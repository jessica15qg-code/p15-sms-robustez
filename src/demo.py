"""Demostración en vivo: clasifica un SMS nuevo con M0, M1 y M2, y muestra cómo cambia ante variaciones.

En Colab (GPU):   from src.demo import Demo; d = Demo(); d.analizar("texto del mensaje")
Terminal:         python -m src.demo "texto del mensaje"

M0 y M1 se entrenan en segundos. M2 se carga de modelos/M2_sinA_s42 si existe (lo guarda src/final.py con
--guardar-modelo-demo); si no, se entrena una vez (~2–3 min en GPU) con la configuración congelada.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from src import modelos
from src.datos import anonimizar
from src.particiones import cargar_corpus
from src.utils import cargar_config, ruta
from src.variaciones import aplicar, cargar_wordnet

DIR_M2 = "modelos/M2_sinA_s42"


class Demo:
    def __init__(self, entrenar_m2_si_falta: bool = True, dir_m2: str = DIR_M2):
        cfg = cargar_config("experimentos.yaml")
        base = cargar_config("baseline.yaml")
        self.cfg_var = cargar_config("variaciones.yaml")
        el = json.load(open(ruta("results/h4/configuracion_elegida.json"), encoding="utf-8"))
        lr = json.load(open(ruta("results/h4/M2_entrenamiento.json"), encoding="utf-8"))["lr_elegido"]
        df = cargar_corpus()
        tr = df[df.particion == "train"]
        print("Entrenando M0 y M1 (segundos)...")
        self.sistemas = {"M0 palabras+RL": modelos.entrenar_m0(tr.texto, tr.y.values, base, el["C_M0"]),
                         "M1 caracteres+SVM": modelos.entrenar_m1(tr.texto, tr.y.values, cfg["M1"], el["C_M1"], 42)}
        d = ruta(dir_m2)
        if d.exists():
            print(f"Cargando M2 (DistilBERT) desde {dir_m2}...")
            self.sistemas["M2 DistilBERT"] = self._cargar_m2(d, cfg["M2"])
        elif entrenar_m2_si_falta:
            print("Entrenando M2 (DistilBERT) una vez con la configuración congelada (~2–3 min en GPU)...")
            m2 = modelos.entrenar_m2(tr.texto, tr.y.values, cfg["M2"], lr, 42)
            d.mkdir(parents=True, exist_ok=True)
            m2.modelo.save_pretrained(d)
            m2.tok.save_pretrained(d)
            self.sistemas["M2 DistilBERT"] = m2
        self.wn = cargar_wordnet()
        print("Listo. Use d.analizar('mensaje').")

    @staticmethod
    def _cargar_m2(d, cfg):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        disp = "cuda" if torch.cuda.is_available() else "cpu"
        return modelos.Transformer(AutoModelForSequenceClassification.from_pretrained(d).to(disp),
                                   AutoTokenizer.from_pretrained(d), cfg, disp)

    def variantes(self, texto: str) -> dict[str, str]:
        import copy
        t = anonimizar(texto)
        out = {"original (anonimizado)": t}
        for v in ("V1", "V2", "V3"):
            out[v] = aplicar(t, v, 0, self.cfg_var, self.wn)
        alta = copy.deepcopy(self.cfg_var)
        alta["V1_ortografica"]["proporcion_palabras"] = alta["intensidad_alta"]["V1_proporcion"]
        alta["V2_ofuscacion"]["proporcion_palabras"] = alta["intensidad_alta"]["V2_proporcion"]
        for v in ("V1", "V2"):
            out[v + "a (intensidad alta)"] = aplicar(t, v, 0, alta, self.wn)
        return out

    def analizar(self, texto: str, mostrar_variantes: bool = True) -> pd.DataFrame:
        vs = self.variantes(texto) if mostrar_variantes else {"original (anonimizado)": anonimizar(texto)}
        filas = []
        for nombre, t in vs.items():
            fila = {"versión": nombre, "texto": t}
            for s, m in self.sistemas.items():
                sc = float(m.puntaje([t])[0])
                fila[s] = ("SPAM" if sc >= m.umbral else "ham") + (f" ({sc:.2f})" if s != "M1 caracteres+SVM" else f" (margen {sc:+.2f})")
            filas.append(fila)
        res = pd.DataFrame(filas)
        with pd.option_context("display.max_colwidth", 90, "display.width", 200):
            try:
                from IPython.display import display
                display(res)
            except ImportError:
                print(res.to_string(index=False))
        return res


if __name__ == "__main__":
    Demo().analizar(" ".join(sys.argv[1:]) or "Congratulations! You have won a £500 voucher. Call 09061234567 now to claim.")
