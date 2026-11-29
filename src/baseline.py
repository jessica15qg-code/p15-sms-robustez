"""M0 (baseline): TF-IDF de palabras (1–2 gramos) + regresión logística con ponderación por clase.

Se entrena con 'train', se elige C en 'val' por F1 macro y se reporta en 'val'.
El conjunto de prueba NO se usa aquí: se evalúa una sola vez al final del proyecto.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluacion import bootstrap_por_familia, metricas
from src.particiones import cargar_corpus
from src.utils import cargar_config, fijar_semilla, guardar_json, info_entorno, ruta


def construir(cfg: dict, C: float) -> Pipeline:
    v, c = cfg["vectorizador"], cfg["clasificador"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=v["analyzer"], ngram_range=tuple(v["ngram_range"]),
                                  lowercase=v["lowercase"], sublinear_tf=v["sublinear_tf"], min_df=v["min_df"])),
        ("rl", LogisticRegression(C=C, solver=c["solver"], class_weight=c["class_weight"],
                                  max_iter=c["max_iter"], random_state=cfg["semilla"])),
    ])


def ejecutar() -> dict:
    cfg = cargar_config("baseline.yaml")
    fijar_semilla(cfg["semilla"])
    df = cargar_corpus()
    train, val = df[df.particion == "train"], df[df.particion == "val"]
    assert set(df.particion) == {"train", "val", "test"}

    filas, mejor = [], None
    for C in cfg["clasificador"]["rejilla_C"]:
        modelo = construir(cfg, C).fit(train.texto, train.y)
        score = modelo.predict_proba(val.texto)[:, 1]
        pred = (score >= cfg["umbral"]).astype(int)
        m = metricas(val.y.values, pred, score)
        filas.append({"C": C, **{k: v for k, v in m.items() if k != "matriz_confusion"}})
        if mejor is None or m["f1_macro"] > mejor[1]["f1_macro"]:
            mejor = (C, m, modelo, score, pred)

    C, m, modelo, score, pred = mejor
    ic = bootstrap_por_familia(val.y.values, pred, val.familia.values,
                               replicas=cfg["evaluacion"]["bootstrap_replicas"],
                               semilla=cfg["evaluacion"]["bootstrap_semilla"],
                               nivel=cfg["evaluacion"]["nivel_confianza"])

    pd.DataFrame(filas).round(4).to_csv(ruta(cfg["salidas"]["rejilla"]), index=False)
    pd.DataFrame({"id": val.id.values, "y": val.y.values, "pred": pred, "score_spam": np.round(score, 6)}) \
        .to_csv(ruta(cfg["salidas"]["predicciones"]), index=False)

    resultado = {
        "sistema": cfg["nombre"],
        "particion_evaluada": "val",
        "conjunto_prueba_usado": False,
        "n_train": int(len(train)), "n_val": int(len(val)),
        "C_elegido": C,
        "criterio_seleccion": "F1 macro en validación",
        "umbral": cfg["umbral"],
        "n_caracteristicas": int(len(modelo.named_steps["tfidf"].vocabulary_)),
        "metricas": m,
        "ic95_bootstrap_por_familia": ic,
        "configuracion": cfg,
        "entorno": info_entorno(),
    }
    guardar_json(resultado, cfg["salidas"]["metricas"])
    print(f"[baseline] C={C} | val: recall_spam={m['recall_spam']:.4f} "
          f"[{ic['recall_spam']['inferior']:.4f}, {ic['recall_spam']['superior']:.4f}] | "
          f"FPR={m['fpr']:.4f} | F1 macro={m['f1_macro']:.4f} "
          f"[{ic['f1_macro']['inferior']:.4f}, {ic['f1_macro']['superior']:.4f}]")
    return resultado


if __name__ == "__main__":
    ejecutar()
