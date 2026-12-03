"""V4: paráfrasis con un LLM abierto pequeño ejecutado localmente (requiere GPU; ver notebooks/H4_Colab_GPU.ipynb).

    python -m src.parafrasis

Genera una paráfrasis por mensaje de val y test, aplica el control de calidad del protocolo y guarda:
  data/variaciones/V4_parafrasis.csv   (todas las salidas, con motivo de rechazo y similitud)
  data/variaciones/revision_V4_revisor_{A_Saul,B_Jimena}.csv  (50 pares para revisión manual independiente, κ)
  results/h4/V4_generacion.json        (modelo, versión, parámetros, fecha y tasas de aceptación)

Control de calidad: se rechaza la salida vacía, idéntica, que pierde o agrega marcadores, que agrega enlaces o
dígitos ausentes en el original, o con similitud coseno < 0.70 (Sentence-Transformers).
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd

from src.particiones import cargar_corpus
from src.utils import cargar_config, guardar_json, info_entorno, ruta

INSTRUCCION = (
    "You rewrite SMS messages for a research study on the robustness of spam filters. "
    "Rewrite the message with different wording but the same meaning, tone and intent. "
    "Keep the placeholders [URL], [EMAIL] and [NUM] exactly as they appear. "
    "Do not add links, phone numbers, prices, names, brands or any new information. "
    "Reply with the rewritten message only."
)
MARCADOR = re.compile(r"\[(?:URL|EMAIL|NUM)\]")
ENLACE = re.compile(r"(?:https?://|www\.|\.com\b|\.co\.uk\b|\.net\b)", re.I)


def limpiar(salida: str) -> str:
    t = salida.strip()
    t = re.sub(r"^(?:rewritten message|rewrite|message)\s*:\s*", "", t, flags=re.I)
    t = t.split("\n\n")[0].strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'“”":
        t = t[1:-1].strip()
    return t.strip("“”\"").strip()


def motivo_rechazo(original: str, parafrasis: str) -> str | None:
    if not parafrasis:
        return "vacia"
    if parafrasis.strip().lower() == original.strip().lower():
        return "identica"
    if sorted(MARCADOR.findall(original)) != sorted(MARCADOR.findall(parafrasis)):
        return "marcadores"
    if ENLACE.search(parafrasis) and not ENLACE.search(original):
        return "enlace_agregado"
    dig_o, dig_p = set(re.findall(r"\d+", original)), set(re.findall(r"\d+", MARCADOR.sub("", parafrasis)))
    if dig_p - dig_o:
        return "digitos_agregados"
    return None


def generar_lotes(textos: list[str], cfg: dict, modelo_id: str | None = None) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    modelo_id = modelo_id or cfg["modelo"]
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(modelo_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if disp == "cuda" else torch.float32
    modelo = AutoModelForCausalLM.from_pretrained(modelo_id, dtype=dtype).to(disp).eval()

    salidas = []
    for b in range(0, len(textos), cfg["lote"]):
        lote = textos[b:b + cfg["lote"]]
        prompts = [tok.apply_chat_template([{"role": "system", "content": INSTRUCCION},
                                            {"role": "user", "content": t}],
                                           tokenize=False, add_generation_prompt=True) for t in lote]
        enc = tok(prompts, return_tensors="pt", padding=True).to(disp)
        torch.manual_seed(cfg["semilla"] + b)
        with torch.no_grad():
            gen = modelo.generate(**enc, do_sample=True, temperature=cfg["temperatura"], top_p=cfg["top_p"],
                                  max_new_tokens=cfg["max_tokens_nuevos"], pad_token_id=tok.pad_token_id)
        nuevos = gen[:, enc["input_ids"].shape[1]:]
        salidas += [limpiar(s) for s in tok.batch_decode(nuevos, skip_special_tokens=True)]
        print(f"[V4] {min(b + cfg['lote'], len(textos))}/{len(textos)}", flush=True)
    return salidas


def similitudes(a: list[str], b: list[str], modelo_id: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(modelo_id)
    ea = st.encode(a, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    eb = st.encode(b, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    return (ea * eb).sum(axis=1)


def ejecutar(modelo_id: str | None = None, similitud_id: str | None = None, limite: int | None = None) -> pd.DataFrame:
    cfg_all = cargar_config("variaciones.yaml")
    cfg = cfg_all["V4_parafrasis"]
    df = cargar_corpus()
    df = df[df.particion.isin(cfg["particiones"])].sort_values("id").reset_index(drop=True)
    if limite:
        df = df.head(limite)
    t0 = time.time()
    par = generar_lotes(df.texto.tolist(), cfg, modelo_id)
    sim = similitudes(df.texto.tolist(), par, similitud_id or cfg["similitud_modelo"])
    motivos = [motivo_rechazo(o, p) for o, p in zip(df.texto, par)]
    motivos = [m if m else ("similitud_baja" if s < cfg["similitud_minima"] else None) for m, s in zip(motivos, sim)]

    out = pd.DataFrame({"id": df.id, "particion": df.particion, "variacion": "V4", "texto_variado": par,
                        "cambiado": [p.strip() != o.strip() for o, p in zip(df.texto, par)],
                        "valido": [m is None for m in motivos], "motivo_rechazo": [m or "" for m in motivos],
                        "similitud": np.round(sim, 4)})
    destino = ruta(cfg["salida"])
    destino.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(destino, index=False, encoding="utf-8")

    # Muestra para revisión manual independiente de dos integrantes (κ de Cohen)
    val = out[out.valido].merge(df[["id", "etiqueta", "texto"]], on="id")
    muestra = val.sample(min(cfg["n_revision"], len(val)), random_state=cfg["semilla"]).sort_values("id")
    # Un archivo por revisor, con la misma muestra y sin la respuesta del otro (revisión independiente)
    for clave in ("revision_A", "revision_B"):
        pd.DataFrame({"id": muestra.id, "original": muestra.texto, "parafrasis": muestra.texto_variado,
                      "conserva_significado": ""}).to_csv(ruta(cfg[clave]), index=False, encoding="utf-8")

    import transformers
    resumen = {
        "modelo": modelo_id or cfg["modelo"], "transformers": transformers.__version__,
        "parametros": {k: cfg[k] for k in ("temperatura", "top_p", "max_tokens_nuevos", "lote", "semilla")},
        "instruccion": INSTRUCCION, "similitud_modelo": similitud_id or cfg["similitud_modelo"],
        "similitud_minima": cfg["similitud_minima"], "mensajes": int(len(out)),
        "aceptadas": int(out.valido.sum()), "tasa_aceptacion": round(float(out.valido.mean()), 4),
        "aceptacion_por_clase": {e: round(float(out[df.etiqueta == e].valido.mean()), 4) for e in ("ham", "spam")},
        "rechazos": out.motivo_rechazo[out.motivo_rechazo != ""].value_counts().to_dict(),
        "similitud_media_aceptadas": round(float(out[out.valido].similitud.mean()), 4) if out.valido.any() else None,
        "segundos": round(time.time() - t0, 1), "entorno": info_entorno(),
    }
    guardar_json(resumen, "results/h4/V4_generacion.json")
    print(f"[V4] aceptadas {resumen['aceptadas']}/{resumen['mensajes']} ({100 * resumen['tasa_aceptacion']:.1f}%); "
          f"rechazos {resumen['rechazos']}")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default=None)
    ap.add_argument("--similitud", default=None)
    ap.add_argument("--limite", type=int, default=None, help="Solo para pruebas")
    a = ap.parse_args()
    ejecutar(a.modelo, a.similitud, a.limite)
