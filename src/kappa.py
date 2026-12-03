"""Acuerdo entre revisores sobre las paráfrasis V4 (κ de Cohen).

Cada revisor llena, sin ver el archivo del otro, la columna `conserva_significado` de su archivo:
  data/variaciones/revision_V4_revisor_A_Saul.csv   y   data/variaciones/revision_V4_revisor_B_Jimena.csv
"si" = la paráfrasis conserva el significado y la intención del original (y sigue siendo ham/spam igual).

    python -m src.kappa
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.utils import cargar_config, guardar_json, ruta

NORMAL = {"si": 1, "sí": 1, "s": 1, "1": 1, "yes": 1, "no": 0, "n": 0, "0": 0}


def calcular() -> dict | None:
    cfg = cargar_config("variaciones.yaml")["V4_parafrasis"]
    pa, pb = ruta(cfg["revision_A"]), ruta(cfg["revision_B"])
    if not (pa.exists() and pb.exists()):
        print("[kappa] no existen las hojas de revisión (generar V4 primero)")
        return None
    ra = pd.read_csv(pa, encoding="utf-8", keep_default_na=False, dtype=str)
    rb = pd.read_csv(pb, encoding="utf-8", keep_default_na=False, dtype=str)
    df = ra[["id", "conserva_significado"]].merge(rb[["id", "conserva_significado"]], on="id", suffixes=("_A", "_B"))
    a = df.conserva_significado_A.str.strip().str.lower().map(NORMAL)
    b = df.conserva_significado_B.str.strip().str.lower().map(NORMAL)
    completos = a.notna() & b.notna()
    if completos.sum() < len(df):
        print(f"[kappa] revisión incompleta: {int(completos.sum())}/{len(df)} filas con ambas respuestas")
        if completos.sum() == 0:
            return None
    a, b = a[completos].astype(int), b[completos].astype(int)
    res = {"n": int(completos.sum()), "kappa_cohen": round(float(cohen_kappa_score(a, b)), 4),
           "acuerdo_observado": round(float((a == b).mean()), 4),
           "proporcion_conserva_A": round(float(a.mean()), 4), "proporcion_conserva_B": round(float(b.mean()), 4),
           "proporcion_conserva_ambos": round(float(((a == 1) & (b == 1)).mean()), 4)}
    guardar_json(res, "results/h4/kappa_V4.json")
    print(f"[kappa] n={res['n']} κ={res['kappa_cohen']} acuerdo={res['acuerdo_observado']} "
          f"conserva (ambos)={res['proporcion_conserva_ambos']}")
    return res


if __name__ == "__main__":
    calcular()
