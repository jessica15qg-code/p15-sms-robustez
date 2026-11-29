"""Partición 70/15/15 estratificada por clase y agrupada por familia de mensaje (semilla fija).

Una familia nunca queda repartida entre particiones, lo que evita fuga por mensajes casi idénticos.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import cargar_config, guardar_json, ruta


def particionar(df: pd.DataFrame) -> pd.DataFrame:
    cfg = cargar_config("datos.yaml")["particion"]
    assert cfg["bloques_train"] + cfg["bloques_val"] + cfg["bloques_test"] == cfg["n_bloques"]

    sgkf = StratifiedGroupKFold(n_splits=cfg["n_bloques"], shuffle=True, random_state=cfg["semilla"])
    bloque = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df.y, groups=df[cfg["agrupar_por"]])):
        bloque[idx] = k

    corte_val = cfg["bloques_train"]
    corte_test = cfg["bloques_train"] + cfg["bloques_val"]
    df = df.copy()
    df["particion"] = np.select([bloque < corte_val, bloque < corte_test], ["train", "val"], "test")
    verificar(df)
    return df


def verificar(df: pd.DataFrame) -> dict:
    """Comprueba que no haya familias ni textos compartidos entre particiones."""
    fam = df.groupby("familia").particion.nunique()
    txt = df.groupby("texto_original").particion.nunique()
    assert (fam == 1).all(), f"{int((fam > 1).sum())} familias aparecen en más de una partición"
    assert (txt == 1).all(), "Hay textos repetidos entre particiones"
    assert not df.duplicated(["etiqueta", "texto_original"]).any(), "Hay duplicados exactos"
    return {"familias_compartidas": 0, "textos_compartidos": 0}


def resumen_particiones(df: pd.DataFrame) -> dict:
    tabla = pd.crosstab(df.particion, df.etiqueta).reindex(["train", "val", "test"])
    res = {}
    for p, fila in tabla.iterrows():
        n = int(fila.sum())
        res[p] = {"n": n, "ham": int(fila.get("ham", 0)), "spam": int(fila.get("spam", 0)),
                  "porcentaje_del_total": round(100 * n / len(df), 1),
                  "porcentaje_spam": round(100 * fila.get("spam", 0) / n, 2),
                  "familias": int(df.loc[df.particion == p, "familia"].nunique())}
    asignacion = "\n".join(f"{i},{p}" for i, p in df.sort_values("id")[["id", "particion"]].itertuples(index=False))
    res["sha256_asignacion_id_particion"] = hashlib.sha256(asignacion.encode()).hexdigest()
    res["verificacion"] = verificar(df)
    return res


def guardar(df: pd.DataFrame) -> None:
    cfg = cargar_config("datos.yaml")
    destino = ruta(cfg["rutas"]["corpus_procesado"])
    destino.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "etiqueta", "y", "particion", "familia", "texto"]
    df.sort_values("id")[cols].to_csv(destino, index=False, encoding="utf-8")

    resumen = cargar_resumen(cfg)
    resumen["particiones"] = resumen_particiones(df)
    resumen["particiones"]["semilla"] = cfg["particion"]["semilla"]
    guardar_json(resumen, cfg["rutas"]["resumen_datos"])
    for p in ("train", "val", "test"):
        r = resumen["particiones"][p]
        print(f"[particiones] {p}: {r['n']} ({r['porcentaje_del_total']}%), spam {r['porcentaje_spam']}%, "
              f"familias {r['familias']}")
    print(f"[particiones] sin familias ni textos compartidos; huella {resumen['particiones']['sha256_asignacion_id_particion'][:16]}…")


def cargar_resumen(cfg: dict) -> dict:
    import json
    with open(ruta(cfg["rutas"]["resumen_datos"]), encoding="utf-8") as f:
        return json.load(f)


def cargar_corpus() -> pd.DataFrame:
    cfg = cargar_config("datos.yaml")
    return pd.read_csv(ruta(cfg["rutas"]["corpus_procesado"]), encoding="utf-8", keep_default_na=False)
