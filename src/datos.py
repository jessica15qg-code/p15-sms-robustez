"""Obtención, verificación, limpieza y anonimización del SMS Spam Collection (UCI).

Uso:  python -m src.datos [--zip RUTA_LOCAL]
Sin --zip descarga el corpus desde UCI; con --zip usa un .zip ya descargado.
"""
from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path

import pandas as pd

from src.utils import cargar_config, guardar_json, ruta, sha256_bytes

PATRON_URL = re.compile(r"(?:https?://|www\.)\S+", flags=re.I)
PATRON_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
PATRON_NUM = re.compile(r"\d[\d ().+-]{4,}\d")


def anonimizar(texto: str) -> str:
    """Reemplaza URLs, correos y secuencias numéricas largas por marcadores."""
    texto = PATRON_URL.sub("[URL]", texto)
    texto = PATRON_EMAIL.sub("[EMAIL]", texto)
    return PATRON_NUM.sub("[NUM]", texto)


def familia(texto: str) -> str:
    """Clave de familia de mensaje (protocolo H2, sección 4): minúsculas, dígitos -> 0, espacios colapsados."""
    t = re.sub(r"\d+", "0", texto.lower())
    return re.sub(r"\s+", " ", t).strip()


def obtener_zip(cfg: dict, zip_local: str | None) -> bytes:
    if zip_local:
        return Path(zip_local).read_bytes()
    destino = ruta(cfg["rutas"]["zip_local"])
    if destino.exists():
        return destino.read_bytes()
    import requests

    r = requests.get(cfg["fuente"]["url"], timeout=120)
    r.raise_for_status()
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(r.content)
    return r.content


def leer_corpus(raw: bytes) -> tuple[pd.DataFrame, list[int], int]:
    """Lee líneas 'etiqueta<TAB>texto'; las líneas sin etiqueta se unen al mensaje anterior."""
    texto = raw.decode("utf-8", errors="replace")
    registros, irregulares = [], []
    for i, linea in enumerate(texto.splitlines(), 1):
        if linea.startswith(("ham\t", "spam\t")):
            registros.append(linea.split("\t", 1))
        elif linea.strip():
            irregulares.append(i)
            if registros:
                registros[-1][1] += " " + linea
    df = pd.DataFrame(registros, columns=["etiqueta", "texto_original"])
    df.insert(0, "id", range(len(df)))  # posición en el archivo original (0-based)
    return df, irregulares, texto.count("�")


def preparar(zip_local: str | None = None) -> pd.DataFrame:
    cfg = cargar_config("datos.yaml")
    contenido_zip = obtener_zip(cfg, zip_local)
    with zipfile.ZipFile(io.BytesIO(contenido_zip)) as z:
        nombre = next(x for x in z.namelist() if Path(x).name == cfg["fuente"]["archivo_en_zip"])
        raw = z.read(nombre)

    df, irregulares, no_decodificables = leer_corpus(raw)
    n_leidos = len(df)
    conflictos = int((df.groupby("texto_original").etiqueta.nunique() > 1).sum())

    dup_mask = df.duplicated(["etiqueta", "texto_original"], keep="first")
    n_dup = int(dup_mask.sum())
    if cfg["limpieza"]["eliminar_duplicados_exactos"]:
        df = df.loc[~dup_mask].reset_index(drop=True)
    assert not df.duplicated(["etiqueta", "texto_original"]).any(), "Quedan duplicados exactos"

    df["familia"] = df.texto_original.map(familia)
    df["texto"] = df.texto_original.map(anonimizar) if cfg["limpieza"]["anonimizar"] else df.texto_original
    df["y"] = (df.etiqueta == "spam").astype(int)

    marcadores = {m: int(df.texto.str.contains(re.escape(m)).sum()) for m in ("[URL]", "[EMAIL]", "[NUM]")}
    dist = df.etiqueta.value_counts()
    resumen = {
        "fuente": cfg["fuente"],
        "sha256_zip": sha256_bytes(contenido_zip),
        "sha256_SMSSpamCollection": sha256_bytes(raw),
        "registros_leidos": n_leidos,
        "diferencia_vs_documentado": n_leidos - cfg["fuente"]["tamano_documentado"],
        "lineas_irregulares": irregulares,
        "caracteres_no_decodificables": no_decodificables,
        "textos_con_etiqueta_en_conflicto": conflictos,
        "duplicados_exactos_eliminados": n_dup,
        "registros_tras_deduplicar": int(len(df)),
        "ham": int(dist.get("ham", 0)),
        "spam": int(dist.get("spam", 0)),
        "porcentaje_spam": round(100 * dist.get("spam", 0) / len(df), 2),
        "familias": int(df.familia.nunique()),
        "mensajes_con_marcador": marcadores,
        "longitud_caracteres_por_clase": {
            k: {"media": round(float(v.mean()), 1), "mediana": float(v.median()), "max": int(v.max())}
            for k, v in df.assign(n=df.texto_original.str.len()).groupby("etiqueta").n
        },
    }
    guardar_json(resumen, cfg["rutas"]["resumen_datos"])
    print(f"[datos] leídos {n_leidos} (documentados {cfg['fuente']['tamano_documentado']}); "
          f"duplicados eliminados {n_dup}; quedan {len(df)} "
          f"(ham {resumen['ham']}, spam {resumen['spam']}, {resumen['porcentaje_spam']}% spam); "
          f"familias {resumen['familias']}; conflictos {conflictos}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=None, help="Ruta a un .zip local del corpus (opcional)")
    preparar(ap.parse_args().zip)
