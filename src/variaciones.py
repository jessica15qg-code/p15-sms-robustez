"""Variaciones textuales controladas V1–V3 (protocolo H2, sección 7).

V1 ortográfica: intercambio, omisión o duplicación de letras en 10–20% de las palabras de 4+ letras.
V2 ofuscación: leetspeak, homoglifos Unicode o separadores dentro de 10–20% de las palabras de 3+ letras.
V3 léxica: hasta 20% de las palabras de contenido sustituidas por sinónimos de WordNet.

Cada mensaje usa un generador aleatorio propio derivado de (semilla, variación, id), de modo que el
resultado no depende del orden de procesamiento. Los marcadores [URL], [EMAIL] y [NUM] no se tocan.
V4 (paráfrasis con LLM) está en src/parafrasis.py.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from src.utils import cargar_config, ruta

TOKEN = re.compile(r"\[(?:URL|EMAIL|NUM)\]|[A-Za-z]+|[^A-Za-z\[]+|\[")
LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
HOMOGLIFOS = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х",
              "y": "у", "i": "і"}  # letras cirílicas visualmente idénticas
STOPWORDS = set("""a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have having
he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not
now of off on once only or other our ours ourselves out over own same she should so some such than that the their
theirs them themselves then there these they this those through to too under until up very was we were what when
where which while who whom why will with would you your yours yourself yourselves u ur r im dont cant ill ok""".split())


def rng_mensaje(semilla: int, variacion: str, id_: int) -> np.random.Generator:
    h = hashlib.sha256(f"{semilla}|{variacion}|{id_}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _elegibles(tokens: list[str], minimo: int) -> list[int]:
    return [i for i, t in enumerate(tokens) if t.isalpha() and len(t) >= minimo]


def _n_cambios(rng, n_eleg: int, rango) -> int:
    if n_eleg == 0:
        return 0
    return max(1, int(round(n_eleg * rng.uniform(*rango))))


def _ortografica(w: str, rng) -> str:
    op = rng.choice(["intercambio", "omision", "duplicacion"])
    if op == "intercambio" and len(w) >= 4:
        j = int(rng.integers(1, len(w) - 2))       # letras interiores: se conservan primera y última
        return w[:j] + w[j + 1] + w[j] + w[j + 2:]
    j = int(rng.integers(1, len(w) - 1))
    if op == "omision":
        return w[:j] + w[j + 1:]
    return w[:j] + w[j] + w[j:]                    # duplicación


def _ofuscada(w: str, rng) -> str:
    op = rng.choice(["leet", "homoglifo", "separador"])
    if op == "leet":
        pos = [j for j, ch in enumerate(w) if ch.lower() in LEET]
        if pos:
            for j in rng.choice(pos, size=max(1, len(pos) // 2), replace=False):
                w = w[:j] + LEET[w[j].lower()] + w[j + 1:]
            return w
    if op == "homoglifo":
        pos = [j for j, ch in enumerate(w) if ch.lower() in HOMOGLIFOS]
        if pos:
            for j in rng.choice(pos, size=max(1, len(pos) // 2), replace=False):
                ch = HOMOGLIFOS[w[j].lower()]
                w = w[:j] + (ch.upper() if w[j].isupper() else ch) + w[j + 1:]
            return w
    sep = str(rng.choice([".", " ", "-"]))
    return sep.join(w)


def _sinonimo(w: str, rng, wn, sentidos: int) -> str | None:
    if w.lower() in STOPWORDS or len(w) < 3:
        return None
    synsets = wn.synsets(w.lower())
    if not synsets:
        return None
    pos = synsets[0].pos()                       # categoría más frecuente de la palabra
    cands, frecuentes = set(), set()
    for s in wn.synsets(w.lower(), pos=pos)[:sentidos]:
        for lem in s.lemmas():
            nombre = lem.name()
            if nombre.lower() != w.lower() and nombre.isascii() and nombre.isalpha():
                cands.add(nombre)
                if lem.count() > 0:              # sinónimos atestiguados en SemCor: más naturales
                    frecuentes.add(nombre)
    cands = frecuentes or cands
    if not cands:
        return None
    s = str(rng.choice(sorted(cands)))
    if w.isupper():
        return s.upper()
    return s.capitalize() if w[0].isupper() else s


def aplicar(texto: str, variacion: str, id_: int, cfg: dict, wn=None) -> str:
    rng = rng_mensaje(cfg["semilla"], variacion, id_)
    tokens = TOKEN.findall(texto)
    if variacion == "V1":
        c = cfg["V1_ortografica"]
        eleg = _elegibles(tokens, c["longitud_minima"])
        for i in rng.choice(eleg, size=_n_cambios(rng, len(eleg), c["proporcion_palabras"]), replace=False) if eleg else []:
            tokens[i] = _ortografica(tokens[i], rng)
    elif variacion == "V2":
        c = cfg["V2_ofuscacion"]
        eleg = _elegibles(tokens, c["longitud_minima"])
        for i in rng.choice(eleg, size=_n_cambios(rng, len(eleg), c["proporcion_palabras"]), replace=False) if eleg else []:
            tokens[i] = _ofuscada(tokens[i], rng)
    elif variacion == "V3":
        c = cfg["V3_lexica"]
        eleg = [i for i in _elegibles(tokens, 3) if tokens[i].lower() not in STOPWORDS]
        limite = int(np.floor(len(eleg) * c["proporcion_max_palabras"])) or (1 if eleg else 0)
        hechos = 0
        for i in rng.permutation(eleg) if eleg else []:
            if hechos >= limite:
                break
            s = _sinonimo(tokens[i], rng, wn, c["sentidos_wordnet"])
            if s:
                tokens[i] = s
                hechos += 1
    else:
        raise ValueError(variacion)
    return "".join(tokens)


def cargar_wordnet():
    import nltk
    try:
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
    return wn


def generar(df: pd.DataFrame) -> pd.DataFrame:
    """Genera V1–V3 para todas las particiones y guarda data/variaciones/variaciones_v1_v3.csv."""
    cfg = cargar_config("variaciones.yaml")
    wn = cargar_wordnet()
    filas = []
    for v in ("V1", "V2", "V3"):
        for r in df.itertuples(index=False):
            nuevo = aplicar(r.texto, v, int(r.id), cfg, wn)
            filas.append((int(r.id), r.particion, v, nuevo, nuevo != r.texto, True))
    # Intensidad alta (exploratoria): V1a, V2a, V3a solo en val y test
    import copy
    alta = cfg["intensidad_alta"]
    cfg_a = copy.deepcopy(cfg)
    cfg_a["V1_ortografica"]["proporcion_palabras"] = alta["V1_proporcion"]
    cfg_a["V2_ofuscacion"]["proporcion_palabras"] = alta["V2_proporcion"]
    cfg_a["V3_lexica"]["proporcion_max_palabras"] = alta["V3_proporcion_max"]
    sub = df[df.particion.isin(alta["particiones"])]
    for v in ("V1", "V2", "V3"):
        for r in sub.itertuples(index=False):
            nuevo = aplicar(r.texto, v, int(r.id), cfg_a, wn)
            filas.append((int(r.id), r.particion, v + "a", nuevo, nuevo != r.texto, True))
    out = pd.DataFrame(filas, columns=["id", "particion", "variacion", "texto_variado", "cambiado", "valido"])
    destino = ruta(cfg["salida"])
    destino.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(destino, index=False, encoding="utf-8")
    for v, g in out.groupby("variacion"):
        print(f"[variaciones] {v}: {g.cambiado.mean() * 100:.1f}% de los mensajes modificados")
    return out


def cargar_todas(df: pd.DataFrame) -> pd.DataFrame:
    """V1–V3 (generadas) + V4 (paráfrasis en caché, si existe)."""
    cfg = cargar_config("variaciones.yaml")
    v13 = pd.read_csv(ruta(cfg["salida"]), encoding="utf-8", keep_default_na=False)
    partes = [v13]
    p4 = ruta(cfg["V4_parafrasis"]["salida"])
    if p4.exists():
        v4 = pd.read_csv(p4, encoding="utf-8", keep_default_na=False)
        v4["valido"] = v4.valido.astype(str).str.lower().isin(["true", "1"])
        partes.append(v4[["id", "particion", "variacion", "texto_variado", "cambiado", "valido"]])
    todas = pd.concat(partes, ignore_index=True)
    todas["cambiado"] = todas.cambiado.astype(str).str.lower().isin(["true", "1"])
    todas["valido"] = todas.valido.astype(str).str.lower().isin(["true", "1"])
    return todas
