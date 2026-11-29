"""Utilidades comunes: configuración, semillas, rutas y registro del entorno."""
from __future__ import annotations

import hashlib
import json
import platform
import random
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

RAIZ = Path(__file__).resolve().parents[1]


def ruta(rel: str | Path) -> Path:
    """Convierte una ruta relativa a la raíz del repositorio en absoluta."""
    p = Path(rel)
    return p if p.is_absolute() else RAIZ / p


def cargar_config(nombre: str) -> dict:
    with open(ruta(Path("configs") / nombre), encoding="utf-8") as f:
        return yaml.safe_load(f)


def fijar_semilla(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)


def sha256_bytes(datos: bytes) -> str:
    return hashlib.sha256(datos).hexdigest()


def sha256_archivo(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def guardar_json(obj: dict, destino: str | Path) -> Path:
    p = ruta(destino)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return p


def info_entorno() -> dict:
    paquetes = {}
    for nombre in ("numpy", "pandas", "scikit-learn", "PyYAML", "requests"):
        try:
            paquetes[nombre] = metadata.version(nombre)
        except metadata.PackageNotFoundError:
            paquetes[nombre] = None
    return {
        "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "plataforma": platform.platform(),
        "procesador": platform.processor() or platform.machine(),
        "paquetes": paquetes,
    }
