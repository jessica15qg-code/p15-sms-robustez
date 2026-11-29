"""Reproduce el pipeline completo con un solo comando.

    python run_all.py              # descarga el corpus desde UCI
    python run_all.py --zip RUTA   # usa un .zip del corpus ya descargado (sin red)

Etapas actuales (H3): datos -> particiones -> baseline M0 en validación.
Etapas siguientes (H4): variaciones V1–V4, M1, M2, aumento y pruebas estadísticas.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import baseline, datos, particiones  # noqa: E402
from src.utils import guardar_json, info_entorno  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=None, help="Ruta a un .zip local del corpus (opcional)")
    args = ap.parse_args()

    t0 = time.time()
    print("== 1/3 Datos: descarga, verificación, deduplicación y anonimización")
    df = datos.preparar(args.zip)
    print("== 2/3 Particiones: 70/15/15 estratificada y agrupada por familia")
    df = particiones.particionar(df)
    particiones.guardar(df)
    print("== 3/3 Baseline M0 en validación (el conjunto de prueba no se usa)")
    baseline.ejecutar()
    guardar_json({**info_entorno(), "segundos": round(time.time() - t0, 1)}, "results/entorno.json")
    print(f"== Listo en {time.time() - t0:.1f} s. Resultados en results/ y data/processed/")


if __name__ == "__main__":
    main()
