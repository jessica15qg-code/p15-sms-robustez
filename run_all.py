"""Reproduce el pipeline completo con un solo comando.

    python run_all.py                    # H3 + H4 en CPU; M2 y V4 desde las salidas en caché del repositorio
    python run_all.py --zip RUTA         # usa un .zip del corpus ya descargado (sin red)
    python run_all.py --entrenar-m2      # reentrena DistilBERT (GPU; ~30–40 min en una T4)
    python run_all.py --generar-v4       # regenera las paráfrasis V4 con el LLM (GPU; ~10 min)
    python run_all.py --etapa h3         # solo datos, particiones y baseline
    python run_all.py --etapa final --entrenar-m2   # evaluación final en prueba reentrenando M2 (GPU)

Etapas: (H3) datos -> particiones -> baseline M0; (H4) variaciones V1–V3 [+ V4] -> M0, M1, M2 sin/con aumento ->
tabla principal y pruebas de hipótesis en validación; (FINAL) evaluación única en prueba con la configuración
congelada, tablas, pruebas y candidatos para el análisis de errores (src/final.py).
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
    ap.add_argument("--etapa", choices=["h3", "h4", "final", "todo"], default="todo")
    ap.add_argument("--entrenar-m2", action="store_true", help="Reentrenar DistilBERT (GPU)")
    ap.add_argument("--generar-v4", action="store_true", help="Regenerar paráfrasis V4 con el LLM (GPU)")
    args = ap.parse_args()

    t0 = time.time()
    if args.etapa in ("h3", "todo"):
        print("== H3 · 1/3 Datos: descarga, verificación, deduplicación y anonimización")
        df = datos.preparar(args.zip)
        print("== H3 · 2/3 Particiones: 70/15/15 estratificada y agrupada por familia")
        df = particiones.particionar(df)
        particiones.guardar(df)
        print("== H3 · 3/3 Baseline M0 en validación (el conjunto de prueba no se usa)")
        baseline.ejecutar()
    if args.etapa in ("h4", "todo"):
        from src import experimentos, variaciones
        print("== H4 · 1/3 Variaciones V1–V3")
        variaciones.generar(particiones.cargar_corpus())
        if args.generar_v4:
            from src import parafrasis
            print("== H4 · Paráfrasis V4 con LLM")
            parafrasis.ejecutar()
        print("== H4 · 2/3 y 3/3 Modelos sin/con aumento, tabla principal y pruebas")
        experimentos.ejecutar(entrenar_m2=args.entrenar_m2)
        from src import kappa
        kappa.calcular()
    if args.etapa in ("final", "todo"):
        from src import final
        print("== FINAL · Evaluación única en el conjunto de prueba (configuración congelada)")
        final.ejecutar(entrenar_m2=args.entrenar_m2 and args.etapa == "final")
        from src import errores, figuras, tablas_articulo
        errores.resumir()
        figuras.generar()
        tablas_articulo.generar()
    guardar_json({**info_entorno(), "segundos": round(time.time() - t0, 1)}, "results/entorno.json")
    print(f"== Listo en {time.time() - t0:.1f} s. Resultados en results/ y data/")


if __name__ == "__main__":
    main()
