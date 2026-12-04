"""Resumen del análisis manual de errores (docs/analisis_errores.csv) sobre las predicciones en prueba.

    python -m src.errores   -> results/final/errores_taxonomia.csv y .md

La clasificación por categoría es manual (asistida por IA y revisada por el equipo; ver bitácora). Este script
verifica que cada error anotado exista en results/final/errores_candidatos.csv y resume frecuencias.
"""
from __future__ import annotations

import pandas as pd

from src.utils import ruta


def resumir() -> pd.DataFrame:
    a = pd.read_csv(ruta("docs/analisis_errores.csv"), keep_default_na=False)
    c = pd.read_csv(ruta("results/final/errores_candidatos.csv"), keep_default_na=False)
    clave = ["modelo", "conjunto", "id"]
    faltan = a.merge(c[clave], on=clave, how="left", indicator=True).query("_merge == 'left_only'")
    assert faltan.empty, f"Errores anotados que no aparecen en las predicciones: {faltan[clave].values.tolist()}"
    t = a.groupby(["categoria", "descripcion_categoria"]).agg(
        total=("id", "size"), M0=("modelo", lambda s: (s == "M0").sum()), M1=("modelo", lambda s: (s == "M1").sum()),
        M2=("modelo", lambda s: (s == "M2").sum()), FN=("tipo", lambda s: (s == "FN").sum()),
        FP=("tipo", lambda s: (s == "FP").sum())).reset_index()
    t.to_csv(ruta("results/final/errores_taxonomia.csv"), index=False)
    lin = [f"Errores revisados: {len(a)} (M0 {(a.modelo == 'M0').sum()}, M1 {(a.modelo == 'M1').sum()}, "
           f"M2 {(a.modelo == 'M2').sum()}; FN {(a.tipo == 'FN').sum()}, FP {(a.tipo == 'FP').sum()})", "",
           "| Cat. | Descripción | Total | M0 | M1 | M2 | FN | FP |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    lin += [f"| {r.categoria} | {r.descripcion_categoria} | {r.total} | {r.M0} | {r.M1} | {r.M2} | {r.FN} | {r.FP} |"
            for r in t.itertuples()]
    ruta("results/final/errores_taxonomia.md").write_text("\n".join(lin) + "\n", encoding="utf-8")
    print("\n".join(lin))
    return t


if __name__ == "__main__":
    resumir()
