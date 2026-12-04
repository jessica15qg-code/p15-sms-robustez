"""Genera las tablas LaTeX de resultados del artículo desde results/final/ (sin transcribir números a mano).

    python -m src.tablas_articulo   -> articulo/tablas_resultados.tex
"""
from __future__ import annotations

import pandas as pd

from src.utils import ruta

ORDEN = ["V1", "V2", "V3", "V4", "V1a", "V2a", "V3a"]


def f(x):
    return f"{100 * x:.1f}"


def generar() -> None:
    r = pd.read_csv(ruta("results/final/rendimiento_prueba.csv"))
    t = pd.read_csv(ruta("results/final/tabla_prueba.csv"))
    modelos = [m for m in ("M0", "M1", "M2") if m in set(r.modelo)]
    nombres = {"M0": "M0 (palabras + RL)", "M1": "M1 (caracteres + SVM)", "M2": "M2 (DistilBERT)"}
    lin = [r"\begin{table}[t]", r"\caption{Rendimiento en el conjunto de prueba sobre mensajes originales (775: 98 spam, 677 ham), sin aumento. M2: media $\pm$ d.e.\ de tres semillas. IC 95\% por bootstrap de familias.}",
           r"\label{tab:prueba}", r"\centering\small", r"\begin{tabular}{@{}lrrrl@{}}", r"\toprule",
           r"Sistema & Recall spam & Precisión & FPR & F1 macro [IC 95\%] \\", r"\midrule"]
    for row in r.set_index("modelo").reindex(modelos).itertuples():
        sd = f" $\\pm$ {f(row.f1_macro_sd)}" if row.semillas > 1 else ""
        lin.append(f"{nombres[row.Index]} & {f(row.recall_spam)} & {f(row.precision_spam)} & {f(row.fpr)} & "
                   f"{f(row.f1_macro)}{sd} [{f(row.f1_macro_ic_inferior)}, {f(row.f1_macro_ic_superior)}] \\\\")
    lin += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    cols = [(m, a) for m in modelos for a in ("sin", "con")]
    enc = " & ".join(f"{m}{'' if a == 'sin' else '+A'}" for m, a in cols)
    lin += [r"\begin{table}[t]",
            r"\caption{Caída de recall de spam en prueba (puntos porcentuales) por variación. $\dagger$: el IC 95\% excluye el 0. +A: con aumento ($p=25\%$, dejar una fuera). Valores negativos: el recall sube. En M2, media $\pm$ d.e.\ de tres semillas. Última fila: cambio del FPR sobre ham parafraseado (V4).}",
            r"\label{tab:robustez}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}l" + "r" * len(cols) + r"@{}}", r"\toprule", f"Var. & {enc} \\\\", r"\midrule"]
    for k in ORDEN:
        celdas = []
        for m, a in cols:
            q = t[(t.modelo == m) & (t.aumento == a) & (t.variacion == k)]
            if q.empty:
                celdas.append("--")
                continue
            q = q.iloc[0]
            s = f(q.caida)
            if q.semillas > 1 and pd.notna(q.get("caida_sd_semillas")):
                s += f"$\\pm${f(q.caida_sd_semillas)}"
            if q.caida_ic_inf > 1e-9 or q.caida_ic_sup < -1e-9:
                s += r"$^\dagger$"
            celdas.append(s)
        if k == "V1a":
            lin.append(r"\midrule \multicolumn{" + str(len(cols) + 1) + r"}{@{}l}{\emph{Intensidad alta (exploratorio)}} \\")
        lin.append(f"{k} & " + " & ".join(celdas) + r" \\")
    fpr = []
    for m, a in cols:
        q = t[(t.modelo == m) & (t.aumento == a) & (t.variacion == "V4")]
        fpr.append("--" if q.empty else f(q.iloc[0].delta_fpr))
    lin += [r"\midrule", r"$\Delta$FPR V4 & " + " & ".join(fpr) + r" \\", r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    destino = ruta("articulo/tablas_resultados.tex")
    destino.write_text("\n".join(lin) + "\n", encoding="utf-8")
    print(f"[tablas] {destino}")


if __name__ == "__main__":
    generar()
