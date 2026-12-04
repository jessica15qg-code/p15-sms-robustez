"""Figura del artículo: caída de recall de spam en prueba por variación y sistema (sin aumento), con IC 95%.

    python -m src.figuras      -> articulo/figuras/caidas_prueba.pdf (y .png)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import ruta

COLORES = {"M0": "#257de0", "M1": "#f47230", "M2": "#00b894"}   # paleta categórica validada (orden fijo)
NOMBRES = {"M0": "M0 · TF-IDF palabras + RL", "M1": "M1 · TF-IDF caracteres + SVM", "M2": "M2 · DistilBERT"}
ORDEN = ["V1", "V2", "V3", "V4", "V1a", "V2a", "V3a"]


def generar() -> None:
    t = pd.read_csv(ruta("results/final/tabla_prueba.csv"))
    t = t[t.aumento == "sin"]
    modelos = [m for m in ("M0", "M1", "M2") if m in set(t.modelo)]
    fig, ax = plt.subplots(figsize=(6.2, 2.6), dpi=200)
    ancho = 0.8 / len(modelos)
    x = np.arange(len(ORDEN))
    for i, m in enumerate(modelos):
        d = t[t.modelo == m].set_index("variacion").reindex(ORDEN)
        c, lo, hi = 100 * d.caida.values, 100 * d.caida_ic_inf.values, 100 * d.caida_ic_sup.values
        pos = x - 0.4 + ancho * (i + 0.5)
        ax.bar(pos, c, width=ancho - 0.02, color=COLORES[m], label=NOMBRES[m], zorder=3,
               edgecolor="white", linewidth=0.6)
        ax.errorbar(pos, c, yerr=[c - lo, hi - c], fmt="none", ecolor="#191919", elinewidth=0.6, capsize=1.5, zorder=4)
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ + 0.12 * (hi_ - lo_))
    ax.axhline(0, color="#666666", linewidth=0.6, zorder=2)
    ax.axvline(3.5, color="#999999", linewidth=0.6, linestyle=(0, (3, 3)), zorder=1)
    ax.text(1.5, 0.99, "Intensidad del protocolo", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=6.5, color="#666666")
    ax.text(5.0, 0.99, "Intensidad alta (exploratorio)", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=6.5, color="#666666")
    ax.set_xticks(x, ORDEN, fontsize=7)
    ax.set_ylabel("Caída de recall de spam (pp)", fontsize=7)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.legend(fontsize=6.3, frameon=False, ncol=len(modelos), loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    d = ruta("articulo/figuras")
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / "caidas_prueba.pdf", bbox_inches="tight")
    fig.savefig(d / "caidas_prueba.png", bbox_inches="tight", dpi=200)
    print(f"[figuras] {d / 'caidas_prueba.pdf'}")


if __name__ == "__main__":
    generar()
