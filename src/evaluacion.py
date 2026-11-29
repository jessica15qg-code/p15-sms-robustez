"""Módulo de evaluación común a todos los sistemas (baseline y propuesta).

Métricas (protocolo H2, sección 10):
  Recall_spam = TP/(TP+FN)      FPR = FP/(FP+TN)      F1 macro = (F1_ham + F1_spam)/2
  Caída_k = Recall_spam(original) - Recall_spam(V_k)      ΔFPR_k = FPR(V_k) - FPR(original)
Intervalos: bootstrap por familia de mensaje.  Comparación: prueba de permutación pareada.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score


def metricas(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {
        "recall_spam": recall_score(y, pred, pos_label=1, zero_division=0),
        "precision_spam": precision_score(y, pred, pos_label=1, zero_division=0),
        "f1_spam": f1_score(y, pred, pos_label=1, zero_division=0),
        "recall_ham": recall_score(y, pred, pos_label=0, zero_division=0),
        "precision_ham": precision_score(y, pred, pos_label=0, zero_division=0),
        "f1_ham": f1_score(y, pred, pos_label=0, zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "exactitud": (tp + tn) / len(y),
    }
    if score is not None and len(np.unique(y)) == 2:
        m["pr_auc_spam"] = average_precision_score(y, score)
    m = {k: float(v) for k, v in m.items()}
    m["matriz_confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return m


def _indices_por_grupo(grupos: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(grupos, return_inverse=True)
    orden = np.argsort(inv, kind="stable")
    cortes = np.cumsum(np.bincount(inv))[:-1]
    return np.split(orden, cortes)


def bootstrap_por_familia(y, pred, grupos, metricas_ic=("recall_spam", "fpr", "f1_macro"),
                          replicas: int = 2000, semilla: int = 42, nivel: float = 0.95) -> dict:
    """IC percentil remuestreando familias completas con reemplazo."""
    y, pred = np.asarray(y), np.asarray(pred)
    bloques = _indices_por_grupo(np.asarray(grupos))
    rng = np.random.default_rng(semilla)
    valores = {k: [] for k in metricas_ic}
    for _ in range(replicas):
        elegidos = rng.integers(0, len(bloques), size=len(bloques))
        idx = np.concatenate([bloques[i] for i in elegidos])
        m = metricas(y[idx], pred[idx])
        for k in metricas_ic:
            valores[k].append(m[k])
    a = (1 - nivel) / 2
    return {k: {"inferior": float(np.quantile(v, a)), "superior": float(np.quantile(v, 1 - a))}
            for k, v in valores.items()}


def prueba_permutacion_pareada(y, pred_a, pred_b, metrica: str = "recall_spam", permutaciones: int = 10000,
                               semilla: int = 42, alternativa: str = "mayor") -> dict:
    """H0: los sistemas A y B son intercambiables. Estadístico: metrica(A) - metrica(B).

    En cada permutación se intercambian al azar, mensaje por mensaje, las predicciones de A y B.
    alternativa="mayor" prueba metrica(A) > metrica(B) (unilateral).
    """
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    obs = metricas(y, a)[metrica] - metricas(y, b)[metrica]
    rng = np.random.default_rng(semilla)
    cuenta = 0
    for _ in range(permutaciones):
        swap = rng.random(len(y)) < 0.5
        pa, pb = np.where(swap, b, a), np.where(swap, a, b)
        d = metricas(y, pa)[metrica] - metricas(y, pb)[metrica]
        cuenta += d >= obs if alternativa == "mayor" else abs(d) >= abs(obs)
    return {"metrica": metrica, "diferencia_observada": float(obs),
            "p_valor": float((cuenta + 1) / (permutaciones + 1)), "permutaciones": permutaciones,
            "alternativa": alternativa}


def holm(p_valores: dict[str, float], alfa: float = 0.05) -> dict[str, dict]:
    """Corrección de Holm-Bonferroni para varias comparaciones (p. ej., V1–V4)."""
    orden = sorted(p_valores.items(), key=lambda kv: kv[1])
    m, res, rechazando = len(orden), {}, True
    for i, (k, p) in enumerate(orden):
        ajustado = min(1.0, p * (m - i))
        rechazando = rechazando and p <= alfa / (m - i)
        res[k] = {"p": p, "p_ajustado_holm": ajustado, "rechaza_H0": rechazando}
    return res
