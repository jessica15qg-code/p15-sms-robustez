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


# ------------------------------------------------------------------ H4: robustez (pares original–variado)
def _tasas(y, pred, w=None):
    """Recall de spam y FPR ponderados; w puede ser una matriz (réplicas x mensajes)."""
    y = np.asarray(y)
    pred = np.asarray(pred, dtype=float)
    if w is None:
        w = np.ones((1, len(y)))
    spam, ham = (y == 1).astype(float), (y == 0).astype(float)
    rec = (w * pred * spam).sum(1) / np.maximum((w * spam).sum(1), 1e-12)
    fpr = (w * pred * ham).sum(1) / np.maximum((w * ham).sum(1), 1e-12)
    return rec, fpr


def robustez(y, pred_orig_por_semilla, pred_var_por_semilla, grupos, replicas: int = 2000, semilla: int = 42,
             nivel: float = 0.95) -> dict:
    """Caída de recall y ΔFPR promediados sobre semillas, con IC por bootstrap de familias.

    pred_*_por_semilla: lista de arreglos (uno por semilla) sobre los mismos mensajes.
    En cada réplica se remuestrean familias completas y se recalcula el promedio sobre semillas.
    """
    y = np.asarray(y)
    _, fam = np.unique(np.asarray(grupos), return_inverse=True)
    rng = np.random.default_rng(semilla)
    conteos = rng.multinomial(fam.max() + 1, np.full(fam.max() + 1, 1 / (fam.max() + 1)), size=replicas)
    W = conteos[:, fam].astype(float)
    puntual, boot = {}, {}
    for nombre, W_ in (("puntual", None), ("boot", W)):
        acum = {k: [] for k in ("recall_orig", "recall_var", "fpr_orig", "fpr_var")}
        for po, pv in zip(pred_orig_por_semilla, pred_var_por_semilla):
            ro, fo = _tasas(y, po, W_)
            rv, fv = _tasas(y, pv, W_)
            for k, v in zip(acum, (ro, rv, fo, fv)):
                acum[k].append(v)
        medias = {k: np.mean(v, axis=0) for k, v in acum.items()}
        medias["caida"] = medias["recall_orig"] - medias["recall_var"]
        medias["delta_fpr"] = medias["fpr_var"] - medias["fpr_orig"]
        (puntual if W_ is None else boot).update(medias)
    a = (1 - nivel) / 2
    res = {k: float(v[0]) for k, v in puntual.items()}
    for k in ("caida", "delta_fpr", "recall_var", "fpr_var"):
        res[f"{k}_ic_inf"] = float(np.quantile(boot[k], a))
        res[f"{k}_ic_sup"] = float(np.quantile(boot[k], 1 - a))
    if len(pred_orig_por_semilla) > 1:
        caidas = [_tasas(y, po)[0][0] - _tasas(y, pv)[0][0] for po, pv in zip(pred_orig_por_semilla, pred_var_por_semilla)]
        res["caida_sd_semillas"] = float(np.std(caidas, ddof=1))
    res["n_spam"], res["n_ham"] = int((y == 1).sum()), int((y == 0).sum())
    return res


def permutacion_caida(y, orig_a, var_a, orig_b, var_b, permutaciones: int = 10000, semilla: int = 42) -> dict:
    """Prueba de permutación pareada, unilateral. H1: caída(A) < caída(B).

    Estadístico: caída(B) - caída(A), sobre los mensajes spam. En cada permutación se intercambian, mensaje por
    mensaje, las predicciones (original y variada, juntas) de A y B.
    """
    y = np.asarray(y)
    s = y == 1
    d_a = np.asarray(orig_a)[s].astype(float) - np.asarray(var_a)[s].astype(float)
    d_b = np.asarray(orig_b)[s].astype(float) - np.asarray(var_b)[s].astype(float)
    delta = d_b - d_a
    obs = delta.mean()
    rng = np.random.default_rng(semilla)
    signos = rng.choice([-1.0, 1.0], size=(permutaciones, len(delta)))
    perm = signos @ delta / len(delta)
    p = (np.sum(perm >= obs - 1e-12) + 1) / (permutaciones + 1)
    return {"diferencia_caidas_B_menos_A": float(obs), "p_valor": float(p), "permutaciones": permutaciones,
            "n_spam": int(s.sum())}
