"""Experimentos H4 en validación: M0, M1 y M2, sin y con aumento, sobre pares original–variado (V1–V4).

    python -m src.experimentos                 # usa predicciones de M2 en caché (results/h4/predicciones/M2_*)
    python -m src.experimentos --entrenar-m2   # reentrena DistilBERT (GPU recomendada, ~30–40 min en T4)

El conjunto de prueba no se usa aquí.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import modelos
from src.evaluacion import holm, metricas, permutacion_caida, robustez
from src.particiones import cargar_corpus
from src.utils import cargar_config, guardar_json, info_entorno, ruta
from src.variaciones import cargar_todas

CONJUNTOS = ["orig", "V1", "V2", "V3", "V4"]


# ------------------------------------------------------------------ datos de evaluación y aumento
def conjuntos_validacion(val: pd.DataFrame, var: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """orig + cada Vk como pares (id, texto_variado) válidos de validación."""
    out = {"orig": val[["id", "y", "familia", "texto"]].rename(columns={"texto": "x"})}
    for k in ("V1", "V2", "V3", "V4", "V1a", "V2a", "V3a"):
        v = var[(var.variacion == k) & (var.particion == "val") & var.valido]
        if len(v):
            out[k] = val[["id", "y", "familia"]].merge(v[["id", "texto_variado"]], on="id") \
                .rename(columns={"texto_variado": "x"})
    return out


def aumentar(train: pd.DataFrame, var: pd.DataFrame, familias: list[str], p: float, semilla: int):
    """Agrega a una proporción p de train una copia variada (familia elegida al azar entre 'familias')."""
    clave = f"{semilla}|{'-'.join(familias)}|{p}"
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(clave.encode()).digest()[:8], "little"))
    elegidos = train.sample(frac=p, random_state=int(rng.integers(0, 2**31 - 1))).copy()
    elegidos["variacion"] = rng.choice(familias, size=len(elegidos))
    vt = var[(var.particion == "train") & var.variacion.isin(familias)][["id", "variacion", "texto_variado"]]
    extra = elegidos.merge(vt, on=["id", "variacion"])
    textos = pd.concat([train.texto, extra.texto_variado], ignore_index=True)
    y = np.concatenate([train.y.values, extra.y.values])
    return textos, y, len(extra)


def nombre_condicion(familias: list[str] | None, p: float) -> str:
    return "sinA" if not familias else f"A{int(round(p * 100))}_{'-'.join(familias)}"


# ------------------------------------------------------------------ predicciones
def predecir_todos(modelo, ev: dict[str, pd.DataFrame]) -> pd.DataFrame:
    partes = []
    for k, d in ev.items():
        s = modelo.puntaje(d.x)
        partes.append(pd.DataFrame({"conjunto": k, "id": d.id.values, "y": d.y.values,
                                    "score": np.round(s, 6), "pred": (s >= modelo.umbral).astype(int)}))
    return pd.concat(partes, ignore_index=True)


def guardar_pred(pred: pd.DataFrame, modelo: str, cond: str, semilla: int, cfg: dict) -> None:
    d = ruta(cfg["salidas"]["predicciones"])
    d.mkdir(parents=True, exist_ok=True)
    pred.to_csv(d / f"{modelo}__{cond}__s{semilla}.csv", index=False)


def cargar_preds(cfg: dict) -> dict[tuple, pd.DataFrame]:
    preds = {}
    for f in sorted(ruta(cfg["salidas"]["predicciones"]).glob("*.csv")):
        m, c, s = f.stem.split("__")
        preds[(m, c, int(s[1:]))] = pd.read_csv(f)
    return preds


# ------------------------------------------------------------------ entrenamiento
def correr_sklearn(nombre, entrenar, train, var, ev, cfg) -> None:
    exp = cfg["aumento"]
    print(f"== {nombre}: sin aumento")
    guardar_pred(predecir_todos(entrenar(train.texto, train.y.values), ev), nombre, "sinA", cfg["semilla_base"], cfg)
    for p in exp["proporciones"]:
        for fams in {tuple(f) for f in exp["familias_por_evaluacion"].values()}:
            x, y, n = aumentar(train, var, list(fams), p, cfg["semilla_base"])
            print(f"== {nombre}: aumento p={p:.2f} con {'+'.join(fams)} (+{n} mensajes)")
            guardar_pred(predecir_todos(entrenar(x, y), ev), nombre, nombre_condicion(list(fams), p),
                         cfg["semilla_base"], cfg)


def elegir_C(entrenar_C, rejilla, train, val) -> tuple[float, list]:
    filas = []
    for C in rejilla:
        m = metricas(val.y.values, entrenar_C(C).predecir(val.texto))
        filas.append({"C": C, "f1_macro": m["f1_macro"], "recall_spam": m["recall_spam"], "fpr": m["fpr"]})
    mejor = max(filas, key=lambda r: r["f1_macro"])  # empate: el primero (más regularizado)
    return mejor["C"], filas


def elegir_p(tabla: pd.DataFrame, modelo: str, max_fpr: float) -> float:
    """p con menor caída media (V1–V4) entre las que no suben el FPR variado más de max_fpr vs. sin aumento."""
    t = tabla[tabla.modelo == modelo]
    base = t[t.aumento == "sin"].set_index("variacion").fpr_var
    cands = []
    for p, g in t[t.aumento == "con"].groupby("p"):
        g = g.set_index("variacion")
        ok = bool(((g.fpr_var - base.reindex(g.index)) <= max_fpr + 1e-12).all())
        cands.append((not ok, round(float(g.caida.mean()), 6), p))  # empate exacto: gana la p menor
    return sorted(cands)[0][2]


# ------------------------------------------------------------------ análisis
def filas_robustez(preds, modelo, cond, semillas, variaciones, familias_eval, ev, cfg_est, aumento, p):
    filas = []
    for k in variaciones:
        if k not in ev:
            continue
        c = cond if aumento == "sin" else nombre_condicion(familias_eval[k], p)
        if any((modelo, c, s) not in preds for s in semillas):
            continue
        ids = ev[k].id.values
        po, pv = [], []
        for s in semillas:
            pr = preds[(modelo, c, s)]
            o = pr[pr.conjunto == "orig"].set_index("id").pred.reindex(ids).values
            v = pr[pr.conjunto == k].set_index("id").pred.reindex(ids).values
            po.append(o)
            pv.append(v)
        r = robustez(ev[k].y.values, po, pv, ev[k].familia.values, replicas=cfg_est["bootstrap_replicas"])
        f1o = np.mean([metricas(ev[k].y.values, o)["f1_macro"] for o in po])
        f1v = np.mean([metricas(ev[k].y.values, v)["f1_macro"] for v in pv])
        filas.append({"modelo": modelo, "aumento": aumento, "p": p, "condicion": c, "variacion": k,
                      "semillas": len(semillas), **r, "f1_macro_orig": f1o, "f1_macro_var": f1v})
    return filas


def pares(preds, ev, k, a, b, s_a, s_b):
    ids = ev[k].id.values
    def g(key, conj):
        pr = preds[key]
        return pr[pr.conjunto == conj].set_index("id").pred.reindex(ids).values
    return ev[k].y.values, g((a[0], a[1], s_a), "orig"), g((a[0], a[1], s_a), k), g((b[0], b[1], s_b), "orig"), g((b[0], b[1], s_b), k)


def ejecutar(entrenar_m2: bool = False, modelo_m2: str | None = None) -> dict:
    cfg = cargar_config("experimentos.yaml")
    cfg_base = cargar_config("baseline.yaml")
    est = cfg["estadistica"]
    df = cargar_corpus()
    var = cargar_todas(df)
    train, val = df[df.particion == "train"], df[df.particion == "val"]
    ev = conjuntos_validacion(val, var)
    print(f"[H4] conjuntos de validación: {', '.join(f'{k} ({len(v)})' for k, v in ev.items())}")
    familias_eval = dict(cfg["aumento"]["familias_por_evaluacion"])
    for k in cfg.get("variaciones_exploratorias", []):
        familias_eval[k] = familias_eval[k.rstrip("a")]
    s0 = cfg["semilla_base"]
    todas_var = cfg["variaciones"] + cfg.get("variaciones_exploratorias", [])

    # --- M0 (C fijo del H3) y M1 (C elegido en validación)
    C0 = json.load(open(ruta(cfg_base["salidas"]["metricas"]), encoding="utf-8"))["C_elegido"]
    correr_sklearn("M0", lambda x, y: modelos.entrenar_m0(x, y, cfg_base, C0), train, var, ev, cfg)
    C1, rejilla1 = elegir_C(lambda C: modelos.entrenar_m1(train.texto, train.y.values, cfg["M1"], C, s0),
                            cfg["M1"]["rejilla_C"], train, val)
    print(f"== M1: C elegido en validación = {C1}")
    correr_sklearn("M1", lambda x, y: modelos.entrenar_m1(x, y, cfg["M1"], C1, s0), train, var, ev, cfg)

    preds = cargar_preds(cfg)
    filas = []
    for m in ("M0", "M1"):
        filas += filas_robustez(preds, m, "sinA", [s0], cfg["variaciones"], familias_eval, ev, est, "sin", 0.0)
        for p in cfg["aumento"]["proporciones"]:
            filas += filas_robustez(preds, m, None, [s0], cfg["variaciones"], familias_eval, ev, est, "con", p)
    sens = pd.DataFrame(filas)
    p_elegida = {m: elegir_p(sens, m, cfg["aumento"]["max_incremento_fpr"]) for m in ("M0", "M1")}
    print(f"[H4] proporción de aumento elegida en validación: {p_elegida}")

    # --- M2 (DistilBERT)
    c2 = cfg["M2"]
    info_m2 = {}
    if entrenar_m2:
        lrs = []
        for lr in c2["rejilla_lr"]:
            print(f"== M2: selección de lr={lr} (semilla {s0}, sin aumento)")
            mod = modelos.entrenar_m2(train.texto, train.y.values, c2, lr, s0, modelo_m2)
            pr = predecir_todos(mod, ev)
            f1 = metricas(pr[pr.conjunto == "orig"].y.values, pr[pr.conjunto == "orig"].pred.values)["f1_macro"]
            lrs.append((f1, -lr, lr, pr))
        f1, _, lr, pr = max(lrs, key=lambda t: (t[0], t[1]))  # empate: lr menor
        info_m2 = {"lr_elegido": lr, "seleccion_lr": [{"lr": t[2], "f1_macro_val": t[0]} for t in lrs]}
        guardar_pred(pr, "M2", "sinA", s0, cfg)
        for s in c2["semillas"]:
            if s != s0:
                print(f"== M2: sin aumento, semilla {s}")
                guardar_pred(predecir_todos(modelos.entrenar_m2(train.texto, train.y.values, c2, lr, s, modelo_m2), ev),
                             "M2", "sinA", s, cfg)
        p2 = p_elegida["M1"]
        for fams in sorted({tuple(f) for f in familias_eval.values()}):
            x, y, n = aumentar(train, var, list(fams), p2, s0)
            for s in c2["semillas"]:
                print(f"== M2: aumento p={p2:.2f} con {'+'.join(fams)} (+{n}), semilla {s}")
                guardar_pred(predecir_todos(modelos.entrenar_m2(x, y, c2, lr, s, modelo_m2), ev), "M2",
                             nombre_condicion(list(fams), p2), s, cfg)
        guardar_json({**info_m2, "p_aumento": p2, "modelo": modelo_m2 or c2["modelo"], "entorno": info_entorno()},
                     Path(cfg["salidas"]["dir"]) / "M2_entrenamiento.json")
        preds = cargar_preds(cfg)
    elif (ruta(cfg["salidas"]["dir"]) / "M2_entrenamiento.json").exists():
        info_m2 = json.load(open(ruta(cfg["salidas"]["dir"]) / "M2_entrenamiento.json", encoding="utf-8"))
        print(f"[H4] M2: se usan las predicciones en caché (lr={info_m2.get('lr_elegido')})")
    hay_m2 = any(k[0] == "M2" for k in preds)
    if not hay_m2:
        print("[H4] AVISO: no hay predicciones de M2; ejecute con --entrenar-m2 en GPU")

    # --- tabla principal (p elegida para M0/M1; p de M1 para M2)
    principal = [f for f in filas if f["aumento"] == "sin" or f["p"] == p_elegida[f["modelo"]]]
    expl_v = cfg.get("variaciones_exploratorias", [])
    for m in ("M0", "M1"):
        principal += filas_robustez(preds, m, "sinA", [s0], expl_v, familias_eval, ev, est, "sin", 0.0)
        principal += filas_robustez(preds, m, None, [s0], expl_v, familias_eval, ev, est, "con", p_elegida[m])
    if hay_m2:
        sem = c2["semillas"]
        p2 = info_m2.get("p_aumento", p_elegida["M1"])
        principal += filas_robustez(preds, "M2", "sinA", sem, todas_var, familias_eval, ev, est, "sin", 0.0)
        principal += filas_robustez(preds, "M2", None, sem, todas_var, familias_eval, ev, est, "con", p2)

    # --- pruebas de hipótesis
    pruebas = {}
    def prueba(k, a, b, sem_a, sem_b):
        res = [permutacion_caida(*pares(preds, ev, k, a, b, sa, sb), permutaciones=est["permutaciones"])
               for sa, sb in zip(sem_a, sem_b)]
        return {"p_valor": max(r["p_valor"] for r in res),  # conservador: el mayor entre semillas
                "diferencia_caidas": float(np.mean([r["diferencia_caidas_B_menos_A"] for r in res])),
                "por_semilla": res}
    disponibles = [k for k in cfg["variaciones"] if k in ev]
    if hay_m2:
        sem = c2["semillas"]
        h1 = {k: prueba(k, ("M2", "sinA"), ("M0", "sinA"), sem, [s0] * len(sem)) for k in disponibles}
        hol = holm({k: v["p_valor"] for k, v in h1.items()}, est["alfa"])
        pruebas["H1_M2_menor_caida_que_M0"] = {k: {**h1[k], **hol[k]} for k in h1}
    h2 = {}
    for m in ("M0", "M1", "M2"):
        if m == "M2" and not hay_m2:
            continue
        sem = c2["semillas"] if m == "M2" else [s0]
        p = (info_m2.get("p_aumento", p_elegida["M1"])) if m == "M2" else p_elegida[m]
        r = {k: prueba(k, (m, nombre_condicion(familias_eval[k], p)), (m, "sinA"), sem, sem) for k in disponibles}
        hol = holm({k: v["p_valor"] for k, v in r.items()}, est["alfa"])
        tp = pd.DataFrame(principal)
        for k in r:
            fs = tp[(tp.modelo == m) & (tp.variacion == k)].set_index("aumento").fpr_var
            inc = float(fs.get("con", np.nan) - fs.get("sin", np.nan))
            r[k] = {**r[k], **hol[k], "incremento_fpr_var": inc,
                    "cumple_fpr": bool(inc <= cfg["aumento"]["max_incremento_fpr"] + 1e-12),
                    "H2_aceptada": bool(hol[k]["rechaza_H0"] and inc <= cfg["aumento"]["max_incremento_fpr"] + 1e-12)}
        h2[m] = {"p_aumento": p, **r}
    pruebas["H2_aumento_reduce_caida"] = h2
    expl = {k: prueba(k, ("M1", "sinA"), ("M0", "sinA"), [s0], [s0]) for k in ("V1", "V2") if k in ev}
    hol = holm({k: v["p_valor"] for k, v in expl.items()}, est["alfa"])
    pruebas["Exploratoria_M1_menor_caida_que_M0"] = {k: {**expl[k], **hol[k]} for k in expl}

    # --- guardar
    d = ruta(cfg["salidas"]["dir"])
    sens.round(4).to_csv(d / "sensibilidad_p_M0_M1.csv", index=False)
    todas = pd.DataFrame(principal)
    todas["tipo"] = np.where(todas.variacion.isin(cfg["variaciones"]), "principal", "exploratoria_intensidad_alta")
    tabla = todas[todas.tipo == "principal"]
    tabla.round(4).to_csv(d / "tabla_principal.csv", index=False)
    todas[todas.tipo != "principal"].round(4).to_csv(d / "tabla_intensidad_alta.csv", index=False)
    guardar_json(pruebas, Path(cfg["salidas"]["dir"]) / "pruebas.json")
    guardar_json({"C_M0": C0, "C_M1": C1, "rejilla_M1": rejilla1, "p_elegida": p_elegida, "M2": info_m2,
                  "conjuntos_val": {k: int(len(v)) for k, v in ev.items()}, "entorno": info_entorno()},
                 Path(cfg["salidas"]["dir"]) / "configuracion_elegida.json")
    escribir_markdown(tabla, pruebas, d / "tabla_principal.md", todas[todas.tipo != "principal"])
    print((d / "tabla_principal.md").read_text(encoding="utf-8"))
    return {"tabla": tabla, "pruebas": pruebas}


def escribir_markdown(t: pd.DataFrame, pruebas: dict, destino: Path, alta: pd.DataFrame | None = None) -> None:
    def pct(x):
        return f"{100 * x:.1f}"
    lin = []
    for titulo, tt in (("Tabla principal (validación)", t), ("Exploratorio: intensidad alta (validación)", alta)):
        if tt is None or not len(tt):
            continue
        lin += [f"### {titulo}", ""] + _tabla_md(tt, pct) + [""]
    lin.append("Valores en %. Caída = recall(original) − recall(variado) sobre los mismos mensajes de validación; "
               "IC por bootstrap de familias (2,000 réplicas). M2: media ± d.e. de 3 semillas.\n")
    _pruebas_md(pruebas, pct, lin)
    destino.write_text("\n".join(lin) + "\n", encoding="utf-8")


def _tabla_md(t, pct):
    lin = ["| Modelo | Aumento | Var. | Recall orig. | Recall var. | Caída (IC 95%) | FPR var. | ΔFPR | F1 macro var. |",
           "|---|---|---|---:|---:|---|---:|---:|---:|"]
    for r in t.sort_values(["modelo", "aumento", "variacion"], ascending=[True, False, True]).itertuples():
        sd = f" ± {pct(r.caida_sd_semillas)}" if hasattr(r, "caida_sd_semillas") and r.semillas > 1 and pd.notna(r.caida_sd_semillas) else ""
        aum = "no" if r.aumento == "sin" else f"p={int(r.p * 100)}%"
        lin.append(f"| {r.modelo} | {aum} | {r.variacion} | {pct(r.recall_orig)} | {pct(r.recall_var)} | "
                   f"{pct(r.caida)}{sd} [{pct(r.caida_ic_inf)}, {pct(r.caida_ic_sup)}] | {pct(r.fpr_var)} | "
                   f"{pct(r.delta_fpr)} | {pct(r.f1_macro_var)} |")
    return lin


def _pruebas_md(pruebas, pct, lin):
    for nombre, bloque in pruebas.items():
        lin.append(f"**{nombre}**")
        if nombre.startswith("H2"):
            for m, r in bloque.items():
                for k, v in r.items():
                    if k == "p_aumento":
                        continue
                    lin.append(f"- {m} {k}: dif. caídas {pct(v['diferencia_caidas'])} pp, p={v['p_valor']:.4f}, "
                               f"p Holm={v['p_ajustado_holm']:.4f}, ΔFPR var {pct(v['incremento_fpr_var'])} pp, "
                               f"H2 aceptada: {v['H2_aceptada']}")
        else:
            for k, v in bloque.items():
                lin.append(f"- {k}: dif. caídas {pct(v['diferencia_caidas'])} pp, p={v['p_valor']:.4f}, "
                           f"p Holm={v['p_ajustado_holm']:.4f}, rechaza H0: {v['rechaza_H0']}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrenar-m2", action="store_true")
    ap.add_argument("--modelo-m2", default=None, help="Solo para pruebas con un modelo local")
    a = ap.parse_args()
    ejecutar(a.entrenar_m2, a.modelo_m2)
