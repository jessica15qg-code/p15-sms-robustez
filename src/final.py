"""Evaluación final ÚNICA en el conjunto de prueba, con la configuración congelada en validación (H4).

    python -m src.final                 # M0 y M1 (CPU); M2 desde predicciones en caché si existen
    python -m src.final --entrenar-m2   # reentrena M2 con lr y p congelados y predice en prueba (GPU, ~30 min)

No se elige ningún hiperparámetro aquí: C de M0/M1, p de aumento, lr de M2 y semillas se leen de
results/h4/configuracion_elegida.json y results/h4/M2_entrenamiento.json.

Salidas en results/final/: tabla_prueba.csv/.md, rendimiento_prueba.csv, pruebas_prueba.json,
predicciones/ y errores_candidatos.csv (insumo del análisis de errores).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import modelos
from src.evaluacion import bootstrap_por_familia, holm, metricas, permutacion_caida, robustez
from src.experimentos import aumentar, nombre_condicion, predecir_todos
from src.particiones import cargar_corpus
from src.utils import cargar_config, guardar_json, info_entorno, ruta
from src.variaciones import cargar_todas

DIR = Path("results/final")
PRED = DIR / "predicciones"


def conjuntos(sub: pd.DataFrame, var: pd.DataFrame, particion: str) -> dict[str, pd.DataFrame]:
    out = {"orig": sub[["id", "y", "familia", "texto"]].rename(columns={"texto": "x"})}
    for k in ("V1", "V2", "V3", "V4", "V1a", "V2a", "V3a"):
        v = var[(var.variacion == k) & (var.particion == particion) & var.valido]
        if len(v):
            out[k] = sub[["id", "y", "familia"]].merge(v[["id", "texto_variado"]], on="id") \
                .rename(columns={"texto_variado": "x"})
    return out


def guardar(pred: pd.DataFrame, m: str, c: str, s: int) -> None:
    ruta(PRED).mkdir(parents=True, exist_ok=True)
    pred.to_csv(ruta(PRED) / f"{m}__{c}__s{s}.csv", index=False)


def cargar() -> dict:
    return {tuple([*f.stem.split("__")[:2], int(f.stem.split("__")[2][1:])]): pd.read_csv(f)
            for f in sorted(ruta(PRED).glob("*.csv"))}


def preds_de(preds, m, c, s, k, ids):
    p = preds[(m, c, s)]
    return p[p.conjunto == k].set_index("id").pred.reindex(ids).values


def ejecutar(entrenar_m2: bool = False, modelo_m2: str | None = None, guardar_modelo_demo: bool = False) -> dict:
    cfg = cargar_config("experimentos.yaml")
    cfg_base = cargar_config("baseline.yaml")
    est = cfg["estadistica"]
    elegida = json.load(open(ruta("results/h4/configuracion_elegida.json"), encoding="utf-8"))
    m2info = json.load(open(ruta("results/h4/M2_entrenamiento.json"), encoding="utf-8"))
    C0, C1, pel = elegida["C_M0"], elegida["C_M1"], elegida["p_elegida"]
    lr, p2 = m2info["lr_elegido"], m2info["p_aumento"]
    s0, sem = cfg["semilla_base"], cfg["M2"]["semillas"]
    fam = dict(cfg["aumento"]["familias_por_evaluacion"])
    for k in cfg.get("variaciones_exploratorias", []):
        fam[k] = fam[k.rstrip("a")]
    principales, explor = cfg["variaciones"], cfg.get("variaciones_exploratorias", [])
    print(f"[final] configuración congelada: C_M0={C0}, C_M1={C1}, p={pel}, M2 lr={lr}, p2={p2}")

    df = cargar_corpus()
    var = cargar_todas(df)
    train, test = df[df.particion == "train"], df[df.particion == "test"]
    ev = conjuntos(test, var, "test")
    print(f"[final] conjuntos de PRUEBA: {', '.join(f'{k} ({len(v)})' for k, v in ev.items())}")

    # --- M0 y M1 (deterministas)
    entrenadores = {"M0": lambda x, y: modelos.entrenar_m0(x, y, cfg_base, C0),
                    "M1": lambda x, y: modelos.entrenar_m1(x, y, cfg["M1"], C1, s0)}
    for m, ent in entrenadores.items():
        guardar(predecir_todos(ent(train.texto, train.y.values), ev), m, "sinA", s0)
        for fams in sorted({tuple(f) for f in cfg["aumento"]["familias_por_evaluacion"].values()}):
            x, y, _ = aumentar(train, var, list(fams), pel[m], s0)
            guardar(predecir_todos(ent(x, y), ev), m, nombre_condicion(list(fams), pel[m]), s0)
        print(f"[final] {m}: listo")

    # --- M2 (DistilBERT) con lr y p congelados
    if entrenar_m2:
        for s in sem:
            print(f"== M2 final: sin aumento, semilla {s}")
            mod = modelos.entrenar_m2(train.texto, train.y.values, cfg["M2"], lr, s, modelo_m2)
            guardar(predecir_todos(mod, ev), "M2", "sinA", s)
            if guardar_modelo_demo and s == s0:
                destino = ruta("modelos/M2_sinA_s42")
                destino.mkdir(parents=True, exist_ok=True)
                mod.modelo.save_pretrained(destino)
                mod.tok.save_pretrained(destino)
                print(f"[final] modelo para la demostración guardado en {destino}")
        for fams in sorted({tuple(f) for f in cfg["aumento"]["familias_por_evaluacion"].values()}):
            x, y, n = aumentar(train, var, list(fams), p2, s0)
            for s in sem:
                print(f"== M2 final: aumento p={p2:.2f} con {'+'.join(fams)} (+{n}), semilla {s}")
                guardar(predecir_todos(modelos.entrenar_m2(x, y, cfg["M2"], lr, s, modelo_m2), ev), "M2",
                        nombre_condicion(list(fams), p2), s)
    preds = cargar()
    hay_m2 = all(("M2", "sinA", s) in preds for s in sem)
    if not hay_m2:
        print("[final] AVISO: faltan predicciones de M2 en prueba; ejecute con --entrenar-m2 en GPU")

    sistemas = [("M0", [s0], pel["M0"]), ("M1", [s0], pel["M1"])] + ([("M2", sem, p2)] if hay_m2 else [])

    # --- rendimiento en mensajes originales de prueba (sin aumento)
    rend = []
    o = ev["orig"]
    for m, ss, _ in sistemas:
        ms = [metricas(o.y.values, preds_de(preds, m, "sinA", s, "orig", o.id.values)) for s in ss]
        fila = {"modelo": m, "semillas": len(ss)}
        for k in ("recall_spam", "precision_spam", "f1_spam", "f1_ham", "f1_macro", "fpr", "exactitud"):
            vals = [x[k] for x in ms]
            fila[k] = float(np.mean(vals))
            fila[k + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        cm = ms[0]["matriz_confusion"]
        fila.update({f"cm_{k}_s{ss[0]}": v for k, v in cm.items()})
        ic = bootstrap_por_familia(o.y.values, preds_de(preds, m, "sinA", ss[0], "orig", o.id.values), o.familia.values,
                                   replicas=est["bootstrap_replicas"])
        fila.update({f"{k}_ic_{lado}": v[lado] for k, v in ic.items() for lado in ("inferior", "superior")})
        rend.append(fila)
    rend = pd.DataFrame(rend)

    # --- robustez en prueba
    filas = []
    for m, ss, p in sistemas:
        for aum in ("sin", "con"):
            for k in principales + explor:
                if k not in ev:
                    continue
                c = "sinA" if aum == "sin" else nombre_condicion(fam[k], p)
                if any((m, c, s) not in preds for s in ss):
                    continue
                ids = ev[k].id.values
                po = [preds_de(preds, m, c, s, "orig", ids) for s in ss]
                pv = [preds_de(preds, m, c, s, k, ids) for s in ss]
                r = robustez(ev[k].y.values, po, pv, ev[k].familia.values, replicas=est["bootstrap_replicas"])
                filas.append({"modelo": m, "aumento": aum, "p": 0.0 if aum == "sin" else p, "condicion": c,
                              "variacion": k, "tipo": "principal" if k in principales else "exploratoria_intensidad_alta",
                              "semillas": len(ss), **r,
                              "f1_macro_orig": float(np.mean([metricas(ev[k].y.values, x)["f1_macro"] for x in po])),
                              "f1_macro_var": float(np.mean([metricas(ev[k].y.values, x)["f1_macro"] for x in pv]))})
    tabla = pd.DataFrame(filas)

    # --- pruebas de hipótesis (mismas que en H4)
    def prueba(k, a, b, sa_, sb_):
        ids = ev[k].id.values
        res = [permutacion_caida(ev[k].y.values, preds_de(preds, *a, sa, "orig", ids), preds_de(preds, *a, sa, k, ids),
                                 preds_de(preds, *b, sb, "orig", ids), preds_de(preds, *b, sb, k, ids),
                                 permutaciones=est["permutaciones"]) for sa, sb in zip(sa_, sb_)]
        return {"p_valor": max(r["p_valor"] for r in res),
                "diferencia_caidas": float(np.mean([r["diferencia_caidas_B_menos_A"] for r in res])), "por_semilla": res}
    disp = [k for k in principales if k in ev]
    pruebas = {}
    if hay_m2:
        h1 = {k: prueba(k, ("M2", "sinA"), ("M0", "sinA"), sem, [s0] * len(sem)) for k in disp}
        hol = holm({k: v["p_valor"] for k, v in h1.items()}, est["alfa"])
        pruebas["H1_M2_menor_caida_que_M0"] = {k: {**h1[k], **hol[k]} for k in h1}
        h1x = {k: prueba(k, ("M2", "sinA"), ("M0", "sinA"), sem, [s0] * len(sem)) for k in explor if k in ev}
        pruebas["Exploratoria_intensidad_alta_M2_vs_M0"] = h1x
    h2 = {}
    for m, ss, p in sistemas:
        r = {k: prueba(k, (m, nombre_condicion(fam[k], p)), (m, "sinA"), ss, ss) for k in disp}
        hol = holm({k: v["p_valor"] for k, v in r.items()}, est["alfa"])
        for k in r:
            t = tabla[(tabla.modelo == m) & (tabla.variacion == k)].set_index("aumento").fpr_var
            inc = float(t.get("con", np.nan) - t.get("sin", np.nan))
            ok = inc <= cfg["aumento"]["max_incremento_fpr"] + 1e-12
            r[k] = {**r[k], **hol[k], "incremento_fpr_var": inc, "cumple_fpr": bool(ok),
                    "H2_aceptada": bool(hol[k]["rechaza_H0"] and ok)}
        h2[m] = {"p_aumento": p, **r}
    pruebas["H2_aumento_reduce_caida"] = h2
    ex = {k: prueba(k, ("M1", "sinA"), ("M0", "sinA"), [s0], [s0]) for k in ("V1", "V2") if k in ev}
    hol = holm({k: v["p_valor"] for k, v in ex.items()}, est["alfa"])
    pruebas["Exploratoria_M1_menor_caida_que_M0"] = {k: {**ex[k], **hol[k]} for k in ex}

    # --- candidatos para el análisis de errores (texto anonimizado)
    textos = df.set_index("id").texto
    cand = []
    for m, ss, _ in sistemas:
        s = ss[0]
        p = preds[(m, "sinA", s)]
        o_ = p[p.conjunto == "orig"].set_index("id")
        for k in ["orig"] + principales + explor:
            if k not in ev:
                continue
            q = p[p.conjunto == k].set_index("id")
            xs = ev[k].set_index("id").x
            for i, r in q.iterrows():
                if r.pred == r.y:
                    continue
                tipo = "FN" if r.y == 1 else "FP"
                inducido = k != "orig" and o_.loc[i, "pred"] == o_.loc[i, "y"]
                cand.append({"modelo": m, "semilla": s, "conjunto": k, "id": int(i), "tipo": tipo,
                             "inducido_por_variacion": bool(inducido), "score_spam": float(r.score),
                             "texto_original": textos.loc[i], "texto_evaluado": xs.loc[i]})
    cand = pd.DataFrame(cand)

    d = ruta(DIR)
    rend.round(4).to_csv(d / "rendimiento_prueba.csv", index=False)
    tabla.round(4).to_csv(d / "tabla_prueba.csv", index=False)
    cand.to_csv(d / "errores_candidatos.csv", index=False, encoding="utf-8")
    guardar_json(pruebas, DIR / "pruebas_prueba.json")
    guardar_json({"configuracion_congelada": {"C_M0": C0, "C_M1": C1, "p": pel, "M2_lr": lr, "M2_p": p2,
                                               "semillas_M2": sem},
                  "conjuntos_prueba": {k: int(len(v)) for k, v in ev.items()}, "entorno": info_entorno()},
                 DIR / "configuracion_prueba.json")
    escribir_md(rend, tabla, pruebas, d / "tabla_prueba.md")
    print((d / "tabla_prueba.md").read_text(encoding="utf-8"))
    return {"rendimiento": rend, "tabla": tabla, "pruebas": pruebas}


def escribir_md(rend, tabla, pruebas, destino):
    pct = lambda x: f"{100 * x:.1f}"
    lin = ["### Rendimiento en prueba (mensajes originales, sin aumento)", "",
           "| Modelo | Recall spam | Precisión spam | FPR | F1 macro [IC 95%] |", "|---|---:|---:|---:|---|"]
    for r in rend.itertuples():
        sd = f" ± {pct(r.f1_macro_sd)}" if r.semillas > 1 else ""
        lin.append(f"| {r.modelo} | {pct(r.recall_spam)} | {pct(r.precision_spam)} | {pct(r.fpr)} | "
                   f"{pct(r.f1_macro)}{sd} [{pct(r.f1_macro_ic_inferior)}, {pct(r.f1_macro_ic_superior)}] |")
    for tipo, titulo in (("principal", "Robustez en prueba"), ("exploratoria_intensidad_alta", "Exploratorio: intensidad alta (prueba)")):
        t = tabla[tabla.tipo == tipo]
        lin += ["", f"### {titulo}", "", "| Modelo | Aumento | Var. | Recall orig. | Recall var. | Caída [IC 95%] | FPR var. | ΔFPR |",
                "|---|---|---|---:|---:|---|---:|---:|"]
        for r in t.sort_values(["modelo", "aumento", "variacion"], ascending=[True, False, True]).itertuples():
            sd = f" ± {pct(r.caida_sd_semillas)}" if r.semillas > 1 and pd.notna(getattr(r, "caida_sd_semillas", np.nan)) else ""
            lin.append(f"| {r.modelo} | {'no' if r.aumento == 'sin' else f'p={int(r.p * 100)}%'} | {r.variacion} | "
                       f"{pct(r.recall_orig)} | {pct(r.recall_var)} | {pct(r.caida)}{sd} [{pct(r.caida_ic_inf)}, "
                       f"{pct(r.caida_ic_sup)}] | {pct(r.fpr_var)} | {pct(r.delta_fpr)} |")
    lin.append("")
    for nombre, bloque in pruebas.items():
        lin.append(f"**{nombre}**")
        for k, v in bloque.items():
            if isinstance(v, dict) and "p_valor" in v:
                lin.append(f"- {k}: dif. caídas {pct(v['diferencia_caidas'])} pp, p={v['p_valor']:.4f}"
                           + (f", p Holm={v['p_ajustado_holm']:.4f}" if "p_ajustado_holm" in v else ""))
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    if isinstance(vv, dict) and "p_valor" in vv:
                        lin.append(f"- {k} {kk}: dif. caídas {pct(vv['diferencia_caidas'])} pp, p={vv['p_valor']:.4f}, "
                                   f"p Holm={vv['p_ajustado_holm']:.4f}, ΔFPR var {pct(vv['incremento_fpr_var'])} pp, "
                                   f"H2 aceptada: {vv['H2_aceptada']}")
    Path(destino).write_text("\n".join(lin) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrenar-m2", action="store_true")
    ap.add_argument("--guardar-modelo-demo", action="store_true")
    ap.add_argument("--modelo-m2", default=None, help="Solo para pruebas con un modelo local")
    a = ap.parse_args()
    ejecutar(a.entrenar_m2, a.modelo_m2, a.guardar_modelo_demo)
