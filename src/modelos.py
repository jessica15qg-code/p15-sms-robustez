"""Sistemas comparados.

M0 (baseline): TF-IDF de palabras (1–2 gramos) + regresión logística   -> src/baseline.py (configs/baseline.yaml)
M1: TF-IDF de caracteres (3–5 gramos, dentro de palabra) + SVM lineal
M2: DistilBERT base uncased ajustado para clasificación binaria (GPU recomendada)

Todos exponen entrenar(textos, y) -> objeto con .puntaje(textos) (probabilidad o margen de spam) y un umbral.
"""
from __future__ import annotations

import random
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.baseline import construir as construir_m0


class Sklearn:
    def __init__(self, pipe: Pipeline, umbral: float, usa_proba: bool):
        self.pipe, self.umbral, self.usa_proba = pipe, umbral, usa_proba

    def puntaje(self, textos) -> np.ndarray:
        if self.usa_proba:
            return self.pipe.predict_proba(list(textos))[:, 1]
        return self.pipe.decision_function(list(textos))

    def predecir(self, textos) -> np.ndarray:
        return (self.puntaje(textos) >= self.umbral).astype(int)


def entrenar_m0(textos, y, cfg_base: dict, C: float) -> Sklearn:
    return Sklearn(construir_m0(cfg_base, C).fit(list(textos), y), cfg_base["umbral"], True)


def entrenar_m1(textos, y, cfg: dict, C: float, semilla: int) -> Sklearn:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=cfg["analyzer"], ngram_range=tuple(cfg["ngram_range"]),
                                  sublinear_tf=cfg["sublinear_tf"], min_df=cfg["min_df"], lowercase=True)),
        ("svm", LinearSVC(C=C, class_weight=cfg["class_weight"], random_state=semilla, max_iter=20000)),
    ])
    return Sklearn(pipe.fit(list(textos), y), 0.0, False)  # margen >= 0 equivale a predecir spam


# ---------------------------------------------------------------- M2: DistilBERT
def fijar_semillas_torch(semilla: int) -> None:
    import torch
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Transformer:
    def __init__(self, modelo, tok, cfg, disp):
        self.modelo, self.tok, self.cfg, self.disp = modelo, tok, cfg, disp
        self.umbral = cfg["umbral"]

    def puntaje(self, textos) -> np.ndarray:
        import torch
        self.modelo.eval()
        textos, salida = list(textos), []
        with torch.no_grad():
            for i in range(0, len(textos), 64):
                enc = self.tok(textos[i:i + 64], truncation=True, max_length=self.cfg["max_longitud"],
                               padding=True, return_tensors="pt").to(self.disp)
                with torch.autocast(device_type=self.disp, dtype=torch.float16, enabled=self.disp == "cuda"):
                    logits = self.modelo(**enc).logits
                salida.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(salida) if salida else np.array([])

    def predecir(self, textos) -> np.ndarray:
        return (self.puntaje(textos) >= self.umbral).astype(int)


def entrenar_m2(textos, y, cfg: dict, lr: float, semilla: int, modelo_id: str | None = None) -> Transformer:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    fijar_semillas_torch(semilla)
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    modelo_id = modelo_id or cfg["modelo"]
    tok = AutoTokenizer.from_pretrained(modelo_id)
    modelo = AutoModelForSequenceClassification.from_pretrained(modelo_id, num_labels=2).to(disp)

    textos, y = list(textos), np.asarray(y)
    enc = tok(textos, truncation=True, max_length=cfg["max_longitud"])
    datos = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "labels": int(y[i])}
             for i in range(len(textos))]

    def colar(lote):
        m = max(len(x["input_ids"]) for x in lote)
        pad = tok.pad_token_id
        return {"input_ids": torch.tensor([x["input_ids"] + [pad] * (m - len(x["input_ids"])) for x in lote]),
                "attention_mask": torch.tensor([x["attention_mask"] + [0] * (m - len(x["attention_mask"])) for x in lote]),
                "labels": torch.tensor([x["labels"] for x in lote])}

    g = torch.Generator().manual_seed(semilla)
    cargador = DataLoader(datos, batch_size=cfg["lote"], shuffle=True, collate_fn=colar, generator=g)
    sin_decaimiento = ("bias", "LayerNorm.weight", "layer_norm.weight")
    grupos = [{"params": [p for n, p in modelo.named_parameters() if not any(s in n for s in sin_decaimiento)],
               "weight_decay": cfg["decaimiento_pesos"]},
              {"params": [p for n, p in modelo.named_parameters() if any(s in n for s in sin_decaimiento)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(grupos, lr=lr)
    pasos = len(cargador) * cfg["epocas"]
    sched = get_linear_schedule_with_warmup(opt, int(cfg["calentamiento"] * pasos), pasos)
    escalador = torch.amp.GradScaler(enabled=disp == "cuda")

    modelo.train()
    t0 = time.time()
    for ep in range(cfg["epocas"]):
        perdida = 0.0
        for lote in cargador:
            lote = {k: v.to(disp) for k, v in lote.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=disp, dtype=torch.float16, enabled=disp == "cuda"):
                out = modelo(**lote)
            escalador.scale(out.loss).backward()
            escalador.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            escalador.step(opt)
            escalador.update()
            sched.step()
            perdida += out.loss.item()
        print(f"    [M2] época {ep + 1}/{cfg['epocas']} pérdida {perdida / len(cargador):.4f} ({time.time() - t0:.0f} s)",
              flush=True)
    return Transformer(modelo, tok, cfg, disp)
