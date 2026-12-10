# -*- coding: utf-8 -*-
"""三分类深度模型训练：TextCNN / LSTM / BiLSTM / GRU。

数据: data/processed/dataset3.csv（0=负面 1=正面 2=中性）
词表: data/processed/vocab3.json（仅训练集构建）
输出: results/three/{checkpoints/, metrics3.json, preds3_*.json, history3_*.json}

用法:
    python src/train_dl3.py --model textcnn
    python src/train_dl3.py --all
"""
import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (BATCH_SIZE, CNN_KW, DATA_PROC, DROPOUT, EMB_DIM, GRU_KW,
                    HIDDEN_DIM, LR, MAX_LEN, PATIENCE, RESULTS, SEED)
from evaluate3 import compute_metrics3, confusion3, dump_preds3
from models import RNNClassifier, TextCNN
from train_dl import SentimentDataset
from utils import set_seed

EPOCHS3 = 8
OUT = RESULTS / "three"
CK3 = OUT / "checkpoints"
NAME = {"textcnn": "TextCNN", "lstm": "LSTM", "bilstm": "BiLSTM", "gru": "GRU"}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_split3():
    df = pd.read_csv(DATA_PROC / "dataset3.csv")
    return df[df.split == "train"], df[df.split == "valid"], df[df.split == "test"]


def build_model3(kind, vocab_size):
    if kind == "textcnn":
        return TextCNN(vocab_size, EMB_DIM, 3, num_filters=CNN_KW["num_filters"],
                       kernel_sizes=CNN_KW["kernel_sizes"], dropout=DROPOUT)
    return RNNClassifier(vocab_size, EMB_DIM, HIDDEN_DIM, 3,
                         rnn_type="gru" if kind == "gru" else "lstm",
                         bidirectional=(kind == "bilstm"), dropout=DROPOUT)


@torch.no_grad()
def evaluate_split(model, loader):
    model.eval()
    preds, probs, ys = [], [], []
    for x, lens, y in loader:
        logit = model(x.to(device), lens.to(device))
        probs.extend(torch.softmax(logit, 1).cpu().numpy().tolist())
        preds.extend(logit.argmax(1).cpu().tolist())
        ys.extend(y.tolist())
    return compute_metrics3(ys, preds, probs), preds, probs


def run(kind: str):
    set_seed(SEED)
    tr, va, te = load_split3()
    vocab = json.loads((DATA_PROC / "vocab3.json").read_text(encoding="utf-8"))
    print(f"[{kind}] 训练 {len(tr)} / 验证 {len(va)} / 测试 {len(te)}，词表 {len(vocab)}")

    ds_tr = SentimentDataset(tr.tokens, tr.label, vocab)
    ds_va = SentimentDataset(va.tokens, va.label, vocab)
    ds_te = SentimentDataset(te.tokens, te.label, vocab)
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)
    dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE)
    dl_te = DataLoader(ds_te, batch_size=BATCH_SIZE)

    model = build_model3(kind, len(vocab)).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"[{kind}] 参数量 {n_param/1e6:.2f}M  设备 {device}")

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    best_f1, best_state, bad = -1.0, None, 0
    history = {"epoch": [], "train_loss": [], "valid_loss": [],
               "valid_acc": [], "valid_f1_macro": []}
    t0 = time.time()

    for epoch in range(1, EPOCHS3 + 1):
        model.train()
        total, n = 0.0, 0
        for x, lens, y in dl_tr:
            x, lens, y = x.to(device), lens.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x, lens), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            total += loss.item() * len(y)
            n += len(y)

        model.eval()
        v_loss, vn, vp, vy = 0.0, 0, [], []
        with torch.no_grad():
            for x, lens, y in dl_va:
                x, lens, y = x.to(device), lens.to(device), y.to(device)
                logit = model(x, lens)
                v_loss += loss_fn(logit, y).item() * len(y)
                vn += len(y)
                vp.extend(logit.argmax(1).cpu().tolist())
                vy.extend(y.cpu().tolist())
        mv = compute_metrics3(vy, vp)

        history["epoch"].append(epoch)
        history["train_loss"].append(round(total / n, 4))
        history["valid_loss"].append(round(v_loss / vn, 4))
        history["valid_acc"].append(mv["accuracy"])
        history["valid_f1_macro"].append(mv["f1_macro"])
        print(f"  epoch {epoch:2d} | train_loss {total/n:.4f} | valid_loss {v_loss/vn:.4f} "
              f"| valid_acc {mv['accuracy']:.4f} | valid_macroF1 {mv['f1_macro']:.4f}")

        if mv["f1_macro"] > best_f1:
            best_f1, best_state, bad = mv["f1_macro"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"  验证集 macro-F1 连续 {PATIENCE} 轮未提升，提前停止。")
                break

    cost = time.time() - t0
    model.load_state_dict(best_state)
    CK3.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, CK3 / f"{kind}.pt")

    mva, _, _ = evaluate_split(model, dl_va)
    mte, preds, probs = evaluate_split(model, dl_te)

    name = NAME[kind]
    dump_preds3(name, te.text.tolist(), te.label.tolist(), preds, probs)
    (OUT / f"history3_{name}.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    rec = {
        "model": name, "family": "深度学习", "task": "三分类",
        "params": {
            "vocab_size": len(vocab), "emb_dim": EMB_DIM, "hidden": HIDDEN_DIM,
            "dropout": DROPOUT, "batch_size": BATCH_SIZE, "lr": LR,
            "epochs_run": len(history["epoch"]), "max_len": MAX_LEN,
            "num_params_M": round(n_param / 1e6, 2),
            "best_epoch": int(np.argmax(history["valid_f1_macro"]) + 1),
        },
        "train_time_s": round(cost, 1),
        "valid_metrics": mva, "metrics": mte,
        "confusion": confusion3(te.label.tolist(), preds),
    }
    p = OUT / "metrics3.json"
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    data = [d for d in data if d["model"] != name] + [rec]
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[{name}] 测试集 Acc {mte['accuracy']:.4f} | MacroF1 {mte['f1_macro']:.4f} "
          f"| 用时 {cost:.0f}s\n")
    return mte


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="textcnn", choices=list(NAME))
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.all:
        for k in ["textcnn", "lstm", "bilstm", "gru"]:
            run(k)
    else:
        run(a.model)
