"""深度学习模型训练：TextCNN / LSTM / BiLSTM / GRU（共享训练流程）。

用法:
    python train_dl.py --model textcnn
    python train_dl.py --model bilstm
    python train_dl.py --all
"""
import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from config import (BATCH_SIZE, CKPT, DATA_PROC, DROPOUT, EMB_DIM, EPOCHS,
                    FIGURES, GRU_KW, HIDDEN_DIM, LABEL_NAMES, LR, MAX_LEN,
                    PATIENCE, RESULTS, SEED, CNN_KW)
from evaluate import compute_metrics, confusion, dump_preds, report
from models import RNNClassifier, TextCNN
from preprocess import PAD, build_vocab, encode
from utils import append_result, set_seed


class SentimentDataset(Dataset):
    def __init__(self, tokens, labels, vocab, max_len=MAX_LEN):
        self.ids, self.lens = [], []
        for toks in tokens:
            t = toks.split()
            self.ids.append(encode(t, vocab, max_len))
            self.lens.append(max(1, min(len(t), max_len)))
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return (torch.tensor(self.ids[i], dtype=torch.long),
                torch.tensor(self.lens[i], dtype=torch.long),
                torch.tensor(self.labels[i], dtype=torch.long))


def load_split():
    df = pd.read_csv(DATA_PROC / "dataset.csv")
    return df[df.split == "train"], df[df.split == "valid"], df[df.split == "test"]


def build_model(kind, vocab_size):
    if kind == "textcnn":
        return TextCNN(vocab_size, EMB_DIM, 2, num_filters=CNN_KW["num_filters"],
                       kernel_sizes=CNN_KW["kernel_sizes"], dropout=DROPOUT)
    return RNNClassifier(vocab_size, EMB_DIM, HIDDEN_DIM, 2, rnn_type="lstm" if kind != "gru" else "gru",
                         bidirectional=(kind == "bilstm"), dropout=DROPOUT)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, preds = [], []
    for x, lens, y in loader:
        logit = model(x, lens)
        p = torch.softmax(logit, dim=1)[:, 1]
        probs.extend(p.tolist())
        preds.extend(logit.argmax(1).tolist())
    return np.array(preds), np.array(probs)


def evaluate_split(model, loader, name, texts, labels, tag):
    preds, probs = predict(model, loader)
    m = compute_metrics(labels, preds, probs)
    print(f"\n[{name}] {tag}")
    print(report(labels, preds))
    return m, preds, probs


def train_one(kind: str):
    set_seed(SEED)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tr, va, te = load_split()

    vocab = build_vocab(tr.tokens.str.split().tolist())
    (DATA_PROC / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print(f"词表大小: {len(vocab)}")

    ds_tr = SentimentDataset(tr.tokens, tr.label, vocab)
    ds_va = SentimentDataset(va.tokens, va.label, vocab)
    ds_te = SentimentDataset(te.tokens, te.label, vocab)
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE)
    dl_te = DataLoader(ds_te, batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(kind, len(vocab)).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_param/1e6:.2f}M  设备: {device}")

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    best_f1, best_state, bad = -1, None, 0
    history = {"epoch": [], "train_loss": [], "valid_loss": [],
               "valid_acc": [], "valid_f1": [], "lr": []}
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, n = 0.0, 0
        for x, lens, y in dl_tr:
            x, lens, y = x.to(device), lens.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x, lens), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            total_loss += loss.item() * len(y)
            n += len(y)

        # 验证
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
        mv = compute_metrics(vy, vp)
        history["epoch"].append(epoch)
        history["train_loss"].append(round(total_loss / n, 4))
        history["valid_loss"].append(round(v_loss / vn, 4))
        history["valid_acc"].append(mv["accuracy"])
        history["valid_f1"].append(mv["f1_macro"])
        history["lr"].append(LR)
        print(f"epoch {epoch:2d} | train_loss {total_loss/n:.4f} | "
              f"valid_loss {v_loss/vn:.4f} | valid_acc {mv['accuracy']:.4f} | "
              f"valid_macroF1 {mv['f1_macro']:.4f}")

        if mv["f1_macro"] > best_f1:
            best_f1 = mv["f1_macro"]
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"验证集 macro-F1 连续 {PATIENCE} 轮未提升，提前停止。")
                break

    cost = time.time() - t0
    model.load_state_dict(best_state)
    torch.save(best_state, CKPT / f"{kind}.pt")

    mva, _, _ = evaluate_split(model, dl_va, kind, va.text, va.label, "验证集")
    mte, preds, probs = evaluate_split(model, dl_te, kind, te.text, te.label, "测试集")

    name = {"textcnn": "TextCNN", "lstm": "LSTM", "bilstm": "BiLSTM", "gru": "GRU"}[kind]
    dump_preds(name, te.text.tolist(), te.label.values, preds, probs)
    (RESULTS / f"history_{name}.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    append_result({
        "model": name,
        "family": "深度学习",
        "params": {
            "vocab_size": len(vocab), "emb_dim": EMB_DIM, "hidden": HIDDEN_DIM,
            "dropout": DROPOUT, "batch_size": BATCH_SIZE, "lr": LR,
            "epochs_run": len(history["epoch"]), "max_len": MAX_LEN,
            "num_params_M": round(n_param / 1e6, 2),
            "early_stop_best_epoch": int(np.argmax(history["valid_f1"]) + 1),
        },
        "train_time_s": round(cost, 1),
        "valid_metrics": mva,
        "metrics": mte,
        "confusion": confusion(te.label.values, preds),
    })
    return mte


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="textcnn",
                    choices=["textcnn", "lstm", "bilstm", "gru"])
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    kinds = ["textcnn", "lstm", "bilstm", "gru"] if args.all else [args.model]
    for k in kinds:
        print(f"\n{'='*20} 训练 {k} {'='*20}")
        train_one(k)
