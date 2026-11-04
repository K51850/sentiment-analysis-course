"""BERT 微调：bert-base-chinese + 线性分类头。

CPU 环境下为控制耗时，默认只在训练集子集上微调 2 个 epoch，
超参见 config.py 的 BERT_* 变量。GPU 上可把 BERT_TRAIN_SUBSET 设为 0（用全量）。

用法:
    python train_bert.py
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from config import (BERT_BATCH, BERT_EPOCHS, BERT_LR, BERT_MAX_LEN, BERT_MODEL,
                    BERT_TRAIN_SUBSET, CKPT, DATA_PROC, FIGURES, RESULTS, SEED)
from evaluate import compute_metrics, confusion, dump_preds, report
from utils import append_result, set_seed


class BertDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=BERT_MAX_LEN):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len,
                             padding="max_length", return_tensors=None)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": torch.tensor(self.enc["input_ids"][i], dtype=torch.long),
            "attention_mask": torch.tensor(self.enc["attention_mask"][i], dtype=torch.long),
            "labels": torch.tensor(self.labels[i], dtype=torch.long),
        }


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    probs, preds = [], []
    for batch in loader:
        out = model(input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device))
        p = torch.softmax(out.logits, dim=1)[:, 1]
        probs.extend(p.cpu().tolist())
        preds.extend(out.logits.argmax(1).cpu().tolist())
    return np.array(preds), np.array(probs)


def main():
    set_seed(SEED)
    df = pd.read_csv(DATA_PROC / "dataset.csv")
    tr = df[df.split == "train"]
    va = df[df.split == "valid"]
    te = df[df.split == "test"]

    if BERT_TRAIN_SUBSET and BERT_TRAIN_SUBSET < len(tr):
        tr = tr.sample(n=BERT_TRAIN_SUBSET, random_state=SEED).reset_index(drop=True)
        print(f"[CPU 轻量模式] 训练集抽样 {len(tr)} 条（全量 {len(df[df.split=='train'])} 条）")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("设备:", device, "| 预训练模型:", BERT_MODEL)

    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_MODEL, num_labels=2).to(device)

    ds_tr = BertDataset(tr.text, tr.label, tokenizer)
    ds_va = BertDataset(va.text, va.label, tokenizer)
    ds_te = BertDataset(te.text, te.label, tokenizer)
    dl_tr = DataLoader(ds_tr, batch_size=BERT_BATCH, shuffle=True)
    dl_va = DataLoader(ds_va, batch_size=BERT_BATCH * 2)
    dl_te = DataLoader(ds_te, batch_size=BERT_BATCH * 2)

    opt = torch.optim.AdamW(model.parameters(), lr=BERT_LR, weight_decay=0.01)
    total_steps = len(dl_tr) * BERT_EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)

    history = {"epoch": [], "train_loss": [], "valid_acc": [], "valid_f1": []}
    best_f1, best_state = -1, None
    t0 = time.time()

    for epoch in range(1, BERT_EPOCHS + 1):
        model.train()
        total, n = 0.0, 0
        for i, batch in enumerate(dl_tr, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += loss.item() * len(batch["labels"]); n += len(batch["labels"])
            if i % 50 == 0:
                print(f"  epoch {epoch} step {i}/{len(dl_tr)} loss={total/n:.4f}", flush=True)

        preds, _ = infer(model, dl_va, device)
        mv = compute_metrics(va.label.values, preds)
        history["epoch"].append(epoch)
        history["train_loss"].append(round(total / n, 4))
        history["valid_acc"].append(mv["accuracy"])
        history["valid_f1"].append(mv["f1_macro"])
        print(f"epoch {epoch} | train_loss {total/n:.4f} | valid_acc {mv['accuracy']:.4f} "
              f"| valid_macroF1 {mv['f1_macro']:.4f}", flush=True)

        if mv["f1_macro"] > best_f1:
            best_f1 = mv["f1_macro"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    cost = time.time() - t0
    if best_state:
        model.load_state_dict(best_state)
    torch.save(best_state, CKPT / "bert.pt")

    # 验证集/测试集评估
    pva, _ = infer(model, dl_va, device)
    mva = compute_metrics(va.label.values, pva)
    pte, prob = infer(model, dl_te, device)
    mte = compute_metrics(te.label.values, pte, prob)

    print("\n[BERT] 验证集"); print(report(va.label.values, pva))
    print("\n[BERT] 测试集"); print(report(te.label.values, pte))

    dump_preds("BERT", te.text.tolist(), te.label.values, pte, prob)
    (RESULTS / "history_BERT.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    append_result({
        "model": "BERT",
        "family": "预训练语言模型",
        "params": {
            "pretrained": BERT_MODEL, "max_len": BERT_MAX_LEN,
            "batch_size": BERT_BATCH, "lr": BERT_LR, "epochs": BERT_EPOCHS,
            "train_samples": int(len(tr)), "num_params_M": 102.3,
            "device": str(device),
        },
        "train_time_s": round(cost, 1),
        "valid_metrics": mva,
        "metrics": mte,
        "confusion": confusion(te.label.values, pte),
    })


if __name__ == "__main__":
    main()
