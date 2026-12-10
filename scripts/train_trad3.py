# -*- coding: utf-8 -*-
"""在三分类数据集（已清洗、已分词）上重训 6 个传统模型。

与 scripts/train_general.py 的区别：本脚本使用 dataset3.csv
    - 词级特征用 tokens 列（pp.tokenize 的结果，已去停用词）
    - 字符级特征用 text 列（已 clean_text）
推理端只需 pp.tokenize / clean_text，训练与推理口径完全一致。

输出: results/general_models/*.joblib（覆盖）
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import joblib
import jieba
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from config import DATA_PROC, RESULTS, TFIDF_KW
from preprocess import clean_text

OUT = RESULTS / "general_models"
LABELS = ["负面", "正面", "中性"]

MODEL_DEFS = {
    "tfidf_svm": ("TF-IDF(词)+SVM", "word", LinearSVC(C=1.0, random_state=42, max_iter=5000)),
    "tfidf_lr": ("TF-IDF(词)+LogReg", "word", LogisticRegression(C=4.0, max_iter=2000, random_state=42)),
    "tfidf_nb": ("TF-IDF(词)+朴素贝叶斯", "word", MultinomialNB(alpha=0.5)),
    "char_svm": ("TF-IDF(字符)+SVM", "char", LinearSVC(C=1.0, random_state=42, max_iter=5000)),
    "char_lr": ("TF-IDF(字符)+LogReg", "char", LogisticRegression(C=4.0, max_iter=2000, random_state=42)),
    "tfidf_mlp": ("TF-IDF(词)+MLP神经网", "word",
                  MLPClassifier(hidden_layer_sizes=(64,), max_iter=120, random_state=42,
                                early_stopping=True)),
}


def make_vec(kind: str):
    if kind == "word":
        return TfidfVectorizer(token_pattern=r"(?u)\S+", **TFIDF_KW)
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2,
                           max_features=80000, sublinear_tf=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只训练指定 key（逗号分隔）")
    a = ap.parse_args()

    df = pd.read_csv(DATA_PROC / "dataset3.csv")
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    print(f"训练 {len(tr)} / 测试 {len(te)}")

    # 词级：jieba 分词但**不过滤停用词**（停用词过滤会丢掉"不/很/太"等情感线索，
    #      实测词级 Acc 从 0.900 掉到 0.836）；字符级：直接吃清洗后的字符串
    def words(d):
        return pd.Series([" ".join(w for w in jieba.lcut(clean_text(t)) if w.strip())
                          for t in d.text])

    src = {"word": words, "char": lambda d: d.text}
    cache = {}
    for kind in ("word", "char"):
        vec = make_vec(kind)
        Xtr = vec.fit_transform(src[kind](tr))
        Xte = vec.transform(src[kind](te))
        cache[kind] = (vec, Xtr, Xte)
        print(f"  {kind} 特征维度 {Xtr.shape[1]:,}")

    keys = list(MODEL_DEFS) if not a.only else a.only.split(",")
    rows = []
    for key in keys:
        name, kind, clf = MODEL_DEFS[key]
        vec, Xtr, Xte = cache[kind]
        t0 = time.time()
        clf.fit(Xtr, tr.label.values)
        cost = round(time.time() - t0, 1)
        pred = clf.predict(Xte)
        y = te.label.values

        acc = accuracy_score(y, pred)
        row = {
            "key": key, "name": name, "train_s": cost, "vocab": int(Xtr.shape[1]),
            "accuracy": round(acc, 4),
            "precision_macro": round(precision_score(y, pred, average="macro", zero_division=0), 4),
            "recall_macro": round(recall_score(y, pred, average="macro", zero_division=0), 4),
            "f1_macro": round(f1_score(y, pred, average="macro", zero_division=0), 4),
            "per_class": {
                LABELS[i]: {
                    "precision": round(precision_score(y, pred, labels=[i], average="macro", zero_division=0), 4),
                    "recall": round(recall_score(y, pred, labels=[i], average="macro", zero_division=0), 4),
                    "f1": round(f1_score(y, pred, labels=[i], average="macro", zero_division=0), 4),
                    "support": int((y == i).sum()),
                } for i in range(3)
            },
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        }
        rows.append(row)
        joblib.dump({"vec": vec, "clf": clf, "labels": LABELS, "name": name,
                     "feat": kind, "f1_macro": row["f1_macro"]}, OUT / f"{key}.joblib")
        print(f"{name:22s} Acc={acc:.4f}  MacroF1={row['f1_macro']:.4f}  {cost}s")

    stats = json.loads((DATA_PROC / "general_stats.json").read_text(encoding="utf-8"))
    # 与既有结果合并，避免只重训部分模型时丢掉其他记录
    p = RESULTS / "general_metrics.json"
    by_key = {}
    if p.exists():
        for m in json.loads(p.read_text(encoding="utf-8")).get("models", []):
            by_key[m["key"]] = m
    for r in rows:
        by_key[r["key"]] = r
    payload = {
        "dataset": stats, "labels": LABELS,
        "n_train": len(tr), "n_test": len(te),
        "models": [by_key[k] for k in MODEL_DEFS if k in by_key],
        "note": "三分类（负面/正面/中性），语料为评论+社交媒体合成 30k，"
                "训练与推理使用同一套清洗与分词规则。",
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已更新 results/general_metrics.json 与对应 joblib")


if __name__ == "__main__":
    main()
