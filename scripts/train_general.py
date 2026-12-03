# -*- coding: utf-8 -*-
"""在多领域三分类数据集上训练并缓存通用模型。
产物：
  results/general_models/<key>.joblib   向量器+分类器+标签
  results/general_metrics.json          各模型指标(含每类P/R/F1与混淆矩阵)
供 workbench_server 启动预加载，网页打开即可分析任意文本。
"""
from pathlib import Path
import re
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data/processed"
OUT = ROOT / "results/general_models"
OUT.mkdir(parents=True, exist_ok=True)
LABELS = ["负面", "正面", "中性"]  # 0/1/2 与数据一致

MODEL_DEFS = {
    "tfidf_svm": ("TF-IDF(词)+SVM", "word", "svm"),
    "tfidf_lr": ("TF-IDF(词)+LogReg", "word", "lr"),
    "tfidf_nb": ("TF-IDF(词)+朴素贝叶斯", "word", "nb"),
    "char_svm": ("TF-IDF(字符)+SVM", "char", "svm"),
    "char_lr": ("TF-IDF(字符)+LogReg", "char", "lr"),
    "tfidf_mlp": ("TF-IDF(词)+MLP神经网", "word", "mlp"),
}


def tokenize(s):
    s = str(s)
    if re.search(r"[\u4e00-\u9fff]", s):
        import jieba
        return [w for w in jieba.lcut(s) if w.strip() and not w.isspace()]
    return re.findall(r"\w+", s.lower())


def make_vectorizer(kind):
    if kind == "word":
        return TfidfVectorizer(tokenizer=tokenize, token_pattern=None,
                               ngram_range=(1, 2), min_df=2, max_df=0.9,
                               max_features=40000, sublinear_tf=True)
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2,
                           max_features=40000, sublinear_tf=True)


def make_clf(kind):
    # 中性类 style 独特、易“吞噬”正负样本，给中性降权(0.75)以均衡三类召回
    if kind == "svm":
        return LinearSVC(C=1.0, class_weight={0:1.0, 1:1.0, 2:0.75}, random_state=42, max_iter=5000)
    if kind == "lr":
        return LogisticRegression(C=4.0, class_weight={0:1.0, 1:1.0, 2:0.75}, max_iter=2000, random_state=42)
    if kind == "nb":
        return MultinomialNB(alpha=0.5)  # NB 不支持 class_weight
    return MLPClassifier(hidden_layer_sizes=(64,), max_iter=100, random_state=42,
                         early_stopping=True, n_iter_no_change=8)


def proba(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    # LinearSVC 无概率：用决策函数做 softmax 近似
    from scipy.special import softmax
    return softmax(clf.decision_function(X), axis=1)


def main():
    df = pd.read_csv(PROC / "dataset_general.csv")
    texts = df["text"].astype(str).tolist()
    y = df["label"].astype(int).values
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.1,
                                      random_state=42, stratify=y)
    Xtr = [texts[i] for i in idx_tr]; Xte = [texts[i] for i in idx_te]
    ytr, yte = y[idx_tr], y[idx_te]
    print(f"训练 {len(Xtr)} / 测试 {len(Xte)}  三类各 {np.bincount(y)[:3].tolist()}")

    all_metrics = []
    for key, (name, feat, clf_kind) in MODEL_DEFS.items():
        t0 = time.time()
        vec = make_vectorizer(feat)
        Xtr_v = vec.fit_transform(Xtr)
        Xte_v = vec.transform(Xte)
        clf = make_clf(clf_kind)
        clf.fit(Xtr_v, ytr)
        pred = clf.predict(Xte_v)
        prob = proba(clf, Xte_v)
        cost = round(time.time() - t0, 1)

        row = {
            "key": key, "name": name,
            "train_s": cost, "vocab": int(Xtr_v.shape[1]),
            "accuracy": round(accuracy_score(yte, pred), 4),
            "precision_macro": round(precision_score(yte, pred, average="macro", zero_division=0), 4),
            "recall_macro": round(recall_score(yte, pred, average="macro", zero_division=0), 4),
            "f1_macro": round(f1_score(yte, pred, average="macro", zero_division=0), 4),
            "per_class": {
                LABELS[i]: {
                    "precision": round(precision_score(yte, pred, labels=[i], average="macro", zero_division=0), 4),
                    "recall": round(recall_score(yte, pred, labels=[i], average="macro", zero_division=0), 4),
                    "f1": round(f1_score(yte, pred, labels=[i], average="macro", zero_division=0), 4),
                    "support": int((yte == i).sum()),
                } for i in range(3)
            },
            "confusion": confusion_matrix(yte, pred, labels=[0, 1, 2]).tolist(),
        }
        all_metrics.append(row)
        joblib.dump({"vec": vec, "clf": clf, "labels": LABELS, "name": name,
                     "f1_macro": row["f1_macro"]}, OUT / f"{key}.joblib")
        print(f"{name:22s} acc={row['accuracy']:.4f} F1宏={row['f1_macro']:.4f} "
              f"P宏={row['precision_macro']:.4f} R宏={row['recall_macro']:.4f} "
              f"词表={row['vocab']} 耗时={cost}s")

    # 附加数据集统计
    stats = json.loads((PROC / "general_stats.json").read_text(encoding="utf-8"))
    payload = {
        "dataset": stats,
        "labels": LABELS,
        "n_train": len(Xtr), "n_test": len(Xte),
        "models": all_metrics,
        "note": "多领域三分类：评论(ChnSentiCorp)+社交媒体(weibo_senti_100k+Weibo8类含none中性)。"
                "中性类来自真实标注的 none 微博；测试集与该训练集同分布划分。",
    }
    (ROOT / "results/general_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存 results/general_metrics.json 与", len(MODEL_DEFS), "个缓存模型")


if __name__ == "__main__":
    main()
