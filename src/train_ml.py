"""传统机器学习基线：TF-IDF + SVM / LR / NB。

用法:
    python train_ml.py                 # 跑全部四组特征-模型组合
"""
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC, SVC

from config import DATA_PROC, SEED, TFIDF_KW
from evaluate import compute_metrics, confusion, dump_preds, report
from utils import append_result, set_seed, timer


def load_split():
    df = pd.read_csv(DATA_PROC / "dataset.csv")
    tr = df[df.split == "train"]
    va = df[df.split == "valid"]
    te = df[df.split == "test"]
    return tr, va, te


def build_features(tr, va, te, mode="word"):
    """mode=word 使用分词结果；mode=char 使用字符 n-gram（对未登录词/古壮更鲁棒）。"""
    if mode == "word":
        vec = TfidfVectorizer(token_pattern=r"(?u)\S+", **TFIDF_KW)
        Xtr = vec.fit_transform(tr.tokens)
    else:
        kw = dict(analyzer="char_wb", ngram_range=(1, 3), min_df=2,
                  max_features=80000, sublinear_tf=True)
        vec = TfidfVectorizer(**kw)
        Xtr = vec.fit_transform(tr.text)
    Xva = vec.transform(va.tokens if mode == "word" else va.text)
    Xte = vec.transform(te.tokens if mode == "word" else te.text)
    return vec, Xtr, Xva, Xte


def run_one(name, clf, Xtr, ytr, Xva, yva, Xte, yte, texts_te, feat_dim, params):
    t0 = time.time()
    clf.fit(Xtr, ytr)

    # 验证集选优 + 记录
    pva = clf.predict(Xva)
    mva = compute_metrics(yva, pva)
    pte = clf.predict(Xte)

    if hasattr(clf, "predict_proba"):
        prob = clf.predict_proba(Xte)[:, 1]
    else:
        d = clf.decision_function(Xte)
        prob = 1 / (1 + np.exp(-d))
    cost = time.time() - t0

    mtest = compute_metrics(yte, pte, prob)
    print(f"\n===== {name} =====")
    print(report(yte, pte))
    print(f"valid: {mva}\ntest : {mtest}\n耗时: {cost:.1f}s")

    dump_preds(name.replace("+", "_").replace(" ", ""), texts_te.tolist(), yte, pte, prob)
    append_result({
        "model": name,
        "family": "传统机器学习",
        "params": params,
        "feature_dim": int(feat_dim),
        "train_time_s": round(cost, 1),
        "valid_metrics": mva,
        "metrics": mtest,
        "confusion": confusion(yte, pte),
    })
    return mtest


@timer
def main():
    set_seed(SEED)
    tr, va, te = load_split()
    ytr, yva, yte = tr.label.values, va.label.values, te.label.values

    results = {}

    # -------- 词级 TF-IDF --------
    vec, Xtr, Xva, Xte = build_features(tr, va, te, mode="word")
    print(f"词级 TF-IDF 维度: {Xtr.shape[1]}")

    results["TF-IDF+SVM"] = run_one(
        "TF-IDF+SVM", LinearSVC(C=1.0, random_state=SEED), Xtr, ytr, Xva, yva, Xte, yte,
        te.text, Xtr.shape[1], {"C": 1.0, "ngram": "(1,2)", "min_df": 2, "max_features": 50000})

    results["TF-IDF+LR"] = run_one(
        "TF-IDF+LR", LogisticRegression(C=4.0, max_iter=2000, random_state=SEED),
        Xtr, ytr, Xva, yva, Xte, yte, te.text, Xtr.shape[1],
        {"C": 4.0, "max_iter": 2000, "ngram": "(1,2)"})

    results["TF-IDF+NB"] = run_one(
        "TF-IDF+NB", MultinomialNB(alpha=0.5), Xtr, ytr, Xva, yva, Xte, yte,
        te.text, Xtr.shape[1], {"alpha": 0.5})

    results["TF-IDF+SVM(RBF)"] = run_one(
        "TF-IDF+SVM(RBF)", SVC(C=2.0, kernel="rbf", gamma="scale", random_state=SEED),
        Xtr, ytr, Xva, yva, Xte, yte, te.text, Xtr.shape[1],
        {"C": 2.0, "kernel": "rbf", "gamma": "scale"})

    # -------- 字符级 TF-IDF（对照） --------
    _, Ctr, Cva, Cte = build_features(tr, va, te, mode="char")
    print(f"字符级 TF-IDF 维度: {Ctr.shape[1]}")
    results["TF-IDF(char)+SVM"] = run_one(
        "TF-IDF(char)+SVM", LinearSVC(C=1.0, random_state=SEED), Ctr, ytr, Cva, yva,
        Cte, yte, te.text, Ctr.shape[1], {"ngram": "(1,3)", "analyzer": "char_wb"})

    print("\n汇总：")
    for k, v in sorted(results.items(), key=lambda kv: -kv[1]["f1"]):
        print(f"  {k:22s} acc={v['accuracy']:.4f} f1={v['f1']:.4f} macroF1={v['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
