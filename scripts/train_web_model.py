# -*- coding: utf-8 -*-
"""训练可嵌入网页的轻量情感模型：字符 n-gram + 逻辑回归。

特点：
  - 不依赖 jieba（浏览器端用纯 JS 切字符 n-gram 即可）
  - 特征数受控（默认 6000），导出 JSON 后整个模型约 100~150 KB，可直接嵌入 HTML
  - 输出 testscore（测试集真实指标）供网页如实展示

用法: python scripts/train_web_model.py
输出: web/model_params.json
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "model_params.json"

# ---- 可调参数 ----
NGRAM = (1, 2)          # 字符 n-gram 范围
MAX_FEATURES = 6000     # 特征上限（控制嵌入体积）
C = 2.0                 # 逻辑回归正则强度


def norm(t: str) -> str:
    """与网页 JS 端保持一致的规范化：去空白、转小写。"""
    return re.sub(r"\s+", "", str(t)).lower()


def ngrams(t: str, ngram=NGRAM):
    out = []
    for n in range(ngram[0], ngram[1] + 1):
        out += [t[i:i + n] for i in range(len(t) - n + 1)]
    return out


def main():
    df = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv")
    tr, te = df[df.split == "train"], df[df.split == "test"]
    tr_t = tr.text.map(norm)
    te_t = te.text.map(norm)

    # 用 binary 字符 n-gram + 逻辑回归：JS 端推理只需"查权重表求和 + sigmoid"，零复算、完全对齐
    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(analyzer=lambda s: ngrams(s), binary=True,
                         min_df=2, max_features=MAX_FEATURES, lowercase=False)
    Xb_tr = cv.fit_transform(tr_t)
    Xb_te = cv.transform(te_t)
    clf_b = LogisticRegression(C=C, max_iter=2000, random_state=42)
    clf_b.fit(Xb_tr, tr.label.values)
    pte_b = clf_b.predict(Xb_te)
    prob_b = clf_b.predict_proba(Xb_te)[:, 1]
    acc_b = accuracy_score(te.label, pte_b)
    f1_b = f1_score(te.label, pte_b)
    auc_b = roc_auc_score(te.label, prob_b)
    print(f"[binary char n-gram] Acc={acc_b:.4f}  F1={f1_b:.4f}  AUC={auc_b:.4f}  特征数={Xb_te.shape[1]}")

    # 按 |权重| 降序保留，便于网页展示"最有区分度的片段"
    vocab_b = cv.vocabulary_
    items = sorted(vocab_b.items(), key=lambda kv: -abs(clf_b.coef_[0][kv[1]]))
    weights = [{"g": g, "w": round(float(clf_b.coef_[0][i]), 4)} for g, i in items]

    model = {
        "version": "web-model-1.0",
        "trained_at": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "kind": "char-ngram-binary-logreg",
        "ngram": list(NGRAM),
        "bias": round(float(clf_b.intercept_[0]), 6),
        "features": len(weights),
        "test_metrics": {"accuracy": round(acc_b, 4), "f1": round(f1_b, 4), "auc": round(auc_b, 4),
                         "n_test": int(len(te))},
        "weights": weights,
        "label_names": ["负面", "正面"],
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")
    print(f"OK -> {OUT}  ({OUT.stat().st_size/1024:.0f} KB)")

    # ---- 保存若干样例预测，供网页预填 ----
    samples = ["这家酒店位置很好，服务也热情，下次还来",
               "房间太脏了，空调还是坏的，非常失望",
               "位置还行，就是隔音太差，一晚上没睡好",
               "性价比很高，早餐丰富，值得推荐"]
    out_s = []
    for s in samples:
        g = ngrams(norm(s))
        wmap = vocab_b
        score = float(clf_b.intercept_[0])
        contrib = []
        for x in set(g):
            i = wmap.get(x)
            if i is not None:
                c = float(clf_b.coef_[0][i])
                score += c
                contrib.append((x, c))
        contrib.sort(key=lambda t: -abs(t[1]))
        p_pos = 1 / (1 + np.exp(-score))
        out_s.append({"text": s, "label": "正面" if p_pos >= 0.5 else "负面",
                      "prob_pos": round(p_pos, 4),
                      "top": [[k, round(v, 3)] for k, v in contrib[:8]]})
    (ROOT / "web" / "model_samples.json").write_text(
        json.dumps(out_s, ensure_ascii=False, indent=1), encoding="utf-8")
    print("样例预测校准数据 -> web/model_samples.json")
    for s in out_s:
        print(f"  {s['label']} {s['prob_pos']:.3f}  {s['text'][:20]}  top={s['top'][:4]}")


if __name__ == "__main__":
    main()
