# -*- coding: utf-8 -*-
"""三分类评价模块：macro 指标 + 3×3 混淆矩阵 + 多类 AUC。

与 evaluate.py（二分类）并存，互不影响。
标签约定: 0=负面 1=正面 2=中性
"""
import json
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from config import RESULTS

LABELS3 = ["负面", "正面", "中性"]
OUT_DIR = RESULTS / "three"


def compute_metrics3(y_true, y_pred, y_prob=None) -> dict:
    """三分类指标：macro 为主（三类均衡时最能反映真实水平）。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    m = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }
    # 每类指标
    p = precision_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    r = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    f = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    m["per_class"] = {
        LABELS3[i]: {"precision": round(float(p[i]), 4),
                     "recall": round(float(r[i]), 4),
                     "f1": round(float(f[i]), 4)}
        for i in range(3)
    }
    if y_prob is not None:
        try:
            m["auc_ovr"] = round(float(roc_auc_score(
                y_true, np.asarray(y_prob), multi_class="ovr", average="macro")), 4)
        except ValueError:
            m["auc_ovr"] = None
    return m


def confusion3(y_true, y_pred) -> list:
    """3×3 混淆矩阵，行=真实，列=预测，顺序 [负面, 正面, 中性]。"""
    return confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()


def report3(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, labels=[0, 1, 2],
                                 target_names=LABELS3, digits=4, zero_division=0)


def dump_preds3(name: str, texts, y_true, y_pred, y_prob=None):
    """保存预测明细（含三类概率），供错误分析与网页错误样例使用。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (t, yt, yp) in enumerate(zip(texts, y_true, y_pred)):
        probs = None
        if y_prob is not None:
            probs = [round(float(v), 4) for v in y_prob[i]]
        rows.append({"text": t, "label": int(yt), "pred": int(yp), "probs": probs})
    path = OUT_DIR / f"preds3_{name}.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
