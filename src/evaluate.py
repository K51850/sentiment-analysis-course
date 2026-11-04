"""统一评价模块：Accuracy / Precision / Recall / F1 / AUC + 混淆矩阵。"""
import json

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from config import LABEL_NAMES, RESULTS


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    """二分类指标：正类（正面）为主，同时给出 macro 平均。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    m = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }
    if y_prob is not None:
        try:
            m["auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
        except ValueError:
            m["auc"] = None
    return m


def confusion(y_true, y_pred) -> list:
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()


def report(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, target_names=LABEL_NAMES,
                                 digits=4, zero_division=0)


def dump_preds(name: str, texts, y_true, y_pred, y_prob=None):
    """保存预测明细，供错误分析（错误样例分析是报告加分项）。"""
    rows = []
    y_prob = y_prob if y_prob is not None else [None] * len(y_true)
    for t, yt, yp, pr in zip(texts, y_true, y_pred, y_prob):
        rows.append({"text": t, "label": int(yt), "pred": int(yp),
                     "prob": None if pr is None else round(float(pr), 4)})
    path = RESULTS / f"preds_{name}.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
