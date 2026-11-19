# -*- coding: utf-8 -*-
"""本地演示服务：网页看板 + 实时情感预测 API。

用法:
    python src/demo_server.py            # http://127.0.0.1:8765

接口:
    GET  /              网页看板（web/index.html）
    GET  /api/results   全部模型指标（results/metrics.json）
    POST /api/predict   {"text": "...", "model": "bilstm|textcnn|lstm|gru|char_svm"}
"""
import json
import sys
import threading

from flask import Flask, jsonify, request, send_file

from config import DATA_PROC, LABEL_NAMES, RESULTS, ROOT
from predict import load_model as load_dl, predict as predict_dl

app = Flask(__name__, static_folder=None)

# ---------------- 深度模型缓存（惰性加载） ----------------
_dl_cache, _dl_lock = {}, threading.Lock()


def get_dl(kind):
    with _dl_lock:
        if kind not in _dl_cache:
            _dl_cache[kind] = load_dl(kind)
        return _dl_cache[kind]


# ---------------- 字符级 TF-IDF + SVM（启动时训练一次，约 1 秒） ----------------
_svm = None


def _train_char_svm():
    global _svm
    import numpy as np
    import torch  # noqa: F401  (确保依赖一致)
    from sklearn.svm import LinearSVC
    from train_ml import build_features, load_split

    tr, _, _ = load_split()
    vec, Xtr, _, _ = build_features(tr, tr, tr, mode="char")
    clf = LinearSVC(C=1.0, random_state=42)
    clf.fit(Xtr, tr.label.values)
    _svm = (vec, clf)
    print("[demo_server] TF-IDF(char)+SVM 就绪")


def get_svm():
    if _svm is None:
        _train_char_svm()
    return _svm


# ---------------- 路由 ----------------
@app.get("/")
def index():
    return send_file(ROOT / "web" / "index.html")


@app.get("/api/results")
def results():
    return send_file(RESULTS / "metrics.json")


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    model = str(data.get("model", "bilstm"))
    if not text:
        return jsonify({"error": "text 为空"}), 400

    if model == "char_svm":
        vec, clf = get_svm()
        x = vec.transform([text])
        score = float(clf.decision_function(x)[0])
        prob_pos = 1 / (1 + 2.718281828459045 ** (-score))
        prob_neg = 1 - prob_pos
        tokens = text  # 字符 n-gram 模型不做分词
    else:
        m, vocab = get_dl(model)
        idx, conf, tokens = predict_dl(text, m, vocab)
        prob_pos = conf if idx == 1 else 1 - conf
        prob_neg = 1 - prob_pos

    label = LABEL_NAMES[1] if prob_pos >= prob_neg else LABEL_NAMES[0]
    return jsonify({
        "model": model,
        "label": label,
        "confidence": max(prob_pos, prob_neg),
        "prob_pos": round(prob_pos, 4),
        "prob_neg": round(prob_neg, 4),
        "tokens": (tokens if isinstance(tokens, list) else [tokens])[:30],
    })


if __name__ == "__main__":
    import os
    os.chdir(ROOT / "src")
    app.run(host="127.0.0.1", port=8765, debug=False, threaded=True)
