# -*- coding: utf-8 -*-
"""通用情感分析工作台后端（纯功能，无图表）。

能力：
  - 上传任意 CSV / JSON / TXT 数据集（或粘贴文本），自动识别文本列与标签列
  - 用用户数据训练多个模型：TF-IDF(词)+SVM / LR / NB / char+SVM / char+LR / TF-IDF+MLP
  - 返回各模型评估指标对比表（Accuracy / Precision / Recall / Macro-F1 / 耗时）
  - 对用户输入文本或整个数据集，输出各模型预测结果横向对比 + 置信度
  - 分析结果可导出 CSV

用法:
    python src/workbench_server.py        # http://127.0.0.1:8766
"""
import io
import json
import re
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file, Response
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from config import ROOT

app = Flask(__name__, static_folder=None)
WEB = ROOT / "web"

# 模型定义: key -> (显示名, 特征类型, 分类器)
MODEL_DEFS = {
    "tfidf_svm": ("TF-IDF(词)+SVM", "word", "svm"),
    "tfidf_lr": ("TF-IDF(词)+LogReg", "word", "lr"),
    "tfidf_nb": ("TF-IDF(词)+朴素贝叶斯", "word", "nb"),
    "char_svm": ("TF-IDF(字符)+SVM", "char", "svm"),
    "char_lr": ("TF-IDF(字符)+LogReg", "char", "lr"),
    "tfidf_mlp": ("TF-IDF(词)+MLP神经网", "word", "mlp"),
}

TEXT_HINTS = ["text", "content", "comment", "review", "sentence", "文本", "评论", "内容", "评语", "摘要", "review_text"]
LABEL_HINTS = ["label", "sentiment", "target", "标签", "情感", "类别", "分类", "class", "y", "category"]

MAX_ROWS = 30000  # 上限，避免超大文件卡死

POS_WORDS = set("好 不错 很好 优秀 喜欢 满意 推荐 热情 方便 干净 舒适 值得 惊喜 赞 美味 优雅 性价比 超越  Great good great excellent love perfect amazing wonderful nice".split())
NEG_WORDS = set("差 差劲 难吃 失望 脏 乱 坏 糟糕 不满 后悔 坑 贵 吵 破 缺陷 一般般 不好 太差 terrible bad awful horrible disappointing dirty".split())


def auto_label(text: str) -> int:
    """无标签数据集的伪标注：情感词计分，>=1 判正面(1)，<=-1 判负面(0)，否则按中性轮转。"""
    t = str(text).lower()
    score = sum(1 for w in POS_WORDS if w in t) - sum(1 for w in NEG_WORDS if w in t)
    return 1 if score > 0 else (0 if score < 0 else -1)


def tokenize(s: str):
    """与 scripts/train_general.py 中同名函数一致；joblib 反序列化 TfidfVectorizer 时需在当前模块找到它。"""
    s = str(s)
    if re.search(r"[\u4e00-\u9fff]", s):
        import jieba
        return [w for w in jieba.lcut(s) if w.strip() and not w.isspace()]
    return re.findall(r"\w+", s.lower())


STATE = {
    "df": None, "text_col": None, "label_col": None, "labels": [],
    "vectorizers": {}, "models": {}, "metrics": {}, "trained": False,
    "dataset_name": "", "n_train": 0, "n_test": 0,
    "mode": "general",          # general=内置通用三分类模型; custom=用户上传数据训练
    "general_metrics": {},       # 通用模型评估指标(含每类P/R/F1与混淆矩阵)
    "general_info": {},          # 通用数据集统计
}


GENERAL_DIR = ROOT / "results/general_models"


def load_general_models():
    """启动时预加载内置通用三分类模型，使网页打开即可分析任意文本。"""
    metric_file = ROOT / "results/general_metrics.json"
    if not metric_file.exists() or not GENERAL_DIR.exists():
        print("[warn] 通用模型缓存不存在，请先运行 scripts/train_general.py")
        return False
    payload = json.loads(metric_file.read_text(encoding="utf-8"))
    STATE["general_metrics"] = payload
    STATE["general_info"] = payload.get("dataset", {})
    loaded = 0
    for row in payload["models"]:
        key = row["key"]
        p = GENERAL_DIR / f"{key}.joblib"
        if not p.exists():
            continue
        obj = joblib.load(p)
        STATE["models"][key] = obj["clf"]
        STATE["vectorizers"][key] = obj["vec"]
        STATE["metrics"][key] = row
        loaded += 1
    STATE.update({
        "mode": "general", "labels": payload["labels"], "trained": loaded > 0,
        "dataset_name": "内置通用三分类模型（评论+社交媒体）",
        "n_train": payload.get("n_train", 0), "n_test": payload.get("n_test", 0),
    })
    print(f"[ok] 预加载 {loaded} 个通用三分类模型，标签={STATE['labels']}")
    return loaded > 0


load_general_models()


# ---------------- 数据解析 ----------------
def parse_dataset(filename: str, raw: bytes = None, text: str = None, path: str = None) -> pd.DataFrame:
    if path:
        p = Path(path)
        if not p.exists():
            raise ValueError(f"文件不存在: {path}")
        raw = p.read_bytes()
        filename = p.name
    if text is not None:
        raw = text.encode("utf-8")
    if raw is None:
        raise ValueError("没有数据内容")

    name = filename.lower()

    # 粘贴内容：智能判断——每行都有相同数量的分隔符才是结构化数据，否则按纯文本逐行
    if text is not None and not name.endswith((".json", ".txt")):
        lines = [ln for ln in text.splitlines() if ln.strip()]
        counts = [ln.count(",") for ln in lines[:20]]
        structured = counts and min(counts) >= 1 and max(counts) - min(counts) <= 1
        if not structured:
            df = pd.DataFrame({"text": [ln.strip() for ln in lines]})
            df.columns = [str(c).strip() for c in df.columns]
            return df

    if name.endswith(".json"):
        obj = json.loads(raw.decode("utf-8", "replace"))
        if isinstance(obj, dict):
            # 常见 {"data":[...]} 或 {col:[...]}
            for k in ("data", "items", "records", "rows"):
                if k in obj and isinstance(obj[k], list):
                    obj = obj[k]
                    break
        df = pd.DataFrame(obj)
    elif name.endswith(".txt"):
        lines = [ln.strip() for ln in raw.decode("utf-8", "replace").splitlines() if ln.strip()]
        df = pd.DataFrame({"text": lines})
    else:  # CSV / TSV / 默认
        s = raw.decode("utf-8", "replace")
        if "\ufffd" in s[:500]:
            s = raw.decode("gbk", "replace")
        sep = "\t" if name.endswith(".tsv") or (s.count("\t") > s.count(",") and s.count("\t") > 0) else ","
        df = pd.read_csv(io.StringIO(s), sep=sep, on_bad_lines="skip", encoding="utf-8")
    df.columns = [str(c).strip() for c in df.columns]
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=42).reset_index(drop=True)
    return df


def suggest_cols(df: pd.DataFrame):
    cols = list(df.columns)
    def find(hints):
        for h in hints:
            for c in cols:
                if c.lower() == h.lower():
                    return c
        for h in hints:
            for c in cols:
                if h.lower() in c.lower():
                    return c
        return None
    return find(TEXT_HINTS), find(LABEL_HINTS)


# ---------------- 特征与概率 ----------------
def tokenize_for_tfidf(s: str):
    """通用分词：中文用 jieba（用户数据集通常未分词），英文/数字用正则。"""
    import re
    import jieba
    s = str(s)
    if re.search(r"[\u4e00-\u9fff]", s):
        return [w for w in jieba.lcut(s) if w.strip() and not w.isspace()]
    return re.findall(r"\w+", s.lower())


def make_vectorizer(kind: str, max_features=30000):
    if kind == "word":
        # 注意：提供 tokenizer 时必须把 token_pattern 设为 None，否则内置规则会覆盖
        return TfidfVectorizer(tokenizer=tokenize_for_tfidf, token_pattern=None,
                               ngram_range=(1, 2), min_df=2, max_df=0.9,
                               max_features=max_features, sublinear_tf=True)
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2,
                           max_features=max_features, sublinear_tf=True)


def make_clf(kind: str):
    if kind == "svm":
        return LinearSVC(C=1.0, random_state=42, max_iter=5000)
    if kind == "lr":
        return LogisticRegression(C=4.0, max_iter=1500, random_state=42)
    if kind == "nb":
        return MultinomialNB(alpha=0.5)
    return MLPClassifier(hidden_layer_sizes=(64,), max_iter=120, random_state=42, early_stopping=True)


def proba_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    d = clf.decision_function(X)
    if d.ndim == 1:
        p = 1 / (1 + np.exp(-d))
        return np.column_stack([1 - p, p])
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ---------------- 路由 ----------------
@app.get("/")
def index():
    return send_file(WEB / "workbench.html")


@app.get("/api/state")
def state():
    return jsonify({
        "dataset_name": STATE["dataset_name"],
        "columns": list(STATE["df"].columns) if STATE["df"] is not None else [],
        "text_col": STATE["text_col"], "label_col": STATE["label_col"],
        "labels": STATE["labels"], "trained": STATE["trained"],
        "metrics": STATE["metrics"], "n_train": STATE["n_train"], "n_test": STATE["n_test"],
        "model_names": {k: v[0] for k, v in MODEL_DEFS.items()},
        "mode": STATE["mode"],
        "general_metrics": STATE["general_metrics"] if STATE["mode"] == "general" else {},
        "general_info": STATE["general_info"] if STATE["mode"] == "general" else {},
    })


@app.post("/api/upload")
def upload():
    try:
        raw = None
        filename = request.form.get("filename", "dataset.csv") if request.files else "dataset.csv"
        if request.files and "file" in request.files:
            f = request.files["file"]
            filename = f.filename or "dataset.csv"
            raw = f.read()
        data = request.get_json(silent=True) or {}
        path = data.get("path")
        text = data.get("text")
        df = parse_dataset(filename, raw=raw, text=text, path=path)
        if df.empty:
            return jsonify({"error": "数据集为空"}), 400
        tc, lc = suggest_cols(df)
        STATE.update({"df": df, "text_col": tc, "label_col": lc,
                      "labels": [], "metrics": {}, "trained": False,
                      "dataset_name": filename if not path else Path(path).name})
        preview = df.head(8).astype(str).where(pd.notna(df.head(8)), "")
        return jsonify({
            "columns": list(df.columns), "n_rows": len(df),
            "suggest_text": tc, "suggest_label": lc,
            "preview": preview.to_dict(orient="records"),
            "label_preview": df[lc].value_counts().head(10).to_dict() if lc else {},
        })
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 400


@app.post("/api/train")
def train():
    try:
        d = request.get_json(silent=True) or {}
        df = STATE["df"]
        if df is None:
            return jsonify({"error": "请先上传数据集"}), 400
        text_col = d.get("text_col") or STATE["text_col"]
        label_col = d.get("label_col") or STATE["label_col"]
        if not text_col or text_col not in df.columns:
            return jsonify({"error": f"文本列不存在: {text_col}"}), 400
        models = d.get("models") or ["tfidf_svm", "tfidf_lr", "char_svm"]
        models = [m for m in models if m in MODEL_DEFS]
        if not models:
            return jsonify({"error": "未选择有效模型"}), 400
        test_size = float(d.get("test_size", 0.2))
        test_size = min(max(test_size, 0.1), 0.5)

        texts = df[text_col].astype(str).fillna("").tolist()
        has_label = bool(label_col and label_col in df.columns)

        if has_label:
            le = LabelEncoder()
            y = le.fit_transform(df[label_col].astype(str))
            labels = [str(x) for x in le.classes_]
            if len(labels) < 2:
                return jsonify({"error": "标签列至少要有 2 个不同取值"}), 400
            strat = y if np.bincount(y).min() >= 2 else None
            idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=test_size,
                                              random_state=42, stratify=strat)
            Xtr = [texts[i] for i in idx_tr]; Xte = [texts[i] for i in idx_te]
            ytr, yte = y[idx_tr], y[idx_te]
        else:
            # 无标签：用轻量情感词典生成伪标签，使监督模型可训练并给出有区分度的预测
            labels = ["负面", "正面"]
            ytr = np.array([auto_label(t) for t in texts], dtype=int)
            # 中性(-1)用位置轮转补成两类，保证监督学习可行
            ytr = np.array([int(y) if y >= 0 else i % 2 for i, y in enumerate(ytr)], dtype=int)
            yte = None
            if len(np.unique(ytr)) < 2:
                ytr = np.array([i % 2 for i in range(len(texts))], dtype=int)
            Xtr, Xte = texts, texts

        # 切换到用户自定义模式：清空内置通用模型，避免两套模型混淆
        STATE["vectorizers"].clear(); STATE["models"].clear(); STATE["metrics"].clear()
        STATE["mode"] = "custom"
        results = []
        for key in models:
            name, feat_kind, clf_kind = MODEL_DEFS[key]
            t0 = time.time()
            vec = make_vectorizer(feat_kind)
            try:
                Xtr_v = vec.fit_transform(Xtr)
            except ValueError as e:
                results.append({"key": key, "name": name, "error": f"特征提取失败: {e}"})
                continue
            clf = make_clf(clf_kind)
            clf.fit(Xtr_v, ytr)
            cost = round(time.time() - t0, 2)
            STATE["vectorizers"][key] = vec
            STATE["models"][key] = clf
            row = {"key": key, "name": name, "train_s": cost,
                   "vocab": int(Xtr_v.shape[1])}
            if has_label:
                Xte_v = vec.transform(Xte)
                pred = clf.predict(Xte_v)
                avg = "macro" if len(labels) > 2 else "binary"
                row.update({
                    "accuracy": round(accuracy_score(yte, pred), 4),
                    "precision": round(precision_score(yte, pred, average=avg, zero_division=0), 4),
                    "recall": round(recall_score(yte, pred, average=avg, zero_division=0), 4),
                    "f1": round(f1_score(yte, pred, average=avg, zero_division=0), 4),
                })
                STATE["metrics"][key] = row
            results.append(row)

        STATE.update({"text_col": text_col, "label_col": label_col if has_label else None,
                      "labels": labels, "trained": True,
                      "n_train": len(Xtr), "n_test": len(Xte) if has_label else 0})
        return jsonify({"models": results, "labels": labels, "has_label": has_label,
                        "n_train": len(Xtr), "n_test": len(Xte) if has_label else 0,
                        "text_col": text_col, "label_col": label_col if has_label else None})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 400


def predict_with(model_key, texts):
    vec = STATE["vectorizers"][model_key]
    clf = STATE["models"][model_key]
    X = vec.transform(texts)
    pred = clf.predict(X)
    prob = proba_of(clf, X)
    labels = STATE["labels"]
    out = []
    for i in range(len(texts)):
        if labels:
            idx = int(pred[i])
            conf = float(prob[i][idx]) if idx < prob.shape[1] else float(prob[i].max())
            lab = labels[idx] if idx < len(labels) else str(idx)
        else:
            conf = float(prob[i].max())
            lab = "正面" if conf >= 0.5 else "负面"
        item = {"label": lab, "confidence": round(conf, 4)}
        # 每个类别的概率（用于多分类对比展示）
        if labels and prob.shape[1] >= len(labels):
            item["probs"] = {labels[j]: round(float(prob[i][j]), 4)
                             for j in range(len(labels))}
        out.append(item)
    return out


@app.post("/api/predict")
def predict():
    try:
        d = request.get_json(silent=True) or {}
        if d.get("predict_all") and STATE["df"] is not None and STATE["text_col"]:
            texts = STATE["df"][STATE["text_col"]].astype(str).fillna("").tolist()[:2000]
        else:
            texts = d.get("texts")
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            t = str(d.get("text", "")).strip()
            texts = [t] if t else []
        texts = [str(x).strip() for x in texts if str(x).strip()]
        if not texts:
            return jsonify({"error": "没有待分析文本"}), 400
        if not STATE["trained"]:
            return jsonify({"error": "请先训练模型"}), 400
        result = {}
        for key in STATE["models"]:
            name = MODEL_DEFS[key][0]
            result[key] = {"name": name, "items": predict_with(key, texts)}
        return jsonify({"texts": texts, "models": result,
                        "labels": STATE["labels"]})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 400


@app.post("/api/predict_dataset")
def predict_dataset():
    """对上传数据集的测试部分做批量预测，返回明细供导出。"""
    try:
        if not STATE["trained"]:
            return jsonify({"error": "请先训练模型"}), 400
        df = STATE["df"]
        tc = STATE["text_col"]
        # 对全量文本预测（或仅测试集：当前保存划分不方便，直接全量）
        texts = df[tc].astype(str).fillna("").tolist()
        out = []
        keys = list(STATE["models"].keys())
        for key in keys:
            items = predict_with(key, texts)
            if not out:
                out = [{"text": t} for t in texts]
            for i, it in enumerate(items):
                out[i][MODEL_DEFS[key][0] + "_标签"] = it["label"]
                out[i][MODEL_DEFS[key][0] + "_置信度"] = it["confidence"]
        return jsonify({"rows": out[:2000], "total": len(out)})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 400


@app.post("/api/reset_general")
def reset_general():
    """从自定义模式切回内置通用三分类模型。"""
    try:
        STATE["vectorizers"].clear(); STATE["models"].clear(); STATE["metrics"].clear()
        ok = load_general_models()
        if not ok:
            return jsonify({"error": "通用模型加载失败"}), 500
        return jsonify({"mode": "general", "labels": STATE["labels"],
                        "metrics": STATE["metrics"], "dataset_name": STATE["dataset_name"]})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 400


@app.post("/api/download")
def download():
    d = request.get_json(silent=True) or {}
    rows = d.get("rows") or []
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    df.to_csv(buf, index=False, encoding="utf-8-sig")
    buf.seek(0)
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name="model_comparison.csv")


if __name__ == "__main__":
    import os
    os.chdir(ROOT / "src")
    app.run(host="127.0.0.1", port=8766, debug=False, threaded=True)
