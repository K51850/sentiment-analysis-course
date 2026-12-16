# -*- coding: utf-8 -*-
"""本地演示服务（三分类版）：网页看板 + 实时情感预测 API。

用法:
    python src/demo_server3.py            # http://127.0.0.1:8765

模型: 6 个传统（joblib, results/general_models/）+ 4 个深度（results/three/checkpoints/）
标签: 0=负面 1=正面 2=中性

接口:
    GET  /                  网页看板（web/index.html）
    GET  /api/results       全部模型指标（results/three/metrics_all3.json）
    GET  /api/errors        典型错误样例（results/three/error_analysis3.json）
    POST /api/predict       单模型预测 {"text": "...", "model": "tfidf_svm"}
    POST /api/predict_all   全部模型并排预测 {"text": "..."}
    POST /api/pipeline      文本处理链条逐步展开 {"text": "..."}
    POST /api/batch         批量预测 {"texts": [...], "labels": [...]}
    POST /api/segment       逐句/逐段分析 {"text": "...", "mode": "sentence"}
"""
import json
import os
import re
import threading
import time
import unicodedata

# 必须在 import torch 之前设置：OpenMP 空闲线程默认空转抢核，会让 jieba 分词慢 4 倍
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import jieba
import numpy as np
from flask import Flask, jsonify, request, send_file

import preprocess as pp
from config import DATA_PROC, MAX_LEN, RESULTS, ROOT

app = Flask(__name__, static_folder=None)

LABELS3 = ["负面", "正面", "中性"]
GENERAL_DIR = RESULTS / "general_models"
THREE = RESULTS / "three"

MODEL_DEFS = {
    "tfidf_svm": ("TF-IDF(词)+SVM", "trad"),
    "tfidf_lr": ("TF-IDF(词)+LR", "trad"),
    "tfidf_nb": ("TF-IDF(词)+NB", "trad"),
    "char_svm": ("TF-IDF(字符)+SVM", "trad"),
    "char_lr": ("TF-IDF(字符)+LR", "trad"),
    "tfidf_mlp": ("TF-IDF(词)+MLP", "trad"),
    "textcnn": ("TextCNN", "dl"),
    "lstm": ("LSTM", "dl"),
    "bilstm": ("BiLSTM", "dl"),
    "gru": ("GRU", "dl"),
}
MODEL_ORDER = list(MODEL_DEFS)


# ---------------- joblib 反序列化需要同名函数 ----------------
def tokenize(s: str):
    """保留以兼容旧 joblib；三分类词级模型实际使用 tokens_for_tfidf。"""
    s = str(s)
    if re.search(r"[\u4e00-\u9fff]", s):
        return [w for w in jieba.lcut(s) if w.strip() and not w.isspace()]
    return re.findall(r"\w+", s.lower())


def tokens_for_tfidf(text: str):
    """与 scripts/train_trad3.py 的训练口径完全一致：清洗 + jieba，不过滤停用词。"""
    return [w for w in jieba.lcut(pp.clean_text(str(text))) if w.strip()]


def trad_source(key: str, text: str):
    """传统模型输入：词级给空格串，字符级给清洗后的原串。"""
    if key.startswith("char_"):
        return [pp.clean_text(str(text))]
    return [" ".join(tokens_for_tfidf(text))]


# ---------------- 模型缓存 ----------------
_trad, _trad_lock = {}, threading.Lock()
_dl, _dl_lock = {}, threading.Lock()


def get_trad(key):
    with _trad_lock:
        if key not in _trad:
            import joblib
            _trad[key] = joblib.load(GENERAL_DIR / f"{key}.joblib")
        return _trad[key]


def get_dl(key):
    with _dl_lock:
        if key not in _dl:
            from predict3 import load_model3
            _dl[key] = load_model3(key)
        return _dl[key]


def proba_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    d = clf.decision_function(X)
    if d.ndim == 1:
        p = 1 / (1 + np.exp(-d))
        return np.column_stack([1 - p, p])
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ---------------- 统一推理 ----------------
def _infer(text, key):
    kind = MODEL_DEFS[key][1]
    if kind == "dl":
        from predict3 import predict3
        m, vocab = get_dl(key)
        probs, toks = predict3(text, m, vocab)
    else:
        obj = get_trad(key)
        x = obj["vec"].transform(trad_source(key, text))
        p = proba_of(obj["clf"], x)[0]
        # 保证三类顺序为 [负面, 正面, 中性]
        order = [list(obj["labels"]).index(l) for l in LABELS3]
        probs = [round(float(p[i]), 4) for i in order]
        toks = pp.tokenize(text)

    idx = int(np.argmax(probs))
    return {
        "model": key,
        "name": MODEL_DEFS[key][0],
        "family": "深度学习" if kind == "dl" else "传统机器学习",
        "label": LABELS3[idx],
        "probs": {"负面": probs[0], "正面": probs[1], "中性": probs[2]},
        "vec3": probs,
        "confidence": round(max(probs), 4),
        "tokens": (toks if isinstance(toks, list) else [toks])[:30],
    }


def _warmup():
    for m in MODEL_ORDER:
        try:
            _infer("服务预热", m)
        except Exception as e:  # noqa: BLE001
            print(f"[demo_server3] 预热 {m} 失败: {e}")
    print("[demo_server3] 全部模型预热完成")


# ---------------- 状态判定 ----------------
MIN_TOKENS = 2
LOW_CONF = 0.45        # 最大概率低于此值，视为模型没有把握
MARGIN_MIN = 0.08      # top1 与 top2 差距小于此值，视为摇摆


def _text_stat(text):
    cleaned, _ = _clean_trace(text)
    toks = pp.tokenize(text)
    n_tok = len(toks)
    return {
        "n_char": len(cleaned.replace(" ", "")),
        "n_token": n_tok,
        "max_len": MAX_LEN,
        "truncated": n_tok > MAX_LEN,
        "n_cut": max(0, n_tok - MAX_LEN),
        "used_token": min(n_tok, MAX_LEN),
    }


def _status(stat, prob_vecs):
    """prob_vecs: 每个模型的三类概率列表。"""
    if stat["n_char"] == 0:
        return {"code": "empty", "label": "无有效文本",
                "detail": "清洗后没有剩下任何中英文内容（可能全是表情、标点或链接），"
                          "模型拿不到可分析的词，因此不给判断。"}
    if stat["n_token"] == 0:
        return {"code": "empty", "label": "无有效文本",
                "detail": "清洗后只剩语气词 / 笑声 / 停用词（如“哈”“啊”），"
                          "没有可用的情感线索，模型拿不到可分析的内容，因此不给判断。"}
    if stat["n_token"] < MIN_TOKENS:
        return {"code": "too_short", "label": "有效文本不足",
                "detail": f"清洗后只剩 {stat['n_token']} 个有效词，低于判断门槛（{MIN_TOKENS} 词）。"
                          "下面的分布可以看，但不构成对这段文本的判断。"}
    if prob_vecs:
        maxes = [max(p) for p in prob_vecs]
        margins = [sorted(p)[-1] - sorted(p)[-2] for p in prob_vecs]
        if np.mean(maxes) < LOW_CONF or np.mean(margins) < MARGIN_MIN:
            return {"code": "uncertain", "label": "判断摇摆",
                    "detail": "多数模型的三类概率彼此接近，没有形成明显优势类别，"
                              "说明这段文本的情感倾向本身模糊（如正负并存的转折句、"
                              "或带反讽的表述），不宜当作确定结论。"}
    return {"code": "ok", "label": "正常判断", "detail": ""}


def _consensus(prob_vecs):
    """三类多数票：每个模型投自己概率最高的那一类。"""
    n = len(prob_vecs)
    votes = [0, 0, 0]
    for p in prob_vecs:
        votes[int(np.argmax(p))] += 1
    top = int(np.argmax(votes))
    # 最高票并列则视为分歧
    if votes.count(votes[top]) > 1:
        return {"votes": dict(zip(LABELS3, votes)), "consensus": "分歧",
                "agree": max(votes), "n_models": n}
    return {"votes": dict(zip(LABELS3, votes)), "consensus": LABELS3[top],
            "agree": votes[top], "n_models": n}


# ---------------- 批量推理 ----------------
BATCH_MAX = 2000
BATCH_SIZE = 256


def _batch_probs(texts, key, toks):
    """返回每条文本的三类概率列表。"""
    kind = MODEL_DEFS[key][1]
    if kind == "trad":
        obj = get_trad(key)
        src = [trad_source(key, t)[0] for t in texts]
        X = obj["vec"].transform(src)
        P = proba_of(obj["clf"], X)
        order = [list(obj["labels"]).index(l) for l in LABELS3]
        return [[float(row[i]) for i in order] for row in P]

    import torch
    from predict3 import predict3  # noqa: F401  (确保模块可用)
    m, vocab = get_dl(key)
    ids = [pp.encode(t, vocab, MAX_LEN) for t in toks]
    lens = [max(1, min(len(t), MAX_LEN)) for t in toks]
    id_t = torch.tensor(ids, dtype=torch.long)
    len_t = torch.tensor(lens, dtype=torch.long)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
            prob = torch.softmax(m(id_t[i:i + BATCH_SIZE], len_t[i:i + BATCH_SIZE]), dim=1)
            out.extend([float(v) for v in row] for row in prob)
    return out


# ---------------- 文本处理链条 ----------------
_vocab_cache = None


def get_vocab():
    global _vocab_cache
    if _vocab_cache is None:
        p = DATA_PROC / "vocab3.json"
        _vocab_cache = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _vocab_cache


def _clean_trace(raw):
    s = unicodedata.normalize("NFKC", raw)
    rules = []
    if s != raw:
        rules.append(["全角字符转半角", "已转换"])
    for name, rx in [("HTML 标签", pp._RE_HTML), ("链接", pp._RE_URL),
                     ("@提及", pp._RE_AT), ("表情符号", pp._RE_EMOJI)]:
        found = rx.findall(s)
        if found:
            rules.append([name, f"{len(found)} 处"])
        s = rx.sub(" ", s)
    found = pp._RE_REPEAT.findall(s)
    if found:
        rules.append(["重复字符压缩", f"{len(found)} 处"])
    s = pp._RE_REPEAT.sub(r"\1", s)
    found = pp._RE_KEEP.findall(s)
    if found:
        rules.append(["标点与特殊符号", f"{len(found)} 处"])
    s = pp._RE_SPACE.sub(" ", pp._RE_KEEP.sub(" ", s)).strip()
    return s, rules


# ---------------- 路由 ----------------
@app.get("/")
def index():
    return send_file(ROOT / "web" / "index.html")


@app.get("/api/results")
def results():
    p = THREE / "metrics_all3.json"
    if p.exists():
        return send_file(p)
    return send_file(THREE / "metrics3.json")


@app.get("/figures3/<path:name>")
def figure(name):
    p = THREE / "figures" / name
    if not p.exists():
        return jsonify({"error": f"缺少图表 {name}"}), 404
    return send_file(p)


@app.get("/api/errors")
def errors():
    p = THREE / "error_analysis3.json"
    if not p.exists():
        return jsonify({"error": "缺少 results/three/error_analysis3.json"}), 404
    return send_file(p)


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    key = str(data.get("model", "bilstm"))
    if not text:
        return jsonify({"error": "text 为空"}), 400
    if key not in MODEL_DEFS:
        return jsonify({"error": f"未知模型 {key}"}), 400
    return jsonify(_infer(text, key))


@app.post("/api/predict_all")
def api_predict_all():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    if not text:
        return jsonify({"error": "text 为空"}), 400

    t_all = time.perf_counter()
    items = []
    for m in MODEL_ORDER:
        t0 = time.perf_counter()
        try:
            r = _infer(text, m)
        except Exception as e:  # noqa: BLE001
            r = {"model": m, "name": MODEL_DEFS[m][0], "error": str(e)}
        r["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        items.append(r)

    ok = [r for r in items if "error" not in r]
    vecs = [r["vec3"] for r in ok]
    vote = _consensus(vecs)
    stat = _text_stat(text)
    mean = [round(sum(v[i] for v in vecs) / len(vecs), 4) for i in range(3)] if vecs else [0, 0, 0]

    return jsonify({
        "text": text,
        "consensus": vote["consensus"],
        "votes": vote["votes"],
        "n_models": vote["n_models"],
        "agreement": round(vote["agree"] / vote["n_models"], 4) if vote["n_models"] else 0,
        "mean_probs": dict(zip(LABELS3, mean)),
        "total_ms": round((time.perf_counter() - t_all) * 1000, 1),
        "stat": stat,
        "status": _status(stat, vecs),
        "results": items,
    })


MAX_SEGMENTS = 80
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;…\n])")


def _split_segments(text, mode):
    if mode == "paragraph":
        parts = re.split(r"\n+", text)
    else:
        parts = _SENT_SPLIT.split(text)
    return [p.strip() for p in parts if p and p.strip()]


@app.post("/api/segment")
def api_segment():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    mode = str(data.get("mode", "sentence"))
    if not text:
        return jsonify({"error": "text 为空"}), 400
    if mode not in ("sentence", "paragraph"):
        return jsonify({"error": f"未知切分方式 {mode}"}), 400

    segs = _split_segments(text, mode)
    dropped = max(0, len(segs) - MAX_SEGMENTS)
    segs = segs[:MAX_SEGMENTS]
    if not segs:
        return jsonify({"mode": mode, "n": 0, "segments": [], "dropped": 0})

    t_all = time.perf_counter()
    toks = [pp.tokenize(s) for s in segs]
    probs = {m: _batch_probs(segs, m, toks) for m in MODEL_ORDER}

    rows = []
    for i, s in enumerate(segs):
        vecs = [probs[m][i] for m in MODEL_ORDER]
        vote = _consensus(vecs)
        st = _text_stat(s)
        mean = [round(sum(v[j] for v in vecs) / len(vecs), 4) for j in range(3)]
        rows.append({
            "i": i,
            "text": s,
            "n_token": st["n_token"],
            "mean_probs": dict(zip(LABELS3, mean)),
            "pos_score": mean[1],          # 供曲线使用
            "votes": vote["votes"],
            "agree": vote["agree"],
            "consensus": vote["consensus"],
            "status": _status(st, vecs)["code"],
        })

    return jsonify({
        "mode": mode, "n": len(rows), "dropped": dropped,
        "elapsed_ms": round((time.perf_counter() - t_all) * 1000, 1),
        "segments": rows,
    })


@app.get("/api/batch/demo")
def batch_demo():
    import random

    import pandas as pd

    df = pd.read_csv(DATA_PROC / "dataset3.csv")
    te = df[df.split == "test"].reset_index(drop=True)
    idx = sorted(random.Random(42).sample(range(len(te)), min(50, len(te))))
    rows = te.iloc[idx]
    return jsonify({"texts": rows.text.tolist(), "labels": rows.label.tolist(),
                    "source": "三分类测试集随机 50 条（评论+社交媒体）"})


@app.post("/api/batch")
def api_batch():
    data = request.get_json(silent=True) or {}
    raw = data.get("texts")
    if isinstance(raw, str):
        raw = raw.splitlines()
    texts = [str(t).strip() for t in (raw or []) if str(t).strip()]
    if not texts:
        return jsonify({"error": "没有可分析的文本"}), 400

    truncated = max(0, len(texts) - BATCH_MAX)
    texts = texts[:BATCH_MAX]

    labels = data.get("labels")
    if not (isinstance(labels, list) and len(labels) == len(texts)):
        labels = None

    t_all = time.perf_counter()
    toks = [pp.tokenize(t) for t in texts]
    prob_map = {m: _batch_probs(texts, m, toks) for m in MODEL_ORDER}
    elapsed_ms = (time.perf_counter() - t_all) * 1000

    n = len(texts)
    items = []
    per_model = {m: {"cnt": [0, 0, 0], "conf": 0.0, "hit": 0} for m in MODEL_ORDER}

    for i, text in enumerate(texts):
        vecs = [prob_map[m][i] for m in MODEL_ORDER]
        vote = _consensus(vecs)
        mean = [sum(v[j] for v in vecs) / len(vecs) for j in range(3)]
        top = int(np.argmax(mean))
        lab = labels[i] if labels else None
        consensus_idx = -1 if vote["consensus"] == "分歧" else LABELS3.index(vote["consensus"])

        for k, m in enumerate(MODEL_ORDER):
            p = prob_map[m][i]
            j = int(np.argmax(p))
            per_model[m]["cnt"][j] += 1
            per_model[m]["conf"] += max(p)
            if lab is not None:
                per_model[m]["hit"] += int(j == lab)

        items.append({
            "text": text,
            "consensus": vote["consensus"],
            "consensus_idx": consensus_idx,
            "votes": vote["votes"],
            "agree": vote["agree"],
            "unanimous": vote["agree"] == len(MODEL_ORDER),
            "label": lab,
            "hit": None if (lab is None or consensus_idx < 0) else int(consensus_idx == lab),
            "mean_probs": {LABELS3[j]: round(mean[j], 4) for j in range(3)},
            "predict_idx": top,
        })

    cnt_pos = sum(1 for x in items if x["consensus"] == "正面")
    cnt_neg = sum(1 for x in items if x["consensus"] == "负面")
    cnt_neu = sum(1 for x in items if x["consensus"] == "中性")
    n_split = sum(1 for x in items if not x["unanimous"])
    n_hit = sum(x["hit"] or 0 for x in items) if labels else 0

    return jsonify({
        "n": n,
        "truncated": truncated,
        "labeled": bool(labels),
        "elapsed_ms": round(elapsed_ms, 1),
        "throughput": round(n / (elapsed_ms / 1000), 1) if elapsed_ms else 0,
        "models": [{"key": m, "name": MODEL_DEFS[m][0], "family": MODEL_DEFS[m][1]} for m in MODEL_ORDER],
        "summary": {
            "neg": cnt_neg, "pos": cnt_pos, "neu": cnt_neu,
            "split": n_split,
            "unanimous_rate": round((n - n_split) / n, 4) if n else 0,
            "accuracy": round(n_hit / n, 4) if labels else None,
            "miss": (n - n_hit) if labels else None,
        },
        "per_model": {
            m: {"neg": v["cnt"][0], "pos": v["cnt"][1], "neu": v["cnt"][2],
                "pos_rate": round(v["cnt"][1] / n, 4),
                "mean_conf": round(v["conf"] / n, 4),
                "accuracy": round(v["hit"] / n, 4) if labels else None}
            for m, v in per_model.items()
        },
        "items": items,
    })


@app.post("/api/pipeline")
def api_pipeline():
    text = str((request.get_json(silent=True) or {}).get("text", "")).strip()
    if not text:
        return jsonify({"error": "text 为空"}), 400

    cleaned, rules = _clean_trace(text)

    words = jieba.lcut(cleaned, cut_all=False)
    kept, dropped = [], []
    for w in words:
        w = w.strip()
        if not w:
            continue
        if w in pp.STOPWORDS:
            dropped.append([w, "停用词"])
        elif len(w) == 1 and not ("\u4e00" <= w <= "\u9fff"):
            dropped.append([w, "单字符标点"])
        else:
            kept.append(w)

    vocab = get_vocab()
    unk = vocab.get(pp.UNK, 1)
    pairs = [[w, vocab.get(w, unk)] for w in kept]
    oov = [w for w in kept if w not in vocab]
    ids = pp.encode(kept, vocab, MAX_LEN)
    n_real = min(len(kept), MAX_LEN)

    return jsonify({
        "raw": text,
        "cleaned": cleaned,
        "clean_rules": rules,
        "clean_len": [len(text), len(cleaned)],
        "tokens": words,
        "kept": kept,
        "dropped": dropped,
        "vocab_pairs": pairs,
        "oov": oov,
        "vocab_size": len(vocab),
        "ids_head": ids[:min(n_real, 40)],
        "n_real": n_real,
        "max_len": MAX_LEN,
        "truncated": len(kept) > MAX_LEN,
    })


if __name__ == "__main__":
    os.chdir(ROOT / "src")
    threading.Thread(target=_warmup, daemon=True).start()
    app.run(host="127.0.0.1", port=8765, debug=False, threaded=True)
