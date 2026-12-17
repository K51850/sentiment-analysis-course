# -*- coding: utf-8 -*-
"""本地演示服务：网页看板 + 实时情感预测 API。

用法:
    python src/demo_server.py            # http://127.0.0.1:8765

接口:
    GET  /               网页看板（web/index.html）
    GET  /api/results    全部模型指标（results/metrics.json）
    GET  /api/errors     典型错误样例（results/error_analysis.json）
    POST /api/predict    单模型预测 {"text": "...", "model": "bilstm|textcnn|lstm|gru|char_svm"}
    POST /api/predict_all  五模型并排预测 {"text": "..."}
    POST /api/pipeline   文本处理链条逐步展开 {"text": "..."}
    POST /api/batch      批量预测 {"texts": ["...", ...]}
"""
import json
import os
import re
import sys
import threading
import time
import unicodedata

# 必须在 import torch 之前设置：OpenMP 空闲线程默认空转抢核，会让 jieba 分词慢 4 倍
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import jieba
from flask import Flask, jsonify, request, send_file

import preprocess as pp
from config import DATA_PROC, LABEL_NAMES, MAX_LEN, RESULTS, ROOT
from predict import load_model as load_dl, predict as predict_dl

app = Flask(__name__, static_folder=None)
from ternary_api import bp as ternary_bp
app.register_blueprint(ternary_bp)

MODEL_ORDER = ["bilstm", "textcnn", "lstm", "gru", "char_svm"]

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


# ---------------- 统一推理，单模型与多模型接口共用 ----------------
def _infer(text, model):
    if model == "char_svm":
        vec, clf = get_svm()
        x = vec.transform([text])
        score = float(clf.decision_function(x)[0])
        prob_pos = 1 / (1 + 2.718281828459045 ** (-score))
        tokens = text  # 字符 n-gram 模型不做分词
    else:
        m, vocab = get_dl(model)
        idx, conf, tokens = predict_dl(text, m, vocab)
        prob_pos = conf if idx == 1 else 1 - conf

    label = LABEL_NAMES[1] if prob_pos >= 0.5 else LABEL_NAMES[0]
    return {
        "model": model,
        "label": label,
        "confidence": round(max(prob_pos, 1 - prob_pos), 4),
        "prob_pos": round(prob_pos, 4),
        "prob_neg": round(1 - prob_pos, 4),
        "tokens": (tokens if isinstance(tokens, list) else [tokens])[:30],
    }


def _warmup():
    """预加载全部模型，避免页面首次点击等待数秒。"""
    for m in MODEL_ORDER:
        try:
            _infer("预热", m)
        except Exception as e:  # noqa: BLE001
            print(f"[demo_server] 预热 {m} 失败: {e}")
    print("[demo_server] 全部模型预热完成")


# ---------------- 有效文本量 / 截断 / 判断状态 ----------------
UNCERTAIN_MARGIN = 0.10   # 五模型都落在 0.5±0.10 内，视为"没有明显倾向"
MIN_TOKENS = 2            # 少于 2 个有效词不足以判断


def _text_stat(text):
    """有效字符数、有效词数、是否被 MAX_LEN 截断。"""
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


def _status(stat, probs):
    """给出明确状态，避免对无效文本强行下结论。"""
    if stat["n_char"] == 0 or stat["n_token"] == 0:
        return {"code": "empty", "label": "无有效文本",
                "detail": "清洗后没有剩下任何中英文内容（可能全是表情、标点或链接），"
                          "模型拿不到可分析的词，因此不给判断。"}
    if stat["n_token"] < MIN_TOKENS:
        return {"code": "too_short", "label": "有效文本不足",
                "detail": f"清洗后只剩 {stat['n_token']} 个有效词，低于判断门槛（{MIN_TOKENS} 词）。"
                          "下面的分数可以看，但不构成对这段文本的判断。"}
    if probs and max(abs(p - 0.5) for p in probs) < UNCERTAIN_MARGIN:
        return {"code": "uncertain", "label": "模型判断不确定",
                "detail": "五个模型的正面倾向全部挤在 0.5 附近，说明这段文本没有明显的情感倾向。"
                          "二分类只能勉强选边，不能当作「中性」的识别结果——"
                          "真正的中性判定需要中性样本参与训练。"}
    return {"code": "ok", "label": "正常判断", "detail": ""}


def _consensus(probs_by_model):
    """五个模型的票数与共识。"""
    n = len(probs_by_model)
    n_pos = sum(1 for p in probs_by_model if p >= 0.5)
    n_neg = n - n_pos
    if n_pos * 2 == n:
        label = "分歧"
    else:
        label = LABEL_NAMES[1] if n_pos * 2 > n else LABEL_NAMES[0]
    return {"n_pos": n_pos, "n_neg": n_neg, "consensus": label,
            "agree": max(n_pos, n_neg), "n_models": n}


# ---------------- 批量推理（拼 batch 前向，比逐条快数倍） ----------------
BATCH_MAX = 2000
BATCH_SIZE = 256  # 实测 64 会让 24 线程空转在同步上，256 快 10 倍


def _batch_probs(texts, model, toks):
    """返回每条文本的 P(正面)。toks 由调用方统一分词，避免每个模型重复算一遍。"""
    if model == "char_svm":
        import numpy as np

        vec, clf = get_svm()
        scores = clf.decision_function(vec.transform(texts))
        return [float(1.0 / (1.0 + np.exp(-s))) for s in scores]

    import torch

    m, vocab = get_dl(model)
    ids = [pp.encode(t, vocab) for t in toks]
    # 与 predict.predict 保持同一口径：不足 1 按 1 算，超长按 MAX_LEN 截断
    lens = [max(1, min(len(t), MAX_LEN)) for t in toks]
    id_t = torch.tensor(ids, dtype=torch.long)
    len_t = torch.tensor(lens, dtype=torch.long)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
            prob = torch.softmax(m(id_t[i:i + BATCH_SIZE], len_t[i:i + BATCH_SIZE]), dim=1)
            out.extend(float(p) for p in prob[:, 1])
    return out


# ---------------- 文本处理链条 ----------------
_vocab_cache = None


def get_vocab():
    global _vocab_cache
    if _vocab_cache is None:
        p = DATA_PROC / "vocab.json"
        _vocab_cache = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _vocab_cache


def _clean_trace(raw):
    """按 clean_text 的同一顺序重放，记录每条规则的命中数。"""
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
    return send_file(ROOT / "web" / "ternary.html")


@app.get("/legacy")
def legacy():
    return send_file(ROOT / "web" / "index.html")


@app.get("/api/results")
def results():
    return send_file(RESULTS / "metrics.json")


@app.get("/api/errors")
def errors():
    p = RESULTS / "error_analysis.json"
    if not p.exists():
        return jsonify({"error": "缺少 results/error_analysis.json"}), 404
    data = json.loads(p.read_text(encoding="utf-8"))

    # 人工分析按原文匹配，重训换了误判条目也只会失去注释，不会错位到别的文本上
    np_ = RESULTS / "error_notes.json"
    notes = json.loads(np_.read_text(encoding="utf-8")) if np_.exists() else {}
    tagged = 0
    for v in data.values():
        for kind in ("fn", "fp"):
            for item in v.get(kind, []):
                ann = notes.get(item["text"]) or {}
                item["note"] = ann.get("note", "")
                item["err_tag"] = ann.get("tag", "")
                tagged += 1 if item["note"] else 0
    return jsonify({"models": data, "n_annotated": tagged})


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    model = str(data.get("model", "bilstm"))
    if not text:
        return jsonify({"error": "text 为空"}), 400
    if model not in MODEL_ORDER:
        return jsonify({"error": f"未知模型 {model}"}), 400
    return jsonify(_infer(text, model))


@app.post("/api/predict_all")
def api_predict_all():
    """五个模型跑同一段文本，并给出判定一致率与可分析性状态。"""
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
            r = {"model": m, "error": str(e)}
        r["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        items.append(r)

    ok = [r for r in items if "error" not in r]
    probs = [r["prob_pos"] for r in ok]
    vote = _consensus(probs)
    stat = _text_stat(text)
    status = _status(stat, probs)

    return jsonify({
        "text": text,
        "consensus": vote["consensus"],
        "n_models": vote["n_models"],
        "n_pos": vote["n_pos"],
        "n_neg": vote["n_neg"],
        "agreement": round(vote["agree"] / vote["n_models"], 4) if vote["n_models"] else 0,
        "mean_prob_pos": round(sum(probs) / len(probs), 4) if probs else None,
        "total_ms": round((time.perf_counter() - t_all) * 1000, 1),
        "stat": stat,
        "status": status,
        "results": items,
    })


MAX_SEGMENTS = 80
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;…\n])")


def _split_segments(text, mode):
    """按句或按段切分，保留原文顺序。"""
    if mode == "paragraph":
        parts = re.split(r"\n+", text)
    else:
        parts = _SENT_SPLIT.split(text)
    return [p.strip() for p in parts if p and p.strip()]


@app.post("/api/segment")
def api_segment():
    """逐句/逐段分析：每段跑一遍五模型，返回情感变化曲线所需的数据。"""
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
        ps = [probs[m][i] for m in MODEL_ORDER]
        vote = _consensus(ps)
        st = _text_stat(s)
        rows.append({
            "i": i,
            "text": s,
            "n_token": st["n_token"],
            "prob_pos": round(sum(ps) / len(ps), 4),
            "n_pos": vote["n_pos"],
            "agree": vote["agree"],
            "consensus": vote["consensus"],
            "status": _status(st, ps)["code"],
            "probs": {m: round(probs[m][i], 4) for m in MODEL_ORDER},
        })

    return jsonify({
        "mode": mode,
        "n": len(rows),
        "dropped": dropped,
        "elapsed_ms": round((time.perf_counter() - t_all) * 1000, 1),
        "segments": rows,
    })


@app.get("/api/batch/demo")
def batch_demo():
    """从测试集抽 50 条带标签的样本，用来演示批量分析并顺带算准确率。"""
    import random

    import pandas as pd

    df = pd.read_csv(DATA_PROC / "dataset.csv")
    te = df[df.split == "test"].reset_index(drop=True)
    idx = sorted(random.Random(42).sample(range(len(te)), min(50, len(te))))
    rows = te.iloc[idx]
    return jsonify({"texts": rows.text.tolist(), "labels": rows.label.tolist(),
                    "source": f"ChnSentiCorp 测试集随机 50 条"})


@app.post("/api/batch")
def api_batch():
    """批量预测：一次请求跑完 N 条 × 五模型，返回统计与逐条结果。"""
    data = request.get_json(silent=True) or {}
    raw = data.get("texts")
    if isinstance(raw, str):
        raw = raw.splitlines()
    texts = [str(t).strip() for t in (raw or []) if str(t).strip()]
    if not texts:
        return jsonify({"error": "没有可分析的文本"}), 400

    truncated = max(0, len(texts) - BATCH_MAX)
    texts = texts[:BATCH_MAX]

    # 可选真实标签：只有长度对得上才采信，避免前端改行后标签错位
    labels = data.get("labels")
    if not (isinstance(labels, list) and len(labels) == len(texts)):
        labels = None

    t_all = time.perf_counter()
    toks = [pp.tokenize(t) for t in texts]
    prob_pos = {m: _batch_probs(texts, m, toks) for m in MODEL_ORDER}
    elapsed_ms = (time.perf_counter() - t_all) * 1000

    items, per_model = [], {m: {"pos": 0, "conf_sum": 0.0, "pos_sum": 0.0, "hit": 0}
                            for m in MODEL_ORDER}
    for i, text in enumerate(texts):
        probs = {m: prob_pos[m][i] for m in MODEL_ORDER}
        votes = {m: (1 if probs[m] >= 0.5 else 0) for m in MODEL_ORDER}
        n_pos = sum(votes.values())
        n = len(MODEL_ORDER)
        agree = max(n_pos, n - n_pos)
        lab = labels[i] if labels else None

        for m in MODEL_ORDER:
            per_model[m]["pos"] += votes[m]
            per_model[m]["conf_sum"] += max(probs[m], 1 - probs[m])
            per_model[m]["pos_sum"] += probs[m]
            if lab is not None:
                per_model[m]["hit"] += int(votes[m] == lab)

        if n_pos * 2 == n:
            consensus = "分歧"
        else:
            consensus = LABEL_NAMES[1] if n_pos * 2 > n else LABEL_NAMES[0]

        items.append({
            "text": text,
            "consensus": consensus,
            "n_pos": n_pos,
            "agree": agree,
            "unanimous": agree == n,
            "label": lab,
            "hit": None if lab is None else int((1 if n_pos * 2 > n else 0) == lab),
            "mean_prob": round(sum(probs.values()) / n, 4),
            "probs": {m: round(probs[m], 4) for m in MODEL_ORDER},
        })

    n = len(items)
    n_neg = sum(1 for x in items if x["consensus"] == LABEL_NAMES[0])
    n_pos = sum(1 for x in items if x["consensus"] == LABEL_NAMES[1])
    n_split = sum(1 for x in items if not x["unanimous"])
    n_hit = sum(x["hit"] or 0 for x in items) if labels else 0

    return jsonify({
        "n": n,
        "truncated": truncated,
        "labeled": bool(labels),
        "elapsed_ms": round(elapsed_ms, 1),
        "throughput": round(n / (elapsed_ms / 1000), 1) if elapsed_ms else 0,
        "models": MODEL_ORDER,
        "summary": {
            "pos": n_pos,
            "neg": n_neg,
            "split": n_split,
            "unanimous_rate": round((n - n_split) / n, 4) if n else 0,
            "mean_conf": round(sum(max(x["mean_prob"], 1 - x["mean_prob"])
                                   for x in items) / n, 4) if n else 0,
            "mean_prob_pos": round(sum(x["mean_prob"] for x in items) / n, 4) if n else 0,
            "miss": (n - n_hit) if labels else None,
            "accuracy": round(n_hit / n, 4) if labels else None,
        },
        "per_model": {
            m: {"pos": v["pos"], "pos_rate": round(v["pos"] / n, 4),
                "mean_conf": round(v["conf_sum"] / n, 4),
                "mean_prob_pos": round(v["pos_sum"] / n, 4),
                "accuracy": round(v["hit"] / n, 4) if labels else None} for m, v in per_model.items()
        },
        "items": items,
    })


@app.post("/api/pipeline")
def api_pipeline():
    """把一段文本走完整条预处理链，逐步返回中间结果。"""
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
    import os
    os.chdir(ROOT / "src")
    threading.Thread(target=_warmup, daemon=True).start()
    app.run(host="127.0.0.1", port=8765, debug=False, threaded=True)
