# -*- coding: utf-8 -*-
"""构建多领域三分类通用数据集：评论(ChnSentiCorp)+社交媒体(weibo_senti_100k+Weibo8类)
输出 data/processed/dataset_general.csv 与统计信息，供通用工作台训练使用。
"""
from pathlib import Path
import re
import json
import random
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
PROC = ROOT / "data/processed"
PROC.mkdir(parents=True, exist_ok=True)
random.seed(42)
np.random.seed(42)

PER_CLASS = 10000          # 每类目标样本数
TEST_SIZE = 0.10
VALID_SIZE = 0.10

URL_RE = re.compile(r"https?://\S+|www\.\S+")
AT_RE = re.compile(r"@[\w\u4e00-\u9fa5\-]+")
SPACE_RE = re.compile(r"\s+")


def clean(t: str) -> str:
    t = str(t)
    t = URL_RE.sub(" ", t)
    t = AT_RE.sub(" ", t)
    t = SPACE_RE.sub(" ", t).strip()
    return t


def read_arrow(sp):
    with pa.memory_map(str(RAW / f"chn_senti_corp-{sp}.arrow"), "rb") as src:
        try:
            t = ipc.open_stream(src).read_all()
        except Exception:
            src.seek(0)
            t = ipc.open_file(src).read_all()
    return pd.DataFrame(t.to_pydict())


def main():
    parts = []   # (text, label, domain)
    # 1) ChnSentiCorp 酒店/商品评论（正负）
    csc = pd.concat([read_arrow(s) for s in ["train", "validation", "test"]], ignore_index=True)
    for _, r in csc.iterrows():
        parts.append((clean(r["text"]), int(r["label"]), "评论"))
    # 2) weibo_senti_100k 社交媒体（正负），CSV 可能有 BOM
    wb = pd.read_csv(RAW / "weibo_senti_100k.csv", encoding="utf-8-sig")
    wb.columns = ["label", "text"]
    for _, r in wb.iterrows():
        parts.append((clean(r["text"]), int(r["label"]), "社交媒体"))
    # 3) seamew/Weibo 8 类情感：映射为 正/负/中
    #    0 like,2 happiness→正; 1 disgust,3 sadness,4 anger→负; 7 none→中; (5 surprise,6 fear 语义模糊，弃用)
    w8 = []
    for sp in ["train", "validation", "test"]:
        with pa.memory_map(str(RAW / f"weibo-{sp}.arrow"), "rb") as src:
            try:
                t = ipc.open_stream(src).read_all()
            except Exception:
                src.seek(0)
                t = ipc.open_file(src).read_all()
        w8.append(pd.DataFrame(t.to_pydict()))
    w8 = pd.concat(w8, ignore_index=True)
    mapping = {0: 1, 2: 1, 1: 0, 3: 0, 4: 0, 7: 2}
    for _, r in w8.iterrows():
        if int(r["label"]) in mapping:
            parts.append((clean(r["text"]), mapping[int(r["label"])], "社交媒体"))

    df = pd.DataFrame(parts, columns=["text", "label", "domain"])
    n_raw = len(df)
    # 清洗与去重
    df = df[(df.text.str.len() >= 4) & (df.text.str.len() <= 300)].copy()
    n_len = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    n_dedup = len(df)

    # 平衡抽样：每类 PER_CLASS，且保证领域多样性
    # 正负类：评论领域保底 3500 条（体现"商品/酒店评价"），其余给社交媒体
    # 中性类：仅社交媒体有真实标注（none 类），全部来自社交媒体
    out = []
    rng = np.random.RandomState(42)
    for lab in [0, 1, 2]:
        sub = df[df.label == lab]
        review = sub[sub.domain == "评论"]
        social = sub[sub.domain == "社交媒体"]
        quota_review = min(len(review), int(PER_CLASS * 0.35)) if lab in (0, 1) else 0
        quota_social = PER_CLASS - quota_review
        if len(review) > quota_review:
            review = review.iloc[rng.choice(len(review), quota_review, replace=False)]
        if len(social) > quota_social:
            social = social.iloc[rng.choice(len(social), quota_social, replace=False)]
        picked = pd.concat([review, social], ignore_index=True)
        out.append(picked)
    data = pd.concat(out, ignore_index=True)
    data = data.iloc[rng.permutation(len(data))].reset_index(drop=True)

    # 分层划分 train/valid/test
    splits = {}
    train_parts, valid_parts, test_parts = [], [], []
    for lab in [0, 1, 2]:
        sub = data[data.label == lab]
        n = len(sub)
        n_te = int(n * TEST_SIZE); n_va = int(n * VALID_SIZE)
        test_parts.append(sub.iloc[:n_te])
        valid_parts.append(sub.iloc[n_te:n_te + n_va])
        train_parts.append(sub.iloc[n_te + n_va:])
    for name, ps in [("train", train_parts), ("valid", valid_parts), ("test", test_parts)]:
        x = pd.concat(ps, ignore_index=True)
        x = x.iloc[rng.permutation(len(x))].reset_index(drop=True)
        x["split"] = name
        splits[name] = x
    final = pd.concat(list(splits.values()), ignore_index=True)
    final = final[["text", "label", "domain", "split"]]
    final.to_csv(PROC / "dataset_general.csv", index=False, encoding="utf-8-sig")

    stats = {
        "raw_rows": n_raw, "after_len_filter": n_len, "after_dedup": n_dedup,
        "final_rows": len(final), "per_class_target": PER_CLASS,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "label_names": {0: "负面", 1: "正面", 2: "中性"},
        "class_counts": {str(k): int(v) for k, v in final.label.value_counts().sort_index().items()},
        "domain_counts": {str(k): int(v) for k, v in final.domain.value_counts().items()},
        "split_class_counts": {
            sp: {str(k): int(v) for k, v in x.label.value_counts().sort_index().items()}
            for sp, x in splits.items()
        },
        "sources": ["ChnSentiCorp(酒店/商品评论)", "weibo_senti_100k(社交媒体)", "seamew/Weibo 8类(社交媒体,含none中性)"],
    }
    (PROC / "general_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
