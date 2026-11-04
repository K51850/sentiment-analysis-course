"""数据加载与整理：arrow -> 清洗 -> 去重 -> 数据集统计 -> 落盘。"""
import json

import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

from config import DATA_PROC, DATA_RAW, LABEL_NAMES
from preprocess import clean_text, tokenize
from utils import timer

SPLITS = ["train", "validation", "test"]


def read_arrow(split: str) -> pd.DataFrame:
    path = DATA_RAW / f"chn_senti_corp-{split}.arrow"
    with pa.memory_map(str(path), "rb") as src:
        try:
            table = ipc.open_stream(src).read_all()
        except Exception:
            src.seek(0)
            table = ipc.open_file(src).read_all()
    df = pd.DataFrame(table.to_pylist())
    df.columns = ["label", "text"]
    df["split"] = "valid" if split == "validation" else split
    return df


@timer
def main():
    frames = [read_arrow(s) for s in SPLITS]
    df = pd.concat(frames, ignore_index=True)
    n_raw = len(df)

    # 1) 去空、去极短样本
    df["text"] = df["text"].astype(str).map(clean_text)
    df = df[df["text"].str.len() >= 4]

    # 2) 标签校验：只保留 0/1
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])]

    # 3) 去重（同一文本多次出现会污染评估）
    n_after_clean = len(df)
    dup_mask = df.duplicated(subset=["text"], keep="first")
    conflict = int(df[df.duplicated(subset=["text"], keep=False)]
                   .groupby("text")["label"].nunique().gt(1).sum())
    df = df[~dup_mask].reset_index(drop=True)

    # 4) 分词
    df["tokens"] = df["text"].map(lambda t: " ".join(tokenize(t)))
    df = df[df["tokens"].str.len() > 0].reset_index(drop=True)

    df[["text", "tokens", "label", "split"]].to_csv(
        DATA_PROC / "dataset.csv", index=False, encoding="utf-8-sig")

    # 5) 统计信息，供实验报告使用
    stats = {
        "raw_samples": int(n_raw),
        "after_clean_samples": int(len(df)),
        "removed_samples": int(n_raw - len(df)),
        "removed_detail": {
            "short_text": int(n_raw - n_after_clean),
            "duplicates": int(dup_mask.sum()),
            "duplicate_conflict_groups": conflict,
        },
        "split_sizes": {k: int(v) for k, v in df["split"].value_counts().items()},
        "label_dist": {
            k: {LABEL_NAMES[int(lab)]: int(c) for lab, c in v["label"].value_counts().items()}
            for k, v in df.groupby("split")
        },
        "char_len": {
            "mean": round(float(df["text"].str.len().mean()), 2),
            "median": float(df["text"].str.len().median()),
            "p90": float(df["text"].str.len().quantile(0.9)),
            "max": int(df["text"].str.len().max()),
            "min": int(df["text"].str.len().min()),
        },
        "token_len": {
            "mean": round(float(df["tokens"].str.split().str.len().mean()), 2),
            "p90": float(df["tokens"].str.split().str.len().quantile(0.9)),
            "max": int(df["tokens"].str.split().str.len().max()),
        },
        "vocab_size_raw": int(len(set(" ".join(df["tokens"]).split()))),
    }
    (DATA_PROC / "data_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("\n样例：")
    for _, r in df.head(3).iterrows():
        print(f"  [{LABEL_NAMES[r['label']]}] {r['text'][:40]} -> {r['tokens'][:30]}")


if __name__ == "__main__":
    main()
