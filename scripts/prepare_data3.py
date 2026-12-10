# -*- coding: utf-8 -*-
"""三分类数据准备：dataset_general.csv -> 清洗 + 分词 + 词表。

输出:
    data/processed/dataset3.csv     text / tokens / label / domain / split
    data/processed/vocab3.json      仅用训练集构建，避免词表泄漏

标签: 0=负面 1=正面 2=中性
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from config import DATA_PROC
from preprocess import build_vocab, clean_text, tokenize

SRC = DATA_PROC / "dataset_general.csv"
OUT = DATA_PROC / "dataset3.csv"
VOCAB = DATA_PROC / "vocab3.json"
LABELS = ["负面", "正面", "中性"]


def main():
    df = pd.read_csv(SRC)
    n_raw = len(df)
    print(f"读入 {n_raw} 条，列 {list(df.columns)}")

    df["text"] = df["text"].astype(str).map(clean_text)
    df = df[df["text"].str.len() >= 4].copy()

    df["tokens"] = df["text"].map(lambda t: " ".join(tokenize(t)))
    df = df[df["tokens"].str.len() > 0].reset_index(drop=True)
    print(f"清洗后 {len(df)} 条（剔除 {n_raw - len(df)}）")

    tr = df[df.split == "train"]
    vocab = build_vocab(tr.tokens.str.split().tolist())
    VOCAB.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print(f"词表（仅训练集）: {len(vocab)}")

    df[["text", "tokens", "label", "domain", "split"]].to_csv(
        OUT, index=False, encoding="utf-8-sig")

    print("\n各 split × 标签:")
    tab = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    tab.columns = [LABELS[int(c)] for c in tab.columns]
    print(tab.to_string())
    print("\n各域 × 标签:")
    tab2 = df.groupby(["domain", "label"]).size().unstack(fill_value=0)
    tab2.columns = [LABELS[int(c)] for c in tab2.columns]
    print(tab2.to_string())

    lens = df.tokens.str.split().str.len()
    print(f"\n分词后长度: 均值 {lens.mean():.1f} 中位 {lens.median():.0f} P90 {lens.quantile(.9):.0f}")
    print(f"输出: {OUT} / {VOCAB}")


if __name__ == "__main__":
    main()
