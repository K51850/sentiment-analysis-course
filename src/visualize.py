"""实验结果可视化：模型对比、混淆矩阵、训练曲线、数据分布。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA_PROC, FIGURES, RESULTS

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 中文环境习惯：正面用暖色(红)、负面用冷色(绿)
C_POS, C_NEG, C_MAIN = "#d9534f", "#3c9d5d", "#4c72b0"


def load_metrics():
    data = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    order = ["TF-IDF+NB", "TF-IDF+LR", "TF-IDF+SVM", "TF-IDF+SVM(RBF)",
             "TF-IDF(char)+SVM", "TextCNN", "LSTM", "BiLSTM", "GRU", "BERT"]
    data.sort(key=lambda d: order.index(d["model"]) if d["model"] in order else 99)
    return data


def plot_comparison(data):
    models = [d["model"] for d in data]
    metrics = ["accuracy", "precision", "recall", "f1", "f1_macro"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "Macro-F1"]
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3"]

    x = np.arange(len(models))
    w = 0.15
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, (m, lab, c) in enumerate(zip(metrics, labels, colors)):
        vals = [d["metrics"].get(m, 0) for d in data]
        bars = ax.bar(x + (i - 2) * w, vals, w, label=lab, color=c, alpha=0.9)
        if m == "f1":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right", fontsize=9)
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("指标值")
    ax.set_title("各模型在测试集上的分类性能对比", fontsize=13)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(ncol=5, fontsize=9, loc="lower left")
    ax.axhline(0.8999, color=C_NEG, ls=":", lw=1)
    ax.text(len(models) - 0.5, 0.902, "TF-IDF+SVM 基线", fontsize=8,
            color=C_NEG, ha="right", va="bottom")
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=200)
    plt.close(fig)


def plot_confusions(data):
    n = len(data)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, d in zip(axes, data):
        cm = np.array(d["confusion"])
        im = ax.imshow(cm, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "#333",
                        fontsize=13, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["负面", "正面"]); ax.set_yticklabels(["负面", "正面"])
        ax.set_xlabel("预测", fontsize=9); ax.set_ylabel("真实", fontsize=9)
        ax.set_title(f"{d['model']}\nAcc={d['metrics']['accuracy']:.4f}", fontsize=10)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("测试集混淆矩阵", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrices.png", dpi=200)
    plt.close(fig)


def plot_curves(data):
    names = [d["model"] for d in data
             if (RESULTS / f"history_{d['model']}.json").exists()]
    if not names:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for name in names:
        h = json.loads((RESULTS / f"history_{name}.json").read_text(encoding="utf-8"))
        if "valid_loss" in h:
            axes[0].plot(h["epoch"], h["train_loss"], "--o", ms=3, label=f"{name} 训练")
            axes[0].plot(h["epoch"], h["valid_loss"], "-o", ms=3, label=f"{name} 验证")
        else:
            axes[0].plot(h["epoch"], h["train_loss"], "--o", ms=3, label=f"{name} 训练")
        axes[1].plot(h["epoch"], h["valid_acc"], "-o", ms=3, label=f"{name} Acc")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("交叉熵损失")
    axes[0].set_title("训练/验证损失曲线"); axes[0].grid(ls="--", alpha=0.3)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("验证集 Accuracy")
    axes[1].set_title("验证集准确率曲线"); axes[1].grid(ls="--", alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "training_curves.png", dpi=200)
    plt.close(fig)


def plot_data():
    stats = json.loads((DATA_PROC / "data_stats.json").read_text(encoding="utf-8"))
    df = pd.read_csv(DATA_PROC / "dataset.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    # 长度分布
    lens = df.text.str.len().clip(upper=400)
    axes[0].hist(lens, bins=50, color=C_MAIN, alpha=0.8)
    axes[0].axvline(stats["char_len"]["mean"], color=C_POS, ls="--",
                    label=f"均值 {stats['char_len']['mean']:.0f}")
    axes[0].set_title("文本字符长度分布"); axes[0].set_xlabel("字符数")
    axes[0].legend(fontsize=8)

    # 词数分布
    tl = df.tokens.str.split().str.len().clip(upper=150)
    axes[1].hist(tl, bins=50, color="#8172b3", alpha=0.8)
    axes[1].set_title("分词后词数分布"); axes[1].set_xlabel("词数")

    # 标签分布
    sub = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    sub.index = ["train", "valid", "test"]
    bottom = np.zeros(len(sub))
    for lab, color, nm in [(0, C_NEG, "负面"), (1, C_POS, "正面")]:
        axes[2].bar(sub.index, sub[lab], bottom=bottom, color=color, label=nm, alpha=0.9)
        bottom += sub[lab].values
    axes[2].set_title("各数据集划分的标签分布"); axes[2].legend(fontsize=8)
    for i, v in enumerate(bottom):
        axes[2].text(i, v + 60, f"{int(v)}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "data_overview.png", dpi=200)
    plt.close(fig)


def plot_radar(data):
    """模型能力雷达图：效果 / 训练成本 / 参数量综合对比。"""
    metrics = ["accuracy", "f1", "f1_macro", "auc"]
    names = [d["model"] for d in data]
    fig, ax = plt.subplots(figsize=(7.2, 6))
    x = np.arange(len(names))
    w = 0.2
    for i, m in enumerate(metrics):
        vals = [d["metrics"].get(m) or 0 for d in data]
        ax.bar(x + (i - 1.5) * w, vals, w, label=m)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0.7, 1.0); ax.grid(axis="y", ls="--", alpha=0.3)
    ax.set_title("AUC 与主要指标对比"); ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(FIGURES / "metric_detail.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    data = load_metrics()
    plot_data()
    plot_comparison(data)
    plot_confusions(data)
    plot_curves(data)
    plot_radar(data)
    print("图表已输出到", FIGURES)
    for f in sorted(FIGURES.glob("*.png")):
        print(" -", f.name)
