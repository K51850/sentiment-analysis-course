# -*- coding: utf-8 -*-
"""三分类实验图表：模型对比、混淆矩阵、三类指标、训练曲线。

输入: results/three/metrics_all3.json、history3_*.json
输出: results/three/figures/*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
THREE = ROOT / "results" / "three"
FIGS = THREE / "figures"
LABELS = ["负面", "正面", "中性"]
COLORS = ["#e74c3c", "#2ecc71", "#95a5a6"]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def short(name: str) -> str:
    return (name.replace("TF-IDF(词)+", "词+").replace("TF-IDF(字符)+", "字+")
            .replace("朴素贝叶斯", "NB").replace("MLP神经网", "MLP"))


def fig_compare(models):
    names = [short(m["model"]) for m in models]
    acc = [m["metrics"]["accuracy"] for m in models]
    f1 = [m["metrics"]["f1_macro"] for m in models]
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    b1 = ax.bar(x - w / 2, acc, w, label="Accuracy", color="#3498db")
    b2 = ax.bar(x + w / 2, f1, w, label="Macro-F1", color="#e67e22")
    lo = max(0.5, min(min(acc), min(f1)) - 0.06)
    ax.set_ylim(lo, 1.0)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004,
                    f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("分数")
    ax.set_title("十个模型在三分类测试集上的表现（Acc / Macro-F1）", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.25, linestyle="--")
    best = int(np.argmax(f1))
    ax.annotate("最优", xy=(best + w / 2, f1[best]), xytext=(best + w / 2, f1[best] + 0.045),
                ha="center", fontsize=8, color="#c0392b",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1))
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_model_compare.png")
    plt.close(fig)


def fig_confusion(models):
    pick = [m for m in models if m["model"] in ("TF-IDF(字符)+SVM", "TF-IDF(词)+SVM",
                                                "TextCNN", "BiLSTM")]
    if not pick:
        pick = models[:4]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.4), dpi=150)
    for ax, m in zip(axes.ravel(), pick):
        cm = np.array(m["confusion"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(LABELS, fontsize=9); ax.set_yticklabels(LABELS, fontsize=9)
        ax.set_xlabel("预测", fontsize=9); ax.set_ylabel("真实", fontsize=9)
        acc = m["metrics"]["accuracy"]
        ax.set_title(f"{short(m['model'])}  Acc={acc:.4f}", fontsize=11)
        vmax = cm.max()
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j] > vmax * 0.55 else "#2c3e50",
                        fontweight="bold" if i == j else "normal")
        fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
    fig.suptitle("三分类混淆矩阵（行=真实，列=预测）", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_confusion.png")
    plt.close(fig)


def fig_per_class(models):
    best = max(models, key=lambda m: m["metrics"]["f1_macro"])
    pc = best["metrics"].get("per_class", {})
    if not pc:
        return
    metrics = ["precision", "recall", "f1"]
    mnames = ["Precision", "Recall", "F1"]
    x = np.arange(3)
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=150)
    for k, (mt, mn) in enumerate(zip(metrics, mnames)):
        vals = [pc[l][mt] for l in LABELS]
        bars = ax.bar(x + (k - 1) * w, vals, w, label=mn)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006,
                    f"{b.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(LABELS, fontsize=10)
    ax.set_ylim(0, 1.05); ax.set_ylabel("分数")
    ax.set_title(f"最优模型 {short(best['model'])} 的三类指标", fontsize=13)
    ax.legend(fontsize=9, ncol=3)
    ax.grid(axis="y", alpha=.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_per_class.png")
    plt.close(fig)


def fig_curves():
    deep = ["TextCNN", "LSTM", "BiLSTM", "GRU"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=150)
    found = False
    for name in deep:
        p = THREE / f"history3_{name}.json"
        if not p.exists():
            continue
        h = json.loads(p.read_text(encoding="utf-8"))
        found = True
        ep = h["epoch"]
        axes[0].plot(ep, h["train_loss"], marker="o", ms=3, label=f"{name} 训练")
        axes[0].plot(ep, h["valid_loss"], marker="s", ms=3, ls="--", label=f"{name} 验证")
        axes[1].plot(ep, h["valid_f1_macro"], marker="o", ms=3, label=name)
    if not found:
        plt.close(fig)
        return
    axes[0].set_title("损失曲线", fontsize=12); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("交叉熵")
    axes[1].set_title("验证集 Macro-F1", fontsize=12); axes[1].set_xlabel("epoch"); axes[1].set_ylabel("Macro-F1")
    for ax in axes:
        ax.grid(alpha=.25, linestyle="--"); ax.legend(fontsize=7.5, ncol=2)
    fig.suptitle("深度模型训练过程（早停后取验证集最优轮）", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_curves.png")
    plt.close(fig)


def fig_dataset(models):
    """三类样本量 + 来源域构成。"""
    ds = json.loads((ROOT / "data" / "processed" / "general_stats.json").read_text(encoding="utf-8"))
    if "split_class_counts" in ds:
        scc = ds["split_class_counts"]
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
        splits = ["train", "valid", "test"]
        x = np.arange(len(splits)); w = 0.26
        for k, lab in enumerate(["0", "1", "2"]):
            vals = [scc[s].get(lab, 0) for s in splits]
            bars = ax.bar(x + (k - 1) * w, vals, w, label=LABELS[k], color=COLORS[k])
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 40,
                        f"{int(b.get_height()):,}", ha="center", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(["训练集", "验证集", "测试集"], fontsize=10)
        ax.set_ylabel("样本数"); ax.set_title("三类样本在三个划分上的分布", fontsize=13)
        ax.legend(fontsize=9); ax.grid(axis="y", alpha=.25, linestyle="--")
        fig.tight_layout()
        fig.savefig(FIGS / "fig5_dataset.png")
        plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    data = json.loads((THREE / "metrics_all3.json").read_text(encoding="utf-8"))
    models = data["models"]
    fig_compare(models)
    fig_confusion(models)
    fig_per_class(models)
    fig_curves()
    fig_dataset(models)
    print("图表已生成:")
    for p in sorted(FIGS.glob("*.png")):
        print(f"  {p.name}  {p.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()
