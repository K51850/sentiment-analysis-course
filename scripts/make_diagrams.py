"""生成算法总体流程图与模型结构示意图（供算法设计文档使用）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG = "../results/figures"


def box(ax, x, y, w, h, text, fc="#dbe9f6", ec="#4c72b0", fs=10, lw=1.2):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                       fc=fc, ec=ec, lw=lw)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x1, y1, x2, y2, color="#555555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=12, color=color, lw=1.2,
                                 shrinkA=2, shrinkB=2))


def flow_chart():
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    box(ax, 0.3, 8.6, 2.2, 0.9, "ChnSentiCorp\n原始数据", fc="#f6e3d5", ec="#dd8452")
    box(ax, 3.0, 8.6, 2.4, 0.9, "清洗去噪\nHTML/URL/表情/全角半角")
    box(ax, 5.9, 8.6, 2.2, 0.9, "去重\n(防数据泄漏)")
    box(ax, 8.2, 8.6, 1.6, 0.9, "划分\ntrain/valid/test")
    arrow(ax, 2.5, 9.05, 3.0, 9.05); arrow(ax, 5.4, 9.05, 5.9, 9.05)
    arrow(ax, 8.1, 9.05, 8.2, 9.05)

    box(ax, 3.0, 7.0, 4.4, 0.8, "jieba 分词 + 停用词过滤(保护否定词)", fc="#e5f3e0", ec="#55a868")
    arrow(ax, 5.2, 8.6, 5.2, 7.8)

    # 三条技术路线
    box(ax, 0.2, 4.6, 2.8, 1.5, "路线A：传统机器学习\nTF-IDF(词1-2gram/\n字符1-3gram)", fc="#e8e8f5", ec="#8172b3")
    box(ax, 3.6, 4.6, 2.8, 1.5, "路线B：深度学习\n词表编码+PAD\nTextCNN/LSTM/BiLSTM/GRU", fc="#e8e8f5", ec="#8172b3")
    box(ax, 7.0, 4.6, 2.8, 1.5, "路线C：预训练模型\nBERT 分词\nbert-base-chinese 微调", fc="#e8e8f5", ec="#8172b3")
    for cx in (1.6, 5.0, 8.4):
        arrow(ax, 5.2, 7.0, cx, 6.1)

    box(ax, 0.5, 2.6, 2.2, 0.9, "SVM / LR / NB")
    box(ax, 3.9, 2.6, 2.2, 0.9, "Softmax 分类头")
    box(ax, 7.3, 2.6, 2.2, 0.9, "[CLS] + 线性分类头")
    for cx in (1.6, 5.0, 8.4):
        arrow(ax, cx, 4.6, cx, 3.5)

    box(ax, 3.2, 0.6, 3.6, 1.0, "统一评估\nAccuracy / Precision / Recall / F1 / AUC", fc="#fbe3e3", ec="#c44e52")
    for cx in (1.6, 5.0, 8.4):
        arrow(ax, cx, 2.6, cx if cx == 5.0 else (3.2 if cx < 5 else 6.8), 1.35 if cx == 5.0 else 1.1)
    fig.suptitle("情感分析算法总体流程", fontsize=14)
    fig.tight_layout()
    fig.savefig(f"{FIG}/algo_flow.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def model_structures():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax in axes:
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    # TextCNN
    ax = axes[0]
    box(ax, 3.2, 8.6, 3.6, 0.9, "输入词序列 [B,L]", fc="#f6e3d5", ec="#dd8452")
    box(ax, 3.2, 7.2, 3.6, 0.9, "Embedding 128d")
    box(ax, 1.0, 5.4, 2.4, 1.0, "Conv1d k=2\n128 filters")
    box(ax, 3.8, 5.4, 2.4, 1.0, "Conv1d k=3\n128 filters")
    box(ax, 6.6, 5.4, 2.4, 1.0, "Conv1d k=4\n128 filters")
    box(ax, 3.2, 3.6, 3.6, 0.9, "MaxPool(时间维) + 拼接 384d")
    box(ax, 3.2, 2.2, 3.6, 0.9, "Dropout 0.5")
    box(ax, 3.6, 0.8, 2.8, 0.9, "全连接 → 2 类", fc="#fbe3e3", ec="#c44e52")
    arrow(ax, 5, 8.6, 5, 8.1); arrow(ax, 5, 7.2, 5, 6.4)
    for cx in (2.2, 5, 7.8):
        arrow(ax, 5, 6.4, cx, 6.4)
        arrow(ax, cx, 5.4, 5, 4.5)
    arrow(ax, 5, 3.6, 5, 3.1); arrow(ax, 5, 2.2, 5, 1.7)
    ax.set_title("TextCNN（多尺度卷积）", fontsize=12)

    # BiLSTM
    ax = axes[1]
    box(ax, 3.2, 8.6, 3.6, 0.9, "输入词序列 [B,L]", fc="#f6e3d5", ec="#dd8452")
    box(ax, 3.2, 7.2, 3.6, 0.9, "Embedding 128d")
    box(ax, 2.6, 5.4, 4.8, 1.0, "BiLSTM(128) 前向+后向\npack_padded 变长处理")
    box(ax, 3.2, 3.8, 3.6, 0.9, "拼接末时刻隐状态 256d")
    box(ax, 3.2, 2.4, 3.6, 0.9, "Dropout 0.5")
    box(ax, 3.6, 1.0, 2.8, 0.9, "全连接 → 2 类", fc="#fbe3e3", ec="#c44e52")
    for y1, y2 in [(8.6, 8.1), (7.2, 6.4), (5.4, 4.7), (3.8, 3.3), (2.4, 1.9)]:
        arrow(ax, 5, y1, 5, y2)
    ax.set_title("BiLSTM（双向时序建模）", fontsize=12)

    # BERT
    ax = axes[2]
    box(ax, 2.8, 8.6, 4.4, 0.9, "输入 [CLS]+文本 [SEP]\nWordPiece 128", fc="#f6e3d5", ec="#dd8452")
    box(ax, 2.8, 7.0, 4.4, 1.0, "bert-base-chinese\n12层 Transformer 768d (110M)")
    box(ax, 3.2, 5.2, 3.6, 0.9, "取 [CLS] 隐向量 768d")
    box(ax, 3.2, 3.6, 3.6, 0.9, "线性分类头 → 2 类", fc="#fbe3e3", ec="#c44e52")
    box(ax, 2.4, 1.8, 5.2, 0.9, "微调: AdamW lr=2e-5\n线性warmup+衰减", fc="#e8e8f5", ec="#8172b3")
    for y1, y2 in [(8.6, 8.0), (7.0, 6.1), (5.2, 4.5), (3.6, 2.7)]:
        arrow(ax, 5, y1, 5, y2)
    ax.set_title("BERT（预训练+微调）", fontsize=12)

    fig.suptitle("三类深度学习模型结构", fontsize=14)
    fig.tight_layout()
    fig.savefig(f"{FIG}/model_structures.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    flow_chart()
    model_structures()
    print("流程图与结构图已生成")
