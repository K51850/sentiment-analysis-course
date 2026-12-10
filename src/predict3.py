# -*- coding: utf-8 -*-
"""三分类推理：加载 results/three/checkpoints/*.pt 与 vocab3.json。

用法:
    python src/predict3.py --model=bilstm "这家店服务很好"
"""
import json

import torch

from config import DATA_PROC, EMB_DIM, HIDDEN_DIM, MAX_LEN, RESULTS
from models import RNNClassifier, TextCNN
from preprocess import encode, tokenize

CKPT3 = RESULTS / "three" / "checkpoints"
LABELS3 = ["负面", "正面", "中性"]


def load_model3(kind: str):
    vocab = json.loads((DATA_PROC / "vocab3.json").read_text(encoding="utf-8"))
    if kind == "textcnn":
        model = TextCNN(len(vocab), EMB_DIM, 3, num_filters=128, kernel_sizes=(2, 3, 4))
    else:
        model = RNNClassifier(len(vocab), EMB_DIM, HIDDEN_DIM, 3,
                              rnn_type="gru" if kind == "gru" else "lstm",
                              bidirectional=(kind == "bilstm"))
    model.load_state_dict(torch.load(CKPT3 / f"{kind}.pt", map_location="cpu"))
    model.eval()
    return model, vocab


@torch.no_grad()
def predict3(text, model, vocab):
    """返回 (三类概率[负,正,中], 分词结果)。"""
    toks = tokenize(text)
    ids = torch.tensor([encode(toks, vocab, MAX_LEN)], dtype=torch.long)
    lens = torch.tensor([max(1, min(len(toks), MAX_LEN))], dtype=torch.long)
    prob = torch.softmax(model(ids, lens), dim=1)[0]
    return [round(float(x), 4) for x in prob], toks


if __name__ == "__main__":
    import sys
    kind = "bilstm"
    for a in sys.argv[1:]:
        if a.startswith("--model="):
            kind = a.split("=")[1]
    m, v = load_model3(kind)
    texts = [a for a in sys.argv[1:] if not a.startswith("--")] or ["这家店服务很好，下次还来"]
    for s in texts:
        p, toks = predict3(s, m, v)
        i = p.index(max(p))
        print(f"{s}\n  -> {LABELS3[i]}  "
              f"负{p[0]:.3f} 正{p[1]:.3f} 中{p[2]:.3f}  | {'/'.join(toks[:12])}\n")
