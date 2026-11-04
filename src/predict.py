"""情感分析推理演示（答辩现场演示用）。

用法:
    python predict.py "这家酒店位置很好，服务也热情"
    python predict.py            # 交互式输入
"""
import json
import sys

import torch

from config import CKPT, DATA_PROC, LABEL_NAMES, EMB_DIM, HIDDEN_DIM
from models import RNNClassifier, TextCNN
from preprocess import build_vocab, encode, tokenize


def load_model(kind="bilstm"):
    vocab = json.loads((DATA_PROC / "vocab.json").read_text(encoding="utf-8"))
    if kind == "textcnn":
        model = TextCNN(len(vocab), EMB_DIM, 2, num_filters=128, kernel_sizes=(2, 3, 4))
    else:
        model = RNNClassifier(len(vocab), EMB_DIM, HIDDEN_DIM, 2,
                              rnn_type="lstm" if kind != "gru" else "gru",
                              bidirectional=(kind == "bilstm"))
    model.load_state_dict(torch.load(CKPT / f"{kind}.pt", map_location="cpu"))
    model.eval()
    return model, vocab


@torch.no_grad()
def predict(text, model, vocab):
    toks = tokenize(text)
    ids = torch.tensor([encode(toks, vocab)], dtype=torch.long)
    lens = torch.tensor([max(1, min(len(toks), 128))], dtype=torch.long)
    prob = torch.softmax(model(ids, lens), dim=1)[0]
    idx = int(prob.argmax())
    return idx, float(prob[idx]), toks


if __name__ == "__main__":
    kind = "bilstm"
    for a in sys.argv[1:]:
        if a.startswith("--model="):
            kind = a.split("=")[1]
    model, vocab = load_model(kind)
    texts = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not texts:
        print("交互模式，输入 q 退出")
        while True:
            s = input("请输入文本> ").strip()
            if s in ("q", "quit", "exit"):
                break
            if s:
                i, p, toks = predict(s, model, vocab)
                print(f"  分词: {'/'.join(toks[:20])}")
                print(f"  预测: {LABEL_NAMES[i]}（置信度 {p:.4f}）\n")
    else:
        for s in texts:
            i, p, toks = predict(s, model, vocab)
            print(f"{s}\n  -> {LABEL_NAMES[i]}  置信度={p:.4f}\n")
