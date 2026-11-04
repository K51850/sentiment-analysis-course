"""循环神经网络分类器：LSTM / BiLSTM / GRU 共用一个实现。

使用 pack_padded_sequence 处理变长序列，取最后时刻隐状态作为句表示，
避免 PAD 位置对结果造成干扰。
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class RNNClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int,
                 num_classes: int = 2, rnn_type: str = "lstm",
                 bidirectional: bool = False, num_layers: int = 1,
                 dropout: float = 0.5, padding_idx: int = 0):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=padding_idx)
        self.dropout_in = nn.Dropout(dropout)

        rnn_cls = nn.LSTM if self.rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * (2 if bidirectional else 1), num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        with torch.no_grad():
            self.embedding.weight[self.embedding.padding_idx].fill_(0)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x, lengths=None):
        emb = self.dropout_in(self.embedding(x))     # [B, L, E]
        if lengths is None:
            lengths = (x != self.embedding.padding_idx).sum(dim=1).clamp(min=1)
        lengths = lengths.cpu().clamp(min=1, max=x.size(1))

        packed = pack_padded_sequence(emb, lengths, batch_first=True,
                                      enforce_sorted=False)
        out_packed, hidden = self.rnn(packed)
        out, _ = pad_packed_sequence(out_packed, batch_first=True,
                                     total_length=x.size(1))

        if self.rnn_type == "lstm":
            h_n = hidden[0]                          # [layers*dirs, B, H]
        else:
            h_n = hidden                             # GRU 只有 h
        if self.bidirectional:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            h = h_n[-1]
        return self.fc(self.dropout(h))


def build_rnn(vocab_size: int, emb_dim: int, hidden_dim: int, num_classes: int,
              kind: str, dropout: float = 0.5) -> RNNClassifier:
    """kind: lstm / bilstm / gru"""
    kind = kind.lower()
    if kind == "lstm":
        return RNNClassifier(vocab_size, emb_dim, hidden_dim, num_classes,
                             rnn_type="lstm", bidirectional=False, dropout=dropout)
    if kind == "bilstm":
        return RNNClassifier(vocab_size, emb_dim, hidden_dim, num_classes,
                             rnn_type="lstm", bidirectional=True, dropout=dropout)
    if kind == "gru":
        return RNNClassifier(vocab_size, emb_dim, hidden_dim, num_classes,
                             rnn_type="gru", bidirectional=False, dropout=dropout)
    raise ValueError(f"未知模型类型: {kind}")
