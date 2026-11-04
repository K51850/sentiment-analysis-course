"""TextCNN：多尺度一维卷积 + 时间维最大池化。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    """Kim (2014) Convolutional Neural Networks for Sentence Classification.

    结构：Embedding -> 多尺寸 Conv1d -> ReLU -> 全局最大池化 -> 拼接 -> Dropout -> FC
    """

    def __init__(self, vocab_size: int, emb_dim: int, num_classes: int = 2,
                 num_filters: int = 128, kernel_sizes=(2, 3, 4),
                 dropout: float = 0.5, padding_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=emb_dim, out_channels=num_filters, kernel_size=k)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        with torch.no_grad():
            self.embedding.weight[self.embedding.padding_idx].fill_(0)
        for c in self.convs:
            nn.init.kaiming_normal_(c.weight, nonlinearity="relu")
            nn.init.zeros_(c.bias)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x, lengths=None):
        emb = self.embedding(x)                 # [B, L, E]
        emb = emb.transpose(1, 2)               # [B, E, L]
        feats = []
        for conv in self.convs:
            h = F.relu(conv(emb))               # [B, F, L-k+1]
            feats.append(F.max_pool1d(h, h.size(2)).squeeze(2))
        h = torch.cat(feats, dim=1)
        h = self.dropout(h)
        return self.fc(h)
