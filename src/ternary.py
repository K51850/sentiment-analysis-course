"""Independent three-class artifacts; 0=negative, 1=positive, 2=neutral."""
import json
import re
import unicodedata
from pathlib import Path
import numpy as np
import torch
from models import RNNClassifier, TextCNN

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/ternary'
ARTIFACTS = ROOT / 'results/checkpoints/ternary'
REPORTS = ROOT / 'results/ternary'
LABELS = ['负面', '正面', '中性']
MODELS = ['char_svm', 'textcnn', 'lstm', 'bilstm', 'gru']
MAX_LEN = 192
EMB_DIM = HIDDEN_DIM = 64

def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip()

def meaningful(text):
    return bool(re.search(r'[\u4e00-\u9fffA-Za-z]', text))

def build_model(kind, size):
    if kind == 'textcnn':
        return TextCNN(size, EMB_DIM, 3, num_filters=64, dropout=.35)
    return RNNClassifier(size, EMB_DIM, HIDDEN_DIM, 3, rnn_type='gru' if kind == 'gru' else 'lstm',
                         bidirectional=kind == 'bilstm', dropout=.35)

def encode(texts, vocab):
    lengths = [max(1, min(len(t), MAX_LEN)) for t in texts]
    ids = [[vocab.get(c, 1) for c in t[:MAX_LEN]] for t in texts]
    ids = [row + [0] * (MAX_LEN - len(row)) for row in ids]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)

def votes(predictions):
    counts = [predictions.count(i) for i in range(3)]
    winners = [i for i, n in enumerate(counts) if n == max(counts)]
    return (winners[0] if len(winners) == 1 else None), counts

class Engine:
    def __init__(self):
        import joblib
        torch.set_num_threads(4)
        manifest = json.loads((ARTIFACTS / 'manifest.json').read_text(encoding='utf-8'))
        if manifest['labels'] != LABELS:
            raise ValueError('三分类标签顺序不兼容，请重新训练')
        self.version = manifest['version']
        self.vocab = json.loads((ARTIFACTS / 'vocab.json').read_text(encoding='utf-8'))
        self.svm = joblib.load(ARTIFACTS / 'char_svm.joblib')
        self.models = {}
        for kind in MODELS[1:]:
            m = build_model(kind, len(self.vocab))
            m.load_state_dict(torch.load(ARTIFACTS / f'{kind}.pt', map_location='cpu', weights_only=True))
            self.models[kind] = m.eval()

    @torch.inference_mode()
    def probabilities(self, texts):
        texts = [normalize(t) for t in texts]
        chunks, owners, weights = [], [], []
        for i, t in enumerate(texts):
            for start in range(0, max(1, len(t)), MAX_LEN):
                part = t[start:start + MAX_LEN]
                chunks.append(part); owners.append(i); weights.append(max(1, len(part)))
        result = {}
        scores = self.svm.predict_proba(texts)
        result['char_svm'] = scores[:, [list(self.svm.classes_).index(i) for i in range(3)]]
        for kind, model in self.models.items():
            aggregate = np.zeros((len(texts), 3)); totals = np.zeros(len(texts))
            for start in range(0, len(chunks), 128):
                x, lengths = encode(chunks[start:start + 128], self.vocab)
                probs = torch.softmax(model(x, lengths), 1).numpy()
                for j, p in enumerate(probs, start):
                    aggregate[owners[j]] += p * weights[j]; totals[owners[j]] += weights[j]
            result[kind] = aggregate / totals[:, None]
        return result
