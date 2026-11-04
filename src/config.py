"""全局配置：路径、随机种子、模型与训练超参数。"""
from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
CKPT = ROOT / "results" / "checkpoints"
for _p in (DATA_PROC, RESULTS, FIGURES, CKPT):
    _p.mkdir(parents=True, exist_ok=True)

# ---------- 全局 ----------
SEED = 42
NUM_CLASSES = 2
LABEL_NAMES = ["负面", "正面"]

# ---------- 文本预处理 ----------
MAX_LEN = 128            # 最大词数
MIN_FREQ = 2             # 词表最小词频
MAX_VOCAB = 30000        # 词表上限

# ---------- TF-IDF + 传统机器学习 ----------
TFIDF_KW = dict(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.9,
    max_features=50000,
    sublinear_tf=True,
)

# ---------- 深度学习通用 ----------
EMB_DIM = 128
HIDDEN_DIM = 128
DROPOUT = 0.5
BATCH_SIZE = 32
EPOCHS = 6
LR = 1e-3
PATIENCE = 2             # 早停耐心

# ---------- 各模型结构超参 ----------
CNN_KW = dict(num_filters=128, kernel_sizes=(2, 3, 4))
RNN_KW = dict(num_layers=1, bidirectional=False)
BILSTM_KW = dict(num_layers=1, bidirectional=True)
GRU_KW = dict(num_layers=1, bidirectional=False)

# ---------- BERT ----------
BERT_MODEL = "bert-base-chinese"
BERT_MAX_LEN = 128
BERT_BATCH = 16
BERT_LR = 2e-5
BERT_EPOCHS = 2
BERT_TRAIN_SUBSET = 4800  # CPU 轻量训练：从训练集抽样
