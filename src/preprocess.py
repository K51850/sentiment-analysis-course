"""文本预处理：清洗去噪、分词、停用词过滤、词表构建与编码。

处理链条（对应实验报告"数据预处理"一节）：
    原始文本 -> 去噪(HTML/URL/@提及/表情/全角半角/重复符号) -> 繁简统一
             -> jieba 分词 -> 停用词过滤(保护否定词与情感词) -> 词表映射/截断补零
"""
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, List

import jieba

from config import DATA_RAW, MAX_LEN, MAX_VOCAB, MIN_FREQ

# 情感极性强、但在通用停用词表里被误删的词，必须保护
PROTECTED_WORDS = {
    "不", "没", "没有", "无", "未", "非", "别", "莫", "勿", "不是", "不太",
    "很", "太", "非常", "好", "差", "坏", "但", "不过", "而且", "还是",
}

PAD, UNK = "<PAD>", "<UNK>"

_RE_HTML = re.compile(r"<[^>]+>")
_RE_URL = re.compile(r"(https?://\S+|www\.\S+)")
_RE_AT = re.compile(r"@[\w\u4e00-\u9fa5\-]+")
_RE_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\uFE0F]"
)
_RE_KEEP = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff\s]+")
_RE_SPACE = re.compile(r"\s+")
_RE_REPEAT = re.compile(r"(.)\1{3,}")   # 4 个以上重复字符压缩为 1 个，如"好好好好好"


def load_stopwords() -> set:
    path = Path(DATA_RAW) / "stopwords.txt"
    words = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            w = line.strip()
            if w:
                words.add(w)
    words -= PROTECTED_WORDS
    return words


STOPWORDS = load_stopwords()


def clean_text(text: str) -> str:
    """去噪：统一编码、去除结构化噪声。"""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)      # 全角 -> 半角
    text = _RE_HTML.sub(" ", text)                  # HTML 标签
    text = _RE_URL.sub(" ", text)                   # 链接
    text = _RE_AT.sub(" ", text)                    # @提及
    text = _RE_EMOJI.sub(" ", text)                 # 表情符号
    text = _RE_REPEAT.sub(r"\1", text)              # 重复字符压缩
    text = _RE_KEEP.sub(" ", text)                  # 仅保留中英文数字
    text = _RE_SPACE.sub(" ", text)
    return text.strip()


def tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    """jieba 精确模式分词 + 停用词过滤 + 单字数字过滤。"""
    words = jieba.lcut(clean_text(text), cut_all=False)
    out = []
    for w in words:
        w = w.strip()
        if not w:
            continue
        if drop_stopwords and w in STOPWORDS:
            continue
        if len(w) == 1 and not ("\u4e00" <= w <= "\u9fff"):
            continue                                 # 丢弃单字符标点/字母
        out.append(w)
    return out


def build_vocab(token_lists: Iterable[List[str]], min_freq: int = MIN_FREQ,
                max_vocab: int = MAX_VOCAB) -> dict:
    counter = Counter()
    for toks in token_lists:
        counter.update(toks)
    items = [(w, c) for w, c in counter.most_common() if c >= min_freq][: max_vocab - 2]
    vocab = {PAD: 0, UNK: 1}
    for w, _ in items:
        vocab[w] = len(vocab)
    return vocab


def encode(tokens: List[str], vocab: dict, max_len: int = MAX_LEN) -> List[int]:
    """词 -> id，超长截断，不足补 PAD。"""
    ids = [vocab.get(t, vocab[UNK]) for t in tokens][:max_len]
    ids += [vocab[PAD]] * (max_len - len(ids))
    return ids
