"""通用工具：随机种子、计时、结果落盘。"""
import json
import random
import time
from functools import wraps
from pathlib import Path

import numpy as np


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        out = func(*args, **kwargs)
        print(f"[耗时] {func.__name__}: {time.time() - t0:.1f}s")
        return out
    return wrapper


def append_result(record: dict):
    """把单条实验结果追加写入 results/metrics.json（列表结构）。"""
    from config import RESULTS
    path = Path(RESULTS) / "metrics.json"
    data = []
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    data = [d for d in data if d.get("model") != record.get("model")]
    data.append(record)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[结果] 已写入 {path.name}: {record['model']} -> {record['metrics']}")
