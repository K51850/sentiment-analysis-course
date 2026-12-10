# -*- coding: utf-8 -*-
"""合并三分类指标：传统 6 模型（general_metrics.json）+ 深度 4 模型（three/metrics3.json）。

输出:
    results/three/metrics_all3.json    统一结构，供网页 /api/results 与文档使用
    results/three/error_analysis3.json 典型错误样例
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
THREE = RES / "three"
LABELS = ["负面", "正面", "中性"]


def main():
    trad = json.loads((RES / "general_metrics.json").read_text(encoding="utf-8"))
    deep_path = THREE / "metrics3.json"
    deep = json.loads(deep_path.read_text(encoding="utf-8")) if deep_path.exists() else []

    rows = []
    for m in trad["models"]:
        rows.append({
            "model": m["name"], "key": m["key"], "family": "传统机器学习",
            "params": {"vocab": m.get("vocab"), "label": "三类"},
            "train_time_s": m.get("train_s"),
            "metrics": {
                "accuracy": m["accuracy"],
                "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"],
                "f1_macro": m["f1_macro"],
                "f1_weighted": m.get("f1_macro"),
                "per_class": {k: {kk: vv for kk, vv in v.items() if kk != "support"}
                              for k, v in m["per_class"].items()},
            },
            "confusion": m["confusion"],
        })
    for m in deep:
        rows.append({
            "model": m["model"], "key": m["model"].lower(), "family": "深度学习",
            "params": m["params"], "train_time_s": m["train_time_s"],
            "metrics": m["metrics"], "confusion": m["confusion"],
        })

    order = ["TF-IDF(词)+SVM", "TF-IDF(词)+LogReg", "TF-IDF(词)+朴素贝叶斯",
             "TF-IDF(字符)+SVM", "TF-IDF(字符)+LogReg", "TF-IDF(词)+MLP神经网",
             "TextCNN", "LSTM", "BiLSTM", "GRU"]
    rows.sort(key=lambda x: order.index(x["model"]) if x["model"] in order else 99)

    payload = {
        "task": "三分类", "labels": LABELS,
        "dataset": trad["dataset"], "note": trad["note"],
        "models": rows,
    }
    (THREE / "metrics_all3.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'模型':<24}{'Acc':>7}{'MacroF1':>9}{'负面F1':>8}{'正面F1':>8}{'中性F1':>8}")
    for r in rows:
        pc = r["metrics"].get("per_class", {})
        f = lambda k: pc.get(k, {}).get("f1", 0)
        print(f"{r['model']:<24}{r['metrics']['accuracy']:>7.4f}"
              f"{r['metrics']['f1_macro']:>9.4f}{f('负面'):>8.4f}{f('正面'):>8.4f}{f('中性'):>8.4f}")
    print(f"\n共 {len(rows)} 个模型，已写入 {THREE / 'metrics_all3.json'}")

    # ---- 错误样例：取一个代表模型 ----
    for cand in ["BiLSTM", "TextCNN"]:
        p = THREE / f"preds3_{cand}.json"
        if p.exists():
            build_errors(p, cand)
            break


def build_errors(pred_path: Path, name: str):
    rows = json.loads(pred_path.read_text(encoding="utf-8"))
    n = len(rows)
    wrong = [r for r in rows if r["label"] != r["pred"]]
    conf = [[0] * 3 for _ in range(3)]
    for r in rows:
        conf[r["label"]][r["pred"]] += 1

    # 每类错误各挑样本，按置信度降序（越自信越值得分析）
    by_pair = {}
    for r in wrong:
        by_pair.setdefault((r["label"], r["pred"]), []).append(r)
    cases = []
    for (yt, yp), items in sorted(by_pair.items(), key=lambda kv: -len(kv[1])):
        items.sort(key=lambda x: -(x["probs"][x["pred"]] if x["probs"] else 0))
        for r in items[:3]:
            cases.append({
                "true": LABELS[yt], "pred": LABELS[yp],
                "text": r["text"], "probs": r["probs"],
                "conf": r["probs"][r["pred"]] if r["probs"] else None,
            })

    payload = {
        "model": name, "n_total": n, "n_errors": len(wrong),
        "error_rate": round(len(wrong) / n, 4), "confusion": conf,
        "cases": cases,
    }
    out = THREE / "error_analysis3.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"错误分析: {name} 错 {len(wrong)}/{n}（{len(wrong)/n*100:.1f}%），"
          f"共 {len(cases)} 条样例 -> {out}")


if __name__ == "__main__":
    main()
