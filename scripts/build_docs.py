"""把 docs/md/*.md 渲染成带样式的 HTML（供 html-to-doc 转换为 docx）。

占位符在构建时用真实实验数据填充；图片以"【图N占位】"文本段落表示，
docx 生成后再通过文档编辑接口插入真实图片。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
MD = ROOT / "docs" / "md"
HTML = ROOT / "docs" / "html"
HTML.mkdir(parents=True, exist_ok=True)

FIGS = ROOT / "results" / "figures"
SKILL = Path("C:/Users/瞿怡灵/.workbuddy/plugins/cache/workbuddy-builtin/workbuddy-docx/"
             "5.9.3-wb.42398134.gd4692421.h480e8d1fee0f/skills/html-to-doc/scripts")

STYLE = """
<style>
@page { size: A4; margin: 2.5cm 2.2cm; }
h1 { font-size: 20px; text-align: center; font-family: SimHei; margin: 6px 0 14px; }
h2 { font-size: 15px; font-family: SimHei; margin: 16px 0 8px; border-left: 4px solid #4c72b0; padding-left: 8px; }
h3 { font-size: 13px; font-family: SimHei; margin: 12px 0 6px; }
p  { font-size: 12px; font-family: SimSun; line-height: 1.7; margin: 6px 0; text-indent: 2em; }
p.noindent { text-indent: 0; }
li { font-size: 12px; font-family: SimSun; line-height: 1.6; }
table { border-collapse: collapse; width: 100%; font-size: 11px; font-family: SimSun; margin: 8px 0; }
th { background: #eef2f8; font-family: SimHei; font-weight: bold; }
th, td { border: 1px solid #8899aa; padding: 4px 6px; text-align: center; }
td.l { text-align: left; }
pre { background: #f5f6f8; border: 1px solid #dde1e6; padding: 8px 10px; font-size: 11px;
      font-family: Consolas, monospace; line-height: 1.5; white-space: pre-wrap; }
code { font-family: Consolas, monospace; background: #f5f6f8; font-size: 11px; }
.figph { text-align: center; color: #b00; font-family: SimHei; font-size: 11px; text-indent: 0; margin: 10px 0 2px; }
.figcap { text-align: center; color: #444; font-family: SimHei; font-size: 11px; text-indent: 0; margin: 2px 0 10px; }
blockquote { border-left: 3px solid #c9a800; background: #fffbe8; margin: 6px 0; padding: 4px 10px;
             font-size: 11px; font-family: SimSun; }
strong { font-family: SimHei; }
</style>
"""


def load_metrics():
    d = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    order = ["TF-IDF+NB", "TF-IDF+LR", "TF-IDF+SVM", "TF-IDF+SVM(RBF)",
             "TF-IDF(char)+SVM", "TextCNN", "LSTM", "BiLSTM", "GRU", "BERT"]
    d.sort(key=lambda x: order.index(x["model"]) if x["model"] in order else 99)
    return {x["model"]: x for x in d}


def fmt(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "—"


def results_table(M):
    rows = ["| 模型 | Accuracy | Precision | Recall | F1 | Macro-F1 | AUC | 训练耗时(s) |",
            "|---|---|---|---|---|---|---|---|"]
    for name, x in M.items():
        m = x["metrics"]
        t = f"{x['train_time_s']}"
        if name == "BERT":
            t = "65525*"
        rows.append(f"| {name} | {fmt(m['accuracy'])} | {fmt(m['precision'])} | {fmt(m['recall'])} "
                    f"| **{fmt(m['f1'])}** | {fmt(m['f1_macro'])} | {fmt(m.get('auc'))} | {t} |")
    rows.append("")
    rows.append("\\* BERT 的训练耗时为墙钟时间：训练跨夜间、机器发生休眠中断，不代表纯计算开销；"
                "按日志步速估算纯计算约 2~4 小时。GPU 环境下全量微调可缩短至分钟级。")
    return "\n".join(rows)


def data_stats_table():
    s = json.loads((ROOT / "data" / "processed" / "data_stats.json").read_text(encoding="utf-8"))
    rows = [
        ["原始样本数", s["raw_samples"]],
        ["清洗去重后样本数", f"{s['after_clean_samples']}（剔除重复 {s['removed_detail']['duplicates']} 条、超短文本 {s['removed_detail']['short_text']} 条）"],
        ["标签冲突重复组", s["removed_detail"]["duplicate_conflict_groups"]],
        ["train / valid / test", f"{s['split_sizes']['train']} / {s['split_sizes']['valid']} / {s['split_sizes']['test']}"],
        ["标签分布(train)", f"正面 {s['label_dist']['train']['正面']}，负面 {s['label_dist']['train']['负面']}"],
        ["字符长度", f"均值 {s['char_len']['mean']}，中位数 {s['char_len']['median']:.0f}，P90 {s['char_len']['p90']:.0f}，最长 {s['char_len']['max']}"],
        ["分词后词数", f"均值 {s['token_len']['mean']}，P90 {s['token_len']['p90']:.0f}（编码最大长度取 128）"],
        ["原始词表规模", s["vocab_size_raw"]],
    ]
    out = ["| 统计项 | 数值 |", "|---|---|"]
    out += [f"| {a} | {b} |" for a, b in rows]
    return "\n".join(out)


def params_table(M):
    rows = ["| 模型 | 关键参数 |", "|---|---|"]
    for name in ["TF-IDF+SVM", "TF-IDF+SVM(RBF)", "TF-IDF+LR", "TF-IDF+NB",
                 "TF-IDF(char)+SVM", "TextCNN", "LSTM", "BiLSTM", "GRU", "BERT"]:
        if name not in M:
            rows.append(f"| {name} | （待补充） |")
            continue
        p = M[name]["params"]
        rows.append(f"| {name} | `{json.dumps(p, ensure_ascii=False)}` |")
    return "\n".join(rows)


def fig_placeholder(n, title):
    return (f'<p class="figph">【图{n}占位：{title}】</p>\n'
            f'<p class="figcap">图{n}　{title}</p>\n')


def fill(md_text, M):
    bert = M.get("BERT", {}).get("metrics", {})

    def rank():
        scored = sorted(M.items(), key=lambda kv: -kv[1]["metrics"]["f1"])
        return " > ".join(f"{k}（F1 {fmt(v['metrics']['f1'])}）" for k, v in scored)

    bert_summary = "（待补充）"
    if bert:
        bert_summary = (f"Acc {fmt(bert['accuracy'])} / F1 {fmt(bert['f1'])} / "
                        f"Macro-F1 {fmt(bert['f1_macro'])} / AUC {fmt(bert.get('auc'))}")
    char_svm = fmt(M["TF-IDF(char)+SVM"]["metrics"]["accuracy"])

    reps = {
        "{{RESULTS_TABLE}}": results_table(M),
        "{{DATA_STATS_TABLE}}": data_stats_table(),
        "{{PARAMS_TABLE}}": params_table(M),
        "{{BERT_SUMMARY}}": bert_summary,
        "{{RANKING}}": rank(),
        "{{CHAR_SVM_ACC}}": char_svm,
        "{{FIG_ALGO_FLOW}}": fig_placeholder(1, "情感分析算法总体流程"),
        "{{FIG_MODEL_STRUCTURES}}": fig_placeholder(2, "三类深度学习模型结构"),
        "{{FIG_DATA_OVERVIEW}}": fig_placeholder(1, "数据集统计与分布总览"),
        "{{FIG_MODEL_COMPARISON}}": fig_placeholder(2, "各模型测试集性能对比"),
        "{{FIG_METRIC_DETAIL}}": fig_placeholder(3, "AUC 与主要指标对比"),
        "{{FIG_CONFUSIONS}}": fig_placeholder(4, "各模型测试集混淆矩阵"),
        "{{FIG_TRAINING_CURVES}}": fig_placeholder(5, "深度学习模型训练曲线"),
    }
    for k, v in reps.items():
        md_text = md_text.replace(k, v)
    return md_text


def md_to_html(md_text):
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    # 去掉表格单元格里的代码标记、以及列表引用里的反引号
    body = body.replace("<code>", "<span class='mono'>").replace("</code>", "</span>")
    # 占位符若是被 markdown 包进 <p>，不影响：figph 是直接插入的 HTML
    return f"<!DOCTYPE html>\n<html><head><meta charset='utf-8'>{STYLE}</head>\n<body>\n{body}\n</body></html>"


def convert(html_path, out_path):
    r = subprocess.run([sys.executable, str(SKILL / "convert_doc.py"),
                        "--html", str(html_path), "--output", str(out_path),
                        "--no-preflight", "--no-verify"],
                       capture_output=True, text=True)
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:]
    print(f"{html_path.name} -> {out_path.name}: {last[:200]}")
    return '"success": true' in last


def main():
    M = load_metrics()
    for name in ["算法设计文档", "算法实验报告", "项目总结报告"]:
        md_path = MD / f"{name}.md"
        text = fill(md_path.read_text(encoding="utf-8"), M)
        html_path = HTML / f"{name}.html"
        html_path.write_text(md_to_html(text), encoding="utf-8")
        ok = convert(html_path, ROOT / "docs" / f"{name}.docx")
        print(("  OK" if ok else "  FAIL"), name)


if __name__ == "__main__":
    main()
