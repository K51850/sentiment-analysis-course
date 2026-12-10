# -*- coding: utf-8 -*-
"""生成本地演示网页（自包含：数据与图片全部内嵌）。

用法: python scripts/build_web.py
注意: 本脚本只覆盖到 v1.1 的单模型界面，web/index.html 已手工演进到 v1.3，
      因此输出改到 web/index.generated.html，避免重跑时覆盖线上使用的页面。
"""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
OUT = ROOT / "web" / "index.generated.html"

PAGE_VERSION = "v1.1"

# 每张图的名词解析与图表分析（数据取自真实实验结果）
FIG_META = [
    {
        "file": "data_overview.png",
        "title": "图1 数据分布概览（清洗前后样本量、标签分布、文本长度）",
        "terms": [
            ("数据清洗", "剔除短文本与重复评论，防止同一条评论既出现在训练集又出现在测试集，导致指标虚高"),
            ("类别均衡", "正负样本数量接近（比例约 1.12:1），训练无需重采样或类别加权"),
            ("P90 长度", "90% 的评论长度不超过该值，用于选择最大序列长度（截断阈值）"),
        ],
        "analysis": [
            "原始 12,000 条清洗后剩 9,881 条：剔除完全重复 2,117 条（含 37 组标签冲突）与超短文本 1 条",
            "训练集正/负 = 4,353/3,880，类别基本均衡，Accuracy 与 F1 可直接比较，不必担心多数类偏置",
            "平均 106 字、中位数 75 字、P90 为 186 字，呈明显长尾分布——设 MAX_LEN=128 词可覆盖绝大多数样本",
        ],
    },
    {
        "file": "algo_flow.png",
        "title": "图2 算法总体流程图",
        "terms": [
            ("分词（jieba）", "把连续中文切成词语，是词级特征的基础；字符级 TF-IDF 则跳过分词直接取字符 n-gram"),
            ("停用词", "出现极频繁但不含情感信息的词（如“的、了”），过滤后可降噪，但需保留否定词“不/没”以免翻转语义"),
            ("词表编码", "按词频建立 词→整数编号 的映射，深度模型的输入入口"),
            ("微调（Fine-tuning）", "在预训练权重基础上用小学习率继续训练，而非从零开始"),
        ],
        "analysis": [
            "流程为双通道设计：传统机器学习走 TF-IDF 稀疏特征路线，深度学习走词表编码+Embedding 路线，最后进入同一评估管线",
            "统一的数据划分（train 8,233 / valid 839 / test 809）与固定随机种子保证 10 组模型结果严格可比",
            "验证集仅用于调参/早停选点，测试集只在最终评估时使用一次，避免测试集泄露",
        ],
    },
    {
        "file": "model_structures.png",
        "title": "图3 四类模型结构示意图",
        "terms": [
            ("TextCNN 多尺寸卷积核", "并排使用宽 2/3/4 的卷积核捕捉相邻 2~4 个词的局部搭配（如“不太 好”），再最大池化"),
            ("LSTM 门控机制", "遗忘门/输入门/输出门控制信息流动，缓解普通 RNN 的梯度消失，能记住较长距离的情感词"),
            ("双向（BiLSTM）", "正反两个方向各扫一遍文本再拼接，评论结尾的“但很糟糕”能影响开头的表示"),
            ("GRU", "把 LSTM 三门简化为更新门/重置门，参数少约 25%，小数据上更不易过拟合"),
            ("BERT 自注意力", "每个词同时关注全句所有词，且权重来自 12 层预训练 Transformer，自带语言先验知识"),
        ],
        "analysis": [
            "五类模型按“局部特征 → 序列建模 → 预训练语言模型”的复杂度递进，正好对应实验精度从 0.90 → 0.93 的梯度",
            "从零训练的 RNN 系列参数量不小（Embedding 占大头）但只有 8k 训练样本，结构优势发挥不出来",
            "BERT 的优势不在结构更新，而在其预训练阶段已见过大规模中文语料——这是小样本场景的核心竞争点",
        ],
    },
    {
        "file": "model_comparison.png",
        "title": "图4 各模型 Accuracy / F1 对比",
        "terms": [
            ("Accuracy", "预测正确样本占总样本比例；类别均衡时最直观"),
            ("F1", "查准率 P 与查全率 R 的调和平均，对二者不平衡敏感，这里指“正面”类的 F1"),
            ("宏平均 Macro-F1", "正负两类各算 F1 再取平均，弱势类话语权更大，更能暴露偏科"),
        ],
        "analysis": [
            "字符级 TF-IDF+SVM（Acc 0.9209）超过全部从零训练的深度模型，且训练只要 0.7 秒——小样本下特征工程性价比极高",
            "BERT 以 Acc 0.9283 / F1 0.9396 居首，比最佳传统模型高约 0.7 个百分点，验证预训练模型的价值",
            "LSTM/BiLSTM/GRU（0.879~0.889）不敌线性基线，原因是 8k 训练样本撑不起从零学习的文本表示",
            "SVM(RBF) 训练 59.5 秒却只比线性核（0.1 秒）高 0.1 个百分点，说明该任务近似线性可分",
        ],
    },
    {
        "file": "metric_detail.png",
        "title": "图5 Precision / Recall / Macro-F1 / AUC 细项对比",
        "terms": [
            ("Precision 查准率", "判为正面的样本里真为正面的比例；低说明“误报”多"),
            ("Recall 查全率", "真为正面的样本里被找出来的比例；低说明“漏报”多"),
            ("AUC", "ROC 曲线下面积，衡量模型对正负样本的排序能力，与阈值选取无关"),
        ],
        "analysis": [
            "BiLSTM 的 Recall 最高（0.9231）但 Precision 仅 0.8934——它倾向多判正面，混淆矩阵中 FP 达 53 个",
            "TF-IDF(char)+SVM 两项最均衡（P 0.9503 / R 0.9148），Macro-F1 0.9186 在非 BERT 模型中最高",
            "BERT 的 AUC 达 0.9786，排序能力全场最强，实际部署可通过调阈值进一步折中 P/R",
            "传统模型 Precision 普遍高于 Recall：词袋特征偏保守，宁漏判不错判",
        ],
    },
    {
        "file": "confusion_matrices.png",
        "title": "图6 各模型测试集混淆矩阵",
        "terms": [
            ("混淆矩阵", "2×2 表格：对角线为判对样本（TN/TP），非对角线为两类错误（FP 把负面判成正面，FN 反之）"),
            ("FN（假阴性）", "真实正面被误判为负面，对应“漏报”"),
            ("FP（假阳性）", "真实负面被误判为正面，对应“误报”"),
        ],
        "analysis": [
            "测试集共 809 条（正 481 / 负 328），矩阵中数字绝对量可直接横向对比",
            "BERT 错误最少且最均衡（FN 30 / FP 28），没有明显偏科",
            "BiLSTM 的 FP=53 是全场最多——双向结构对结尾否定信息更敏感的同时也放大了正面词权重",
            "LSTM 的 FN=58 最弱，单向结构读不到句尾转折（如开头夸、结尾“总之不会再住”）",
        ],
    },
    {
        "file": "training_curves.png",
        "title": "图7 深度模型训练/验证曲线",
        "terms": [
            ("训练损失 train_loss", "模型在训练集上的误差，正常应持续下降"),
            ("验证准确率 valid_acc", "在未见过的验证集上的正确率，是泛化能力的真实反映"),
            ("过拟合", "训练损失持续下降而验证指标停滞/回落，模型在背训练集而非学规律"),
            ("早停（Early Stopping）", "验证指标连续若干轮不再提升就停止训练，取历史最优点"),
        ],
        "analysis": [
            "所有模型 train_loss 一路下降（BiLSTM 0.468→0.077）而验证准确率在第 1~3 轮就见顶（BiLSTM 0.8939@2 轮后回落到 0.8713），是教科书级小数据过拟合曲线",
            "早停机制生效：各模型实际训练 4~5 轮即停，落点均为验证集最优点而非最后一轮",
            "BERT 仅微调 2 轮验证准确率即达 0.9178，且尚未饱和——公开 GPU 全量训练通常还能再涨约 2 个百分点",
            "这一组曲线直接支撑报告结论：瓶颈在数据规模而非模型容量",
        ],
    },
]


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def fmt(v, n=4):
    return "-" if v is None else f"{v:.{n}f}"


def build():
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    stats = json.loads((ROOT / "data" / "processed" / "data_stats.json").read_text(encoding="utf-8"))
    errs = json.loads((ROOT / "results" / "error_analysis.json").read_text(encoding="utf-8"))
    order = ["TF-IDF+NB", "TF-IDF+LR", "TF-IDF+SVM", "TF-IDF+SVM(RBF)",
             "TF-IDF(char)+SVM", "TextCNN", "LSTM", "BiLSTM", "GRU", "BERT"]
    metrics.sort(key=lambda x: order.index(x["model"]) if x["model"] in order else 99)

    # ---- 表格行 ----
    rows = []
    for x in metrics:
        m = x["metrics"]
        best = " class='best'" if x["model"] == "BERT" else ""
        rows.append(
            f"<tr{best}><td>{x['model']}</td><td>{fmt(m['accuracy'])}</td>"
            f"<td>{fmt(m['precision'])}</td><td>{fmt(m['recall'])}</td>"
            f"<td>{fmt(m['f1'])}</td><td>{fmt(m['f1_macro'])}</td>"
            f"<td>{fmt(m.get('auc'))}</td><td>{x['train_time_s']}s</td></tr>")
    table = "\n".join(rows)

    # ---- 对比柱状图（SVG） ----
    names = [x["model"].replace("TF-IDF(char)+SVM", "TF-IDF(char)\n+SVM") for x in metrics]
    accs = [x["metrics"]["accuracy"] for x in metrics]
    f1s = [x["metrics"]["f1"] for x in metrics]
    W, H, pad_l, pad_b = 960, 420, 60, 80
    n = len(names)
    bar_w = (W - pad_l - 20) / n / 2.2
    gap = (W - pad_l - 20) / n
    y0 = H - pad_b
    scale = (y0 - 30) / 0.95  # 0~0.95
    bars = []
    for i, (a, f) in enumerate(zip(accs, f1s)):
        x = pad_l + i * gap + gap * 0.18
        ha = (a - 0.75) * scale
        hf = (f - 0.75) * scale
        bars.append(
            f"<rect x='{x:.0f}' y='{y0 - ha:.0f}' width='{bar_w:.0f}' height='{ha:.0f}' fill='#e74c3c' rx='3'><title>{names[i]} Acc={a:.4f}</title></rect>"
            f"<rect x='{x + bar_w + 3:.0f}' y='{y0 - hf:.0f}' width='{bar_w:.0f}' height='{hf:.0f}' fill='#3498db' rx='3'><title>{names[i]} F1={f:.4f}</title></rect>"
            f"<text x='{x + bar_w + 1:.0f}' y='{y0 - ha - 6:.0f}' font-size='11' fill='#e74c3c' text-anchor='middle'>{a:.3f}</text>"
            f"<text x='{x + bar_w * 2 + 4:.0f}' y='{y0 - hf - 6:.0f}' font-size='11' fill='#2980b9' text-anchor='middle'>{f:.3f}</text>"
            f"<text x='{x + bar_w + 2:.0f}' y='{y0 + 18:.0f}' font-size='11' fill='#555' text-anchor='middle'>{' '.join(names[i].splitlines())}</text>")
    for g in [0.75, 0.80, 0.85, 0.90, 0.95]:
        gy = y0 - (g - 0.75) * scale
        bars.append(f"<line x1='{pad_l}' y1='{gy:.0f}' x2='{W - 20}' y2='{gy:.0f}' stroke='#eee'/>"
                    f"<text x='{pad_l - 8}' y='{gy + 4:.0f}' font-size='11' fill='#999' text-anchor='end'>{g:.2f}</text>")
    chart = (f"<svg viewBox='0 0 {W} {H}' role='img'>"
             f"<line x1='{pad_l}' y1='{y0}' x2='{W - 20}' y2='{y0}' stroke='#999'/>"
             + "".join(bars)
             + f"<rect x='{W - 240}' y='16' width='14' height='14' fill='#e74c3c' rx='2'/><text x='{W - 220}' y='28' font-size='13' fill='#444'>Accuracy</text>"
             + f"<rect x='{W - 150}' y='16' width='14' height='14' fill='#3498db' rx='2'/><text x='{W - 130}' y='28' font-size='13' fill='#444'>F1(正面)</text></svg>")

    # ---- 数据集卡片 ----
    ds = stats["split_sizes"]

    def card(k, v):
        s = f"{v:,}" if isinstance(v, int) else str(v)
        return f"<div class='card'><div class='num'>{s}</div><div class='lab'>{k}</div></div>"

    cards = "".join(card(k, v) for k, v in
                    [("原始样本", stats["raw_samples"]), ("清洗后", stats["after_clean_samples"]),
                     ("训练集", ds["train"]), ("验证集", ds["valid"]), ("测试集", ds["test"]),
                     ("词表规模", stats["vocab_size_raw"])])

    # ---- 错误分析 ----
    def err_rows(key, title):
        e = errs.get(key, {})
        items = []
        for kind in ["fn", "fp"]:
            for r in e.get(kind, [])[:3]:
                tag = "真实正面→判负面" if kind == "fn" else "真实负面→判正面"
                items.append(f"<tr><td>{tag}</td><td>{r['text'][:80]}…</td>"
                             f"<td>{r['prob']:.3f}</td></tr>")
        return (f"<h4>{title}（错误 {e.get('n_errors','?')}/{e.get('n_total','?')}，"
                f"错误率 {e.get('error_rate',0)*100:.1f}%）</h4>"
                "<table><tr><th>类型</th><th>文本（截断）</th><th>置信度</th></tr>"
                + "".join(items) + "</table>")
    err_html = err_rows("TF-IDF(char)_SVM", "最佳传统模型：TF-IDF(char)+SVM") + \
               err_rows("BiLSTM", "深度模型代表：BiLSTM")

    def aside(meta):
        terms = "".join(f"<li><b>{k}：</b>{v}</li>" for k, v in meta["terms"])
        ana = "".join(f"<li>{s}</li>" for s in meta["analysis"])
        return (f"<aside class='fig-aside'><h4>📖 名词解析</h4><ul>{terms}</ul>"
                f"<h4>🔍 图表分析</h4><ul>{ana}</ul></aside>")

    figs_html = "".join(
        f"<div class='fig-row'><figure>"
        f"<img src='data:image/png;base64,{b64(FIGS / f['file'])}' alt='{f['title']}' loading='lazy'>"
        f"<figcaption>{f['title']}</figcaption></figure>{aside(f)}</div>"
        for f in FIG_META)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>情感分析课程设计 · 实验看板</title>
<style>
:root {{ --ink:#2c3e50; --muted:#7f8c8d; --line:#e4e8ee; --accent:#e74c3c; --blue:#3498db;
        --bg:#f6f8fa; --card:#ffffff; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
       font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif; line-height:1.65; }}
header {{ background:linear-gradient(135deg,#34495e,#2c3e50); color:#fff; padding:36px 24px 28px; }}
header h1 {{ margin:0 0 6px; font-size:26px; }}
header p {{ margin:0; color:#b8c6d4; font-size:14px; }}
.badge {{ display:inline-block; background:#e67e22; color:#fff; font-size:12px; padding:2px 10px;
          border-radius:10px; margin-left:10px; vertical-align:middle; }}
main {{ max-width:1080px; margin:0 auto; padding:28px 20px 60px; }}
section {{ background:var(--card); border:1px solid var(--line); border-radius:12px;
           padding:26px 28px; margin-top:26px; box-shadow:0 1px 4px rgba(0,0,0,.04); }}
h2 {{ margin:0 0 14px; font-size:20px; border-left:4px solid var(--accent); padding-left:12px; }}
h3 {{ font-size:16px; margin:18px 0 8px; }}
h4 {{ font-size:14px; margin:14px 0 6px; color:var(--muted); }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:12px; }}
.card {{ background:#f4f7fb; border-radius:10px; padding:14px; text-align:center; }}
.card .num {{ font-size:22px; font-weight:700; color:var(--accent); }}
.card .lab {{ font-size:13px; color:var(--muted); margin-top:2px; }}
table {{ width:100%; border-collapse:collapse; font-size:13.5px; margin-top:8px; }}
th {{ background:#f0f3f7; text-align:left; padding:9px 10px; border-bottom:2px solid var(--line); }}
td {{ padding:8px 10px; border-bottom:1px solid var(--line); }}
tr.best td {{ background:#fff7ec; font-weight:600; }}
figure {{ margin:20px 0 6px; text-align:center; }}
figure img {{ max-width:100%; border:1px solid var(--line); border-radius:8px; background:#fff; }}
figcaption {{ font-size:13px; color:var(--muted); margin-top:8px; }}
.fig-row {{ display:flex; gap:22px; align-items:flex-start; flex-wrap:wrap; margin-top:24px; }}
.fig-row figure {{ flex:1 1 520px; margin:0; }}
.fig-aside {{ flex:1 1 300px; max-width:420px; background:#f4f7fb; border:1px solid var(--line);
              border-radius:10px; padding:16px 18px; font-size:13.5px; }}
.fig-aside h4 {{ margin:0 0 8px; color:var(--accent); font-size:14px; }}
.fig-aside h4:not(:first-child) {{ margin-top:14px; }}
.fig-aside ul {{ margin:0; padding-left:18px; }}
.fig-aside li {{ margin-bottom:5px; }}
.fig-aside li::marker {{ color:var(--accent); }}
.demo-box {{ display:flex; gap:10px; flex-wrap:wrap; margin-top:10px; }}
.demo-box textarea {{ flex:1 1 420px; min-height:72px; padding:10px 12px; border:1px solid var(--line);
                      border-radius:8px; font-size:14px; font-family:inherit; resize:vertical; }}
.demo-box select, .demo-box button {{ padding:9px 16px; border-radius:8px; border:1px solid var(--line);
                      font-size:14px; font-family:inherit; }}
.demo-box button {{ background:var(--accent); color:#fff; border:none; cursor:pointer; }}
.demo-box button:hover {{ background:#c0392b; }}
.demo-box button:disabled {{ background:#95a5a6; cursor:wait; }}
#out {{ margin-top:16px; }}
.verdict {{ font-size:18px; font-weight:700; padding:12px 16px; border-radius:10px; display:inline-block; }}
.pos {{ background:#eafaf1; color:#1e8e5a; border:1px solid #bfe8d2; }}
.neg {{ background:#fdecea; color:#c0392b; border:1px solid #f5c6c2; }}
.pbar {{ margin:8px 0; }}
.pbar .track {{ background:#f0f3f7; border-radius:6px; height:18px; position:relative; overflow:hidden; }}
.pbar .fill {{ height:100%; border-radius:6px; }}
.pbar .t {{ font-size:13px; color:var(--muted); margin-bottom:3px; }}
.toks {{ font-size:13px; color:var(--muted); margin-top:10px; word-break:break-all; }}
.note {{ font-size:13px; color:var(--muted); background:#fff8e6; border:1px solid #f2e3b3;
         padding:10px 14px; border-radius:8px; margin-top:12px; }}
footer {{ text-align:center; color:var(--muted); font-size:13px; padding:30px 0; }}
code {{ background:#eef1f5; padding:2px 6px; border-radius:4px; font-size:13px; }}
</style>
</head>
<body>
<header>
  <h1>中文情感分析课程设计 <span class="badge">{PAGE_VERSION}</span></h1>
  <p>ChnSentiCorp 酒店评论二分类 · 传统机器学习 vs 深度学习 · 10 组模型横向对比</p>
</header>
<main>

<section>
  <h2>项目概览</h2>
  <p>面向评论类中文文本，实现<strong>正面 / 负面</strong>情感自动分类。流程：数据整理与清洗 → 分词 / 去噪 / 编码 →
  传统机器学习基线（TF-IDF + SVM / LR / NB）→ 深度模型（TextCNN、LSTM、BiLSTM、GRU、BERT）→
  多指标评估（Accuracy / Precision / Recall / F1 / AUC）→ 可视化对比与错误分析。</p>
  <div class="cards">{cards}</div>
  <h3>数据要点</h3>
  <ul>
    <li>清洗剔除 2,119 条：短文本 1 条 + 完全重复 2,117 条（其中 37 组存在标签冲突）</li>
    <li>平均长度 {stats['char_len']['mean']:.0f} 字（中位数 {stats['char_len']['median']:.0f}），90 分位 {stats['char_len']['p90']:.0f} 字</li>
    <li>类别基本均衡：训练集 正面 4,353 / 负面 3,880</li>
  </ul>
</section>

<section>
  <h2>十模型测试集结果（809 条）</h2>
  <div class="fig-row">
    <figure>{chart}
      <figcaption>十模型 Accuracy / F1 对比（纵轴自 0.75 起，放大差异）</figcaption>
    </figure>
    {aside({
        "terms": [
            ("Accuracy", "预测正确样本占总样本比例；类别均衡时最直观"),
            ("F1(正面)", "查准率与查全率的调和平均，对二者不平衡敏感"),
            ("红色柱 / 蓝色柱", "分别代表 Accuracy 与正面类 F1，柱内数值为四位小数指标"),
        ],
        "analysis": [
            "全场最优是 BERT 微调（Acc 0.9283 / F1 0.9396），其次为字符级 TF-IDF+SVM（0.9209 / 0.9322）",
            "字符级 TF-IDF+SVM 训练仅 0.7 秒却超过所有从零训练的深度模型——小样本场景特征工程的性价比极高",
            "从零训练的 RNN 系（LSTM/BiLSTM/GRU，0.879~0.889）整体低于线性基线，8k 训练样本撑不起从零学习的文本表示",
            "SVM(RBF) 花 59.5 秒只比线性核高 0.1 个百分点，说明该任务近似线性可分，复杂核函数收益有限",
        ],
        "file": "",
    })}
  </div>
  <table>
    <tr><th>模型</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>Macro-F1</th><th>AUC</th><th>训练耗时</th></tr>
    {table}
  </table>
  <p class="note">橙色底行为全场最优（BERT 微调）。纵轴自 0.75 起，便于放大差异；训练耗时为 CPU 墙钟时间，BERT 含跨夜休眠，仅供参考。</p>
</section>

<section>
  <h2>在线演示（实时预测）</h2>
  <div class="demo-box">
    <textarea id="txt" placeholder="输入一条中文评论，例如：这家酒店位置很好，服务也热情，下次还来"></textarea>
    <select id="model">
      <option value="bilstm">BiLSTM</option>
      <option value="textcnn">TextCNN</option>
      <option value="lstm">LSTM</option>
      <option value="gru">GRU</option>
      <option value="char_svm">TF-IDF(char)+SVM 基线</option>
    </select>
    <button id="go" onclick="run()">预 测</button>
  </div>
  <div id="out"></div>
  <div class="note" id="static-note" style="display:none">
    当前页面是直接双击打开的静态文件，在线演示不可用。请在项目目录运行
    <code>python src/demo_server.py</code> 后访问 <code>http://127.0.0.1:8765</code>。
  </div>
</section>

<section>
  <h2>实验图表</h2>
  {figs_html}
</section>

<section>
  <h2>错误样例分析</h2>
  {err_html}
  <p class="note">典型难例：长评论"先扬后抑"（前半好评、后半列举缺点）与反讽表达，传统词袋特征易被正面词主导；这也是 BERT 相对优势所在。</p>
</section>

<section>
  <h2>复现方式</h2>
  <p><code>pip install -r requirements.txt</code> → 依次运行
  <code>src/prepare_data.py</code> → <code>src/train_ml.py</code> → <code>src/train_dl.py --all</code> →
  <code>src/train_bert.py</code> → <code>src/visualize.py</code>；
  实时演示服务：<code>python src/demo_server.py</code>（端口 8765）。</p>
</section>

</main>
<footer>软件工程课程设计 · 情感分析 · {PAGE_VERSION} · 数据与图表均为真实实验结果</footer>

<script>
const VER = "{PAGE_VERSION}";
document.getElementById("model-anchor");
async function run() {{
  const txt = document.getElementById("txt").value.trim();
  const model = document.getElementById("model").value;
  const btn = document.getElementById("go"), out = document.getElementById("out");
  if (!txt) {{ out.innerHTML = "<div class='note'>请先输入评论文本。</div>"; return; }}
  btn.disabled = true; btn.textContent = "推理中…";
  try {{
    const r = await fetch("/api/predict", {{
      method: "POST", headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{text: txt, model: model}})
    }});
    if (!r.ok) throw new Error("HTTP " + r.status);
    const d = await r.json();
    const cls = d.label === "正面" ? "pos" : "neg";
    const pctPos = (d.prob_pos * 100).toFixed(1), pctNeg = (d.prob_neg * 100).toFixed(1);
    out.innerHTML = `
      <div class="verdict ${{cls}}">预测：${{d.label}}　置信度 ${{(d.confidence*100).toFixed(1)}}%</div>
      <div class="pbar"><div class="t">负面概率 ${{pctNeg}}%</div>
        <div class="track"><div class="fill" style="width:${{pctNeg}}%;background:#e74c3c"></div></div></div>
      <div class="pbar"><div class="t">正面概率 ${{pctPos}}%</div>
        <div class="track"><div class="fill" style="width:${{pctPos}}%;background:#2ecc71"></div></div></div>
      <div class="toks">分词：${{d.tokens.join(" / ")}}</div>`;
  }} catch (e) {{
    document.getElementById("static-note").style.display = "block";
    out.innerHTML = "";
  }} finally {{
    btn.disabled = false; btn.textContent = "预 测";
  }}
}}
console.log("sentiment dashboard " + VER);
</script>
</body>
</html>"""

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"OK -> {OUT}  ({OUT.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    build()
