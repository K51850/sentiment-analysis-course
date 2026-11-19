# -*- coding: utf-8 -*-
"""生成本地演示网页 web/index.html（自包含：数据与图片全部内嵌）。

用法: python scripts/build_web.py
"""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
OUT = ROOT / "web" / "index.html"

PAGE_VERSION = "v1.0"

FIG_TITLES = [
    ("data_overview.png", "图1 数据分布概览（清洗前后样本量、标签分布、文本长度）"),
    ("algo_flow.png", "图2 算法总体流程图"),
    ("model_structures.png", "图3 四类模型结构示意图"),
    ("model_comparison.png", "图4 各模型 Accuracy / F1 对比"),
    ("metric_detail.png", "图5 Precision / Recall / Macro-F1 / AUC 细项对比"),
    ("confusion_matrices.png", "图6 各模型测试集混淆矩阵"),
    ("training_curves.png", "图7 深度模型训练/验证曲线"),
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

    figs_html = "".join(
        f"<figure><img src='data:image/png;base64,{b64(FIGS / f)}' alt='{t}' loading='lazy'>"
        f"<figcaption>{t}</figcaption></figure>" for f, t in FIG_TITLES)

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
  {chart}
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
