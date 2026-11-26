# -*- coding: utf-8 -*-
"""生成完全独立的演示网页 web/standalone.html。

特点：
  - 不依赖 Flask 服务、不加载任何 .pt/checkpoint 文件
  - Python 训练的字符 n-gram 逻辑回归模型参数直接内嵌进 HTML
  - 推理在浏览器端用纯 JavaScript 完成，双击打开即可用
  - 可解释：展示每个片段对决策的贡献值

用法: python scripts/build_standalone.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "standalone.html"
PAGE_VERSION = "v2.0-standalone"


def build():
    model = json.loads((ROOT / "web" / "model_params.json").read_text(encoding="utf-8"))
    samples = json.loads((ROOT / "web" / "model_samples.json").read_text(encoding="utf-8"))
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    order = ["TF-IDF+NB", "TF-IDF+LR", "TF-IDF+SVM", "TF-IDF+SVM(RBF)",
             "TF-IDF(char)+SVM", "TextCNN", "LSTM", "BiLSTM", "GRU", "BERT"]
    metrics.sort(key=lambda x: order.index(x["model"]) if x["model"] in order else 99)
    cmp_rows = "".join(
        f"<tr{' class=hl' if x['model'] == 'BERT' else ''}><td>{x['model']}</td>"
        f"<td>{x['metrics']['accuracy']:.4f}</td><td>{x['metrics']['f1']:.4f}</td>"
        f"<td>{x['train_time_s']}s</td></tr>"
        for x in metrics)

    tm = model["test_metrics"]
    chips = "".join(
        f"<button class='chip' onclick='tryText({json.dumps(s['text'], ensure_ascii=False)})'>{s['text'][:14]}…</button>"
        for s in samples)

    model_json = json.dumps(model, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>情感分析 · 独立网页版（模型内嵌）</title>
<style>
:root {{ --ink:#2c3e50; --muted:#7f8c8d; --line:#e4e8ee; --accent:#e74c3c; --green:#27ae60;
        --bg:#f6f8fa; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
       font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif; line-height:1.65; }}
header {{ background:linear-gradient(135deg,#145a32,#1e8e5a); color:#fff; padding:34px 24px 26px; }}
header h1 {{ margin:0 0 6px; font-size:25px; }}
header p {{ margin:0; color:#c9ecd8; font-size:14px; }}
.badge {{ display:inline-block; background:#f39c12; color:#fff; font-size:12px; padding:2px 10px;
          border-radius:10px; margin-left:10px; vertical-align:middle; }}
main {{ max-width:1000px; margin:0 auto; padding:26px 20px 60px; }}
section {{ background:#fff; border:1px solid var(--line); border-radius:12px;
           padding:24px 28px; margin-top:24px; box-shadow:0 1px 4px rgba(0,0,0,.04); }}
h2 {{ margin:0 0 14px; font-size:19px; border-left:4px solid var(--green); padding-left:12px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:12px; }}
.card {{ background:#f2faf5; border-radius:10px; padding:13px; text-align:center; }}
.card .num {{ font-size:20px; font-weight:700; color:var(--green); }}
.card .lab {{ font-size:13px; color:var(--muted); margin-top:2px; }}
.demo-box {{ display:flex; gap:10px; flex-wrap:wrap; margin-top:8px; }}
.demo-box textarea {{ flex:1 1 440px; min-height:76px; padding:10px 12px; border:1px solid var(--line);
                      border-radius:8px; font-size:14px; font-family:inherit; resize:vertical; }}
.demo-box button {{ padding:9px 22px; border-radius:8px; border:none; background:var(--green);
                    color:#fff; font-size:14px; cursor:pointer; font-family:inherit; }}
.demo-box button:hover {{ background:#1e8e5a; }}
.demo-box button:disabled {{ background:#95a5a6; cursor:wait; }}
.chips {{ margin-top:12px; display:flex; gap:8px; flex-wrap:wrap; }}
.chip {{ font-size:13px; padding:6px 12px; border-radius:16px; border:1px solid var(--line);
         background:#f4f7fb; color:var(--ink); cursor:pointer; font-family:inherit; }}
.chip:hover {{ background:#e8f5ee; border-color:var(--green); }}
#out {{ margin-top:18px; }}
.verdict {{ font-size:18px; font-weight:700; padding:12px 16px; border-radius:10px; display:inline-block; }}
.pos {{ background:#eafaf1; color:#1e8e5a; border:1px solid #bfe8d2; }}
.neg {{ background:#fdecea; color:#c0392b; border:1px solid #f5c6c2; }}
.pbar {{ margin:8px 0; max-width:560px; }}
.pbar .t {{ font-size:13px; color:var(--muted); margin-bottom:3px; }}
.pbar .track {{ background:#f0f3f7; border-radius:6px; height:18px; overflow:hidden; }}
.pbar .fill {{ height:100%; border-radius:6px; }}
table {{ width:100%; border-collapse:collapse; font-size:13.5px; margin-top:8px; }}
th {{ background:#f0f3f7; text-align:left; padding:8px 10px; border-bottom:2px solid var(--line); }}
td {{ padding:7px 10px; border-bottom:1px solid var(--line); }}
tr.hl td {{ background:#fff7ec; font-weight:600; }}
.feat td {{ font-family:Consolas,monospace; }}
.feat .plus {{ color:var(--green); font-weight:600; }}
.feat .minus {{ color:var(--accent); font-weight:600; }}
.note {{ font-size:13px; color:var(--muted); background:#f4f7fb; border:1px solid var(--line);
         padding:10px 14px; border-radius:8px; margin-top:12px; }}
h3 {{ font-size:15px; margin:16px 0 6px; }}
h4 {{ font-size:14px; margin:12px 0 6px; color:var(--muted); }}
footer {{ text-align:center; color:var(--muted); font-size:13px; padding:28px 0; }}
code {{ background:#eef1f5; padding:2px 6px; border-radius:4px; font-size:13px; }}
</style>
</head>
<body>
<header>
  <h1>中文情感分析 · 独立网页版 <span class="badge">{PAGE_VERSION}</span></h1>
  <p>Python 训练的字符 n-gram 逻辑回归模型参数直接内嵌本页 · 浏览器纯 JS 推理 · 无需服务器 / 无外部模型文件</p>
</header>
<main>

<section>
  <h2>内嵌模型说明</h2>
  <div class="cards">
    <div class="card"><div class="num">{tm['accuracy']:.4f}</div><div class="lab">测试集 Accuracy</div></div>
    <div class="card"><div class="num">{tm['f1']:.4f}</div><div class="lab">测试集 F1</div></div>
    <div class="card"><div class="num">{tm['auc']:.4f}</div><div class="lab">AUC</div></div>
    <div class="card"><div class="num">{model['features']:,}</div><div class="lab">特征数（字符 n-gram）</div></div>
    <div class="card"><div class="num">{model['trained_at']}</div><div class="lab">训练日期</div></div>
  </div>
  <h3>它是怎么来的（全流程离线完成）</h3>
  <ol>
    <li><b>Python 训练</b>：用 scikit-learn 在 ChnSentiCorp 训练集（8,233 条）上训练
        <code>字符 1~2 gram + 二值特征 + 逻辑回归</code>（ LogisticRegression, C={model.get('C', 2.0)} ）</li>
    <li><b>导出参数</b>：把 6,000 个最有区分度的字符片段权重 + 偏置导出为约 {173} KB 的 JSON，写入本页源码</li>
    <li><b>浏览器推理</b>：JavaScript 对输入做相同规范化 → 切字符 n-gram → 查权重求和 → sigmoid 输出概率</li>
  </ol>
  <h4>📖 名词解析</h4>
  <ul>
    <li><b>字符 n-gram</b>：把文本按连续 1~2 个字切片（如“服务很好”→ 服务/务很/很好 + 单字）。不需要分词器，浏览器直接实现</li>
    <li><b>逻辑回归</b>：对每个特征学一个权重，得分 = Σ权重 + 偏置，过 sigmoid 得到正面概率；权重符号即情感方向</li>
    <li><b>可解释性</b>：本页会列出对当前预测贡献最大的片段及其权重——绿色推正面，红色推负面</li>
  </ul>
  <h4>🔍 说明</h4>
  <ul>
    <li>指标为真实测试集（{tm['n_test']} 条）结果，非估计值</li>
    <li>精度低于项目中的 BERT（0.9283）约 4 个百分点——这是"模型轻量化换便携性"的代价，见下方对比表</li>
  </ul>
</section>

<section>
  <h2>在线演示（纯本地推理，断网可用）</h2>
  <div class="demo-box">
    <textarea id="txt" placeholder="输入一条中文评论，例如：这家酒店位置很好，服务也热情，下次还来"></textarea>
    <button id="go" onclick="run()">预 测</button>
  </div>
  <div class="chips">{chips}</div>
  <div id="out"></div>
</section>

<section>
  <h2>与大模型家族对比（同一测试集 {tm['n_test']} 条）</h2>
  <table>
    <tr><th>模型</th><th>Accuracy</th><th>F1</th><th>训练耗时</th></tr>
    {cmp_rows}
  </table>
  <p class="note">橙色行 = 项目最优 BERT 微调（391 MB 权重，需 PyTorch 环境）；本页内嵌模型仅 173 KB、零依赖，牺牲约 4 个百分点精度换取"任何浏览器双击可用"。答辩时可现场对比两者在反讽/长难句上的差异。</p>
</section>

</main>
<footer>软件工程课程设计 · 情感分析独立网页版 · {PAGE_VERSION} · 模型由 Python 训练导出，指标为真实测试集结果</footer>

<script type="application/json" id="model-data">{model_json}</script>
<script>
const M = JSON.parse(document.getElementById("model-data").textContent);
const WMAP = {{}};
M.weights.forEach(x => {{ WMAP[x.g] = x.w; }});

function norm(t) {{ return t.replace(/\\s+/g, "").toLowerCase(); }}
function ngrams(t, n1, n2) {{
  const o = [];
  for (let n = n1; n <= n2; n++)
    for (let i = 0; i + n <= t.length; i++) o.push(t.slice(i, i + n));
  return o;
}}
function predict(text) {{
  const gs = ngrams(norm(text), M.ngram[0], M.ngram[1]);
  const seen = new Set(gs);
  let score = M.bias;
  const contrib = [];
  seen.forEach(g => {{
    const w = WMAP[g];
    if (w !== undefined) {{ score += w; contrib.push([g, w]); }}
  }});
  contrib.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const p = 1 / (1 + Math.exp(-score));
  return {{ p_pos: p, contrib: contrib.slice(0, 12), n_hit: contrib.length }};
}}

function render(text) {{
  const r = predict(text);
  const pos = r.p_pos >= 0.5;
  const cls = pos ? "pos" : "neg";
  const pctPos = (r.p_pos * 100).toFixed(1), pctNeg = (100 - pctPos).toFixed(1);
  let feats = r.contrib.map(([g, w]) =>
    `<td class="feat"><span class="${{w >= 0 ? "plus" : "minus"}}">${{g}} ${{w >= 0 ? "+" : ""}}${{w.toFixed(3)}}</span></td>`)
    .join("");
  document.getElementById("out").innerHTML = `
    <div class="verdict ${{cls}}">预测：${{pos ? "正面" : "负面"}}　正面概率 ${{pctPos}}%</div>
    <div class="pbar"><div class="t">负面概率 ${{pctNeg}}%</div>
      <div class="track"><div class="fill" style="width:${{pctNeg}}%;background:#e74c3c"></div></div></div>
    <div class="pbar"><div class="t">正面概率 ${{pctPos}}%</div>
      <div class="track"><div class="fill" style="width:${{pctPos}}%;background:#27ae60"></div></div></div>
    <h4>特征贡献（命中 ${{r.n_hit}} 个词表片段，按 |权重| 排序前 12）</h4>
    <table class="feat"><tr>${{feats}}</tr></table>
    <div class="note">解读：绿色片段（权重为正）把结果推向"正面"，红色片段（权重为负）推向"负面"。
      若未命中任何片段（n_hit=0），输出将接近偏置项的先验倾向。</div>`;
}}

function run() {{
  const txt = document.getElementById("txt").value.trim();
  if (!txt) {{ document.getElementById("out").innerHTML = "<div class='note'>请先输入评论文本。</div>"; return; }}
  render(txt);
}}
function tryText(t) {{
  document.getElementById("txt").value = t;
  render(t);
}}
console.log("standalone sentiment page {PAGE_VERSION}");
</script>
</body>
</html>"""

    OUT.write_text(html, encoding="utf-8")
    print(f"OK -> {OUT}  ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    build()
