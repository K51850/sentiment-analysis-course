"""调用本地演示服务批量预测，生成带网页实际结果的对照表。"""
import json
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
src = BASE / "网页批量测试文本_新增60条.txt"
texts = [l.strip() for l in open(src, encoding="utf-8") if l.strip()]

body = json.dumps({"texts": texts}).encode()
req = urllib.request.Request(
    "http://127.0.0.1:8765/api/batch",
    data=body,
    headers={"Content-Type": "application/json"},
)
r = json.load(urllib.request.urlopen(req, timeout=120))

lines = [
    "# 网页批量测试案例 — 实测结果对照",
    "",
    "服务：`http://127.0.0.1:8765`，10 个模型投票，consensus=网页显示的最终情感。",
    f"本批 {len(texts)} 条；网页判定分布：" +
    "、".join(f"{k} {v}" for k, v in [("正面", sum(i['consensus']=='正面' for i in r['items'])),
                                    ("负面", sum(i['consensus']=='负面' for i in r['items'])),
                                    ("中性", sum(i['consensus']=='中性' for i in r['items'])),
                                    ("分歧", sum(i['consensus']=='分歧' for i in r['items']))]) + "。",
    "",
    "| # | 文本 | 网页判定 | 投票(正/负/中) | 一致模型数 | 平均正面概率 |",
    "|---:|---|---|---:|---:|---:|",
]
for n, it in enumerate(r["items"], 1):
    mp = it["mean_probs"]
    v = it["votes"]
    lines.append(
        f"| {n} | {it['text']} | {it['consensus']} | "
        f"{v.get('正面',0)}/{v.get('负面',0)}/{v.get('中性',0)} | "
        f"{it['agree']}/10 | {mp['正面']:.3f} |"
    )

out = BASE / "网页批量测试文本_新增60条_结果对照.md"
out.write_text("\n".join(lines), encoding="utf-8")
print("写入:", out)
print("判定分布: 正面", sum(i['consensus']=='正面' for i in r['items']),
      "负面", sum(i['consensus']=='负面' for i in r['items']),
      "中性", sum(i['consensus']=='中性' for i in r['items']),
      "分歧", sum(i['consensus']=='分歧' for i in r['items']))
