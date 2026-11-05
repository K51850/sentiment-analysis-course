"""把生成的实验图表插入 docx 的占位符位置（占位符文本随后删除）。

用法:
    D:/python/python.exe insert_figs.py
"""
import json
import subprocess
import sys
from pathlib import Path

EDSDK = Path("D:/Users/瞿怡灵/AppData/Local/Programs/WorkBuddy/resources/app.asar.unpacked/"
             "resources/plugins/workbuddy-builtin/skills/workbuddy-local-office-edit/edsdk.py")
ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
FIGS = ROOT / "results" / "figures"

DOC_FIGS = {
    "算法设计文档.docx": {1: ("algo_flow.png", "情感分析算法总体流程"),
                       2: ("model_structures.png", "三类深度学习模型结构")},
    "算法实验报告.docx": {1: ("data_overview.png", "数据集统计与分布总览"),
                       2: ("model_comparison.png", "各模型测试集性能对比"),
                       3: ("metric_detail.png", "AUC 与主要指标对比"),
                       4: ("confusion_matrices.png", "各模型测试集混淆矩阵"),
                       5: ("training_curves.png", "深度学习模型训练曲线")},
}
MAX_W = 620  # A4 可用宽度约 620px @96DPI


def run(*args, timeout=180):
    r = subprocess.run([sys.executable, str(EDSDK), *args],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr


def jcall(tool, **params):
    args = ["call", tool]
    for k, v in params.items():
        args.append(f"{k}={json.dumps(v, ensure_ascii=False)}" if isinstance(v, (dict, list)) else f"{k}={v}")
    out = run(*args)
    try:
        return json.loads(out.strip().splitlines()[-1])
    except Exception:
        return {"_raw": out[-400:]}


def insert_figures(docx_path: Path, figs: dict):
    print(f"\n== {docx_path.name} ==")
    out = run("call", "open_file", f"file_path={docx_path.as_posix()}", "wait=true")
    print(" open:", out.strip()[:150])
    fid = docx_path.as_posix()  # 后台 open_file 的 file_id 即路径字符串

    for n, (png, title) in figs.items():
        ph = f"【图{n}占位：{title}】"
        found = jcall("doc_find", file_id=fid, text=ph)
        locations = found.get("locations") if isinstance(found, dict) else None
        if not locations:
            print(f" 图{n}: 未找到占位符（{str(found)[:150]}）")
            continue
        m = locations[0]
        begin, end = m["begin"], m["end"]

        # 1) 在占位符位置插入图片（限宽等比）
        img = jcall("doc_insert_image", file_id=fid, idx=begin,
                    image_path=str(FIGS / png), w=MAX_W)
        if "error" in json.dumps(img)[:80].lower():
            print(f" 图{n}: 插入失败 {img}")
            continue

        # 2) 插入后坐标偏移，重新查找占位符并删除文本
        found2 = jcall("doc_find", file_id=fid, text=ph)
        loc2 = (found2.get("locations") or [None])[0]
        if loc2:
            jcall("doc_replace_text", file_id=fid, text="",
                  ranges=[{"begin": loc2["begin"], "end": loc2["end"]}])
        print(f" 图{n}: 已插入 {png}")

    # 保存并关闭，释放编辑器槽位
    print(" save:", run("call", "save_file", f"file_id={fid}", timeout=180).strip()[:120])
    run("call", "close_file", f"file_id={fid}")
    print(" done")


if __name__ == "__main__":
    for name, figs in DOC_FIGS.items():
        p = DOCS / name
        if p.exists():
            insert_figures(p, figs)
