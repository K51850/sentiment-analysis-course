# -*- coding: utf-8 -*-
"""
extract.py — 用 MediaPipe FaceLandmarker 从真人表情照片提取 52 个 ARKit blendshape，
与小灵 emotion.js 中的预设求差，生成校准报告。
"""
import os
import sys
import json
import glob

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = 'D:/workbuddy-node/mp-models/face_landmarker.task'  # 中文路径 MediaPipe C++ 打不开，放英文路径

# ── 小灵当前预设（与 js/emotion.js v2.0 保持一致，改动后需同步） ──
PRESETS = {
    'happy': {
        'mouthSmileLeft': 0.55, 'mouthSmileRight': 0.55,
        'cheekSquintLeft': 0.30, 'cheekSquintRight': 0.30,
        'browInnerUp': 0.12,
    },
    'angry': {
        'browDownLeft': 0.65, 'browDownRight': 0.65,
        'browInnerUp': 0.20,
        'noseSneerLeft': 0.35, 'noseSneerRight': 0.35,
        'eyeSquintLeft': 0.30, 'eyeSquintRight': 0.30,
        'mouthPressLeft': 0.35, 'mouthPressRight': 0.35,
        'mouthFrownLeft': 0.28, 'mouthFrownRight': 0.28,
    },
    'sad': {
        'browInnerUp': 0.75,
        'browDownLeft': 0.15, 'browDownRight': 0.15,
        'eyeLookDownLeft': 0.30, 'eyeLookDownRight': 0.30,
        'eyeSquintLeft': 0.18, 'eyeSquintRight': 0.18,
        'mouthFrownLeft': 0.50, 'mouthFrownRight': 0.50,
        'mouthShrugLower': 0.30,
    },
}

EMOTIONS = ['happy', 'angry', 'sad']


def main():
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        output_face_blendshapes=True,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    per_file = {}   # emotion -> [(filename, {key: score})]
    skipped = []
    for emo in EMOTIONS:
        rows = []
        for path in sorted(glob.glob(os.path.join(BASE, 'refs', emo, '*.jpg'))):
            # cv2.imread 在 Windows 上读不了中文路径，改用 fromfile+imdecode
            buf = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                skipped.append(path)
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = detector.detect(mp_img)
            if not res.face_blendshapes:
                skipped.append(path + ' (未检出人脸)')
                continue
            bs = {}
            for c in res.face_blendshapes[0]:
                if '_neutral' in c.category_name:
                    continue
                bs[c.category_name] = round(float(c.score), 3)
            rows.append((os.path.basename(path), bs))
        per_file[emo] = rows

    detector.close()

    # ── 按情绪求均值 ──
    avg = {}
    for emo in EMOTIONS:
        acc = {}
        for _, bs in per_file[emo]:
            for k, v in bs.items():
                acc.setdefault(k, []).append(v)
        avg[emo] = {k: sum(v) / len(v) for k, v in acc.items()}

    # ── 生成差值表 ──
    lines = []
    lines.append('# 微表情校准 · 真人参照差值报告\n')
    lines.append('数据源：Pexels 免版权真人表情照片（每档 6 张），MediaPipe FaceLandmarker（官方 float16 bundle，含 52 ARKit blendshape）逐图提取。\n')

    for emo in EMOTIONS:
        n = len(per_file[emo])
        lines.append(f'\n## {emo}（{n} 张样本）\n')
        if n == 0:
            lines.append('无有效样本，跳过。\n')
            continue
        lines.append('| 形态键 | 小灵现值 | 真人均值 | 差值 | 建议 |')
        lines.append('| --- | --- | --- | --- | --- |')
        pre = PRESETS[emo]
        for key in sorted(set(pre) | set(avg[emo])):
            cur = pre.get(key)
            real = avg[emo].get(key)
            if cur is None and real is not None and real >= 0.15:
                lines.append(f'| {key} | —（预设缺失） | {real:.2f} | — | 建议新增 |')
                continue
            if cur is None or real is None:
                continue
            d = real - cur
            mark = '' if abs(d) < 0.08 else ('↑' if d > 0 else '↓')
            sugg = f'{max(0.0, real):.2f}' if abs(d) >= 0.08 else '维持'
            lines.append(f'| {key} | {cur:.2f} | {real:.2f} | {d:+.2f} {mark} | {sugg} |')

    lines.append('\n## 备注\n')
    lines.append('- 差值 ≥ 0.08 视为显著偏差并给出建议值；0.08 以内视为「维持」。')
    lines.append('- `eyeLookDown` 系列（哀的视线）无法从正面照片校准（照片里视线朝镜头），保留手工值。')
    lines.append('- 真人均值代表「中等强度」的表情；小灵的预设是满强度基准且运行时会乘 intensity，采纳建议值时可整体保留 10~20% 余量。')
    lines.append('- 每张图的原始 52 键数值在 `blendshapes.json`，可直接在对比调参台里复用。\n')

    out_md = os.path.join(BASE, '差值报告.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    out_json = os.path.join(BASE, 'blendshapes.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump({'per_file': per_file, 'average': {e: {k: round(v, 3) for k, v in avg[e].items()} for e in EMOTIONS}},
                  f, ensure_ascii=False, indent=1)

    print(f'报告: {out_md}')
    print(f'原始数据: {out_json}')
    if skipped:
        print('跳过:', skipped)
    for emo in EMOTIONS:
        n = len(per_file[emo])
        if n:
            top = sorted(avg[emo].items(), key=lambda kv: -kv[1])[:6]
            print(f'{emo}({n}张) Top6: ' + ', '.join(f'{k}={v:.2f}' for k, v in top))


if __name__ == '__main__':
    sys.exit(main())
