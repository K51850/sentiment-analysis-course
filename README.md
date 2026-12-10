# 中文情感分析（软件工程课程设计 · 算法类项目）

面向**评论与社交媒体**文本的情感倾向自动识别，输出 **正面 / 负面 / 中性** 三类。
完成数据整理与清洗、分词去噪编码等预处理，以 **TF-IDF + SVM / LR / NB / MLP** 为传统基线，
实现并对比 **TextCNN / LSTM / BiLSTM / GRU** 四个深度模型，共 10 个模型统一评测，
采用 Accuracy、Macro-F1、三类 P/R/F1 与混淆矩阵评价。

> **当前版本 v2.0 为三分类**。二分类（ChnSentiCorp 酒店评论，809 条测试集，BERT 最优 0.9283）
> 的完整结果保留在 `results/binary_backup/`，可作为「二分类 vs 三分类」的对照材料。

## 三分类结果（测试集 2,976 条）

| 模型 | Accuracy | Macro-F1 | 负面 F1 | 正面 F1 | 中性 F1 |
|---|---|---|---|---|---|
| **TF-IDF(字符)+SVM** | **0.9032** | **0.9031** | 0.8966 | 0.9039 | 0.9089 |
| TF-IDF(字符)+LogReg | 0.9029 | 0.9028 | 0.8984 | 0.9004 | 0.9096 |
| TF-IDF(词)+SVM | 0.8905 | 0.8904 | 0.8856 | 0.8890 | 0.8966 |
| TF-IDF(词)+LogReg | 0.8884 | 0.8883 | 0.8827 | 0.8859 | 0.8964 |
| BiLSTM | 0.8525 | 0.8515 | 0.8881 | 0.8105 | 0.8560 |
| TextCNN | 0.8495 | 0.8493 | 0.8809 | 0.8120 | 0.8550 |
| LSTM | 0.8471 | 0.8461 | 0.8817 | 0.7987 | 0.8578 |
| GRU | 0.8417 | 0.8413 | 0.8814 | 0.8013 | 0.8410 |
| TF-IDF(词)+MLP | 0.8101 | 0.8101 | 0.8334 | 0.7894 | 0.8075 |
| TF-IDF(词)+NB | 0.7517 | 0.7489 | 0.7676 | 0.7801 | 0.6989 |

分域看：社交媒体 2,271 条 Acc 0.9102，评论 705 条 Acc 0.8809（均以字符级 SVM 计）。

**已知局限（写进报告比藏着好）**：中性样本 100% 来自微博 `none` 标注，平均 27 字，
正负样本 57~64 字，模型因此学到"短句偏中性"的捷径——把评论/客服风格的域外短句喂进去，
会大量判中性。压低中性概率能让中性判定变少，但域内 Acc 会从 0.9032 掉到 0.87~0.89，
说明根因是数据分布而非决策阈值。

## 项目结构

```
情感分析/
├── data/
│   ├── raw/                # ChnSentiCorp 原始数据(arrow) + 中文停用词表
│   └── processed/          # 清洗/分词后的 dataset.csv、词表 vocab.json、统计 data_stats.json
├── src/
│   ├── config.py           # 全部路径与超参数
│   ├── prepare_data.py     # 数据整理：清洗、去重、分词、统计
│   ├── preprocess.py       # 文本预处理：去噪、jieba分词、停用词、词表、编码
│   ├── train_ml.py         # 传统机器学习基线（TF-IDF + SVM/LR/NB，词级+字符级）
│   ├── train_dl.py         # TextCNN / LSTM / BiLSTM / GRU 训练（早停、曲线记录）
│   ├── train_bert.py       # BERT 微调（bert-base-chinese）
│   ├── evaluate.py         # 统一评价指标与预测明细落盘
│   ├── visualize.py        # 全部实验图表生成
│   ├── predict.py          # 推理演示 CLI（答辩演示用）
│   └── models/             # TextCNN、RNN(LSTM/BiLSTM/GRU) 模型定义
├── results/
│   ├── metrics.json        # 所有模型的实验指标（单一事实来源）
│   ├── history_*.json      # 训练曲线数据
│   ├── preds_*.json        # 各模型测试集预测明细（错误分析用）
│   ├── checkpoints/        # 训练好的模型权重
│   └── figures/            # 实验图表 png
└── docs/                   # 算法设计文档 / 算法实验报告 / 项目总结报告
```

## 三分类复现步骤

```bash
pip install -r requirements.txt

# 1. 生成 dataset3.csv（清洗 + 分词）与 vocab3.json（仅训练集）
python scripts/prepare_data3.py

# 2. 传统模型（约 1.5 分钟，产出 results/general_models/*.joblib）
python scripts/train_trad3.py

# 3. 深度模型三分类（4 个模型，CPU 约 20 分钟，产出 results/three/checkpoints/*.pt）
python src/train_dl3.py --all

# 4. 合并指标 + 错误样例
python scripts/build_metrics3.py

# 5. 生成图表（results/three/figures/）
python scripts/visualize3.py

# 6. 启动网页（http://127.0.0.1:8765）
python src/demo_server3.py
```

> `results/three/checkpoints/` 与 `results/general_models/tfidf_mlp.joblib` 未入库（体积原因），
> 按上面第 2、3 步重跑即可重建，约 20 分钟。

## 二分类版本（对照用）

二分类的完整结果在 `results/binary_backup/`，原训练脚本仍保留：

```bash
python src/prepare_data.py      # ChnSentiCorp 三划分 + 全局去重（12,000 → 9,881）
python src/train_ml.py          # 5 个传统模型
python src/train_dl.py --all    # 4 个深度模型
python src/train_bert.py        # BERT 微调（CPU 约 18 小时，可选）
```

## 原复现步骤（二分类）

```bash
pip install -r requirements.txt

# 1. 数据整理与预处理
python src/prepare_data.py

# 2. 传统机器学习基线
python src/train_ml.py

# 3. 深度学习模型（可 --model textcnn|lstm|bilstm|gru 单跑）
python src/train_dl.py --all

# 4. BERT 微调（CPU 下默认抽样 4800 条训练 2 轮；GPU 全量请改 config.py）
python src/train_bert.py

# 5. 汇总图表
python src/visualize.py

# 6. 单条文本演示
python src/predict.py --model=bilstm "这家酒店位置很好，服务也热情"
```

## 数据集

ChnSentiCorp（中英文酒店/商品评论，二分类），train 9600 / valid 1200 / test 1200。
清洗去重后 train 8233 / valid 839 / test 809（去除 2117 条重复及 1 条超短文本，避免数据泄漏）。

## 实验结论（详见 docs/算法实验报告.md）

- 基线 TF-IDF(word 1-2gram)+SVM：Acc 0.8999 / F1 0.9145
- 字符级 TF-IDF(1-3gram)+SVM：Acc 0.9209 / F1 0.9322（最强传统方法）
- TextCNN：Acc 0.9023 / F1 0.9175；BiLSTM：Acc 0.8888 / F1 0.9080
- BERT（bert-base-chinese 微调）：见 results/metrics.json

# 通用数据集工作台（v3.0）
启动: python src/workbench_server.py  → http://127.0.0.1:8766
功能: 上传任意CSV/JSON/TXT数据集，自动识别文本列/标签列，训练6种模型并对比指标与预测结果，支持导出CSV。

# 通用三分类工作台 v4.0
启动: python src/workbench_server.py → http://127.0.0.1:8766
默认内置多领域三分类模型(评论+社交媒体,正/负/中,6模型对比),打开即可分析任意文本。
数据集: scripts/build_general_dataset.py → data/processed/dataset_general.csv
重训: scripts/train_general.py → results/general_models/*.joblib
