# 中文评论情感分析（软件工程课程设计 · 算法类项目）

面向酒店/商品评论文本的情感倾向自动识别：完成数据整理与清洗、分词去噪编码等预处理，
以 **TF-IDF + SVM** 为传统机器学习基线，实现并对比 **TextCNN / LSTM / BiLSTM / GRU / BERT**
等深度学习模型，采用 Accuracy、Precision、Recall、F1（含 Macro-F1）、AUC 评价。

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

## 复现步骤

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
