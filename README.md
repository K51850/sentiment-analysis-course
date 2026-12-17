# 中文评论情感分析（软件工程课程设计 · 算法类项目）

## 三分类实验基线（2026-12-10）

当前默认网页已支持 **负面 / 正面 / 中性**，固定编号为 **0 / 1 / 2**，原有二分类实验保留在 `/legacy`。
运行 `run.bat` 后打开 http://127.0.0.1:8765 ，不要直接双击 HTML。
新模型的训练数据、词表、权重、评估均位于独立的 `ternary` 子目录，不覆盖旧二分类结果。

功能包括单条及逐句分析、完整长文本分段、批量三类统计、CSV 真实标签导入、逐模型展开、误判筛选与导出。
中性由真正的三分类输出决定，不使用“正面得分约 0.5 就是中性”的规则。
五模型投票 2/2/1 时显示待复核；纯标点、表情、数字等没有可用文字的输入不计为中性，也不计入准确率分母。

### 数据与标注

- 原 ChnSentiCorp：保留原有评论标签与划分。
- [CPED](https://github.com/scutcyr/CPED)：使用原始 negative / positive / neutral 标注，固定提交 `1e4b81c28a123f22387e06664f37e5dc9322380f`；原始论文 https://arxiv.org/abs/2205.14727 。
- 保留官方训练、验证、测试划分，移除规范化后跨集合重复文本及标签冲突；CPED 每类最多抽取训练 3000、验证 400、测试 800 条，随机种子 42。
- 合并后训练 17,233、验证 2,039、测试 3,209 条；中性分别为 3,000、400、800 条。数据指纹、原文件指纹、统计、来源限制见 `data/processed/ternary/manifest.json`。
- CPED 标注使用对话/影音上下文，本项目只输入单条文本；中性全部来自 CPED，存在来源和文体混淆，不代表已经验证通知、新闻等任意场景。
- `data/annotation/neutral_candidates_review.csv` 中的 40 条通知、说明、普通问句、新闻陈述、情感词引用例句是助手编写的**待人工复核候选**，未用于训练或正式指标。标注步骤见同目录 `标注说明.txt`。

### 本次实际评估

| 模型 | 测试准确率 | Macro-F1 | 中性 F1 |
|---|---:|---:|---:|
| 字符 SVM | 52.70% | 44.06% | 13.19% |
| TextCNN | 49.17% | 49.26% | 43.44% |
| LSTM | 47.52% | 47.56% | 47.19% |
| BiLSTM | 48.80% | 48.93% | 47.06% |
| GRU | 48.83% | 48.99% | 46.01% |

多数投票准确率 48.68%，92 条并列计为未判对。该基线效果有限，不能宣称已可靠支持任意文本。
完整各类 Precision/Recall/F1、混淆矩阵、分来源指标、训练曲线和耗时见 `results/ternary/metrics.json`；逐条预测见同目录 `preds_*.json`。
分来源 Macro-F1 固定按三类计算，ChnSentiCorp 没有中性参考样本。历史二分类与此处数据不同，不直接比较。

### 复现三分类

```powershell
# 首次获取原始 CPED（仓库根目录运行）
git clone --depth 1 --filter=blob:none --sparse https://github.com/scutcyr/CPED.git data/raw/cped
git -C data/raw/cped fetch origin 1e4b81c28a123f22387e06664f37e5dc9322380f
git -C data/raw/cped checkout 1e4b81c28a123f22387e06664f37e5dc9322380f
git -C data/raw/cped sparse-checkout set data/CPED
.venv/Scripts/python src/prepare_ternary.py
.venv/Scripts/python src/train_ternary.py --epochs 5
.venv/Scripts/python scripts/make_ternary_review.py
.venv/Scripts/python -m unittest discover -s test -p test_ternary.py -v
node test/test_ternary_ui.js
```

深度模型采用 64 维字符嵌入、64 维循环隐状态（TextCNN 为 64 个卷积通道）、加权交叉熵，最多 5 轮，验证集 Macro-F1 连续 2 轮不提升早停。词表只由训练集生成。
训练使用前 192 字符；推理对全文按 192 字符分段并按长度加权，SVM 使用全文；正式测试使用相同推理路径。长文本加权可能淡化局部转折，可用逐句分析检查。
SVM 用三折训练集内校准，特征拟合也在对应训练折内完成。其余神经网络 softmax 分数未做概率校准，不应解释为判断正确率。
本机训练完成的权重保存在 `results/checkpoints/ternary`（被 Git 忽略）。复制项目时应带上该目录，或按上面命令重训。重训期间不要同时运行服务，完成后重新启动以加载新权重。

### 导入标签与测试文件

CSV 两列 `text,label`，支持负面/正面/中性、negative/positive/neutral、0/1/2。不要使用其他数据集的编号而不映射。
修改文本会解除标签绑定；非法标签、数量不一致、超出条数限制会报错，不静默丢行。
`test/08_三分类真实标注测试集_30条.csv` 来自独立测试集原标注，每类 10 条；`test/07_中性专项候选_无人工标签.txt` 为待复核例句，仅测试展示，不报告正式准确率。

以下为历史二分类说明。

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
