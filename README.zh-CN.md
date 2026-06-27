<div align="right">

[English](README.md) | 简体中文

</div>

<div align="center">
  <h1>Euterpe ML</h1>
  <p><strong>仅凭音符结构推断喵斯快跑谱面难度定数的模型。</strong></p>
</div>

<div align="center">

![License](https://img.shields.io/badge/license-AGPL--3.0-8b5cf6?style=flat&labelColor=1f2937)
![Python](https://img.shields.io/badge/python-3.12-3776ab?style=flat&labelColor=1f2937)
![Model](https://img.shields.io/badge/model-XGBoost-f59e0b?style=flat&labelColor=1f2937)

</div>

</br>

## 🎯 这是什么

Euterpe ML 把谱面难度定数当作一个**回归问题**来预测，**只使用谱面的音符结构数据**——每个音符的时间、轨道、类型与长按信息。它刻意忽略音频、封面、曲名与谱师名、谱师标注的整数等级，以及音符的视觉大小。难度被视为*双手需要做什么*的属性，而非呈现方式的属性。

## 🧠 原理

一张谱面是一串带时间戳的音符事件。流水线把这串事件转成一个定宽数值特征向量，再用梯度提升回归器把向量映射到难度定数。几个关键的建模思想：

- **把密度看作分布，而非平均值。** 单一的"每秒音符数（NPS）"过于粗糙。密度在滑动窗口（1s / 2s / 5s / 10s）内度量，并保留其*百分位画像*（p50…p99、最大值、标准差）——一张谱面最难的那 5% 时间，比它的均值更能说明问题。
- **模式相对于谱面自身的基线。** 绝对阈值无法跨速度迁移。连打、交互、夹击、长按/连打交叠、节奏不规则等模式，都是在毫秒级事件聚类之后、相对于每张谱面自身的节奏基线来判定的。
- **融合优先于裸信号。** 单纯的模式计数很弱。模式被*融合*进它所发生的时间窗口、局部密度与局部熵之后，才喂给模型。
- **压缩的难度维度。** 最后一代特征不给模型任何裸信号——每个窗口只给若干个融合后的标量*难度维度*，迫使回归器从压缩后的"意图"去推理，而不是去记忆表层计数。

评估采用**按歌曲分组的交叉验证**：同一首歌的所有谱面一起被留出，因此报告的误差反映的是模型从未见过的歌曲上的表现。

## 🧩 特征设计

每张谱面都会计算三代相互独立、彼此互补的特征并拼接在一起：

| 模块 | 代次 | 思路 |
|------|------|------|
| `features.py` | **v1 — 复合 NPS 叠加**（约 96 维）| 跨多个时间尺度的窗口密度百分位统计、基础结构统计、模式比率，以及工程化的交互项（如连打压力、峰值比）。 |
| `features_pattern.py` | **v2 — 基线相对的模式结构**（8 层）| 音符分类 → 裁剪、3ms 事件聚类与节奏基线 → 基于优先级、互斥的模式标记 → 夹击 / 长按-连打 / 不规则性检测 → 窗口化的*模式 × 密度 × 熵*融合。 |
| `features_god.py` | **v3 — 压缩的难度维度** | 在每个窗口里把一切坍缩成少数几个融合标量——*速度压力*、*复杂度*、*阅读负荷*、*体力消耗*，以及统一的*总强度*——再取其百分位。不向模型暴露任何裸密度 / 熵 / 模式数值。 |

非可打音符（视觉特效、动画）会被过滤；收集品不计入难度、仅单独计数；特殊音符类型（齿轮、幽灵、连打、长按）各有专门处理。

## 📂 结构

| 路径 | 用途 |
|------|------|
| `odin_parser.py`、`mdcp_parser.py`、`bms_parser.py` | 将谱面容器格式解码为统一的音符事件表示。 |
| `features.py`、`features_pattern.py`、`features_god.py` | 上述三代特征。 |
| `build_unified_dataset.py` | 将解码后的谱面装配成单一带标签的特征矩阵。 |
| `train.py` | 用分组交叉验证训练梯度提升回归器并导出模型。 |
| `predict.py` | 载入已训练模型，为一张谱面提取特征，返回难度预测与结构分析。 |

## 🗃️ 数据

本仓库包含完整的建模代码，但**不含任何谱面数据**。原始训练资料不在其中，也无法在此提供。若您希望亲自复现模型，需自行通过正规渠道获取合适的训练资料，并放到流水线预期的位置——代码已经清楚地表明了这些数据应有的形态。

## 📜 许可证

本项目采用 [GNU Affero 通用公共许可证 v3.0](LICENSE)。

<details>
<summary><b>第三方声明</b></summary>

</br>

| 库 | 许可证 |
|----|--------|
| [NumPy](https://github.com/numpy/numpy) | [BSD-3-Clause](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| [pandas](https://github.com/pandas-dev/pandas) | [BSD-3-Clause](https://github.com/pandas-dev/pandas/blob/main/LICENSE) |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | [BSD-3-Clause](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| [XGBoost](https://github.com/dmlc/xgboost) | [Apache-2.0](https://github.com/dmlc/xgboost/blob/master/LICENSE) |

</details>
