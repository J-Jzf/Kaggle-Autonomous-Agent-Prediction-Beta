# Adaptive ROC-AUC Prediction Agent

## 1. 项目是什么

这是一个面向未知二分类表格数据集的自动建模 Agent。

初始提交于 Kaggle [`Autonomous Agent Prediction (Beta)`](https://www.kaggle.com/competitions/autonomous-agent-prediction-beta/overview) 竞赛。

项目目录：
```text
kaggle-prediction
├─ .git/                                  # Git 本地版本控制信息
├─ .pytest_cache/                         # pytest 测试缓存（不上传）
├─ autonomous-agent-prediction-beta/      # 项目主体
│  ├─ data/                               # 训练数据，来自 Kaggle 提供
│  │  ├─ train_01/ ～ train_16/           # 16 份训练数据分片
│  ├─ kaggle-kaggle-skill/                # Kaggle 相关技能包，来自 Kaggle 提供
│  │  ├─ resources/                       # 技能包资源文件
│  │  └─ scripts/                         # 技能包辅助脚本
│  ├─ submissions/                        # 最终提交方案
│  │  └─ 03.2prohyponly/                  # ★ 最终提交内容：唯一需要上传的 submissions 子目录
│  │     ├─ config/                       # 最终方案配置
│  │     ├─ prompts/                      # Agent 提示词
│  │     ├─ skills/                       # Agent 技能定义
│  │     │  ├─ adaptive-modeling/         # 自适应建模技能及脚本
│  │     │  └─ structured-eda/            # 结构化探索分析技能及脚本
│  │     ├─ tools/                        # Agent 可调用工具、subagent
│  │     ├─ agent.yaml                    # Agent 主配置
│  │     ├─ quick.yaml                    # 快速运行配置
│  │     ├─ README.md                     # 最终方案说明
│  │     └─ submission.zip                # 最终提交压缩包
│  ├─ wheels/                             # 离线安装用 Python 依赖包，来自 Kaggle 提供
│  ├─ .env.example                        # 环境变量模板
│  ├─ .gitignore                          # Git 忽略规则
│  ├─ models.yaml                         # 模型配置，来自 Kaggle 提供
│  ├─ requirements.txt                    # Python 依赖清单，来自 Kaggle 提供
│  └─ run_local_eval.py                   # 本地评估脚本，来自 Kaggle 提供
├─ tests/                                 # 项目测试代码
│  ├─ test_agent_layout.py                # Agent 目录结构测试
│  ├─ test_feature_engineering.py         # 特征工程测试
│  ├─ test_model_search.py                # 模型搜索测试
│  ├─ test_modeling_smoke.py              # 建模冒烟测试
│  ├─ test_offline_evaluator.py           # 离线评估测试
│  └─ test_submission_contract.py         # 提交规范测试
└─ data_download.py                       # 数据下载脚本
```

所有内容都会在 Kaggle 的 Docker image 中运行，仅有 cpu。

项目的目标是：

1. 先快速生成一个可以提交的保底预测；
2. 自动分析当前数据集的规模、字段类型、缺失、类别分布、信号和 train/test 漂移；
3. 根据数据画像选择适合的模型路线；
4. 为这条路线准备相应的预处理结果；
5. 用验证集或交叉验证比较多个候选模型；
6. 只对候选阶段表现较好的模型进行更完整的最终训练；
7. 提交最终候选；
8. 在保留已有提交作为保底的前提下，利用剩余时间进行受控的持续优化；
9. 根据公开 ROC-AUC 选择最终提交 ID。

这个项目的核心思想是：

> 让 LLM 负责流程控制，让已经写好的 Python 脚本负责数据分析、预处理、训练和文件生成。

LLM 并不是直接编写模型代码，而是按照 prompt 调用不同阶段的脚本，读取脚本输出的 manifest，并把流程推进到下一阶段。

### 1.1 整体九阶段流程

整个链路固定为：

```text
Quick → EDA → route → preprocess → Probe → Finalist → submit → continuous_optimize → select
```

#### 1. Quick：最早的保底提交

Quick 先生成按照训练集正类比例预测的合法 CSV，再尝试轻量 CatBoost，失败时尝试
HistGradientBoosting；两者都失败仍保留类别先验。它会立刻提交，因而后续流程即使失败也已有一份合法公榜结果。Quick 不参与后续 Probe 排名。

#### 2. EDA：建立数据画像

EDA 结构化分析 train/test 的规模、目标比例、字段类型、缺失、常量、高基数、疑似 ID、重复、数值偏度和单变量信号、类别稀有度、train/test 漂移、对抗验证，以及简单 Logistic、HistGB、Spline probe 的信号。结果写入 `eda_profile.json`，供首轮 route 和持续优化读取。

#### 3. Route：首轮按 EDA 规则选模型路线

首轮不是由 LLM 自由选模型，而是由 `route_from_eda.py` 根据 EDA 规则选择：文本/高基数优先稀疏 Logistic，类别主导优先 CatBoost、分类 LightGBM、Target-LGBM，大型数值表优先 LightGBM、XGBoost、HistGB，小型数值表优先 Logistic、GAM、BF-SVM，混合表优先 CatBoost、LightGBM、RSFC-lite。它再按路线补充候选，首轮最多保留 8 个模型，并固定模型到预处理器的映射、Probe 划分方式、Finalist 折数和最多 4 个 Finalist 模型。

#### 4. Preprocess：准备路由需要的特征表示

只运行 Route 实际需要的预处理器。基础特征工程包括日期拆分与周期编码、频次/计数变换、分箱、低基数数值类别视图、偏度变换、行统计量和 EDA 排名交互；然后按模型需要生成 `native_tree`、`tree_matrix`、`dense_robust`、`smooth_numeric` 或 `sparse_text` 表示。模型不能任意更换为不兼容的预处理器。

#### 5. Probe：快速比较模型和固定参数

首轮 Probe 对 Route 选出的至多 8 个模型，各跑 1 组 baseline 参数。不同模型最多 4 个一批并行训练；同一模型的参数配置和各折仍串行执行。大数据通常用一次分层 holdout，其他情况用两折交叉验证；每组记录平均 AUC、各折 AUC、标准差和 `robust_score = mean_auc - 0.35 × fold_std`。按稳定性取 baseline 最好的前 6 个模型，每个再跑 2 组固定参数变体，所以最多约 20 组 Probe 参数试验。每个模型只保留自己的最佳参数，再按稳定性排序，最多前 4 个模型进入 Finalist。

#### 6. Finalist：完整交叉验证和候选融合

每个入选模型用完整 2/4/5 折交叉验证跑当前参数和两组局部变体，即每模型 3 组、最多 12 组训练。不同 Finalist 模型最多 4 个一批并行训练；同一模型的参数配置和各折仍串行执行。它保留每个模型自己的最佳配置，再额外保留全局 OOF 最好的两组不同配置，去重后通常得到 4～6 个单模型候选。若至少两个候选成功，则将其预测转为 rank 并生成等权 `rank blend`；每个候选和 blend 都保存 OOF AUC、折间波动和可提交 CSV。

#### 7. Submit：提交首轮完整候选

除最早的 Quick 外，Finalist 阶段还会提交至多两个单模型候选，以及存在时的一份 rank blend；没有融合时则至多提交三个单模型候选。因此首轮保底是 Quick 加上完整的特征工程、Probe、Finalist 和融合结果，而不是只有 Quick。

#### 8. Continuous Optimize：在独立工作区只优化超参数

只有已有成功提交时才启动。它在比赛容器 `/work/` 中创建可修改的 `continuous_opt_workspace`、初始为首轮完整流程副本的 `continuous_opt_best`、冻结每轮结果的`continuous_opt_trials`，以及保存首轮和全部后续试验信息的 `continuous_opt_history.json`。原始项目文件不会被修改。

每轮开始前，LLM 必须完整阅读实验历史和 `get_status()` 的公榜历史，再参考首轮 Finalist 的参数与 OOF 结果设计一个超参数假设。持续优化固定使用首轮 Finalist 选出的**恰好 4 个模型**，不重新选模型、不修改特征工程、不重新运行 Probe，也不修改 Finalist 保留配置或 rank blend 规则。LLM 只能在工作区 `modeling.py` 的 `get_param_configs()` 中调整这 4 个模型的有界超参数组合，并在 `experiment_plan.json` 记录非空的 `model_parameter_changes`；`feature_changes` 和 `model_selection_changes` 必须为空。

随后复用首轮已经生成的预处理产物，跳过 preprocess 和 Probe，只对固定的 4 个 Finalist 模型重新执行 `train_finalists.py`，生成同一套 Finalist 候选和等权 rank blend。不同模型最多 4 个并行训练，同一模型内部参数组合和交叉验证折仍串行。本轮的超参数计划、固定模型、Finalist 参数/OOF、融合和失败信息会写入历史；LLM 最多提交两份本轮候选。

只有新候选的公开榜分数**严格超过**当前历史最佳分数，才 snapshot 当前工作区为新的 best。分数相等、下降、缺失或训练失败都会 restore 到 best，因此首轮完整流程会一直保底，直至后续公榜真正超过它。

剩余少于 12 分钟时不再开启新的超参数 Finalist 试验，少于 5 分钟立即停止。

#### 9. Select：从全部提交中最终选择

最后不再训练或生成 CSV。选择阶段读取 Quick、首轮 Finalist/blend 和持续优化提交的全部成功 submission ID 与公开 ROC-AUC，从中选择公开榜最好的一个或两个 ID 交给 `select_submission()`。持续优化失败不会删除、覆盖或替代首轮保底提交。

---

## 2. 项目结构

以下是对 submission 文件夹中内容的解释。

```text
submission/
├── agent.yaml                         # 总体顺序编排
├── quick.yaml                         # 快速保底阶段的 Agent 配置
├── tools/                             # 其他阶段的 Agent 配置
│   ├── eda.yaml
│   ├── route.yaml
│   ├── preprocess.yaml
│   ├── probe.yaml
│   ├── finalist.yaml
│   ├── submit.yaml
│   ├── continuous_optimize.yaml
│   └── select.yaml
├── prompts/                           # 各阶段给 LLM 的执行规则
├── config/                            # 采样相关配置
└── skills/
    ├── structured-eda/                # 结构化 EDA
    │   ├── SKILL.md
    │   └── scripts/
    └── adaptive-modeling/             # 预处理、Probe、Finalist 和提交文件生成
        ├── SKILL.md
        └── scripts/
```

阅读这个项目时，可以按照下面的顺序：

```text
agent.yaml
    → prompts/*.md
    → skills/*/SKILL.md
    → skills/*/scripts/*.py
    → *_MANIFEST
    → 下一阶段读取的 json/csv/pkl/npy/npz 文件
```

各类文件的作用不同：

| 文件类型 | 作用 |
|---|---|
| `agent.yaml` | 决定所有 Agent 阶段的执行顺序 |
| `tools/*.yaml` | 定义每个阶段使用的 LLM、工具和 Skill |
| `prompts/*.md` | 规定当前阶段必须完成的动作 |
| `SKILL.md` | 说明 Skill 的用途、脚本目录和使用约束 |
| `references/*` | 解释路由规则或预处理接口契约 |
| `scripts/*.py` | 执行真正的数据分析、预处理和模型训练 |
| `*_MANIFEST` | 向 LLM 汇报某阶段结果，并给下一阶段提供路径或计划 |

### 2.1 Tool 和 Skill 的声明式注册

这个项目使用 `adk-submission` 的声明式 YAML 配置，不使用 Python 代码中的
`@tool`、`bind_tools()` 或 `tools=[some_function]` 来注册工具。编译器和评测 harness 会把 YAML 中的名字解析到外部维护的闭合注册表：

```text
YAML
    ↓
adk-submission 编译器
    ↓
ToolRegistry / SkillRegistry / ModelRegistry
    ↓
运行时 Agent 和可调用工具
```

#### Tool 注册

例如 `tools/probe.yaml` 中的：

```yaml
tools:
  - get_status
  - run_command
```

表示把外部 `ToolRegistry` 中名为 `get_status` 和 `run_command` 的工具绑定到这个 `LlmAgent`。这里的 YAML 只声明工具名称；工具的函数签名和实际实现由评测 harness 提供，不在本提交目录中。`submit_predictions`、`select_submission` 等工具也是同样的机制。

#### Agent 工作流注册

根目录的 `agent.yaml` 注册的是 Agent 工作流，而不是 Python 工具：

```yaml
sub_agents:
  - config_path: tools/probe.yaml
  - config_path: tools/finalist.yaml
```

`config_path` 指向另一个 Agent 配置。根配置使用 `SequentialAgent` 时，这些子 Agent 会按顺序运行；每个子 Agent 自己的 `tools:` 字段决定它能调用哪些外部工具。

#### Skill 注册

`tools/*.yaml` 中的：

```yaml
skills:
  - skills/adaptive-modeling
```

表示加载这个相对路径下的 Skill 目录。编译器和 harness 会读取：

```text
skills/adaptive-modeling/SKILL.md
skills/adaptive-modeling/scripts/*.py
skills/adaptive-modeling/references/*
```

其中 `SKILL.md` 的 frontmatter 提供：

```yaml
---
name: adaptive-modeling
description: ...
---
```

`name` 用于 Skill 身份和目录校验，`description` 用于帮助 LLM 理解该 Skill 适合什么任务，正文则说明脚本、输入、输出和使用顺序。Skill 脚本不是通过 `tools:` 逐个写成 Python 函数，而是由 Skill 机制暴露给运行时；本项目的 prompt 使用 `run_skill_script(...)` 调用这些已加载的脚本。

当前项目是显式绑定 Skill，而不是从所有 Skill 中动态搜索：`skills:` 已经决定某个
Agent 可用哪些 Skill。`name` 和 `description` 会辅助 LLM 判断何时使用，但项目中没有另一个 `select_skill_by_description()` 的运行时注册函数。

因此，项目内的连接关系是：

```text
agent.yaml
    → tools/*.yaml 中的 tools 和 skills
    → 外部 ToolRegistry / SkillRegistry 解析
    → SKILL.md 提供说明，scripts/*.py 提供执行内容
    → prompt 要求调用对应工具或 Skill 脚本
```

真正的 Registry、YAML 编译器和工具实现位于外部 `adk-submission`/评测 harness；本项目只保存声明式配置、Skill manifest、Prompt 和可执行脚本。

---

## 3. Agent 的总体编排

根配置 `agent.yaml` 使用 `SequentialAgent`，按照固定顺序运行 9 个阶段：

```mermaid
flowchart TD
    A["1. Quick 保底提交"] --> B["2. 结构化 EDA"]
    B --> C["3. 根据 EDA 生成建模路线"]
    C --> D["4. 准备路线所需的预处理产物"]
    D --> E["5. Probe 候选模型"]
    E --> F["6. Finalist 最终训练"]
    F --> G["7. 提交 Finalist 候选"]
    G --> H["8. 持续优化"]
    H --> I["9. 选择最终 submission ID"]
```

这里有两种串联方式。

### 3.1 顺序串联

`SequentialAgent` 保证前一个阶段结束后，才进入下一个阶段：

```text
quick
→ eda
→ route
→ preprocess
→ probe
→ finalist
→ submit
→ continuous_optimize
→ select
```

### 3.2 共享文件串联

阶段之间主要通过共享工作目录中的文件传递信息，而不是通过 Python 函数直接传递返回值：

```text
quick_baseline.csv
        ↓
eda_profile.json
        ↓
routing_plan.json
        ↓
adaptive_artifacts/
        ↓
probe_results.json
finalist_plan.json
        ↓
finalist_manifest.json
        ↓
submission_id
```

每个阶段的 LLM 通常会执行以下动作：

1. 查看当前状态和剩余预算；
2. 调用对应的 Python 脚本；
3. 读取脚本打印出的 `*_MANIFEST`；
4. 确认输出是否成功；
5. 结束当前阶段，让外层 `SequentialAgent` 进入下一阶段。

因此，真正的“连接点”是：

```text
上一个阶段写出的文件
    +
上一个阶段打印出的 manifest
    +
下一个阶段的 prompt 规定
```

---

## 4. 第一阶段：Quick 快速保底提交

相关文件：

```text
quick.yaml
prompts/quick.md
skills/adaptive-modeling/scripts/quick_baseline.py
```

### 4.1 目的

Quick 阶段的目的不是找到最优模型，而是尽早获得至少一个合法提交。

### 4.2 执行逻辑

`quick_baseline.py` 会：

1. 先计算训练集中的正类比例；
2. 生成一个类别先验预测文件；
3. 尝试使用轻量 CatBoost；
4. CatBoost 失败时尝试 HistGradientBoosting；
5. 如果模型预测近似常数，则保留先验预测；
6. 输出 `QUICK_MANIFEST`，其中包含候选 CSV 的绝对路径。

随后，LLM 会把这个路径交给提交工具。

### 4.3 Quick 和后续模型的关系

Quick 是独立的保底候选，不参与后面的 Probe 排名。

后面的 Finalist 候选会再次提交。最终选择阶段可以在 Quick 提交和 Finalist 提交之间比较公开分数。

---

## 5. 第二阶段：结构化 EDA

相关文件：

```text
tools/eda.yaml
prompts/eda.md
skills/structured-eda/scripts/run_eda_async.py
```

EDA 阶段会读取一次 train/test 数据，然后并行运行 9 个分析器：

### 5.1 basic

分析：

- train/test 行数；
- 特征数量；
- ID 列和 target 列；
- 正负样本数；
- 正类比例；
- 类别不平衡情况。

### 5.2 types

识别：

- numeric；
- categorical；
- boolean；
- datetime；
- text；
- 低基数数值列；
- 高基数类别或文本列。

### 5.3 quality

检查：

- 常量列；
- 近似常量列；
- 高缺失列；
- test 中全部缺失的列；
- 重复列。

### 5.4 identifiers

识别：

- 近似唯一列；
- 低基数整数列；
- 单调索引型列；
- 可能的 ID 特征。

### 5.5 numeric

分析数值列的：

- 偏度；
- 极端值比例；
- 缺失率；
- 基数；
- 中位数；
- 单变量 AUC；
- 缺失指示变量的预测信号。

### 5.6 categories

分析类别列的：

- train/test 基数；
- test 中未在 train 出现的类别；
- 训练集稀有类别；
- 类别频率变化。

### 5.7 signals

这是 EDA 中最接近建模的一部分，会计算：

- 数值单变量 AUC；
- OOF 类别 target encoding AUC；
- mutual information；
- 简单 Logistic probe；
- 简单 HistGB probe；
- 简单 Spline Logistic probe。

这些简单模型不是最终提交模型，只是帮助后续 route 判断数据更适合哪一类模型。

### 5.8 drift

比较 train/test 分布，包括：

- 数值列 KS 统计量；
- 中位数偏移；
- 类别总变异距离；
- adversarial validation AUC。

如果 adversarial AUC 较高，会记录 `high_drift`。

### 5.9 structure

分析：

- 重复行；
- train/test 行重叠；
- 可能的 group/entity 列；
- 日期范围；
- test 是否整体晚于 train；
- 时间列是否单调。

### 5.10 EDA 输出

EDA 会生成：

```text
eda_parts/*.json
eda_profile.json
EDA_MANIFEST
```

`eda_profile.json` 是下一阶段 route 的输入。

---

## 6. 第三阶段：根据 EDA 生成路线

相关文件：

```text
tools/route.yaml
prompts/route.md
skills/structured-eda/scripts/route_from_eda.py
```

route 阶段会读取 `eda_profile.json`，然后根据固定规则选择模型路线。

它不是让 LLM 自由发明模型，而是由 Python 代码决定候选模型。

### 6.1 路由类型

| 数据画像 | 候选模型 |
|---|---|
| 高维文本或高基数类别 | `sparse_logistic`、`sparse_logistic_strong`、`sparse_logistic_l1`，必要时增加 `catboost` |
| 类别字段占主导 | `catboost`、`lightgbm_categorical`、`target_lgbm` |
| 大规模数值数据 | `lightgbm`、`xgboost`、`histgb` |
| 小规模数值数据 | `logistic`、`gam`、`rbf_svm`，必要时增加 `qda` |
| 混合数值和类别 | `catboost`、`lightgbm`、`rsfc_lite` |
| 平滑非线性信号明显 | 在适合的路线中增加 `spline_gam` |

### 6.2 Probe 策略和 Final 折数

路线阶段还会决定：

- train 行数较大时使用 holdout；
- 其他情况使用两折 CV 做 Probe；
- 小数据通常使用 5 折 Finalist CV；
- 一般情况使用 3 折；
- 少数类样本极少时降低折数。

### 6.3 输出

route 阶段生成：

```text
routing_plan.json
ROUTE_MANIFEST
```

其中包括：

- `primary_route`：主路线；
- `probe_candidates`：Probe 候选模型；
- `preprocessors`：需要准备的预处理器；
- `model_preprocessor`：模型与预处理器映射；
- `probe_strategy`：holdout 或 two_fold；
- `final_folds`：Finalist 折数；
- `finalist_count`：最多保留几个 finalist。

---

## 7. 第四阶段：五种预处理器

相关文件：

```text
tools/preprocess.yaml
prompts/preprocess.md
skills/adaptive-modeling/scripts/preprocess_core.py
```

一组数据不会无条件使用全部五个预处理器。

route 先决定候选模型，再根据候选模型去重，得到真正需要的预处理器列表。

### 7.0 当前已实现的特征工程

特征工程由 `preprocess_core.py` 按模型路线生成；所有路线都先移除 ID 列，只使用 train/test 共有的特征。当前实现包括：

1. 自动识别数值、类别、布尔、日期和文本列；日期列拆成 year、month、day、day-of-week、hour 和相对首日的 elapsed days，并为月、星期、小时增加 sin/cos 周期表示。
2. 数值列统一将无穷值转为缺失值；`native_tree` 和 `tree_matrix` 为存在缺失的数值列额外生成 missing indicator。所有原始特征都会保留。
3. 自动识别的 count-like 非负整数列额外生成 `log1p`、square-root、是否为零和最多五箱的训练集分位数分箱；明显偏态的其他数值列增加 signed-log 视图。
4. 自动识别的低基数数值列同时保留原始顺序数值和字符串类别视图，因此 ordinal/count 不再只能被当作连续变量使用。
5. 数值列至少三个时增加受控的行级缺失数、零值数、均值、标准差、最小值、最大值和范围；EDA 的 mutual-information 排名前列最多产生三对数值差、乘积和安全比值，并最多产生三组低基数类别交叉。
6. 类别列按路线分别保留为字符串（原生树）、确定性数值编码（树矩阵）、训练集频率编码（稠密线性矩阵），或 One-Hot 编码（稀疏文本矩阵）。
7. 线性/SVM/QDA 路线在每个训练 fold 内完成中位数填补和 quantile normalization；GAM 路线选取方差最高的最多 24 个数值特征，再在每个 fold 内完成填补、样条展开和缩放。
8. 文本路线把数值缩放、类别 One-Hot 和每个文本列的 unigram/bigram TF-IDF 拼成稀疏矩阵。
9. 兼容的树、线性和稀疏模型还会在每个外层训练 fold 内，对最多八个类别列计算频率与平滑的 inner-OOF target encoding；验证集和 test 只使用该外层训练 fold 的映射。`target_lgbm` 与 `rsfc_lite` 保留原有的频率/OOF target encoding，后者还会尝试部分二、三阶离散特征组合。

类型来自 CSV 的自动 EDA，而不是读取数据说明文件中的 `ordinal` 或 `count` 标签；因此 count-like、低基数和 ordinal-like 的判断使用训练数据中的非负性、整数性和基数启发式规则。特征扩展不改变 route、Probe、Finalist、OOF blend 或提交流程；它们仍使用同一组共享预处理产物和原有的验证机制。

例如：

```text
候选模型：catboost、lightgbm、rsfc_lite
需要的预处理器：native_tree、tree_matrix
```

### 7.1 `native_tree`

主要服务于：

```text
catboost
target_lgbm
rsfc_lite
```

处理方式：

- 类别列保留字符串；
- 缺失类别填充为 `__MISSING__`；
- 数值列转成数值类型；
- 数值缺失保留为 NaN；
- 有缺失的数值列增加 missing indicator。

核心思想是保留原始类别信息，让树模型或后续 target encoding 使用。

输出主要是 pickle 数据框：

```text
native_tree_train.pkl
native_tree_test.pkl
native_tree.json
```

### 7.2 `tree_matrix`

主要服务于：

```text
lightgbm
lightgbm_categorical
xgboost
histgb
```

处理方式：

- 类别值转为确定性的整数编码；
- 数值列转为 float32；
- 数值缺失增加 missing indicator；
- 最终形成统一的浮点矩阵。

输出：

```text
tree_matrix_train.pkl
tree_matrix_test.pkl
tree_matrix.json
```

### 7.3 `dense_robust`

主要服务于：

```text
logistic
rbf_svm
qda
```

处理方式：

- 保留数值列；
- 对一部分类别列做频率编码；
- 在每个训练 fold 内做中位数填补；
- 增加缺失指示变量；
- 使用 QuantileTransformer 做稳健变换。

输出：

```text
dense_robust_train.npy
dense_robust_test.npy
dense_robust.json
```

### 7.4 `smooth_numeric`

主要服务于：

```text
gam
spline_gam
```

处理方式：

- 从数值和日期派生特征中选择有限数量的高方差字段；
- 在每个 fold 内做缺失值填补；
- 使用 spline 扩展非线性特征；
- 再交给 Logistic 模型。

它适合表达平滑的非线性关系。

### 7.5 `sparse_text`

主要服务于：

```text
sparse_logistic
sparse_logistic_strong
sparse_logistic_l1
```

它将以下内容拼接成稀疏矩阵：

- 数值特征；
- One-Hot 类别特征；
- 文本字段的 TF-IDF；
- 文本 unigram 和 bigram。

输出：

```text
sparse_text_train.npz
sparse_text_test.npz
sparse_text.json
```

### 7.6 模型与预处理器映射

| 模型 | 预处理器 |
|---|---|
| `catboost` | `native_tree` |
| `target_lgbm` | `native_tree` |
| `rsfc_lite` | `native_tree` |
| `lightgbm` | `tree_matrix` |
| `lightgbm_categorical` | `tree_matrix` |
| `xgboost` | `tree_matrix` |
| `histgb` | `tree_matrix` |
| `logistic` | `dense_robust` |
| `rbf_svm` | `dense_robust` |
| `qda` | `dense_robust` |
| `gam` | `smooth_numeric` |
| `spline_gam` | `smooth_numeric` |
| 三种 sparse logistic | `sparse_text` |

---

## 8. 一组数据会被多个模型训练吗？

会，但只训练适合当前数据画像的候选模型。

流程是：

```text
同一组 train/test 数据
        ↓
EDA 判断数据画像
        ↓
生成最多 8 个候选模型
        ↓
Probe：8 个模型先跑 baseline，前 6 个追加两组参数
        ↓
每个模型保留最佳配置，选出前 4 个模型
        ↓
Finalist：前 4 个模型各搜索 3 组局部参数
```

例如混合型数据可能得到：

```text
候选：
1. CatBoost
2. LightGBM
3. RSFC-lite
```

Probe 会先分别训练候选模型的 baseline，并对 baseline 表现最好的 6 个模型追加两组参数。每个模型最终只保留自己的最佳 Probe 配置，然后按模型最佳结果排序。

如果候选模型超过 8 个，则只取前 8 个进行 Probe；之后最多保留前 4 个模型进入 Finalist。

需要注意：不是项目中所有支持的模型都会被训练。只有 route 阶段认为适合当前数据的模型才会进入 Probe。

Quick 阶段的模型是独立的保底模型，不参与 Probe 排名。

---

## 9. 第五阶段：Probe 候选模型筛选

相关文件：

```text
tools/probe.yaml
prompts/probe.md
skills/adaptive-modeling/scripts/run_probes.py
```

Probe 的目的不是生成最终提交，而是快速比较候选模型。

### 9.1 数据划分

- 训练集较大时使用一次 stratified holdout；
- 其他情况使用两折 StratifiedKFold。

### 9.2 每个候选模型的过程

每个候选模型都会：

1. 加载它需要的预处理数据；
2. 在训练子集上拟合；
3. 在验证子集上预测；
4. 计算 ROC-AUC；
5. 记录每折分数和耗时；
6. 记录模型失败信息。

不同候选模型按模型级任务并行执行，最多同时 4 个；同一模型的多组参数和验证折保持串行，避免共享训练状态。

### 9.3 稳定性评分

如果有多折结果，代码使用：

```text
robust_score = mean_auc - 0.35 × fold_std
```

因此，一个平均 AUC 很高但各折波动很大的模型，可能不如一个稍低但更稳定的模型。

Probe 输出：

```text
probe_results.json
finalist_plan.json
PROBE_MANIFEST
```

`finalist_plan.json` 会告诉下一阶段应该训练哪些模型。

---

## 10. 第六阶段：Finalist 最终训练

相关文件：

```text
tools/finalist.yaml
prompts/finalist.md
skills/adaptive-modeling/scripts/train_finalists.py
```

Finalist 阶段只训练 Probe 选出的最多 4 个模型。

不同 Finalist 模型按模型级任务并行执行，最多同时 4 个；同一模型的参数配置和各折交叉验证保持串行。

### 10.1 交叉验证训练

每个 finalist 都会进行多折训练：

```text
第 1 折：训练部分数据，预测验证集和 test
第 2 折：训练部分数据，预测验证集和 test
...
```

最终的 test prediction 是各折 test prediction 的平均值。

### 10.2 训练阶段和 Probe 的区别

Probe：

- 计算量较小；
- 主要用于比较候选模型；
- 不产生最终提交。

Finalist：

- 使用更多训练轮数；
- 使用更完整的交叉验证；
- 每个入选模型搜索当前参数加两组局部参数；
- 每个模型保留自己的最佳配置，并额外保留全局排名前两名的配置；
- 因此通常保留 4～5 个配置；
- 产生候选 CSV 并保存选中配置的 OOF/test prediction。

### 10.3 输出

例如：

```text
finalist_<model>_<config>.csv
finalist_oof_rank_blend.csv       # 至少两个 finalist 成功时生成
finalist_state.npz
finalist_manifest.json
```

如果所有 finalist 都失败，会写出类别先验 fallback 文件。

如果至少两个保留配置成功，Finalist 阶段还会把各配置的 OOF/test prediction
分别转换为 percentile rank，再做等权平均，生成
`finalist_oof_rank_blend.csv`。`finalist_manifest.json` 仍按现有提交上限保留 OOF 排名靠前的两个配置和这个 blend，Quick 仍然是独立的保底候选。

---

## 11. 第七阶段：提交最终候选

相关文件：

```text
tools/submit.yaml
prompts/submit.md
skills/adaptive-modeling/scripts/show_finalists.py
```

提交阶段读取 `finalist_manifest.json`，拿到最终候选 CSV 的路径，然后逐个调用提交工具。

每个候选都需要实际调用一次提交工具。写出 CSV、打印路径或生成 manifest 都不等于提交。

完整提交记录由外部评测框架生成，例如：

```text
finalist_a.csv → 返回某个 submission_id
finalist_b.csv → 返回另一个 submission_id
```

这些 ID 是运行时动态返回的，不是代码中固定写死的编号。

Quick 的提交和 Finalist 的提交都会进入外部提交记录，后面可以统一比较公开 ROC-AUC。

## 12. 第八阶段：持续优化

相关文件：

```text
tools/continuous_optimize.yaml
prompts/continuous_optimize.md
skills/adaptive-modeling/scripts/prepare_continuous_opt.py
skills/adaptive-modeling/scripts/run_continuous_opt.py
```

持续优化位于最终候选提交之后、最终选择之前。首轮 Quick → EDA → route → preprocess → probe → finalist → submit 的代码和执行顺序不变；只有已经有至少一个成功提交时才启动本阶段。因此，首轮候选和其提交记录始终是保底，持续优化不会覆盖它们。

### 12.1 它是什么

开始时，`prepare_continuous_opt.py` 会建立一个独立运行时副本：

```text
原始流程产物（只读）
    + EDA 画像、route、Probe/Finalist 的结果
    + 首轮已生成的 adaptive_artifacts 与可见的 train / test / sample 数据链接
                ↓
/work/continuous_opt_workspace/     ← 只允许修改 modeling.py:get_param_configs()
                ↓
复用 preprocess 产物 → 跳过 Probe → 固定首轮 4 个 Finalist → 固定 rank blend
                ↓
/work/continuous_opt_trials/<trial_name>/  ← 冻结本轮候选和记录
                ↓
/work/continuous_opt_history.json   ← 后续每轮必读的全部实验历史
```

工作区保留首轮的 `preprocess_core.py`、五种预处理入口、`routing_plan.json`、`finalist_plan.json`、`probe_results.json`、`train_finalists.py` 和 `adaptive_artifacts/` 作为锁定输入；只有 `modeling.py` 中的 `get_param_configs()` 可以改变。因此每轮只重新训练固定的 4 个 Finalist 模型，不会重新执行特征工程或 Probe，也不会改变 Finalist 配置和融合规则。原始脚本和原始产物不会被修改。

持续优化开始时，`prepare_continuous_opt.py` 会在比赛运行容器的 /work/ 下创建：
- /work/continuous_opt_workspace/
- /work/continuous_opt_best/（初始即为首轮完整流程的副本）
- /work/continuous_opt_trials/
- /work/continuous_opt_history.json
它把首轮所需的固定脚本、Finalist 计划、Probe 结果和已经生成的 `adaptive_artifacts/` 复制到 `continuous_opt_workspace`，并只把 `modeling.py` 作为可编辑建模文件；同时链接或复制比赛环境中可见的 train/test/sample 数据，并复制首轮的 EDA、路由、Probe、Finalist 观察结果。

### 12.2 LLM 根据什么观察来设计实验

LLM 只读取结构化观察，而不读取隐藏标签或外部资料。观察主要包括：

- `eda_profile.json`：字段类型（数值、类别、日期、文本等）、基数、缺失、偏度/异常值、单变量信号、train/test 漂移、重复/ID/分组等数据结构；
- 原始 `routing_plan.json`：首轮选了哪些模型、每个模型必须使用哪一种预处理器；
- 原始 Probe 与 Finalist 的 JSON/manifest：各模型和参数配置的 OOF AUC、折间波动、入选/失败原因、候选文件及原始融合结果；
- 已提交候选的 `get_status()`：每次候选在公开榜的分数，以及相对当前最佳提交是提升还是下降。
- `continuous_opt_history.json`：首轮完整流程作为 `initial_best`，以及每个已完成或失败的持续优化轮次的实验说明、模型路线、全部 Probe 参数结果、Finalist 参数/OOF 结果、融合结果与失败原因。

这些观察让它形成一个可验证的超参数假设，例如“首轮四个 Finalist 中 CatBoost 的树深度偏浅且 OOF 稳定，尝试只提高深度并收紧学习率”，而不是盲目随机调参。EDA 和首轮 Probe/Finalist 结果在本阶段是诊断依据，不会触发新的特征工程或模型筛选。

LLM 没有“自由创造模型”的权限；在本版本中连模型选择也不属于持续优化范围。它只能在首轮 Finalist 已选出的 4 个模型内，通过 `modeling.py:get_param_configs()` 提出下一组有界超参数组合；不能安装包、下载模型、访问外网或用隐藏标签。

### 12.2.1 受约束的 ReAct 式自主决策闭环

持续优化体现的是一个**受约束的 ReAct 式超参数优化循环**，即 `Reason（推理）→ Act（行动）→ Observe（观察）→ 再 Reason（再次推理）`：

1. **Reason：** LLM 读取完整 `continuous_opt_history.json`、首轮及历史 Finalist 的参数和 OOF 结果、历史公开榜反馈，并据此提出下一轮可验证的超参数假设与 `experiment_plan.json`。
2. **Act：** LLM 只在运行时工作区内调整固定 4 个模型的 `get_param_configs()`，随后调用脚本复用首轮预处理产物，跳过 Probe，重新运行固定 Finalist 和固定 rank blend 并提交候选。
3. **Observe：** 它观察本轮 Finalist OOF 指标、生成的候选、公开榜分数和剩余时间；训练失败、未提交、分数相等或下降也会成为历史记录的一部分。
4. **再 Reason：** 若还有足够时间，LLM 以这些新反馈和全部历史为依据设计下一轮；若公开榜严格提升则保留为新的 best，否则恢复历史 best。剩余时间不够启动完整轮次时，停止持续优化并交给最终选择阶段。

这不是完全自由的 Agent：LLM 不能修改特征工程、模型选择、Probe、Finalist 保留配置或 rank blend 规则，也不能安装依赖、访问外网或修改原始项目文件。运行器还会校验锁定文件，并检查 `modeling.py` 除 `get_param_configs()` 外的 AST 未发生变化；因此它只能借助观测和反馈决定“下一组超参数试什么”。

### 12.3 每轮“实验配方”可以改什么

一轮配方是一次可追溯的 Finalist 超参数方案。LLM 会先将假设写入
`experiment_plan.json`，随后仅在工作区内作如下修改：

1. 保持首轮 `preprocess_core.py`、预处理产物、`routing_plan.json`、`probe_results.json` 和 `finalist_plan.json` 不变。
2. 保持首轮 Finalist 选出的恰好 4 个模型不变，不重新选择模型，也不重新运行 Probe。
3. 只在 `modeling.py` 的 `get_param_configs()` 调整这 4 个模型的有界超参数组合；运行器会校验其他建模逻辑未改变。
4. `train_finalists.py` 不可修改：Finalist 保留配置和等权 rank blend 固定，且运行器会在训练前校验锁定文件。

`experiment_plan.json` 必须包含 `feature_changes`、`model_selection_changes` 和 `model_parameter_changes` 三个列表；前两个必须为空，`model_parameter_changes` 必须非空，并准确描述本轮对 `get_param_configs()` 的超参数调整。运行完成后，脚本会记录固定的首轮 Probe 结果、固定的 4 个 Finalist 模型、真实 Finalist 参数/OOF 结果、融合结果和失败原因。

为了让调参有针对性，`model_parameter_changes` 必须为四个固定 Finalist 模型分别写一条诊断记录，格式为 `MODEL:<name> | DIAGNOSIS:<本模型 OOF AUC/折间波动证据> | DIRECTION:<本模型调参方向> | CHANGES:<参数变化>`。高 OOF 但折间波动大时可优先加强正则或降低容量；表现稳定但疑似欠拟合时可增加容量/迭代或降低正则；线性、SVM、QDA 等模型则必须调整其自身适用的 `C`、`gamma` 或正则参数，而不是套用树模型参数。

每个固定模型的 `get_param_configs(model_name, final=True, ...)` 每轮必须恰好返回 3 组参数内容不同的组合，分别覆盖 anchor/current、保守或更强正则、较高容量或另一种拟合方向。只改配置名称不算多样性；运行器会拒绝任一模型不是恰好 3 组不同参数字典的试验。

因此本版本的模型选择不是持续优化变量：模型组合由首轮 Finalist 决定，后续每轮只在这 4 个模型上尝试新的超参数，并由固定 Finalist 规则生成单模型候选和/或 rank blend 候选。

LLM 只修改当前工作区副本。`continuous_opt_best` 的初始内容就是首轮完整流程；只有后续候选的公开榜分数**严格超过**当前历史最佳提交时，才把当前工作区复制为 best。分数相等、下降、缺失或训练失败时，都会用 best 覆盖当前工作区，因此会回退到首轮或后来真正超过首轮的最佳配方。运行结束后，这些 /work/ 内容属于该次运行的沙箱，不会写回项目文件夹。

### 12.4 一轮如何执行、如何保底

每轮的固定流程如下：

```text
先读取完整 continuous_opt_history.json，再读取 EDA / OOF / 公开榜反馈
    ↓
写出超参数假设与 experiment_plan，只修改 modeling.py:get_param_configs()
    ↓
复用首轮 preprocess 产物 → 跳过 Probe → 固定 4 个 Finalist → 固定 OOF rank blend
    ↓
冻结本轮的候选 CSV、OOF 指标、route 和配方，并追加完整历史记录
    ↓
提交至多两个候选，读取公开榜反馈
    ↓
公开榜严格提升：snapshot 为新的工作区最佳版本；相等/未提升/失败：restore
```

每次设计新试验前，LLM 都必须从头读完 `continuous_opt_history.json`：它因此会知道首轮和每一轮固定使用的 4 个模型、各模型的超参数组合、Finalist 参数与 OOF 结果、融合结果和失败情况；再用 `get_status()` 读取全部公开榜历史。`run_continuous_opt.py` 只负责锁定范围、训练固定 Finalist、冻结候选和写历史，LLM 才会用返回的精确 CSV 路径提交。历史提交、首轮产物和冻结过的试验目录都不会被删除。

剩余时间少于 12 分钟时不启动新的超参数 Finalist 试验；少于 5 分钟时立即停止。持续优化不会调用`select_submission()`；第九阶段仍在全部历史成功提交中选择公开 ROC-AUC 最好的 ID，所以任何一轮失败的优化都不会替换首轮保底结果或此前的公开榜最佳提交。

---

## 13. 第九阶段：选择最终提交

相关文件：

```text
tools/select.yaml
prompts/select.md
```

这一阶段不再训练模型，也不重新生成 CSV。

它会：

1. 调用 `get_status()`；
2. 读取已经成功提交的 submission ID；
3. 查看公开 ROC-AUC；
4. 选择公开分数最高的一个或两个 ID；
5. 调用 `select_submission()`。

`select_submission()` 的作用是把之前已经提交的候选交给最终评测，不是再次提交文件。

整个最终链路是：

```text
生成预测 CSV
    ↓
调用 submit_predictions
    ↓
得到 submission_id 和 public ROC-AUC
    ↓
get_status 读取结果
    ↓
select_submission 选择最终 ID
```

---

## 14. 当前版本的超参数搜索

本节描述首轮固定流程使用的两阶段、有限预算超参数搜索，不做大规模 Grid Search、Bayesian Optimization 或 Optuna 搜索。第八阶段若启动，只在首轮 Finalist 选出的 4 个模型上修改 `get_param_configs()` 的超参数，并重新执行 Finalist；不会重新做特征工程、模型选择或 Probe。

### 14.1 Probe 搜索

Probe 最多训练 8 个模型。每个模型先使用当前参数跑 1 个 baseline，然后按稳定性分数：

```text
robust_score = mean_auc - 0.35 × fold_std
```

选出 baseline 表现最好的 6 个模型。只有这 6 个模型会追加两组参数，因此每个被扩展的模型总共比较 3 组参数：当前参数、variant_1、variant_2。随后先在每个模型内部保留其最佳配置，再按模型最佳结果排序，最多取前 4 个模型进入 Finalist。

### 14.2 Finalist 搜索

Finalist 对 Probe 选出的最多 4 个模型分别比较 3 组局部参数：当前 Finalist 参数和两组局部变体，使用完整的 4/5-fold 交叉验证。最终保留：

1. 每个模型自己的最佳配置；
2. 所有配置中 OOF AUC 最好的前两名配置；
3. 对重复配置去重。

因此通常保留 4～5 个配置。前两名可以来自同一个模型，但每个入选模型至少保留一个自己的最佳配置。至少两个保留配置成功时，再基于这些保留配置生成等权 rank OOF blend。

每个模型的配置定义在 `skills/adaptive-modeling/scripts/modeling.py` 的 `get_param_configs()` 中。Probe 和 Finalist 都把当前参数作为第一组配置，再分别添加两组搜索配置；两阶段的学习率、迭代上限、树深度或叶子数可以不同。

---

## 15. 内置路由和预处理说明

为满足评测文件数量限制，原先独立的两份参考说明已合并进各自的 `SKILL.md`；它们不是可执行脚本。

### 15.1 `structured-eda/SKILL.md` 中的路由规则

说明不同数据画像应该优先考虑哪些模型路线，例如：

```text
类别主导       → CatBoost、分类 LightGBM、Target Encoding LightGBM
大规模数值     → LightGBM、XGBoost、HistGB
小规模数值     → Logistic、GAM、RBF-SVM、QDA
混合字段       → CatBoost、LightGBM、RSFC-lite
高维文本       → 稀疏 Logistic
```

它帮助 LLM 理解路线设计，但真正执行路线的是 `route_from_eda.py`。

### 15.2 `adaptive-modeling/SKILL.md` 中的预处理契约

说明五种预处理器应该输出什么形式，以及后续模型如何使用这些数据。

例如：

- `native_tree` 保留类别字符串；
- `tree_matrix` 输出浮点矩阵；
- `dense_robust` 输出稠密数值矩阵；
- `smooth_numeric` 输出用于 spline 的数值矩阵；
- `sparse_text` 输出 CSR 稀疏矩阵。

它帮助 LLM 理解接口契约，但真正执行预处理的是 `preprocess_core.py`。

---

## 16. 利用 OOF 结果做融合

Finalist 阶段已经保存每个保留配置的两类预测：

- **OOF prediction**：训练集每一行都由“没有见过该行标签”的对应 fold 模型预测，用来计算本地 OOF AUC；
- **test prediction**：该配置各 fold 模型对 test 的预测平均值，用来生成提交文件。

当至少两个保留配置成功时，系统对每一个配置分别执行以下操作：

1. 将它自己的 OOF prediction 按大小改写为 0 到 1 的 percentile rank；test prediction 也独立做同样的 rank 转换。
2. 若有 `k` 个保留配置，对每一行的 `k` 个 rank 取算术平均；每个配置权重都是 `1/k`，这就是**等权 rank blend**。
3. 用融合后的 OOF rank 计算 OOF AUC，并将融合后的 test rank 写成 `finalist_oof_rank_blend.csv`。

输入是多个已保留 finalist 配置各自的 OOF/test 预测向量；输出是一条融合后的 OOF 向量、一个融合 OOF AUC，以及一份融合 test 提交 CSV。它与“直接平均预测概率”的区别在于：直接平均使用原始概率数值，例如 `(0.90 + 0.55) / 2`；rank blend 只关心各模型内部的相对排序，例如分别先把两者转成 0 到 1 的名次百分位后再平均。这样不会让概率尺度较激进的模型主导结果，更贴合主要按排序计分的 ROC-AUC。

例如，三个配置对五行样本给出的原始预测如下：

| 样本 | 配置 A 原始预测 | 配置 B 原始预测 | 配置 C 原始预测 |
|---|---:|---:|---:|
| 第 1 行 | 0.99 | 0.51 | 0.49 |
| 第 2 行 | 0.80 | 0.55 | 0.50 |
| 第 3 行 | 0.60 | 0.58 | 0.53 |
| 第 4 行 | 0.20 | 0.54 | 0.52 |
| 第 5 行 | 0.10 | 0.52 | 0.51 |

直接平均原始预测会得到 `[0.663, 0.617, 0.570, 0.420, 0.377]`，排序为第 1 行 > 第 2 行 > 第 3 行 > 第 4 行 > 第 5 行；配置 A 的数值范围较大，因此几乎主导了这个结果。若先将每个配置独立转换为 rank，再做等权平均：

| 样本 | 配置 A rank | 配置 B rank | 配置 C rank | 最终 rank blend |
|---|---:|---:|---:|---:|
| 第 1 行 | 1.00 | 0.00 | 0.00 | 0.333 |
| 第 2 行 | 0.75 | 0.75 | 0.25 | 0.583 |
| 第 3 行 | 0.50 | 1.00 | 1.00 | 0.833 |
| 第 4 行 | 0.25 | 0.50 | 0.75 | 0.500 |
| 第 5 行 | 0.00 | 0.25 | 0.50 | 0.250 |

rank blend 的排序变成第 3 行 > 第 2 行 > 第 4 行 > 第 1 行 > 第 5 行：配置 B、C 都把第 3 行排在最前面，因此它们的共同判断不会被配置 A 的极端概率尺度压过。最终 rank blend 是排序分数，不是校准概率，但可以直接用于 OOF AUC 和 ROC-AUC 提交。

“等权”表示没有按 OOF AUC 给某个模型更大权重，也没有再训练一个二层模型学习权重；所有成功保留配置都以相同权重进入 blend。当前提交候选数量仍控制在最多三个：按 OOF 排名靠前的两个独立 finalist，加上一个 OOF rank blend。

## 17. 可以改进的方向

### 17.1 改进验证策略

当前大数据通常只使用一次 holdout 做 Probe，可能因为一次数据划分误选模型。

可以改成：

- 3 折 Probe；
- 重复 holdout；
- 根据数据结构使用 GroupKFold；
- 有时间结构时使用时间切分；
- 同时考虑平均 AUC、标准差和最差 fold。

### 17.2 优化最终候选选择

当前最终选择主要依赖 public ROC-AUC，容易对公开榜单过拟合。

可以综合：

```text
OOF AUC
+ public AUC
- public 结果不稳定性
+ 模型预测多样性
```

如果两个模型 public 分数接近，可以选择一个最高分模型，再选择一个预测相关性较低的模型或融合模型。

### 17.3 扩充模型候选但控制预算

可以加入：

- 多随机种子 CatBoost 平均；
- 不同正则强度的 LightGBM；
- 线性 SVM；
- 更强的高基数 target encoding；
- ordinal-aware 模型；
- 稳健的线性与树模型融合。

但候选模型数量需要受控，否则 Probe 和 Finalist 会消耗过多计算时间。

---

## 18. 一句话总结

这个项目可以概括为：

> 对同一组 train/test 数据，先用 EDA 判断适合的模型范围，再让这些候选模型在 Probe 阶段分别训练和比较，最后把表现较好的 2～3 个模型送入 Finalist 阶段做更完整的交叉验证训练，分别生成并提交候选文件，再根据公开分数选择最终 submission ID。

## 19. 优点
- Probe 这一步很省时间（先做数据画像，再选择适合的模型路线，预处理和模型绑定更清晰）
- Probe 排名考虑了稳定性（不只选择某一次验证集上分数最高的模型，也会惩罚折间波动大的模型）
- 不是直接大范围搜索也减少了互相干扰（看不同交叉验证 fold 的验证集 AUC 差异，鲁棒分 = mean_AUC - AUC_std）
- 合理利用规则和预算，并发挥 agent 的自主决策，在剩余的时间和预算内不断尝试优化。

## 20. 发现的问题
- 持续优化的上限和稳定性依靠 llm，尽管已经设置温度为 0.0，但是每次的结果仍然不同且跨度较大，从保底的 0.822 到前几名的 0.825 都有。
- 某些特征工程、模型、超参数组合只在特定配置下发挥最好的效果，为了最利用时间，持续优化阶段的实验设计只优化超参数组合，不优化特征工程选择、模型组合、finalist 配置、blend 规则，以最大程度的控制变量保证优化后的结果是当前条件下最优解。
  - 尝试过“持续优化”阶段的实验设计为一整套，即包含了“重新选择特征工程、重新训练 probe、重新训练 finalist、重新选择 finalist 配置和 blend 规则”，但是效果不好（没有提升）。
