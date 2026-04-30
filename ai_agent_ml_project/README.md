# 🤖 AI Agent + ML 自动化机器学习平台

> 基于大语言模型（LLM）Agent 架构的端到端自动化数据分析与机器学习平台。将 AI Agent 的智能决策能力与机器学习模型的预测能力深度结合，实现"一句话完成数据分析"的自动化体验。

---

## 🌟 项目亮点

| 特性 | 说明 |
|------|------|
| 🧠 **智能 Agent 架构** | 基于 LLM 的任务规划、工具调用链、反思迭代机制 |
| 📊 **自动数据理解** | 自动推断数据类型、缺失值策略、目标变量，生成 LLM 可读的数据摘要 |
| 🔧 **端到端流水线** | 数据加载 → 清洗 → 特征工程 → 模型训练 → 评估 → 报告，一键完成 |
| 🏆 **多模型自动对比** | 自动训练 RandomForest / XGBoost / LightGBM / SVM / LogisticRegression 并排序 |
| 📝 **可解释报告** | 自动生成模型性能报告、特征重要性分析、Top10 关键特征 |
| 🔌 **多 LLM 支持** | 支持 OpenAI GPT-4、Azure、Ollama 本地模型等多种后端 |
| 🎯 **零配置启动** | 无需手动调参，Agent 自动完成问题类型检测、特征编码、模型选择 |

---

## 📁 项目结构

```
ai_agent_ml_project/
├── configs/
│   └── config.yaml              # 主配置文件（LLM、模型、日志等）
├── data/
│   └── customer_churn.csv       # 示例数据集：客户流失预测
├── notebooks/
│   └── demo.ipynb               # Jupyter Notebook 交互式演示
├── scripts/
│   └── generate_demo_data.py    # 示例数据生成脚本
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   └── base_agent.py        # Agent 核心：任务规划、执行、反思
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── data_tools.py        # 数据工具：加载、清洗、摘要、元数据
│   │   └── ml_tools.py          # ML 工具：特征预处理、模型训练、评估
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── templates.py         # LLM 提示词模板
│   └── utils/
│       ├── __init__.py
│       └── llm_client.py        # LLM 客户端工厂（OpenAI / Ollama）
├── tests/
│   └── test_core.py             # 单元测试
├── main.py                      # 主入口：命令行模式 + 交互模式
├── requirements.txt             # Python 依赖
└── README.md                    # 项目说明（本文件）
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

**核心依赖：**
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- xgboost >= 2.0.0
- lightgbm >= 4.0.0
- openai >= 1.0.0
- pyyaml >= 6.0

### 2. 生成示例数据

```bash
python scripts/generate_demo_data.py
```

生成 `data/customer_churn.csv`（1000 条客户流失预测数据，含缺失值模拟真实场景）。

### 3. 一键自动分析（推荐）

```bash
# 全自动模式：Agent 自动完成所有步骤
python main.py --mode auto --data data/customer_churn.csv --target churn
```

输出示例：
```
🤖 Agent [DataScienceAgent] 启动
📝 目标: 分析客户流失数据并训练预测模型
============================================================
📊 数据概览
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• 数据形状: 1000 行 × 12 列
• 内存占用: 0.40 MB
...
✅ 清洗完成: (1000, 12) -> (1000, 12)
✅ 特征预处理完成，特征数: 11
🤖 开始自动训练，问题类型: classification，模型数量: 5
  ✅ random_forest: F1=0.6291
  ✅ logistic_regression: F1=0.5970
  ✅ svm: F1=0.6017
  ✅ xgboost: F1=0.6313
  ✅ lightgbm: F1=0.6533
🏆 最优模型: lightgbm | F1=0.6533 | CV=0.5988
```

### 4. 交互模式

```bash
python main.py --mode interactive
```

支持命令：
- `load <文件路径>` — 加载数据
- `analyze` — 自动分析
- `train [目标列]` — 训练模型
- `summary` — 查看数据摘要
- `quit` — 退出

### 5. Jupyter Notebook 演示

```bash
jupyter notebook notebooks/demo.ipynb
```

包含完整的分步演示：数据生成 → Agent 初始化 → 端到端分析 → 手动工具调用。

---

## 🏗️ 核心架构

### Agent 工作流

```
用户输入目标
    ↓
[任务规划] Agent 基于规则/LLM 分解任务为子任务链
    ↓
[工具路由] 根据任务关键词匹配 DataTools / MLTools
    ↓
[执行迭代] 逐个执行任务，自动处理依赖关系
    ↓
[反思机制] 评估结果，失败时重新规划
    ↓
[结果汇总] 返回结构化结果、模型报告、特征重要性
```

### 工具系统

| 工具类 | 方法 | 功能 |
|--------|------|------|
| **DataTools** | `load_data()` | 加载 CSV / Excel / Parquet |
| | `clean_data()` | 自动清洗：缺失值填充、异常值处理、去重 |
| | `get_data_summary()` | 生成 LLM 可读的数据摘要（统计、分布、缺失） |
| **MLTools** | `detect_problem_type()` | 自动检测分类 / 回归问题 |
| | `preprocess_features()` | 自动编码（LabelEncoder）+ 标准化（StandardScaler） |
| | `train_model()` | 训练单个模型，返回指标和特征重要性 |
| | `auto_train()` | 自动训练所有可用模型，排序返回 Top N |
| | `get_model_summary()` | 生成模型性能报告 |

### 支持的模型

**分类问题：**
- ✅ Random Forest
- ✅ XGBoost
- ✅ LightGBM
- ✅ Logistic Regression
- ✅ SVM

**回归问题：**
- ✅ Random Forest
- ✅ XGBoost
- ✅ LightGBM
- ✅ Ridge
- ✅ Elastic Net

---

## 🔧 配置 LLM（可选）

在 `configs/config.yaml` 中配置：

### OpenAI
```yaml
llm:
  provider: "openai"
  model: "gpt-4o"
  api_key: "${OPENAI_API_KEY}"  # 或直接在文件中填写
  temperature: 0.3
```

### Ollama 本地模型
```yaml
llm:
  provider: "local"
  model: "llama3"
  base_url: "http://localhost:11434"
```

> 注：当前版本 Agent 的任务规划基于规则引擎，无需 LLM 也可完整运行。接入 LLM 后可实现更智能的任务分解和自然语言报告生成。

---

## 📝 Python API 使用

```python
from src.agents.base_agent import DataScienceAgent

# 创建 Agent
agent = DataScienceAgent()

# 一键完成端到端分析
result = agent.analyze_dataset("data/customer_churn.csv", target_col="churn")

# 查看最优模型
best = result['training_result']['best_model']
print(f"最佳模型: {best['model_name']}")
print(f"F1 分数: {best['metrics']['f1']:.4f}")

# 查看特征重要性
print(agent.ml_tools.get_model_summary(best['model_id']))
```

### 单独使用工具

```python
from src.tools.data_tools import DataTools
from src.tools.ml_tools import MLTools

# 数据工具
dt = DataTools()
load_result = dt.load_data("data.csv")
print(dt.get_data_summary(load_result['data_id']))

# ML 工具
ml = MLTools()
X, y = ml.preprocess_features(df, "target")
result = ml.auto_train(X, y, top_n=3)
```

---

## 🧪 测试

```bash
# 运行单元测试
python -m pytest tests/test_core.py

# 或直接用 Python 运行
python tests/test_core.py
```

---

## 📊 示例输出

### 数据摘要
```
📊 数据概览
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• 数据形状: 1000 行 × 12 列
• 内存占用: 0.40 MB
• 缺失值情况:
  - monthly_charges: 2.5% 缺失
  - tech_support: 2.5% 缺失

📋 字段详情:

【customer_id】int64 | 唯一值: 1000 | 缺失: 0
  范围: [1.00, 1000.00] | 均值: 500.50

【churn】object | 唯一值: 2 | 缺失: 0
  主要取值: ['No', 'Yes']
```

### 模型报告
```
🎯 模型: lightgbm (classification)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• ACCURACY: 0.6550
• PRECISION: 0.6523
• RECALL: 0.6550
• F1: 0.6533
• AUC: 0.6708
• CV_MEAN: 0.5988
• CV_STD: 0.0430

📊 Top 10 重要特征:
  monthly_charges: 557.0000
  customer_id: 520.0000
  total_charges: 513.0000
  tenure: 470.0000
  age: 374.0000
```

---

## 🎓 技术原理

### 1. Agent 架构
- **任务规划（Planning）**：将用户目标分解为可执行的子任务链，支持依赖关系管理
- **工具路由（Routing）**：基于关键词匹配将任务分配给 DataTools 或 MLTools
- **反思机制（Reflection）**：评估执行结果，失败时触发重新规划
- **记忆管理（Memory）**：记录执行历史，支持上下文理解

### 2. 自动特征工程
- **类型推断**：自动区分数值型 / 类别型 / 时间型特征
- **缺失值处理**：数值型用中位数填充，类别型用众数填充
- **编码策略**：类别特征自动 LabelEncoder 编码
- **标准化**：数值特征自动 StandardScaler 标准化

### 3. 自动模型选择
- **问题类型检测**：基于目标变量唯一值比例自动判断分类/回归
- **多模型对比**：训练所有可用模型，按 F1（分类）或 R²（回归）排序
- **交叉验证**：5 折交叉验证评估模型稳定性
- **特征重要性**：自动提取并排序关键特征

---

## 🤝 扩展开发

### 添加新模型

在 `src/tools/ml_tools.py` 的 `MODELS` 字典中注册：

```python
from sklearn.neighbors import KNeighborsClassifier

self.MODELS["classification"]["knn"] = KNeighborsClassifier
```

### 添加新工具

在 `BaseAgent.register_tool()` 中注册：

```python
agent.register_tool("my_tool", my_tool_instance, "自定义工具描述")
```

### 接入 LLM

```python
from src.utils.llm_client import create_llm_client

llm = create_llm_client({
    "provider": "openai",
    "model": "gpt-4o",
    "api_key": "your-key"
})

agent = DataScienceAgent(llm_client=llm)
```

---

## 📄 许可证

MIT License

---

## 🙏 致谢

本项目展示了 AI Agent 与机器学习结合的典型范式，适用于：
- 自动化数据分析报告生成
- 零代码机器学习平台原型
- 智能数据科学助手
- 教学演示（Agent 架构、AutoML、特征工程）

**希望你选我没有错。** 🎯
