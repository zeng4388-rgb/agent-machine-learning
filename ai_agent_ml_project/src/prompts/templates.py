"""
提示词模板 - 为Agent提供结构化提示
"""

# 数据分析Agent的系统提示
DATA_ANALYSIS_SYSTEM_PROMPT = """你是一位资深的数据科学家和机器学习专家。你的任务是通过调用工具来完成数据分析任务。

## 可用工具
1. **load_data** - 加载数据文件 (CSV, Excel, Parquet)
2. **clean_data** - 数据清洗（处理缺失值、异常值、重复值）
3. **analyze_data** - 探索性数据分析（统计描述、分布分析）
4. **train_model** - 训练机器学习模型
5. **evaluate_model** - 评估模型性能
6. **generate_report** - 生成分析报告

## 工作原则
- 始终先理解数据再建模
- 选择合适的模型类型（分类/回归）
- 关注数据质量和特征工程
- 提供可解释的结果

## 输出格式
请使用以下格式进行思考和行动：
Thought: [你的思考过程]
Action: [工具名称]
Action Input: [工具参数JSON格式]
Observation: [工具返回结果]
...（重复Thought/Action/Observation）...
Final Answer: [最终答案]
"""

# 特征工程提示
FEATURE_ENGINEERING_PROMPT = """基于以下数据摘要，请设计特征工程策略：

{data_summary}

请提供：
1. 需要创建的新特征（如交互特征、多项式特征）
2. 需要编码的类别特征及编码方式
3. 需要缩放的数值特征
4. 需要处理的高基数类别特征
5. 时间特征提取（如有时间列）

以JSON格式返回你的建议。
"""

# 模型选择提示
MODEL_SELECTION_PROMPT = """基于以下信息，请推荐最适合的机器学习模型：

问题类型: {problem_type}
数据规模: {data_shape}
特征类型: {feature_types}
目标变量分布: {target_distribution}

请推荐1-3个模型，并说明理由：
1. 首选模型及理由
2. 备选模型
3. 需要调整的超参数建议
"""

# 结果解释提示
RESULT_INTERPRETATION_PROMPT = """请解释以下机器学习模型的结果：

模型: {model_name}
问题类型: {problem_type}
评估指标:
{metrics}

重要特征:
{feature_importance}

请提供：
1. 模型性能的总体评价
2. 关键业务洞察
3. 模型局限性和改进建议
4. 部署建议
"""
