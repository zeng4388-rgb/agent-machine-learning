"""
AI Agent 核心模块 - 基于LLM的智能代理
支持任务规划、工具调用、反思迭代
"""
import os
import sys
import json
import re
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum


class TaskStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Task:
    """任务节点"""
    id: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: str = None
    dependencies: List[str] = field(default_factory=list)
    tool_calls: List[Dict] = field(default_factory=list)


class BaseAgent:
    """
    AI Agent 基类
    支持: 任务分解、工具调用链、记忆管理、反思机制
    """

    def __init__(self, name: str, llm_client=None, tools: Dict[str, Callable] = None):
        self.name = name
        self.llm = llm_client
        self.tools = tools or {}
        self.memory = []
        self.tasks = {}
        self.max_iterations = 10
        self.current_iteration = 0

    def register_tool(self, name: str, func: Callable, description: str = ""):
        """注册工具"""
        self.tools[name] = {
            "function": func,
            "description": description
        }

    def plan(self, objective: str, context: Dict = None) -> List[Task]:
        """
        任务规划 - 将目标分解为可执行任务
        可由LLM驱动，也可基于规则
        """
        tasks = []

        if "分析" in objective or "数据" in objective:
            tasks.append(Task("1", "加载并理解数据"))
            tasks.append(Task("2", "数据清洗与预处理", dependencies=["1"]))
            tasks.append(Task("3", "探索性数据分析", dependencies=["1"]))
            tasks.append(Task("4", "特征工程", dependencies=["2"]))
            tasks.append(Task("5", "模型训练与评估", dependencies=["4"]))
            tasks.append(Task("6", "生成分析报告", dependencies=["3", "5"]))
        elif "预测" in objective or "训练" in objective:
            tasks.append(Task("1", "准备训练数据"))
            tasks.append(Task("2", "训练模型", dependencies=["1"]))
            tasks.append(Task("3", "评估模型性能", dependencies=["2"]))
        else:
            tasks.append(Task("1", objective))

        for task in tasks:
            self.tasks[task.id] = task

        return tasks

    def execute_task(self, task: Task, context: Dict = None) -> Any:
        """执行单个任务"""
        task.status = TaskStatus.IN_PROGRESS

        try:
            result = self._route_to_tool(task, context)
            task.result = result
            task.status = TaskStatus.COMPLETED

            self.memory.append({
                "task": task.description,
                "result": result,
                "status": "success"
            })

            return result

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            self.memory.append({
                "task": task.description,
                "error": str(e),
                "status": "failed"
            })
            raise

    def _route_to_tool(self, task: Task, context: Dict = None):
        """任务路由 - 将任务分配给合适的工具"""
        desc = task.description.lower()

        if "加载" in desc or "读取" in desc:
            if "data_tools" in self.tools:
                file_path = context.get("file_path") if context else None
                if file_path:
                    return self.tools["data_tools"]["function"].load_data(file_path)

        elif "清洗" in desc or "预处理" in desc:
            if "data_tools" in self.tools:
                data_id = context.get("data_id") if context else None
                if data_id:
                    return self.tools["data_tools"]["function"].clean_data(data_id)

        elif "训练" in desc or "模型" in desc:
            if "ml_tools" in self.tools:
                X = context.get("X")
                y = context.get("y")
                if X is not None and y is not None:
                    return self.tools["ml_tools"]["function"].auto_train(X, y)

        return {"message": f"任务 '{task.description}' 需要手动处理", "task": task.description}

    def reflect(self, task: Task) -> str:
        """反思机制 - 评估执行结果并决定下一步"""
        if task.status == TaskStatus.FAILED:
            return f"任务失败: {task.error}。需要重新规划或调整策略。"

        if isinstance(task.result, dict):
            if task.result.get("success"):
                return f"任务成功完成。结果: {task.result.get('message', 'OK')}"
            else:
                return f"任务执行异常: {task.result.get('error', '未知错误')}"

        return "任务执行完毕。"

    def run(self, objective: str, context: Dict = None) -> Dict[str, Any]:
        """主执行循环"""
        print(f"\n🚀 Agent [{self.name}] 启动")
        print(f"📝 目标: {objective}")
        print("=" * 50)

        tasks = self.plan(objective, context)
        print(f"📋 任务规划完成，共 {len(tasks)} 个任务")

        results = {}
        for task in tasks:
            for dep_id in task.dependencies:
                if dep_id in self.tasks and self.tasks[dep_id].status != TaskStatus.COMPLETED:
                    print(f"⏳ 等待依赖任务 {dep_id} 完成...")
                    continue

            print(f"\n▶️ 执行任务 [{task.id}]: {task.description}")
            try:
                result = self.execute_task(task, context)
                results[task.id] = result
                reflection = self.reflect(task)
                print(f"✅ {reflection}")
            except Exception as e:
                print(f"❌ 任务失败: {e}")
                results[task.id] = {"error": str(e)}

        summary = self._generate_summary(results)
        print(f"\n🏁 Agent [{self.name}] 执行完成")
        print(f"📊 总结: {summary}")

        return {
            "objective": objective,
            "tasks_completed": sum(1 for t in tasks if t.status == TaskStatus.COMPLETED),
            "tasks_failed": sum(1 for t in tasks if t.status == TaskStatus.FAILED),
            "results": results,
            "summary": summary,
            "memory": self.memory
        }

    def _generate_summary(self, results: Dict) -> str:
        """生成执行摘要"""
        success_count = sum(1 for r in results.values() 
                          if isinstance(r, dict) and r.get("success"))
        total = len(results)
        return f"完成 {success_count}/{total} 个任务"


class DataScienceAgent(BaseAgent):
    """
    数据科学专用Agent
    整合数据工具 + ML工具，实现端到端数据分析
    """

    def __init__(self, llm_client=None):
        # 使用 sys.path 确保能导入 tools 模块
        import sys
        import os
        src_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)

        from data_tools import DataTools
        from ml_tools import MLTools

        super().__init__("DataScienceAgent", llm_client)

        self.data_tools = DataTools()
        self.ml_tools = MLTools()

        self.register_tool("data_tools", self.data_tools, "数据加载、清洗、分析工具")
        self.register_tool("ml_tools", self.ml_tools, "机器学习模型训练工具")

        self.current_data_id = None
        self.current_X = None
        self.current_y = None

    def analyze_dataset(self, file_path: str, target_col: str = None) -> Dict[str, Any]:
        """端到端数据分析流程"""
        print(f"\n🔬 开始分析数据集: {file_path}")

        # Step 1: 加载数据
        load_result = self.data_tools.load_data(file_path)
        if not load_result["success"]:
            return load_result

        data_id = load_result["data_id"]
        self.current_data_id = data_id

        print(self.data_tools.get_data_summary(data_id))

        # Step 2: 数据清洗
        clean_result = self.data_tools.clean_data(data_id)
        if clean_result["success"]:
            data_id = clean_result["new_data_id"]
            self.current_data_id = data_id
            print(f"✅ {clean_result['message']}")

        df = self.data_tools.get_dataframe(data_id)

        # Step 3: 自动推断目标变量
        if target_col is None:
            target_col = self._infer_target_column(df)
            print(f"🎯 自动推断目标变量: {target_col}")

        # Step 4: 预处理
        X, y = self.ml_tools.preprocess_features(df, target_col)
        self.current_X = X
        self.current_y = y

        # 对字符串标签进行编码
        from sklearn.preprocessing import LabelEncoder
        import pandas as pd
        if y.dtype == object:
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y.astype(str)), name=y.name)

        print(f"✅ 特征预处理完成，特征数: {X.shape[1]}")

        # Step 5: 自动训练模型
        train_result = self.ml_tools.auto_train(X, y)

        if train_result["success"]:
            print(f"\n🏆 最优模型:")
            best = train_result["best_model"]
            print(self.ml_tools.get_model_summary(best["model_id"]))

        return {
            "success": True,
            "data_summary": self.data_tools.get_data_summary(data_id),
            "cleaning_result": clean_result,
            "target_column": target_col,
            "training_result": train_result
        }

    def _infer_target_column(self, df) -> str:
        """智能推断目标变量"""
        candidates = []
        for col in df.columns:
            score = 0
            if col == df.columns[-1]:
                score += 10
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio < 0.1:
                score += 5
            if any(keyword in col.lower() for keyword in ['target', 'label', 'class', 'y', 'output', 'result']):
                score += 20
            candidates.append((col, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]
