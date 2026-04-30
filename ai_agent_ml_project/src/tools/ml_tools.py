"""
机器学习工具模块 - 为Agent提供ML能力
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge, ElasticNet
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
import warnings
import sys
import io
import logging

# 彻底屏蔽 LightGBM 的 C++ 日志
logging.getLogger("lightgbm").setLevel(logging.ERROR)
warnings.filterwarnings('ignore')

# 尝试导入 xgboost 和 lightgbm，失败则跳过
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    xgb = None

try:
    _old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    import lightgbm as lgb
    sys.stdout = _old_stdout
    HAS_LGB = True
except ImportError:
    sys.stdout = _old_stdout if '_old_stdout' in dir() else sys.stdout
    HAS_LGB = False
    lgb = None


class MLTools:
    """机器学习工具集"""

    MODELS = {
        "classification": {},
        "regression": {}
    }

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.trained_models = {}
        self.preprocessors = {}
        self.label_encoders = {}

        # 动态注册可用模型
        self.MODELS["classification"]["random_forest"] = RandomForestClassifier
        self.MODELS["classification"]["logistic_regression"] = LogisticRegression
        self.MODELS["classification"]["svm"] = SVC

        self.MODELS["regression"]["random_forest"] = RandomForestRegressor
        self.MODELS["regression"]["ridge"] = Ridge
        self.MODELS["regression"]["elastic_net"] = ElasticNet

        if HAS_XGB:
            self.MODELS["classification"]["xgboost"] = xgb.XGBClassifier
            self.MODELS["regression"]["xgboost"] = xgb.XGBRegressor

        if HAS_LGB:
            self.MODELS["classification"]["lightgbm"] = lgb.LGBMClassifier
            self.MODELS["regression"]["lightgbm"] = lgb.LGBMRegressor

    def detect_problem_type(self, y: pd.Series) -> str:
        """自动检测问题类型"""
        if pd.api.types.is_numeric_dtype(y):
            unique_ratio = y.nunique() / len(y)
            if unique_ratio < 0.05 or y.nunique() <= 10:
                return "classification"
            return "regression"
        return "classification"

    def preprocess_features(self, df: pd.DataFrame, target_col: str, 
                           scaling: str = "standard") -> Tuple[pd.DataFrame, pd.Series]:
        """特征预处理"""
        X = df.drop(columns=[target_col])
        y = df[target_col].copy()

        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

        X_processed = X.copy()
        for col in categorical_cols:
            le = LabelEncoder()
            X_processed[col] = le.fit_transform(X_processed[col].astype(str))
            self.label_encoders[col] = le

        if scaling == "standard":
            scaler = StandardScaler()
        elif scaling == "minmax":
            scaler = MinMaxScaler()
        elif scaling == "robust":
            scaler = RobustScaler()
        else:
            scaler = None

        if scaler and numeric_cols:
            X_processed[numeric_cols] = scaler.fit_transform(X_processed[numeric_cols])
            self.preprocessors['scaler'] = scaler
            self.preprocessors['numeric_cols'] = numeric_cols

        return X_processed, y

    def train_model(self, X: pd.DataFrame, y: pd.Series, 
                   model_name: str, problem_type: str = None,
                   test_size: float = 0.2, cv_folds: int = 5) -> Dict[str, Any]:
        """训练单个模型"""

        if problem_type is None:
            problem_type = self.detect_problem_type(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, 
            stratify=y if problem_type == "classification" else None
        )

        model_class = self.MODELS[problem_type].get(model_name)
        if model_class is None:
            return {"success": False, "error": f"不支持的模型: {model_name}"}

        # 初始化模型参数
        kwargs = {"random_state": self.random_state}
        if model_name == "xgboost":
            kwargs["verbosity"] = 0  # XGBoost 合法范围 [0,3]
        elif model_name == "lightgbm":
            kwargs["verbosity"] = -1
            kwargs["verbose"] = -1
        elif model_name == "logistic_regression":
            kwargs["max_iter"] = 1000
        elif model_name == "svm":
            kwargs["probability"] = True
        elif model_name == "elastic_net":
            kwargs["max_iter"] = 10000

        model = model_class(**kwargs)

        # 训练（完全静默）
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            model.fit(X_train, y_train)
        finally:
            sys.stdout = old_stdout

        y_pred = model.predict(X_test)
        y_pred_proba = None
        if hasattr(model, "predict_proba") and problem_type == "classification":
            try:
                y_pred_proba = model.predict_proba(X_test)
            except:
                pass

        # 交叉验证（静默）
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            cv_scores = cross_val_score(
                model, X_train, y_train, cv=cv_folds, 
                scoring='accuracy' if problem_type == "classification" else 'r2'
            )
        finally:
            sys.stdout = old_stdout

        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba, problem_type)
        metrics["cv_mean"] = float(cv_scores.mean())
        metrics["cv_std"] = float(cv_scores.std())

        feature_importance = None
        if hasattr(model, "feature_importances_"):
            feature_importance = dict(zip(X.columns, model.feature_importances_.tolist()))
        elif hasattr(model, "coef_"):
            coef = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
            feature_importance = dict(zip(X.columns, np.abs(coef).tolist()))

        model_id = f"{model_name}_{problem_type}_{len(self.trained_models)}"
        self.trained_models[model_id] = {
            "model": model,
            "metrics": metrics,
            "feature_importance": feature_importance,
            "problem_type": problem_type,
            "model_name": model_name
        }

        return {
            "success": True,
            "model_id": model_id,
            "model_name": model_name,
            "problem_type": problem_type,
            "metrics": metrics,
            "feature_importance": feature_importance,
            "test_size": len(X_test),
            "train_size": len(X_train)
        }

    def _calculate_metrics(self, y_true, y_pred, y_pred_proba, problem_type):
        """计算评估指标"""
        metrics = {}

        if problem_type == "classification":
            metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
            metrics["precision"] = float(precision_score(y_true, y_pred, average='weighted', zero_division=0))
            metrics["recall"] = float(recall_score(y_true, y_pred, average='weighted', zero_division=0))
            metrics["f1"] = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
            if y_pred_proba is not None and len(np.unique(y_true)) == 2:
                try:
                    metrics["auc"] = float(roc_auc_score(y_true, y_pred_proba[:, 1]))
                except:
                    pass
        else:
            metrics["mse"] = float(mean_squared_error(y_true, y_pred))
            metrics["rmse"] = float(np.sqrt(metrics["mse"]))
            metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
            metrics["r2"] = float(r2_score(y_true, y_pred))

        return metrics

    def auto_train(self, X: pd.DataFrame, y: pd.Series, 
                   problem_type: str = None, top_n: int = 3) -> Dict[str, Any]:
        """自动训练多个模型并返回最优结果"""

        if problem_type is None:
            problem_type = self.detect_problem_type(y)

        available_models = list(self.MODELS[problem_type].keys())
        results = []

        print(f"🤖 开始自动训练，问题类型: {problem_type}，模型数量: {len(available_models)}")

        for model_name in available_models:
            try:
                result = self.train_model(X, y, model_name, problem_type)
                if result["success"]:
                    results.append(result)
                    print(f"  ✅ {model_name}: F1={result['metrics']['f1']:.4f}" if problem_type == "classification" else f"  ✅ {model_name}: R2={result['metrics']['r2']:.4f}")
            except Exception as e:
                print(f"  ❌ {model_name} 训练失败: {e}")

        if problem_type == "classification":
            results.sort(key=lambda x: x["metrics"]["f1"], reverse=True)
        else:
            results.sort(key=lambda x: x["metrics"]["r2"], reverse=True)

        top_results = results[:top_n]

        return {
            "success": True,
            "problem_type": problem_type,
            "total_models": len(available_models),
            "successful_models": len(results),
            "top_models": top_results,
            "best_model": top_results[0] if top_results else None
        }

    def get_model_summary(self, model_id: str) -> str:
        """获取模型摘要"""
        if model_id not in self.trained_models:
            return "错误: 模型ID不存在"

        info = self.trained_models[model_id]
        metrics = info["metrics"]

        summary = f"""
🎯 模型: {info['model_name']} ({info['problem_type']})
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        for metric, value in metrics.items():
            summary += f"• {metric.upper()}: {value:.4f}\n"

        if info["feature_importance"]:
            sorted_features = sorted(info["feature_importance"].items(), 
                                    key=lambda x: x[1], reverse=True)[:10]
            summary += "\n📊 Top 10 重要特征:\n"
            for feat, imp in sorted_features:
                summary += f"  {feat}: {imp:.4f}\n"

        return summary
