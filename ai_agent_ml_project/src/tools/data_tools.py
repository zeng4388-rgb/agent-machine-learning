"""
数据工具模块 - 为Agent提供数据操作能力
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import json


class DataTools:
    """数据操作工具集"""

    def __init__(self):
        self.data_cache = {}
        self.metadata = {}

    def load_data(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """加载数据文件"""
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path, **kwargs)
            elif file_path.endswith('.xlsx'):
                df = pd.read_excel(file_path, **kwargs)
            elif file_path.endswith('.parquet'):
                df = pd.read_parquet(file_path, **kwargs)
            else:
                raise ValueError(f"不支持的文件格式: {file_path}")

            # 缓存数据
            data_id = f"data_{len(self.data_cache)}"
            self.data_cache[data_id] = df

            # 生成元数据
            metadata = self._generate_metadata(df)
            self.metadata[data_id] = metadata

            return {
                "success": True,
                "data_id": data_id,
                "shape": df.shape,
                "columns": df.columns.tolist(),
                "metadata": metadata,
                "message": f"成功加载数据，形状: {df.shape}"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _generate_metadata(self, df: pd.DataFrame) -> Dict:
        """生成数据元数据"""
        metadata = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "columns": {},
            "missing_values": df.isnull().sum().to_dict(),
            "missing_rate": (df.isnull().sum() / len(df)).to_dict(),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024**2
        }

        for col in df.columns:
            col_info = {
                "dtype": str(df[col].dtype),
                "unique_count": df[col].nunique(),
                "missing_count": int(df[col].isnull().sum()),
            }

            if pd.api.types.is_numeric_dtype(df[col]):
                col_info.update({
                    "type": "numeric",
                    "min": float(df[col].min()) if not pd.isna(df[col].min()) else None,
                    "max": float(df[col].max()) if not pd.isna(df[col].max()) else None,
                    "mean": float(df[col].mean()) if not pd.isna(df[col].mean()) else None,
                    "std": float(df[col].std()) if not pd.isna(df[col].std()) else None,
                })
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                col_info["type"] = "datetime"
            else:
                col_info["type"] = "categorical"
                if df[col].nunique() <= 20:
                    col_info["top_values"] = df[col].value_counts().head(10).to_dict()

            metadata["columns"][col] = col_info

        return metadata

    def get_data_summary(self, data_id: str) -> str:
        """获取数据摘要（供LLM阅读）"""
        if data_id not in self.data_cache:
            return "错误: 数据ID不存在"

        df = self.data_cache[data_id]
        meta = self.metadata[data_id]

        summary = f"""
📊 数据概览
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• 数据形状: {df.shape[0]} 行 × {df.shape[1]} 列
• 内存占用: {meta['memory_usage_mb']:.2f} MB
• 缺失值情况:
"""
        for col, rate in meta["missing_rate"].items():
            if rate > 0:
                summary += f"  - {col}: {rate*100:.1f}% 缺失\n"

        summary += "\n📋 字段详情:\n"
        for col, info in meta["columns"].items():
            summary += f"\n【{col}】{info['dtype']} | 唯一值: {info['unique_count']} | 缺失: {info['missing_count']}\n"
            if info.get("type") == "numeric":
                summary += f"  范围: [{info.get('min'):.2f}, {info.get('max'):.2f}] | 均值: {info.get('mean'):.2f}\n"
            elif info.get("top_values"):
                summary += f"  主要取值: {list(info['top_values'].keys())[:5]}\n"

        return summary

    def clean_data(self, data_id: str, strategy: str = "auto") -> Dict[str, Any]:
        """数据清洗"""
        if data_id not in self.data_cache:
            return {"success": False, "error": "数据ID不存在"}

        df = self.data_cache[data_id].copy()
        original_shape = df.shape

        # 自动清洗策略
        if strategy == "auto":
            # 删除完全缺失的列
            df = df.dropna(axis=1, how='all')
            # 删除完全缺失的行
            df = df.dropna(axis=0, how='all')
            # 处理重复值
            df = df.drop_duplicates()
            # 数值型缺失值用中位数填充
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if df[col].isnull().any():
                    df[col] = df[col].fillna(df[col].median())
            # 类别型缺失值用众数填充
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns
            for col in categorical_cols:
                if df[col].isnull().any():
                    df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "未知")

        # 更新缓存
        new_id = f"{data_id}_cleaned"
        self.data_cache[new_id] = df
        self.metadata[new_id] = self._generate_metadata(df)

        return {
            "success": True,
            "new_data_id": new_id,
            "original_shape": original_shape,
            "new_shape": df.shape,
            "rows_removed": original_shape[0] - df.shape[0],
            "message": f"清洗完成: {original_shape} -> {df.shape}"
        }

    def get_dataframe(self, data_id: str) -> Optional[pd.DataFrame]:
        """获取DataFrame对象"""
        return self.data_cache.get(data_id)
