import pandas as pd
import numpy as np
import os

# 设置随机种子
np.random.seed(42)

# 生成客户流失预测数据集（分类问题）
n_samples = 1000

data = {
    "customer_id": range(1, n_samples + 1),
    "age": np.random.randint(18, 80, n_samples),
    "gender": np.random.choice(["Male", "Female"], n_samples),
    "tenure": np.random.randint(0, 72, n_samples),
    "monthly_charges": np.round(np.random.uniform(20, 120, n_samples), 2),
    "total_charges": np.round(np.random.uniform(100, 8000, n_samples), 2),
    "contract_type": np.random.choice(["Month-to-month", "One year", "Two year"], n_samples),
    "payment_method": np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n_samples),
    "internet_service": np.random.choice(["DSL", "Fiber optic", "No"], n_samples),
    "tech_support": np.random.choice(["Yes", "No"], n_samples),
    "online_security": np.random.choice(["Yes", "No"], n_samples),
}

df = pd.DataFrame(data)

# 生成目标变量（是否流失）- 基于业务规则
churn_prob = (
    0.1 +
    0.3 * (df["contract_type"] == "Month-to-month") +
    0.2 * (df["tenure"] < 12) +
    0.15 * (df["payment_method"] == "Electronic check") +
    0.1 * (df["tech_support"] == "No") +
    0.1 * (df["online_security"] == "No") +
    0.05 * (df["monthly_charges"] > 80)
)

df["churn"] = np.random.binomial(1, churn_prob.clip(0, 0.9))
df["churn"] = df["churn"].map({0: "No", 1: "Yes"})

# 添加一些缺失值（模拟真实场景）
missing_idx = np.random.choice(df.index, size=50, replace=False)
df.loc[missing_idx[:25], "monthly_charges"] = np.nan
df.loc[missing_idx[25:], "tech_support"] = np.nan

# 保存到 data 目录
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "..", "data")
os.makedirs(data_dir, exist_ok=True)
output_path = os.path.join(data_dir, "customer_churn.csv")
df.to_csv(output_path, index=False)

print(f"✅ 示例数据集已生成: {output_path}")
print(f"   样本数: {len(df)}")
print(f"   特征数: {len(df.columns) - 1}")
print(f"   目标变量: churn")
print(f"   流失率: {(df['churn'] == 'Yes').mean():.2%}")
