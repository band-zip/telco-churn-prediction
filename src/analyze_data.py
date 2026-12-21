import matplotlib.pyplot as plt
import seaborn as sns

from utils import DataError, FIGURE_DIR, TelcoDataLoader

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

try:
    df = TelcoDataLoader().load()
except DataError as exc:
    raise SystemExit(f"数据加载失败：{exc}")

# 设置绘图风格
sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def save_figure(filename):
    """保存当前图表并关闭画布，避免阻塞脚本。"""
    plt.tight_layout()
    output_path = FIGURE_DIR / filename
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存：{output_path}")


# 1. 查看目标变量分布
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Churn")
plt.title("客户流失分布")
plt.xlabel("是否流失")
plt.ylabel("客户数量")
save_figure("10_churn_distribution_detail.png")

# 2. 比较流失与未流失客户的入网时长
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    bins=30,
    element="step",
    stat="density",
    common_norm=False,
)
plt.title("不同流失状态的入网时长分布")
plt.xlabel("入网时长（月）")
plt.ylabel("密度")
save_figure("11_tenure_by_churn.png")

# 3. 计算不同合同类型的流失率
contract_churn = (
    df.groupby("Contract", observed=True)["Churn"]
    .apply(lambda s: (s == "Yes").mean())
    .sort_values(ascending=False)
)

print("\n不同合同类型的流失率：")
print((contract_churn * 100).round(2).astype(str) + "%")

plt.figure(figsize=(8, 5))
sns.barplot(
    data=df,
    x="Contract",
    y=df["Churn"].eq("Yes").astype(int),
    errorbar=None,
)
plt.title("不同合同类型的流失率")
plt.xlabel("合同类型")
plt.ylabel("流失率")
save_figure("12_contract_churn_rate_detail.png")

# 4. 查看流失与未流失客户的月费用
print("\n不同流失状态的月费用统计：")
print(
    df.groupby("Churn")["MonthlyCharges"]
    .agg(["count", "mean", "median"])
    .round(2)
)

print(f"\n图表已保存至：{FIGURE_DIR}")
