import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from utils import FIGURE_DIR, ModelEvaluator, ResultFileError

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def save_figure(filename):
    """保存当前图表并关闭画布。"""
    plt.tight_layout()
    output_path = FIGURE_DIR / filename
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"已保存：{output_path}")


# =========================
# 1. 读取训练脚本写入的指标
# =========================
try:
    data = ModelEvaluator.load_metrics()
except ResultFileError as exc:
    raise SystemExit(f"读取评估结果失败：{exc}")

MODEL_LABELS = [
    ("logistic_regression", "逻辑回归"),
    ("random_forest", "原始随机森林"),
    ("tuned_random_forest", "优化随机森林"),
]

rows = []
for key, label in MODEL_LABELS:
    if key not in data:
        raise SystemExit(f"results 缺少 {key} 的结果，请先运行对应的训练脚本。")
    m = data[key]
    rows.append(
        {
            "模型": label,
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1-score": m["f1"],
            "ROC-AUC": m["roc_auc"],
        }
    )

metrics = pd.DataFrame(rows)
metrics_long = metrics.melt(
    id_vars="模型", var_name="评估指标", value_name="得分"
)

# =========================
# 2. 图 7：三个模型的测试集性能对比
# =========================
plt.figure(figsize=(11, 6))
sns.barplot(
    data=metrics_long,
    x="评估指标",
    y="得分",
    hue="模型",
)
plt.ylim(0, 1)
plt.title("不同模型的测试集性能对比")
plt.xlabel("评估指标")
plt.ylabel("得分")
plt.legend(title="模型")
save_figure("07_model_comparison.png")

# =========================
# 3. 图 8：随机森林内置特征重要性
# =========================
rf_result = data.get("random_forest", {})
feature_importance = pd.DataFrame(rf_result.get("feature_importance", []))
if feature_importance.empty:
    raise SystemExit("结果文件中没有特征重要性数据，请重新运行 train_random_forest.py。")

feature_importance = feature_importance.rename(
    columns={"feature": "特征", "importance": "重要性"}
).sort_values("重要性", ascending=True)

plt.figure(figsize=(10, 8))
sns.barplot(data=feature_importance, x="重要性", y="特征")
plt.title("随机森林内置特征重要性 Top 15")
plt.xlabel("特征重要性")
plt.ylabel("特征")
save_figure("08_feature_importance.png")

# =========================
# 4. 图 9：置换特征重要性
# =========================
permutation_importance = pd.DataFrame(
    rf_result.get("permutation_importance", [])
)
if permutation_importance.empty:
    raise SystemExit("结果文件中没有置换重要性数据，请重新运行 train_random_forest.py。")

permutation_importance = permutation_importance.rename(
    columns={
        "feature": "特征",
        "importance_mean": "平均重要性",
        "importance_std": "标准差",
    }
).sort_values("平均重要性", ascending=True)

plt.figure(figsize=(10, 8))
plt.barh(
    permutation_importance["特征"],
    permutation_importance["平均重要性"],
    xerr=permutation_importance["标准差"],
    capsize=3,
)
plt.axvline(x=0, linewidth=1)
plt.title("随机森林置换特征重要性 Top 15")
plt.xlabel("ROC-AUC 平均变化（含标准差）")
plt.ylabel("特征")
save_figure("09_permutation_importance.png")

print("\n模型对比与特征重要性图表生成完毕！")
print("数据来源：reports/metrics.json（由训练脚本自动写入）")
