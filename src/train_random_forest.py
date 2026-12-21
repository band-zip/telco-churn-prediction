import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix

from utils import DataError, ModelEvaluator, TelcoDataLoader

# 1. 加载并清洗数据
try:
    df = TelcoDataLoader().load()
except DataError as exc:
    raise SystemExit(f"数据加载失败：{exc}")

# 2. 构造特征 X 和目标 y
X, y = TelcoDataLoader.split_xy(df)

# 3. 自动区分数值特征和类别特征
numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

print("数值特征：", numeric_features)
print("类别特征：", categorical_features)

# 4. 划分训练集和测试集（分层抽样，固定随机种子）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("训练集大小：", X_train.shape)
print("测试集大小：", X_test.shape)

# 5. 定义预处理
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

# 6. 建立随机森林模型
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)
model.fit(X_train, y_train)

# 7. 置换重要性（在原始测试特征上计算）
perm_result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    n_jobs=-1,
)

perm_df = pd.DataFrame(
    {
        "feature": X_test.columns,
        "importance_mean": perm_result.importances_mean,
        "importance_std": perm_result.importances_std,
    }
).sort_values("importance_mean", ascending=False)

print("\n===== 置换重要性 Top 15 =====")
print(perm_df.head(15).to_string(index=False))

# 8. 随机森林内置特征重要性
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
rf_model = model.named_steps["classifier"]
importance_df = pd.DataFrame(
    {
        "feature": feature_names,
        "importance": rf_model.feature_importances_,
    }
).sort_values("importance", ascending=False)

print("\n===== Top 15 特征重要性 =====")
print(importance_df.head(15).to_string(index=False))

# 9. 预测与评估
y_prob = model.predict_proba(X_test)[:, 1]
evaluator = ModelEvaluator(y_test, y_prob)

print("\n===== 分类阈值实验 =====")
for row in evaluator.threshold_report():
    print(f"\n阈值：{row['threshold']}")
    print(f"Precision：{row['precision']:.4f}")
    print(f"Recall：   {row['recall']:.4f}")
    print(f"F1：       {row['f1']:.4f}")
    print(f"误报 FP：  {row['fp']}")
    print(f"漏报 FN：  {row['fn']}")

metrics = evaluator.metrics()
print("\n===== 随机森林模型评估 =====")
print(f"Accuracy : {metrics['accuracy']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall   : {metrics['recall']:.4f}")
print(f"F1-score : {metrics['f1']:.4f}")
print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")

print("\n分类报告：")
print(
    classification_report(
        y_test,
        evaluator.predict(),
        target_names=["未流失", "已流失"],
        zero_division=0,
    )
)

print("混淆矩阵：")
print(confusion_matrix(y_test, evaluator.predict()))

# 10. 保存指标与特征重要性，供绘图脚本读取
top_features = [
    {
        "feature": str(row["feature"]).split("__", 1)[-1],
        "importance": round(float(row["importance"]), 6),
    }
    for _, row in importance_df.head(15).iterrows()
]
top_permutation = [
    {
        "feature": str(row["feature"]),
        "importance_mean": round(float(row["importance_mean"]), 6),
        "importance_std": round(float(row["importance_std"]), 6),
    }
    for _, row in perm_df.head(15).iterrows()
]

ModelEvaluator.save_metrics(
    {
        "random_forest": {
            **metrics,
            "feature_importance": top_features,
            "permutation_importance": top_permutation,
        }
    }
)
print("\n指标与特征重要性已写入 reports/metrics.json")
