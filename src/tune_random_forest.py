import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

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

# 4. 划分训练集 / 验证集 / 测试集
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.2,
    random_state=42,
    stratify=y_train_full,
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

# 5. 在验证集上比较三组参数
configs = [
    {"name": "A_depth10", "max_depth": 10, "min_samples_leaf": 2},
    {"name": "B_depth20", "max_depth": 20, "min_samples_leaf": 2},
    {"name": "C_leaf4", "max_depth": None, "min_samples_leaf": 4},
]

results = []
for config in configs:
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=config["max_depth"],
                    min_samples_leaf=config["min_samples_leaf"],
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    val_prob = model.predict_proba(X_val)[:, 1]
    val_metrics = ModelEvaluator(y_val, val_prob).metrics()
    results.append(
        {
            "model": config["name"],
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
        }
    )

results_df = pd.DataFrame(results).sort_values("val_roc_auc", ascending=False)
print("\n===== 验证集参数比较 =====")
print(results_df.to_string(index=False))

# 6. 用验证集选出的参数在完整训练集上重训，测试集只做最终评估
best_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)
best_model.fit(X_train_full, y_train_full)

test_prob = best_model.predict_proba(X_test)[:, 1]
metrics = ModelEvaluator(y_test, test_prob).metrics()

print("\n===== 最终测试集评估：A_depth10 =====")
print(f"Accuracy : {metrics['accuracy']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall   : {metrics['recall']:.4f}")
print(f"F1-score : {metrics['f1']:.4f}")
print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")

ModelEvaluator.save_metrics({"tuned_random_forest": metrics})
print("\n优化随机森林指标已写入 reports/metrics.json")
