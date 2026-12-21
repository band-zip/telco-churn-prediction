from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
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

# 5. 定义预处理，避免数据泄漏
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

# 6. 建立逻辑回归基线模型
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
    ]
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
evaluator = ModelEvaluator(y_test, y_prob)

# 7. 分类阈值实验（探索性分析）
print("\n===== 分类阈值实验 =====")
for row in evaluator.threshold_report():
    print(f"\n阈值：{row['threshold']}")
    print(f"Precision：{row['precision']:.4f}")
    print(f"Recall：   {row['recall']:.4f}")
    print(f"F1：       {row['f1']:.4f}")
    print(f"误报 FP：  {row['fp']}")
    print(f"漏报 FN：  {row['fn']}")

# 8. 输出评价指标
metrics = evaluator.metrics()
print("\n===== 基线模型评估 =====")
print(f"Accuracy : {metrics['accuracy']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall   : {metrics['recall']:.4f}")
print(f"F1-score : {metrics['f1']:.4f}")
print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")

print("\n分类报告：")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["未流失", "已流失"],
        zero_division=0,
    )
)

print("混淆矩阵：")
print(confusion_matrix(y_test, y_pred))

# 9. 保存结果供绘图脚本使用
ModelEvaluator.save_metrics({"logistic_regression": metrics})
print("\n指标已写入 reports/metrics.json")
