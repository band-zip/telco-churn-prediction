from utils import DataError, TelcoDataLoader

try:
    df = TelcoDataLoader().read_raw()
except DataError as exc:
    raise SystemExit(f"数据加载失败：{exc}")

print("数据集形状：", df.shape)
print("数据前五行：", df.head())
print("数据字段类型：", df.dtypes)
print("缺失值数量：", df.isnull().sum())
print("目标变量分布：", df["Churn"].value_counts(dropna=False))


