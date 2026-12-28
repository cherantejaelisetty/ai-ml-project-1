from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# 1. Load dataset from W2D2 (or fallback to W2D1)
possible_paths = [
    Path("encoded_df.csv"),
    Path("data/encoded_df.csv"),
    Path("cleaned_df.csv"),
    Path("data/cleaned_df.csv"),
]
data_path = next((p for p in possible_paths if p.exists()), None)
if data_path is None:
    raise FileNotFoundError("Run W2D1/W2D2 first to generate encoded_df.csv or cleaned_df.csv")

df = pd.read_csv(data_path)
print(f"Loaded {data_path} | Shape: {df.shape}")

# 2. Standard Scaling on 'age' (mean=0, std=1)
ss = StandardScaler()
df["age_scaled"] = ss.fit_transform(df[["age"]])

# 3. Min-Max Scaling on 'fare' (range 0 to 1)
mm = MinMaxScaler()
df["fare_scaled"] = mm.fit_transform(df[["fare"]])

# 4. Inspect before vs after
print("\n=== Before vs After Scaling ===")
print(df[["age", "age_scaled", "fare", "fare_scaled"]].head())
print("\nSummary Stats:")
print(df[["age", "age_scaled", "fare", "fare_scaled"]].describe().round(3))

# 5. Save scaled dataset
df.to_csv("scaled_df.csv", index=False)
Path("data").mkdir(exist_ok=True)
df.to_csv("data/scaled_df.csv", index=False)
print("\nSaved scaled_df.csv")
