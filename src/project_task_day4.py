from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load dataset from W2D3 (or fallback to W2D2 / W2D1)
possible_paths = [
    Path("scaled_df.csv"),
    Path("data/scaled_df.csv"),
    Path("encoded_df.csv"),
    Path("data/encoded_df.csv"),
    Path("cleaned_df.csv"),
    Path("data/cleaned_df.csv"),
]
data_path = next((p for p in possible_paths if p.exists()), None)
if data_path is None:
    raise FileNotFoundError("Run W2D1–W2D3 first to generate cleaned/encoded/scaled CSV.")

df = pd.read_csv(data_path)
print(f"Loaded {data_path} | Shape: {df.shape}")

# 2. Numeric columns & correlation with target ('survived')
numerics = df.select_dtypes(include="number")
corr_with_target = numerics.corr()["survived"].sort_values(ascending=False)

print("\n=== Correlation with 'survived' ===")
print(corr_with_target.round(4))

# 3. Correlation Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(numerics.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap — Titanic Dataset")
plt.tight_layout()

Path("docs").mkdir(exist_ok=True)
plt.savefig("docs/w2d4_correlation_heatmap.png", dpi=150)
plt.show()

# 4. Select final features (|corr| >= 0.05, excluding target & leaky columns)
drop_cols = {"survived", "alive"}
selected_features = [
    col for col, val in corr_with_target.items()
    if col not in drop_cols and abs(val) >= 0.05
]
print("\n=== Final Selected Features ===")
print(selected_features)
