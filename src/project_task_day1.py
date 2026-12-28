from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer

# 1. Load dataset (checks data/train.csv, titanic.csv, or ../data/train.csv)
possible_paths = [Path("titanic.csv"), Path("data/train.csv"), Path("../data/train.csv")]
data_path = next((p for p in possible_paths if p.exists()), None)

if data_path is None:
    import seaborn as sns
    data_path = Path("data/train.csv")
    data_path.parent.mkdir(parents=True, exist_ok=True)
    sns.load_dataset("titanic").to_csv(data_path, index=False)

df = pd.read_csv(data_path)

print("=== Missing Values BEFORE ===")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 2. Numeric imputation (median for age and fare)
df["age"] = df["age"].fillna(df["age"].median())
if "fare" in df.columns:
    df["fare"] = df["fare"].fillna(df["fare"].median())

# 3. Categorical imputation (mode for embarked)
if "embarked" in df.columns:
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
if "embark_town" in df.columns:
    df["embark_town"] = df["embark_town"].fillna(df["embark_town"].mode()[0])

# 4. Drop high-missing columns (>40% null)
for col in ["deck", "cabin"]:
    if col in df.columns:
        df = df.drop(columns=[col])

print("\n=== Missing Values AFTER ===")
print(df.isnull().sum().sum(), "total nulls remaining")

# 5. Save cleaned dataset
df.to_csv("cleaned_df.csv", index=False)
Path("data").mkdir(exist_ok=True)
df.to_csv("data/cleaned_df.csv", index=False)
print(f"\nSaved cleaned_df.csv | Shape: {df.shape}")

# 6. Bonus: Compare KNNImputer for age
raw_df = pd.read_csv(data_path)
knn_cols = [c for c in ["pclass", "age", "sibsp", "parch", "fare"] if c in raw_df.columns]
knn = KNNImputer(n_neighbors=5)
df_knn = pd.DataFrame(knn.fit_transform(raw_df[knn_cols]), columns=knn_cols)
print(f"Median-imputed age mean: {df['age'].mean():.2f}")
print(f"KNN-imputed age mean:    {df_knn['age'].mean():.2f}")
