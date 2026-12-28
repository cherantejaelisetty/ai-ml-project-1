from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# 1. Load cleaned dataset from W2D1
possible_paths = [Path("cleaned_df.csv"), Path("data/cleaned_df.csv"), Path("../data/cleaned_df.csv")]
data_path = next((p for p in possible_paths if p.exists()), None)

if data_path is None:
    raise FileNotFoundError("cleaned_df.csv not found. Run W2D1 first!")

df = pd.read_csv(data_path)
print(f"Loaded {data_path} | Shape BEFORE encoding: {df.shape}")

# 2. Label Encoding (binary categorical column: 'sex')
le = LabelEncoder()
if "sex" in df.columns:
    df["sex_encoded"] = le.fit_transform(df["sex"])
    print("\nLabel Encoding mapping for 'sex':", dict(zip(le.classes_, le.transform(le.classes_))))

# 3. One-Hot Encoding (nominal categorical column: 'embarked')
if "embarked" in df.columns:
    df = pd.get_dummies(df, columns=["embarked"], drop_first=False, dtype=int)

print(f"\nShape AFTER encoding: {df.shape}")
print("Columns:", list(df.columns))

# 4. Save encoded dataset
df.to_csv("encoded_df.csv", index=False)
Path("data").mkdir(exist_ok=True)
df.to_csv("data/encoded_df.csv", index=False)
print("\nSaved encoded_df.csv")
print(df.head())
