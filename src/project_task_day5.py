from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load encoded/scaled dataset from earlier days
possible_paths = [
    Path("encoded_df.csv"),
    Path("data/encoded_df.csv"),
    Path("scaled_df.csv"),
    Path("data/scaled_df.csv"),
    Path("cleaned_df.csv"),
    Path("data/cleaned_df.csv"),
]
data_path = next((p for p in possible_paths if p.exists()), None)
if data_path is None:
    raise FileNotFoundError("Run W2D1–W2D3 first to generate cleaned/encoded/scaled CSV.")

df = pd.read_csv(data_path)

# 2. Build final feature list (no target or leaky columns like 'alive')
candidate_features = ["pclass", "sex_encoded", "age", "fare", "embarked_Q", "embarked_S"]
features = [c for c in candidate_features if c in df.columns]

X = df[features]
y = df["survived"]

# 3. Stratified 80/20 train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train shape: X={X_train.shape}, y={y_train.shape}")
print(f"Test  shape: X={X_test.shape}, y={y_test.shape}")

print("\n=== Class Balance Confirmation ===")
print("Full dataset survival rate: ", round(y.mean(), 4))
print("Train set    survival rate: ", round(y_train.mean(), 4))
print("Test  set    survival rate: ", round(y_test.mean(), 4))

# 4. Data leakage check
assert "survived" not in X.columns and "alive" not in X.columns, "Target leakage detected!"
assert X_train.isnull().sum().sum() == 0, "Missing values found in X_train!"
print("\nNo data leakage and zero missing values confirmed.")
