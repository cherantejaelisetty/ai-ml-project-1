from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# 1. Load encoded/cleaned dataset from Week 2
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
    raise FileNotFoundError("Run W2D1–W2D2 first to generate encoded_df.csv or cleaned_df.csv.")

df = pd.read_csv(data_path)

# 2. Build X and y (matching W2D5 features)
candidate_features = ["pclass", "sex_encoded", "age", "fare", "embarked_Q", "embarked_S"]
features = [c for c in candidate_features if c in df.columns]
X = df[features]
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train Logistic Regression (Pipeline with StandardScaler for clean convergence)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 4. Evaluate
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}")
assert acc >= 0.70, f"Expected accuracy >= 0.70, got {acc:.4f}"

print("\n=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=["Not Survived", "Survived"]))
