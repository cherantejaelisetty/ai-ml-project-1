from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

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

# 2. Build X and y
candidate_features = ["pclass", "sex_encoded", "age", "fare", "embarked_Q", "embarked_S"]
features = [c for c in candidate_features if c in df.columns]
X = df[features]
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))

# 4. Train Logistic Regression for comparison
lr = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
lr.fit(X_train, y_train)
lr_acc = accuracy_score(y_test, lr.predict(X_test))

print("=== Model Accuracy Comparison ===")
print(f"Logistic Regression Accuracy: {lr_acc:.4f}")
print(f"Random Forest Accuracy:       {rf_acc:.4f}")
print(f"Difference (RF - LR):         {rf_acc - lr_acc:+.4f}")

# 5. Extract & print sorted feature importances
importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\n=== Feature Importances ===")
print(importances.round(4))

# 6. Plot and save bar chart
plt.figure(figsize=(8, 5))
importances.sort_values(ascending=True).plot(kind="barh", color="#2b6cb0")
plt.title("Random Forest Feature Importances — Titanic Dataset")
plt.xlabel("Importance Score")
plt.tight_layout()

Path("docs").mkdir(exist_ok=True)
plt.savefig("docs/w3d3_feature_importance.png", dpi=150)
plt.show()
