from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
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

# 3. Compare 3 max_depth values
print("=== Decision Tree Accuracy by max_depth ===")
for depth in [2, 4, 8]:
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, dt.predict(X_train))
    test_acc = accuracy_score(y_test, dt.predict(X_test))
    print(f"max_depth={depth} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")

# 4. Visualize the tuned tree (max_depth=4)
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)
print(f"\nFinal Decision Tree (max_depth=4) Test Accuracy: {model.score(X_test, y_test):.4f}")

plt.figure(figsize=(16, 8))
plot_tree(
    model,
    feature_names=list(X_train.columns),
    class_names=["Died", "Survived"],
    filled=True,
    rounded=True,
    fontsize=9,
)
plt.title("Decision Tree — Titanic Survival Prediction (max_depth=4)")
plt.tight_layout()

Path("docs").mkdir(exist_ok=True)
plt.savefig("docs/w3d2_decision_tree.png", dpi=150)
plt.show()
