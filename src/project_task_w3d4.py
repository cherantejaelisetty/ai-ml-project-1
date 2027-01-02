from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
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

# 3. 5-Fold Cross-Validation (baseline Random Forest)
rf = RandomForestClassifier(random_state=42)
cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring="accuracy")
print("=== 5-Fold Cross-Validation ===")
print("CV Scores:", cv_scores.round(4))
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

# 4. GridSearchCV Hyperparameter Tuning
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [4, 6, 8, None],
    "min_samples_split": [2, 5],
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
test_acc = accuracy_score(y_test, best_model.predict(X_test))

print("\n=== GridSearchCV Results ===")
print("Best Parameters: ", grid_search.best_params_)
print(f"Best CV Accuracy: {grid_search.best_score_:.4f}")
print(f"Test Set Accuracy: {test_acc:.4f}")

# 5. Save best model
Path("models").mkdir(exist_ok=True)
model_path = Path("models/best_rf_model.joblib")
joblib.dump(best_model, model_path)
print(f"\nSaved best model to {model_path}")
