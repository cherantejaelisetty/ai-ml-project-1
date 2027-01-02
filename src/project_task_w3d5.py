from pathlib import Path
import joblib
import pandas as pd

# 1. Load best model from W3D4
w3d4_model_path = Path("models/best_rf_model.joblib")
if not w3d4_model_path.exists():
    raise FileNotFoundError("models/best_rf_model.joblib not found. Run W3D4 first!")

best_model = joblib.load(w3d4_model_path)

# 2. Save as titanic_model.pkl (matching W3D5 deliverable)
output_path = Path("titanic_model.pkl")
joblib.dump(best_model, output_path)
print(f"Model saved to {output_path}")

# 3. Reload the saved model
loaded_model = joblib.load(output_path)
print("Model reloaded successfully.")

# 4. Prediction function
FEATURES = ["pclass", "sex_encoded", "age", "fare", "embarked_Q", "embarked_S"]


def predict_survival(model, sample_list):
    sample_df = pd.DataFrame([sample_list], columns=FEATURES)
    pred = int(model.predict(sample_df)[0])
    proba = float(model.predict_proba(sample_df)[0][1])
    label = "Survived" if pred == 1 else "Not Survived"
    return pred, label, round(proba, 4)


# 5. Test with 2 sample inputs: [pclass, sex_encoded, age, fare, embarked_Q, embarked_S]
sample_1 = [3, 0, 22, 7.25, 0, 1]   # 3rd class male, age 22
sample_2 = [1, 1, 30, 80.0, 0, 0]   # 1st class female, age 30

for i, sample in enumerate([sample_1, sample_2], start=1):
    pred, label, proba = predict_survival(loaded_model, sample)
    print(f"Sample {i}: {sample} -> Prediction: {pred} ({label}) | Survival Prob: {proba}")
