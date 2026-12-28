# AI/ML Project 1 — Titanic Survival Prediction

Binary classification project predicting Titanic passenger survival using NumPy, Pandas, Matplotlib/Seaborn, and Scikit-Learn.

## Week 1 Progress (Setup & EDA)
- Set up isolated virtual environment (`venv`), registered `Python (titanic-ml)` Jupyter kernel, and saved Titanic dataset (`891` rows, `15` columns) to `data/train.csv`.
- Built `notebooks/week1_complete.ipynb` covering NumPy array operations, Pandas data inspection, missing value audit, correlation heatmap, and exploratory visualizations.

## Week 2 Progress (Core Implementation)
- Cleaned missing values (`age`, `fare`, `embarked`) and engineered `family_size` and `is_alone` features.
- Encoded categorical variables (`sex`, `embarked`) and removed leaky/redundant columns.
- Split data using an 80/20 stratified train/test split (`random_state=42`).
- Trained and evaluated **Logistic Regression** (with `StandardScaler`) and **Decision Tree** (`max_depth=4`).
- Saved confusion matrices, classification reports, and decision tree visualization in `notebooks/week2_modeling.ipynb`.

### Feature Scaling Justification (W2D3)
**Why scaling matters:** Distance-based and gradient-based algorithms (like KNN, SVM, K-Means, and Logistic Regression) are sensitive to feature magnitude. Without scaling, `fare` (ranging roughly 0–512) would dominate `age` (0–80) in distance calculations and slow down gradient descent convergence. `StandardScaler` works well when features are roughly normal or have outliers, while `MinMaxScaler` compresses values cleanly into `[0, 1]`. Tree-based models (like Decision Trees and Random Forests) do not require scaling.
