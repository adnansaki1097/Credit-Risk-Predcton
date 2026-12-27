import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    cross_val_predict,
    RandomizedSearchCV,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_PATH = "credit_risk_dataset.csv"
TARGET = "loan_status"
np.random.seed(RANDOM_STATE)

print("=" * 60)
print("CREDIT RISK PREDICTION PIPELINE")
print("=" * 60)

# 1. Load Data
REQUIRED_COLS = [
    "person_age", "person_income", "person_home_ownership", "person_emp_length", "loan_intent",
    "loan_grade", "loan_amnt", "loan_int_rate", "loan_status", "loan_percent_income",
    "cb_person_default_on_file", "cb_person_cred_hist_length"
]

def tidy(data):
    d = data.copy()
    d.columns = [c.strip().lower() for c in d.columns]
    for c in d.select_dtypes(include="category").columns:
        d[c] = d[c].astype(object)
    d["loan_status"] = pd.to_numeric(d["loan_status"], errors="coerce").astype(int)
    missing_cols = [c for c in REQUIRED_COLS if c not in d.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    return d[REQUIRED_COLS].replace({pd.NA: np.nan})

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset file {DATA_PATH} not found!")

print(f"\n[1] Loading dataset from: {DATA_PATH} ...")
df = tidy(pd.read_csv(DATA_PATH))
print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Target distribution:\n{df[TARGET].value_counts(normalize=True).mul(100).round(2).to_string()}")

# 2. Data Cleaning
print("\n[2] Cleaning data...")
n_before = len(df)
df_clean = df.drop_duplicates()
df_clean = df_clean[df_clean["person_age"] <= 100]
df_clean = df_clean[(df_clean["person_emp_length"].isna()) | (df_clean["person_emp_length"] <= 60)]
df_clean = df_clean[(df_clean["person_emp_length"].isna()) | (df_clean["person_emp_length"] <= df_clean["person_age"] - 14)]

for col in df_clean.select_dtypes(include="object").columns:
    df_clean[col] = df_clean[col].str.strip().str.upper()

df_clean = df_clean.reset_index(drop=True)
print(f"Rows before: {n_before:,} | after cleaning: {len(df_clean):,} | removed: {n_before - len(df_clean):,}")

# 3. Feature Engineering
print("\n[3] Engineering features...")
def add_features(data):
    d = data.copy()
    d["log_income"] = np.log1p(d["person_income"])
    d["log_loan_amnt"] = np.log1p(d["loan_amnt"])
    d["monthly_interest_burden"] = (d["loan_amnt"] * d["loan_int_rate"] / 100 / 12) / (d["person_income"] / 12)
    d["credit_history_ratio"] = d["cb_person_cred_hist_length"] / d["person_age"]
    d["employment_ratio"] = d["person_emp_length"] / d["person_age"]
    d["high_loan_to_income"] = (d["loan_percent_income"] > 0.30).astype(int)
    return d

df_fe = add_features(df_clean)

# 4. Train / Test Split
print("\n[4] Splitting train and test sets (80/20 stratified)...")
X = df_fe.drop(columns=[TARGET])
y = df_fe[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"Train set: {X_train.shape[0]:,} samples | Test set: {X_test.shape[0]:,} samples")
print(f"Train default rate: {y_train.mean():.3f} | Test default rate: {y_test.mean():.3f}")

num_features = X.select_dtypes(include="number").columns.tolist()
cat_features = X.select_dtypes(exclude="number").columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), num_features),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_features),
])

# 5. Model Comparison (5-fold CV)
print("\n[5] Training and evaluating baseline models with 5-Fold Stratified CV...")
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=5, class_weight="balanced",
                                            n_jobs=2, random_state=RANDOM_STATE),
    "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE),
}

def make_pipe(model):
    return Pipeline([("prep", preprocessor), ("model", model)])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_rows = []
for name, model in models.items():
    scores = cross_val_score(make_pipe(model), X_train, y_train, cv=cv, scoring="roc_auc")
    cv_rows.append({"Model": name, "CV ROC-AUC (mean)": scores.mean(), "CV ROC-AUC (std)": scores.std()})
    print(f"  - {name:20s}: CV ROC-AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")

# 6. Evaluation on Test Set
print("\n[6] Evaluating fitted models on Holdout Test Set (threshold = 0.50)...")
fitted = {}
test_rows = []
for name, model in models.items():
    pipe = make_pipe(model).fit(X_train, y_train)
    fitted[name] = pipe
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    test_rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC": average_precision_score(y_test, proba),
    })

test_df = pd.DataFrame(test_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
print(test_df.to_string(index=False))

# 7. Hyperparameter Tuning on Gradient Boosting
print("\n[7] Hyperparameter tuning on Gradient Boosting (RandomizedSearchCV)...")
param_dist = {
    "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
    "model__max_iter": [150, 250],
    "model__max_depth": [None, 4, 6],
    "model__max_leaf_nodes": [15, 31, 63],
    "model__min_samples_leaf": [20, 40],
    "model__l2_regularization": [0.0, 0.1, 1.0],
}

search = RandomizedSearchCV(
    make_pipe(HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
    param_distributions=param_dist,
    n_iter=10,
    scoring="roc_auc",
    cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
    random_state=RANDOM_STATE,
    verbose=0,
)
search.fit(X_train, y_train)
best_model = search.best_estimator_

proba_test = best_model.predict_proba(X_test)[:, 1]
print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
print("Best parameters:")
for k, v in search.best_params_.items():
    print(f"  {k}: {v}")
print(f"Tuned Test ROC-AUC: {roc_auc_score(y_test, proba_test):.4f}")
print(f"Tuned Test PR-AUC : {average_precision_score(y_test, proba_test):.4f}")

# 8. Decision Threshold Optimization
print("\n[8] Finding cost-optimal decision threshold...")
COST_FN, COST_FP = 5, 1

oof_proba = cross_val_predict(
    best_model, X_train, y_train,
    cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
    method="predict_proba"
)[:, 1]

thresholds = np.linspace(0.05, 0.95, 91)
def total_cost(y_true, proba, t):
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return fn * COST_FN + fp * COST_FP

costs = [total_cost(y_train, oof_proba, t) for t in thresholds]
best_t = thresholds[int(np.argmin(costs))]
print(f"Optimal decision threshold: {best_t:.2f} (minimizing business cost: 5x FN vs 1x FP)")

print(f"\nClassification Report at optimal threshold ({best_t:.2f}):")
pred_opt = (proba_test >= best_t).astype(int)
print(classification_report(y_test, pred_opt, target_names=["Repaid", "Default"], digits=4))

# 9. Permutation Feature Importance
print("\n[9] Computing feature importance (permutation importance on test set)...")
perm = permutation_importance(best_model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=RANDOM_STATE)
imp = pd.DataFrame({"feature": X_test.columns, "importance": perm.importances_mean, "std": perm.importances_std}).sort_values("importance", ascending=False)
print("Top 10 most influential features:")
for _, row in imp.head(10).iterrows():
    print(f"  {row['feature']:26s}: Drop in ROC-AUC = {row['importance']:.4f} (+/- {row['std']:.4f})")

# 10. Save Model Artifact
os.makedirs("models", exist_ok=True)
artifact = {"pipeline": best_model, "threshold": float(best_t), "features": X.columns.tolist()}
artifact_path = os.path.join("models", "credit_risk_model.joblib")
joblib.dump(artifact, artifact_path)
print(f"\n[10] Model artifact successfully saved to: {artifact_path}")

# 11. Test Applicant Prediction
def predict_applicant(applicant: dict, path=artifact_path):
    art = joblib.load(path)
    row = pd.DataFrame([applicant])
    row = add_features(row)
    p = art["pipeline"].predict_proba(row[art["features"]])[0, 1]
    decision = "REJECT / REVIEW (high risk)" if p >= art["threshold"] else "APPROVE (low risk)"
    return {
        "default_probability": round(float(p), 4),
        "threshold": round(art["threshold"], 2),
        "decision": decision
    }

new_applicant = {
    "person_age": 27,
    "person_income": 42000,
    "person_home_ownership": "RENT",
    "person_emp_length": 3,
    "loan_intent": "PERSONAL",
    "loan_grade": "C",
    "loan_amnt": 12000,
    "loan_int_rate": 13.5,
    "loan_percent_income": round(12000 / 42000, 2),
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 4,
}
print("\n[11] Test prediction on sample applicant:")
print("Applicant data:", new_applicant)
result = predict_applicant(new_applicant)
print("Model Prediction Result:", result)
print("\n" + "=" * 60)
print("PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
print("=" * 60)
