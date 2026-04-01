import os
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier  # Use XGBoost for SHAP compatibility
from sklearn.metrics import classification_report, accuracy_score

os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("data/Cleaned_Employee_Attrition.csv")

# Split features and target
X = df.drop(columns=["Attrition_Flag"])
y = df["Attrition_Flag"]

categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

with open("models/categorical_columns.json", "w") as f:
    json.dump(categorical_cols, f)
with open("models/numerical_columns.json", "w") as f:
    json.dump(numerical_cols, f)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# SMOTE oversampling
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

print("✅ After SMOTE oversampling:")
print(y_train.value_counts())

# Preprocessing
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
scaler = StandardScaler()

# Fit/transform encoder/scaler
X_train_cat = encoder.fit_transform(X_train[categorical_cols])
X_test_cat = encoder.transform(X_test[categorical_cols])
X_train_num = scaler.fit_transform(X_train[numerical_cols])
X_test_num = scaler.transform(X_test[numerical_cols])

# Concatenate features
X_train_processed = np.hstack([X_train_num, X_train_cat])
X_test_processed = np.hstack([X_test_num, X_test_cat])

# Store all feature names in correct order
ohe_feature_names = list(encoder.get_feature_names_out(categorical_cols))
all_feature_names = numerical_cols + ohe_feature_names

# Save for use in inference
with open("models/all_feature_names.json", "w") as f:
    json.dump(all_feature_names, f)

# Train XGBoost (for SHAP compatibility and model performance)
xgb = XGBClassifier(random_state=42, scale_pos_weight=1, use_label_encoder=False, eval_metric="logloss")
param_grid = {
    'n_estimators': [60, 100],
    'max_depth': [3, 4, 6],
    'learning_rate': [0.01, 0.1, 0.3]
}
grid = GridSearchCV(xgb, param_grid, cv=3, scoring="f1", n_jobs=-1)
grid.fit(X_train_processed, y_train)
best_model = grid.best_estimator_

y_pred = best_model.predict(X_test_processed)

print("\n🔹 XGBoost Results (Best Params):", grid.best_params_)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model & preprocessors
joblib.dump(best_model, "final_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(encoder, "encoder.pkl")

print("\n✅ Final model, scaler, encoder, categorical and numerical columns, all feature names saved in 'models/'.")
