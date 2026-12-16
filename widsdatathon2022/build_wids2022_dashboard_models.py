"""Train the three WiDS regressors and save real dashboard artifacts."""

from pathlib import Path
import importlib.util

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_FOLDER = PROJECT_ROOT / "models"
MODEL_FOLDER.mkdir(exist_ok=True)
ARTIFACT_PATH = MODEL_FOLDER / "wids2022_dashboard_artifacts.joblib"

train_data = pd.read_csv(PROJECT_ROOT / "train.csv")
target = train_data["site_eui"]
features = train_data.drop(columns=["site_eui", "id"])

# Keep Year_Factor categorical because it is an anonymized year label.
categorical_columns = features.select_dtypes(include=["object", "str"]).columns.tolist()
categorical_columns.append("Year_Factor")
numeric_columns = [column for column in features.columns if column not in categorical_columns]

# Use Years 1–5 for training and Year 6 for validation, matching the modeling notebook.
train_rows = features["Year_Factor"] <= 5
validation_rows = features["Year_Factor"] == 6
X_train = features.loc[train_rows]
y_train = target.loc[train_rows]
X_validation = features.loc[validation_rows]
y_validation = target.loc[validation_rows]

model_definitions = [
    ("Linear Regression", LinearRegression()),
    ("Decision Tree Regressor", DecisionTreeRegressor(random_state=42)),
    ("Random Forest Regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )),
]

pipelines = {}
model_results = []
validation_predictions = {}
feature_importances = {}

for model_name, regression_model in model_definitions:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])
    model_pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("model", regression_model),
    ])

    model_pipeline.fit(X_train, y_train)
    predictions = model_pipeline.predict(X_validation)
    validation_predictions[model_name] = predictions
    pipelines[model_name] = model_pipeline

    model_results.append({
        "model_name": model_name,
        "rmse": float(np.sqrt(mean_squared_error(y_validation, predictions))),
        "mae": float(mean_absolute_error(y_validation, predictions)),
        "r2": float(r2_score(y_validation, predictions)),
    })

    transformed_names = model_pipeline.named_steps["preprocessing"].get_feature_names_out()
    fitted_model = model_pipeline.named_steps["model"]
    if model_name == "Linear Regression":
        importance_values = np.abs(fitted_model.coef_)
        importance_label = "Absolute coefficient"
    else:
        importance_values = fitted_model.feature_importances_
        importance_label = "Tree feature importance"
    importance_table = pd.DataFrame({
        "feature": transformed_names,
        "importance": importance_values,
    }).sort_values("importance", ascending=False)
    feature_importances[model_name] = {
        "label": importance_label,
        "data": importance_table.head(30).to_dict("records"),
    }

best_result = min(model_results, key=lambda row: row["rmse"])
best_model_name = best_result["model_name"]
best_pipeline = pipelines[best_model_name]

# Refit the selected, real pipeline on all labeled rows for live predictions.
best_pipeline.fit(features, target)

categorical_defaults = {
    column: features[column].mode(dropna=True).iloc[0]
    for column in categorical_columns
}
numeric_defaults = features[numeric_columns].median().to_dict()

try:
    shap_installed = importlib.util.find_spec("shap") is not None
except (ImportError, ValueError):
    shap_installed = False
if shap_installed:
    shap_status = "SHAP is installed, but no SHAP values have been computed for this dashboard artifact."
else:
    shap_status = "SHAP is not installed in the current environment."

artifacts = {
    "model_results": model_results,
    "validation_actual": y_validation.to_numpy(),
    "validation_predictions": validation_predictions,
    "best_model_name": best_model_name,
    "best_pipeline": best_pipeline,
    "feature_importances": feature_importances,
    "feature_metadata": {
        "feature_order": features.columns.tolist(),
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "categorical_options": {
            column: sorted(features[column].dropna().unique().tolist())
            for column in categorical_columns
        },
        "categorical_defaults": categorical_defaults,
        "numeric_defaults": numeric_defaults,
    },
    "split_info": {
        "train_rows": int(train_rows.sum()),
        "validation_rows": int(validation_rows.sum()),
        "validation_year": 6,
    },
    "shap_status": shap_status,
}
joblib.dump(artifacts, ARTIFACT_PATH)

print("Saved actual dashboard artifacts to:", ARTIFACT_PATH)
print("Validation results:")
for row in sorted(model_results, key=lambda item: item["rmse"]):
    print(
        row["model_name"],
        f"RMSE={row['rmse']:.2f}",
        f"MAE={row['mae']:.2f}",
        f"R²={row['r2']:.3f}",
    )
print("Selected model:", best_model_name)
