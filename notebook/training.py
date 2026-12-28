from pathlib import Path
import json

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "churn"

EXCLUDED_COLUMNS = [
    "Customer_ID",
    "customer_id",
    "customerid",
    "churn"
]


def split_data(df):
    print("\nSPLITTING THE DATA")
    X = df.drop(columns=EXCLUDED_COLUMNS, errors="ignore")
    y = df[TARGET].astype(int)
    # 60% training, 20% validation, 20% testing
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=42,
        stratify=y
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )
    print(f"Training records: {len(X_train)}")
    print(f"Validation records: {len(X_validation)}")
    print(f"Testing records: {len(X_test)}")
    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    )


def create_preprocessor(X):
    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()
    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])
    return preprocessor


def build_models(X):
    models = {
        "Logistic Regression (LR)": Pipeline([
            ("preprocessing", create_preprocessor(X)),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            ))
        ]),
        "Random Forest (RF)": Pipeline([
            ("preprocessing", create_preprocessor(X)),
            ("classifier", RandomForestClassifier(
                n_estimators=150,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ]),
        "Extra Trees (ET)": Pipeline([
            ("preprocessing", create_preprocessor(X)),
            ("classifier", ExtraTreesClassifier(
                n_estimators=150,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ])
    }
    return models


def train_and_compare(
    X_train,
    X_validation,
    y_train,
    y_validation
):

    print("\nMODEL TRAINING")

    models = build_models(X_train)
    results = []
    for name, model in models.items():
        print(f"\nIm training {name}.")
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(
            X_validation
        )[:, 1]
        auc = roc_auc_score(
            y_validation,
            probabilities
        )
        results.append({
            "model": name,
            "validation_roc_auc": float(auc)
        })
        print(f"Validation ROC-AUC: {auc:.4f}")
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="validation_roc_auc",
        ascending=False
    ).reset_index(drop=True)
    output_path = RESULT_DIR / "model_comparison.csv"

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))
    print(f"\nThe model comparison was saved: {output_path}")
    best_model_name = results_df.iloc[0]["model"]
    print(f"\nThe selected model is: {best_model_name}")
    X_combined = pd.concat(
        [X_train, X_validation],
        axis=0
    )
    y_combined = pd.concat(
        [y_train, y_validation],
        axis=0
    )

    final_models = build_models(X_combined)
    selected_model = final_models[best_model_name]
    print("\nI am retraining the selected model on training and validation data.")
    selected_model.fit(
        X_combined,
        y_combined
    )
    return selected_model, best_model_name, results_df


def save_model_selection(name, results_df):
    output_path = RESULT_DIR / "model_selection.json"
    selection = {
        "selected_model": name,
        "validation_results": results_df.to_dict(
            orient="records"
        )
    }
    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            selection,
            file,
            indent=4
        )
    print(f"\nThe model selection was saved: {output_path}")


def run_model_training(df):
    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    ) = split_data(df)
    (
        selected_model,
        selected_model_name,
        comparison
    ) = train_and_compare(
        X_train,
        X_validation,
        y_train,
        y_validation
    )
    save_model_selection(
        selected_model_name,
        comparison
    )

    print("\nThe model training has been completed.")
    return (
        selected_model,
        selected_model_name,
        X_test,
        y_test,
        comparison
    )
