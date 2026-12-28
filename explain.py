from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)


def calculate_importance(
    model,
    X_test,
    y_test,
    sample_size=500
):
    print("\nMODEL EXPLAINABILITY")
    if len(X_test) > sample_size:
        X_sample = X_test.sample(
            n=sample_size,
            random_state=42
        )
        y_sample = y_test.loc[
            X_sample.index
        ]
    else:
        X_sample = X_test
        y_sample = y_test
    importance = permutation_importance(
        model,
        X_sample,
        y_sample,
        scoring="roc_auc",
        n_repeats=1,
        random_state=42,
        n_jobs=1
    )
    importance_df = pd.DataFrame({
        "feature": X_sample.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std
    })
    importance_df = importance_df.sort_values(
        by="importance_mean",
        ascending=False
    )

    output_path = RESULT_DIR / "feature_importance.csv"
    importance_df.to_csv(
        output_path,
        index=False
    )
    print("\nTHE TOP 20 FEATURES")
    print(
        importance_df.head(20).to_string(index=False)
    )
    print(f"\nThe importance was saved: {output_path}")
    plot_importance(
        importance_df
    )
    print("\nThe explainability analysis has been completed.")
    return importance_df


def plot_importance(importance_df):
    top_features = importance_df.head(20).copy()
    top_features = top_features.sort_values(
        by="importance_mean",
        ascending=True
    )
    plt.figure(figsize=(10, 8))
    plt.barh(
        top_features["feature"],
        top_features["importance_mean"]
    )

    plt.title("Top 20 Features by Permutation Importance")
    plt.xlabel("Reduction in ROC-AUC when shuffled")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(
        CHART_DIR / "feature_importance.png",
        dpi=300
    )

    plt.close()