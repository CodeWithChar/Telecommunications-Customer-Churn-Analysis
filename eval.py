from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    brier_score_loss
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(model, X_test, y_test):
    print("\nMODEL EVALUATION")
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (
        probabilities >= 0.50
    ).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),
        "pr_auc": average_precision_score(
            y_test, probabilities
        ),
        "brier_score": brier_score_loss(
            y_test, probabilities
        )
    }

    print("\nTEST METRICS")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    with open(
        RESULT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {key: float(value) for key, value in metrics.items()},
            file,
            indent=4
        )
    confusion = confusion_matrix(
        y_test,
        predictions
    )
    save_confusion_matrix(confusion)
    save_roc_curve(y_test, probabilities)
    save_precision_recall_curve(y_test, probabilities)
    threshold_analysis(
        y_test,
        probabilities
    )
    predictions_df = pd.DataFrame({
        "actual_churn": y_test.to_numpy(),
        "churn_probability": probabilities,
        "predicted_churn": predictions
    })
    predictions_path = RESULT_DIR / "test_predictions.csv"
    predictions_df.to_csv(
        predictions_path,
        index=False
    )
    print(f"\nThe predictions have been saved: {predictions_path}")
    print("\nThe model evaluation has been completed.")
    return metrics, probabilities, predictions_df


def save_confusion_matrix(confusion):
    plt.figure(figsize=(6, 5))
    plt.imshow(confusion)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Status")
    plt.ylabel("Actual Status")
    plt.xticks([0, 1], ["Retained", "Churned"])
    plt.yticks([0, 1], ["Retained", "Churned"])
    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                str(confusion[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()
    plt.savefig(
        CHART_DIR / "confusion_matrix.png",
        dpi=300
    )
    plt.close()


def save_roc_curve(y_test, probabilities):
    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )
    auc = roc_auc_score(
        y_test,
        probabilities
    )
    plt.figure(figsize=(8, 5))
    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {auc:.3f}"
    )
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )
    plt.title("Receiver Operating Characteristic")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        CHART_DIR / "roc_curve.png",
        dpi=300
    )
    plt.close()


def save_precision_recall_curve(y_test, probabilities):
    precision, recall, _ = precision_recall_curve(
        y_test,
        probabilities
    )
    plt.figure(figsize=(8, 5))
    plt.plot(
        recall,
        precision
    )
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(
        CHART_DIR / "precision_recall_curve.png",
        dpi=300
    )
    plt.close()


def threshold_analysis(y_test, probabilities):
    print("\nTHRESHOLD ANALYSIS")
    thresholds = [
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80
    ]
    rows = []
    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)
        rows.append({
            "threshold": threshold,
            "precision": precision_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "f1_score": f1_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "customers_flagged": int(
                predictions.sum()
            )
        })

    results = pd.DataFrame(rows)
    output_path = RESULT_DIR / "threshold_analysis.csv"
    results.to_csv(
        output_path,
        index=False
    )

    print(results.to_string(index=False))
    print(f"\nThe threshold analysis was saved: {output_path}")
    plt.figure(figsize=(8, 5))
    plt.plot(
        results["threshold"],
        results["precision"],
        marker="o",
        label="Precision"
    )
    plt.plot(
        results["threshold"],
        results["recall"],
        marker="o",
        label="Recall"
    )
    plt.plot(
        results["threshold"],
        results["f1_score"],
        marker="o",
        label="F1 Score"
    )

    plt.title("Performance Across Decision Thresholds")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        CHART_DIR / "threshold_comparison.png",
        dpi=300
    )
    plt.close()

    return results