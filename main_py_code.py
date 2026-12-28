from pathlib import Path
import sys
import os

os.environ["MPLBACKEND"] = "Agg"

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(
    0,
    str(SRC_DIR)
)


from preprocessing import prepare_data
from feature_engineering import run_feature_engineering
from edanalysis import run_eda
from training import run_model_training
from eval import evaluate_model
from explain import calculate_importance
from b_a import run_business_analysis


def main():
    print("THE FINAL PROJECT")
    try:
        df, quality_report = prepare_data()
        engineered_df, feature_summary = (
            run_feature_engineering(df)
        )
        eda_summary = run_eda(
            engineered_df
        )
        (
            model,
            model_name,
            X_test,
            y_test,
            comparison
        ) = run_model_training(
            engineered_df
        )
        metrics, probabilities, predictions_df = (
            evaluate_model(
                model,
                X_test,
                y_test
            )
        )
        importance_df = calculate_importance(
            model,
            X_test,
            y_test
        )
        (
            customers,
            targeting_results,
            sensitivity_df
        ) = run_business_analysis(
            X_test,
            y_test,
            probabilities
        )
        print("PROJECT EXECUTION COMPLETE")
        print(f"\nThe selected model is: {model_name}")
        print(
            f"Test ROC-AUC: {metrics['roc_auc']:.4f}"
        )
        print(
            f"Test Recall: {metrics['recall']:.4f}"
        )
        print(
            f"Test Precision: {metrics['precision']:.4f}"
        )
        print(
            "\nAll of the analysis outputs have been generated."
        )
        print(
            f"\nProject directory: {PROJECT_ROOT}"
        )

    except Exception as error:
        print("\nTHE PROJECT EXECUTION FAILED")
        print(
            f"SORRY! Error: {error}"
        )
        raise


if __name__ == "__main__":
    main()