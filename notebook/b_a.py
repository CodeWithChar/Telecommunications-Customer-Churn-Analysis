from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)


def create_risk_ranking(
    X_test,
    y_test,
    probabilities
):
    print("\nCUSTOMER RETENTION ANALYSIS")
    customers = pd.DataFrame({
        "actual_churn": y_test.to_numpy(),
        "churn_probability": probabilities
    })
    customers["risk_rank"] = (
        customers["churn_probability"]
        .rank(method="first", ascending=False)
    )
    customers = customers.sort_values(
        by="churn_probability",
        ascending=False
    ).reset_index(drop=True)

    customers["risk_group"] = pd.cut(
        customers["churn_probability"],
        bins=[-np.inf, 0.30, 0.60, np.inf],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )

    output_path = RESULT_DIR / "customer_risk_ranking.csv"
    customers.to_csv(
        output_path,
        index=False
    )
    print(f"The risk ranking is saved: {output_path}")

    return customers


def analyse_targeting(
    customers,
    contact_percentages=(10, 20, 30)
):
    print("\nRETENTION TARGETING SCENARIOS")
    rows = []
    total_customers = len(customers)
    actual_churners = customers["actual_churn"].sum()
    for percentage in contact_percentages:
        customer_count = int(
            round(total_customers * percentage / 100)
        )
        targeted = customers.head(
            customer_count
        )
        actual_churners_in_target = int(
            targeted["actual_churn"].sum()
        )
        rows.append({
            "targeting_percentage": percentage,
            "customers_contacted": customer_count,
            "actual_churners_in_target": actual_churners_in_target,
            "precision_in_target": (
                actual_churners_in_target / customer_count
                if customer_count > 0
                else 0
            ),
            "churners_captured": (
                actual_churners_in_target / actual_churners
                if actual_churners > 0
                else 0
            )
        })
    results = pd.DataFrame(rows)
    output_path = RESULT_DIR / "retention_targeting_scenarios.csv"
    results.to_csv(
        output_path,
        index=False
    )
    print(results.to_string(index=False))
    print(f"\nThe targeting scenarios were saved: {output_path}")
    return results


def intervention_sensitivity(
    targeting_results,
    intervention_rates=(0.05, 0.10, 0.20)
):
    print("\nINTERVENTION SENSITIVITY ANALYSIS")
    rows = []
    for _, scenario in targeting_results.iterrows():
        targeted_churners = scenario[
            "actual_churners_in_target"
        ]
        for rate in intervention_rates:
            hypothetical_avoided = (
                targeted_churners * rate
            )
            rows.append({
                "targeting_percentage": int(
                    scenario["targeting_percentage"]
                ),
                "hypothetical_intervention_success_rate": rate,
                "targeted_actual_churners": int(
                    targeted_churners
                ),
                "hypothetical_churn_avoided": hypothetical_avoided
            })
    sensitivity_df = pd.DataFrame(rows)
    output_path = RESULT_DIR / "intervention_sensitivity.csv"
    sensitivity_df.to_csv(
        output_path,
        index=False
    )
    print(
        sensitivity_df.to_string(index=False)
    )
    print(f"\nSensitivity analysis saved: {output_path}")
    return sensitivity_df


def plot_targeting_results(results):
    plt.figure(figsize=(8, 5))
    plt.plot(
        results["targeting_percentage"],
        results["churners_captured"],
        marker="o"
    )
    plt.title("Churners Captured by Targeting Budget")
    plt.xlabel("Percentage of Customers Targeted")
    plt.ylabel("Share of Actual Churners Captured")
    plt.tight_layout()
    plt.savefig(
        CHART_DIR / "targeting_capture.png",
        dpi=300
    )
    plt.close()


def plot_intervention_sensitivity(sensitivity_df):
    plt.figure(figsize=(8, 5))
    for rate in sorted(
        sensitivity_df[
            "hypothetical_intervention_success_rate"
        ].unique()
    ):
        subset = sensitivity_df[
            sensitivity_df[
                "hypothetical_intervention_success_rate"
            ] == rate
        ]
        plt.plot(
            subset["targeting_percentage"],
            subset["hypothetical_churn_avoided"],
            marker="o",
            label=f"{rate:.0%} scenario"
        )

    plt.title("Hypothetical Retention Outcomes")
    plt.xlabel("Percentage of Customers Targeted")
    plt.ylabel("Hypothetical Churn Avoided")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        CHART_DIR / "intervention_sensitivity.png",
        dpi=300
    )
    plt.close()


def run_business_analysis(
    X_test,
    y_test,
    probabilities
):
    customers = create_risk_ranking(
        X_test,
        y_test,
        probabilities
    )
    targeting_results = analyse_targeting(
        customers
    )
    sensitivity_df = intervention_sensitivity(
        targeting_results
    )
    plot_targeting_results(
        targeting_results
    )
    plot_intervention_sensitivity(
        sensitivity_df
    )
    print("\nThe business analysis has been completed.")

    return (
        customers,
        targeting_results,
        sensitivity_df
    )
