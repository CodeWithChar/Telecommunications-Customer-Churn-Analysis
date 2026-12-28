from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)


def save_chart(filename):
    path = CHART_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"The chart has been saved: {path}")


def plot_churn_distribution(df):
    churn_counts = df["churn"].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    plt.bar(
        ["Retained", "Churned"],
        [churn_counts.get(0, 0), churn_counts.get(1, 0)]
    )
    plt.title("Customer Churn Distribution")
    plt.ylabel("Number of Customers")
    plt.xlabel("Customer Status")
    save_chart("churn_distribution.png")

def plot_missing_values(df):
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        print("There were no missing values were found.")
        return
    missing = missing.head(20)
    plt.figure(figsize=(10, 7))
    plt.barh(missing.index[::-1], missing.values[::-1])
    plt.title("Top 20 Features with Missing Values")
    plt.xlabel("Number of Missing Values")
    plt.ylabel("Features")
    save_chart("missing_values.png")


def plot_numeric_distributions(df):
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    numeric_columns = [
        column for column in numeric_columns
        if column != "churn"
    ]
    selected_columns = numeric_columns[:8]
    if not selected_columns:
        return
    for column in selected_columns:
        plt.figure(figsize=(8, 5))
        data = df[column].dropna()
        if data.empty:
            plt.close()
            continue
        plt.hist(data, bins=30)
        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")
        save_chart(f"distribution_{column}.png")


def plot_churn_rates_by_category(df):
    candidate_columns = [
        "months",
        "creditcd",
        "area",
        "marital",
        "gender",
        "income"
    ]
    available_columns = [
        column for column in candidate_columns
        if column in df.columns
    ]
    for column in available_columns:
        if df[column].nunique(dropna=True) > 20:
            continue
        grouped = df.groupby(column, dropna=False)["churn"].mean()
        if grouped.empty:
            continue
        plt.figure(figsize=(8, 5))
        grouped.plot(kind="bar")
        plt.title(f"Churn Rate by {column}")
        plt.ylabel("Churn Rate")
        plt.xlabel(column)
        save_chart(f"churn_by_{column}.png")


def plot_churn_by_numeric_feature(df):
    candidate_columns = [
        "avg6mou",
        "avg6rev",
        "months",
        "avgmou",
        "avgrev",
        "eqpdays",
        "totmrc_Mean"
    ]
    available_columns = [
        column for column in candidate_columns
        if column in df.columns
    ]
    for column in available_columns:
        data = df[[column, "churn"]].copy()
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data = data.dropna()
        if data.empty:
            continue
        grouped = data.groupby("churn")[column].median()
        if len(grouped) < 2:
            continue
        plt.figure(figsize=(8, 5))
        grouped.plot(kind="bar")
        plt.title(f"Median {column} by Customer Status")
        plt.xlabel("Customer Status (0 = Retained, 1 = Churned)")
        plt.ylabel(f"Median {column}")
        save_chart(f"median_{column}_by_churn.png")


def create_eda_summary(df):
    summary = {
        "total_customers": int(len(df)),
        "total_features": int(df.shape[1]),
        "churned_customers": int((df["churn"] == 1).sum()),
        "retained_customers": int((df["churn"] == 0).sum()),
        "churn_rate": float(df["churn"].mean()),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum())
    }
    summary_df = pd.DataFrame(
        [summary]
    )
    output_path = PROJECT_ROOT / "outputs" / "results" / "eda_summary.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_path, index=False)

    print("\nThis is the EDA SUMMARY")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nThe EDA summary is saved: {output_path}")
    return summary


def run_eda(df):
    print("\nEXPLORATORY DATA ANALYSIS")
    plot_churn_distribution(df)
    plot_missing_values(df)
    plot_numeric_distributions(df)
    plot_churn_rates_by_category(df)
    plot_churn_by_numeric_feature(df)
    summary = create_eda_summary(df)
    print("\nThe EDA has been completed.")

    return summary