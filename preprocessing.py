from pathlib import Path
import json

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "results"

CLIENT_FILE = DATA_DIR / "Client.csv"
RECORD_FILE = DATA_DIR / "Record.csv"

CUSTOMER_ID = "Customer_ID"
TARGET_COLUMN = "churn"


def load_csv(file_path):
    if not file_path.exists():
        raise FileNotFoundError(
            f"I could not find the file you are looking for: {file_path}\n"
            "Please can you ensure the file is indeed located in the 'data' folder."
        )

    try:
        return pd.read_csv(file_path)

    except Exception as error:
        raise RuntimeError(
            f"Sorry, unable to read file: {file_path.name}"
        ) from error


def load_datasets():
    client = load_csv(CLIENT_FILE)
    record = load_csv(RECORD_FILE)
    return client, record


def validate_dataset(df, dataset_name, required_columns):
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"This data set {dataset_name} is missing required columns: "
            f"These are the columns missing : {missing_columns}"
        )

    if df.empty:
        raise ValueError(
            f"This dataset {dataset_name} contains no rows."
        )

    duplicate_ids = df[CUSTOMER_ID].duplicated().sum()
    if duplicate_ids > 0:
        raise ValueError(
            f"This dataset {dataset_name} contains {duplicate_ids} "
            "duplicate Customer_ID values. "
            "Please resolve these before you continue to merge."
        )

    if df[CUSTOMER_ID].isna().any():
        raise ValueError(
            f"This dataset {dataset_name} contains missing Customer_ID values."
        )


def validate_target(df):
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"The target column '{TARGET_COLUMN}' was not found. Try again or view the dataset to see if the column exists."
        )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(
            "The target variable currently contains missing values."
        )

    unique_values = set(df[TARGET_COLUMN].unique())
    if not unique_values.issubset({0, 1}):
        raise ValueError(
            "The churn target must contain only 0 and 1. Any other digit will result in an error."
        )


def merge_datasets(client, record):
    validate_dataset(
        client,
        "Client dataset",
        [CUSTOMER_ID]
    )
    validate_dataset(
        record,
        "Record dataset",
        [CUSTOMER_ID, TARGET_COLUMN]
    )

    validate_target(record)
    merge_result = record.merge(
        client,
        on=CUSTOMER_ID,
        how="inner",
        validate="one_to_one",
        indicator=True
    )

    unmatched_records = (
        merge_result["_merge"] != "both"
    ).sum()
    merged = merge_result.drop(
        columns=["_merge"]
    )

    if merged.empty:
        raise ValueError(
            "Sorry the merge returned no records. "
            "Please check whether the Customer_ID values match."
        )

    return merged, int(unmatched_records)

def create_quality_report(
    client,
    record,
    merged,
    unmatched_records
):
    report = {
        "client_dataset": {
            "rows": int(client.shape[0]),
            "columns": int(client.shape[1]),
            "missing_values": int(
                client.isna().sum().sum()
            ),
            "duplicate_customer_ids": int(
                client[CUSTOMER_ID].duplicated().sum()
            )
        },
        "record_dataset": {
            "rows": int(record.shape[0]),
            "columns": int(record.shape[1]),
            "missing_values": int(
                record.isna().sum().sum()
            ),
            "duplicate_customer_ids": int(
                record[CUSTOMER_ID].duplicated().sum()
            )
        },
        "merged_dataset": {
            "rows": int(merged.shape[0]),
            "columns": int(merged.shape[1]),
            "missing_values": int(
                merged.isna().sum().sum()
            ),
            "unmatched_records": unmatched_records,
            "churn_rate": float(
                merged[TARGET_COLUMN].mean()
            ),
            "churn_distribution": {
                str(key): int(value)
                for key, value in
                merged[TARGET_COLUMN].value_counts().items()
            }
        },
        "column_missingness": {
            column: int(value)
            for column, value in
            merged.isna().sum().items()
        }
    }
    return report

def save_quality_report(report):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = OUTPUT_DIR / "data_quality_report.json"
    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4
        )
    return report_path


def prepare_data():
    print("DATA PREPARATION")

    client, record = load_datasets()
    print("\nThe datasets were loaded successfully.")
    print(
        f"Here is the client dataset: {client.shape[0]:,} rows "
        f"| {client.shape[1]} columns"
    )
    print(
        f"Here is the record dataset: {record.shape[0]:,} rows "
        f"| {record.shape[1]} columns"
    )
    merged, unmatched = merge_datasets(
        client,
        record
    )
    print("\nThe datasets have merged successfully.")
    print(
        f"Currently merging dataset: {merged.shape[0]:,} rows "
        f"| {merged.shape[1]} columns"
    )

    report = create_quality_report(
        client,
        record,
        merged,
        unmatched
    )
    report_path = save_quality_report(report)
    print("\nThe data quality report has been saved:")
    print(report_path)

    print("\nChurn distribution:")
    print(
        merged[TARGET_COLUMN].value_counts()
    )
    print(
        f"\nChurn rate: "
        f"{merged[TARGET_COLUMN].mean():.2%}"
    )

    print("\nThese are the missing values by column:")
    print(
        merged.isna().sum().sort_values(
            ascending=False
        ).head(15)
    )

    print("\nThe data preparation has been completed.")
    return merged, report


if __name__ == "__main__":

    df, report = prepare_data()