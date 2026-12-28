import numpy as np
import pandas as pd


CUSTOMER_ID = "Customer_ID"
TARGET_COLUMN = "churn"


REQUIRED_FEATURE_COLUMNS = [
    "eqpdays",
    "months",
    "avg3mou",
    "avg6mou",
    "avg3rev",
    "avg6rev",
    "avgmou",
    "drop_blk_Mean",
    "attempt_Mean",
    "custcare_Mean",
    "ovrrev_Mean",
    "rev_Mean",
    "totmrc_Mean",
    "mou_Mean"
]


ENGINEERED_FEATURES = [
    "eq_to_tenure",
    "usage_trend_3m",
    "rev_trend_3m",
    "usage_vs_life",
    "fail_rate",
    "care_per_call",
    "overage_share",
    "price_per_min"
]

def validate_feature_columns(df):
    missing_columns = [
        column for column in REQUIRED_FEATURE_COLUMNS
        if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            "I cannot create the engineered features because the following columns are missing: "
            f"{missing_columns}"
        )


def safe_ratio(numerator, denominator):
    numerator = pd.to_numeric(
        numerator,
        errors="coerce"
    )
    denominator = pd.to_numeric(
        denominator,
        errors="coerce"
    )
    denominator = denominator.where(
        denominator != 0
    )

    result = numerator / denominator
    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return result


def create_engineered_features(df):
    validate_feature_columns(df)
    data = df.copy()
    data["eq_to_tenure"] = safe_ratio(
        data["eqpdays"],
        data["months"] * 30.4
    )
    data["usage_trend_3m"] = safe_ratio(
        data["avg3mou"],
        data["avg6mou"]
    )
    data["rev_trend_3m"] = safe_ratio(
        data["avg3rev"],
        data["avg6rev"]
    )
    data["usage_vs_life"] = safe_ratio(
        data["avg3mou"],
        data["avgmou"]
    )
    data["fail_rate"] = safe_ratio(
        data["drop_blk_Mean"],
        data["attempt_Mean"]
    )
    data["care_per_call"] = safe_ratio(
        data["custcare_Mean"],
        data["attempt_Mean"]
    )
    positive_revenue = data["rev_Mean"].clip(
        lower=0
    )
    data["overage_share"] = safe_ratio(
        data["ovrrev_Mean"],
        positive_revenue
    )
    data["price_per_min"] = safe_ratio(
        data["totmrc_Mean"],
        data["mou_Mean"]
    )
    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )
    return data


def feature_summary(df):

    summary = pd.DataFrame({

        "Here are the engineered features": ENGINEERED_FEATURES,
        "Here are the missing values": [
            int(df[column].isna().sum())
            for column in ENGINEERED_FEATURES
        ],
        "Here are unique values": [
            int(df[column].nunique())
            for column in ENGINEERED_FEATURES
        ],
        "Here is the mean": [
            float(df[column].mean())
            if df[column].notna().any()
            else np.nan
            for column in ENGINEERED_FEATURES
        ],
        "Here is the median": [
            float(df[column].median())
            if df[column].notna().any()
            else np.nan
            for column in ENGINEERED_FEATURES
        ]

    })

    return summary

def run_feature_engineering(df):
    print("FEATURE ENGINEERING")
    print(
        f"\nThis is the original dataset shape: {df.shape}"
    )
    engineered_data = create_engineered_features(
        df
    )
    print(
        f"This is the dataset after feature engineering: "
        f"{engineered_data.shape}"
    )
    print(
        f"\nI created the {len(ENGINEERED_FEATURES)} engineered features."
    )

    print("\nHere is the feature summary:")
    summary = feature_summary(
        engineered_data
    )
    print(
        summary.to_string(index=False)
    )
    print(
        "\nThe feature engineering has been completed."
    )
    return engineered_data, summary


if __name__ == "__main__":

    print(
        "This module is designed to be imported into the main project workflow. Please ensure that this has been done."
    )