from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
RAW_DIR=ROOT/"data"/"raw"
PROCESSED_DIR=ROOT/"data"/"processed"
DOCS_DIR=ROOT/"docs"
#LOAD DATASETS 
def load_data():
    orders=pd.read_csv(RAW_DIR/"orders.csv")
    tickets=pd.read_csv(RAW_DIR/"tickets.csv")
    policies=(RAW_DIR/"policies.md").read_text(encoding="utf-8")
    return orders,tickets,policies
#DATA AUDIT
def audit_data(orders):
    print("\n================DATA AUDIT ============")
    print("\nDataset shape:")
    print(orders.shape)
    print("\nColumn Names:")
    print(orders.columns.tolist())
    print("\n Data types")
    print(orders.dtypes)
    print("\nMissing Values:")
    print(orders.isnull().sum())

    print("\nDuplicate Rows:")
    print(orders.duplicated().sum())

    print("\nRefund Distribution:")
    print(orders["refund_requested"].value_counts())


# STEP 3: EXPLORATORY DATA ANALYSIS
def perform_eda(orders):

    print("\n========== EXPLORATORY DATA ANALYSIS ==========")

    print("\nStatistical Summary:")
    print(orders.describe().T)

    print("\nRefund Percentage:")
    print(
        orders["refund_requested"]
        .value_counts(normalize=True) * 100
    )


# STEP 4: OUTLIER DETECTION
def detect_outliers(orders, column):

    Q1 = orders[column].quantile(0.25)

    Q3 = orders[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR

    upper = Q3 + 1.5 * IQR

    outliers = orders[
        (orders[column] < lower) |
        (orders[column] > upper)
    ]

    print("\n========== OUTLIER DETECTION ==========")

    print("Column:", column)
    print("Lower Bound:", lower)
    print("Upper Bound:", upper)
    print("Outliers:", len(outliers))

    return outliers


# STEP 5: DATA CLEANING
def clean_orders(orders):

    clean = orders.copy()

    # Remove duplicate records
    clean = clean.drop_duplicates()

    # Convert date column
    if "order_date" in clean.columns:

        clean["order_date"] = pd.to_datetime(
            clean["order_date"],
            format="%d-%m-%Y",
            errors="coerce"
        )

    # Fill missing numerical values
    numerical_columns = clean.select_dtypes(
        include="number"
    ).columns

    for col in numerical_columns:

        if col != "refund_requested":

            clean[col] = clean[col].fillna(
                clean[col].median()
            )

    # Fill missing categorical values
    categorical_columns = clean.select_dtypes(
        include=["object"]
    ).columns

    for col in categorical_columns:

        clean[col] = clean[col].fillna("Unknown")

    return clean.reset_index(drop=True)


# STEP 6: SAVE CLEANED DATA
def save_data(clean):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = PROCESSED_DIR / "clean_orders.csv"

    clean.to_csv(output, index=False)

    print("\nCleaned data saved:", output)


# MAIN PROGRAM
if __name__ == "__main__":

    orders, tickets, policies = load_data()

    print("Orders:", orders.shape)
    print("Tickets:", tickets.shape)
    print("Policy characters:", len(policies))

    audit_data(orders)

    perform_eda(orders)

    detect_outliers(
        orders,
        "order_value_inr"
    )

    clean = clean_orders(orders)

    print("\nOriginal Dataset:", orders.shape)

    print("Cleaned Dataset:", clean.shape)

    save_data(clean)

    print("\nPART A DATA PROCESSING COMPLETED")

# STEP 7: SAVE DATA AUDIT REPORT
def save_audit_report(orders):

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    report = f"""
# Data Audit Report

## Dataset Information

- Total rows: {orders.shape[0]}
- Total columns: {orders.shape[1]}

## Column Names

{orders.columns.tolist()}

## Data Types

{orders.dtypes.to_string()}

## Missing Values

{orders.isnull().sum().to_string()}

## Duplicate Rows

{orders.duplicated().sum()}

## Refund Distribution

{orders["refund_requested"].value_counts().to_string()}
"""

    output = DOCS_DIR / "data_audit.md"
    output.write_text(report, encoding="utf-8")

    print("Data audit report saved:", output)


# STEP 8: SAVE EDA REPORT
def save_eda_report(orders):

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    numeric_data = orders.select_dtypes(include="number")

    summary = numeric_data.describe().T.to_string()

    refund_percentage = (
        orders["refund_requested"]
        .value_counts(normalize=True) * 100
    ).to_string()

    q1 = orders["order_value_inr"].quantile(0.25)
    q3 = orders["order_value_inr"].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outlier_count = (
        (orders["order_value_inr"] < lower) |
        (orders["order_value_inr"] > upper)
    ).sum()

    report = f"""
# Exploratory Data Analysis Report

## Statistical Summary

{summary}

## Refund Percentage

{refund_percentage}

## Order Value Outlier Analysis

- Q1: {q1}
- Q3: {q3}
- IQR: {iqr}
- Lower Bound: {lower}
- Upper Bound: {upper}
- Number of outliers: {outlier_count}

## Dataset Observations

- The refund target is imbalanced.
- Missing values are present in restaurant_rating and customer_age.
- Order value and delivery time contain potential outliers.
"""

    output = DOCS_DIR / "eda_findings.md"
    output.write_text(report, encoding="utf-8")

    print("EDA report saved:", output)
