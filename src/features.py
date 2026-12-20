from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"


def build_features(df):
    df = df.copy()

    # Convert order date into datetime format
    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    # Extract date-based features
    df["order_month"] = df["order_date"].dt.month
    df["order_dayofweek"] = df["order_date"].dt.dayofweek
    df["is_weekend"] = (df["order_dayofweek"] >= 5).astype(int)

    # Calculate delivery delay
    df["delay_min"] = (
        df["actual_delivery_min"] - df["promised_eta_min"]
    )

    df["delay_ratio"] = (
        df["delay_min"] / df["promised_eta_min"].replace(0, float("nan"))
    )

    # Calculate average order value per item
    df["value_per_item"] = (
        df["order_value_inr"] / df["items_count"].replace(0, float("nan"))
    )

    # Group delivery distances into categories
    df["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=[0, 2, 5, 10, float("inf")],
        labels=["Very Short", "Short", "Medium", "Long"],
        include_lowest=True
    )

    # Convert membership levels into numbers
    membership_order = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    df["membership_level_encoded"] = (
        df["membership_level"].map(membership_order)
    )

    # Convert categorical columns into numerical columns
    categorical_columns = [
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather"
    ]

    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        dtype=int
    )

    return df


if __name__ == "__main__":
    input_file = PROCESSED_DIR / "clean_orders.csv"
    output_file = PROCESSED_DIR / "orders_features.csv"

    orders = pd.read_csv(input_file)

    features = build_features(orders)

    features.to_csv(output_file, index=False)

    print("Feature engineering completed!")
    print("Original rows:", len(orders))
    print("Features shape:", features.shape)
    print("Saved file:", output_file)
