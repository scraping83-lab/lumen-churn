import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "customers.csv"


def test_customers_table_is_complete():
    df = pd.read_csv(DATA)
    assert len(df) >= 300, f"only {len(df)} customers"
    assert df.isna().sum().sum() == 0, "missing values in the customers table"
    assert set(df["churn"].unique()) <= {0, 1}, "churn must be 0 or 1"


def test_customer_ids_are_unique():
    df = pd.read_csv(DATA)
    assert df["customer_id"].is_unique, "duplicate customer ids"
