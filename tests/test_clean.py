import pandas as pd

from churnguard.data.clean import clean, drop_duplicate_profiles


def make_df():
    return pd.DataFrame(
        {
            "CustomerID": [1, 2, 3],
            "PreferredLoginDevice": ["Phone", "Mobile Phone", "Computer"],
            "PreferredPaymentMode": ["CC", "COD", "UPI"],
            "PreferedOrderCat": ["Mobile", "Mobile Phone", "Fashion"],
        }
    )


def test_clean_merges_duplicate_categories():
    out = clean(make_df())
    assert set(out["PreferredLoginDevice"]) == {"Mobile Phone", "Computer"}
    assert set(out["PreferredPaymentMode"]) == {
        "Credit Card",
        "Cash on Delivery",
        "UPI",
    }
    assert set(out["PreferedOrderCat"]) == {"Mobile Phone", "Fashion"}


def test_clean_keeps_rows_and_input_untouched():
    df = make_df()
    out = clean(df)
    assert len(out) == len(df)
    assert "Phone" in set(df["PreferredLoginDevice"])


def test_drop_duplicate_profiles_ignores_customer_id():
    df = pd.DataFrame(
        {
            "CustomerID": [1, 2, 3],
            "Churn": [0, 0, 1],
            "Tenure": [5, 5, 5],
        }
    )
    out = drop_duplicate_profiles(df)
    assert len(out) == 2
    assert set(out["Churn"]) == {0, 1}
