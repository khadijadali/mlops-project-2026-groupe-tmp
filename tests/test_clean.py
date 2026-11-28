import pandas as pd

from churnguard.data.clean import clean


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
    assert set(out["PreferredPaymentMode"]) == {"Credit Card", "Cash on Delivery", "UPI"}
    assert set(out["PreferedOrderCat"]) == {"Mobile Phone", "Fashion"}


def test_clean_keeps_rows_and_input_untouched():
    df = make_df()
    out = clean(df)
    assert len(out) == len(df)
    assert "Phone" in set(df["PreferredLoginDevice"])