"""Nettoyage du dataset E-Commerce Customer Churn."""

from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/ecommerce_churn.xlsx")
OUT_PATH = Path("data/processed/clean.csv")
SHEET_NAME = "E Comm"

# Modalités écrites de deux façons dans le fichier d'origine
CATEGORY_MAPPING = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
}


def load_raw(path: Path = RAW_PATH, sheet_name: str = SHEET_NAME) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fusionne les modalités en double. L'imputation est faite plus tard,
    sur le jeu d'entraînement uniquement, pour éviter toute fuite de données."""
    df = df.copy()
    for column, mapping in CATEGORY_MAPPING.items():
        df[column] = df[column].str.strip().replace(mapping)
    return df


def main() -> None:
    df = clean(load_raw())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"{len(df)} lignes écrites dans {OUT_PATH}")


if __name__ == "__main__":
    main()