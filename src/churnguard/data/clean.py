"""Nettoyage du dataset E-Commerce Customer Churn."""

from pathlib import Path

import pandas as pd

from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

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


def drop_duplicate_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les clients au profil identique (mêmes variables et même cible).

    Sans cela, un même profil peut se retrouver dans le train et dans la
    validation / le test, ce qui gonfle artificiellement les scores."""
    subset = [
        c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET] if c in df.columns
    ]
    return df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)


def main() -> None:
    df = clean(load_raw())
    before = len(df)
    df = drop_duplicate_profiles(df)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    removed = before - len(df)
    print(f"{removed} doublons supprimés, {len(df)} lignes écrites dans {OUT_PATH}")


if __name__ == "__main__":
    main()
