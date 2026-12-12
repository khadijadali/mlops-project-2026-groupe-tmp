"""Simulation d’une dérive : hausse tarifaire et campagne concurrente."""

import numpy as np
import pandas as pd

# Décalage en écarts-types pour une intensité de 1
NUMERIC_SHIFTS = {
    "OrderAmountHikeFromlastYear": 1.5,
    "CashbackAmount": 1.0,
    "DaySinceLastOrder": 1.0,
    "WarehouseToHome": 0.8,
    "Tenure": -0.8,
    "HourSpendOnApp": -0.8,
    "OrderCount": -0.8,
}
# Modalité vers laquelle bascule une part des clients
CATEGORY_TARGETS = {
    "PreferredPaymentMode": "E wallet",
    "PreferedOrderCat": "Grocery",
}
SWITCH_RATE = 0.4


class DriftSimulator:
    def __init__(self, intensity: float = 1.0, seed: int = 42):
        self.intensity = intensity
        self.rng = np.random.default_rng(seed)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if self.intensity <= 0:
            return out
        for col, shift in NUMERIC_SHIFTS.items():
            std = out[col].std()
            noise = self.rng.normal(0, 0.1 * std, size=len(out))
            shifted = out[col] + self.intensity * shift * std + noise
            out[col] = shifted.clip(lower=0)
        rate = min(1.0, SWITCH_RATE * self.intensity)
        for col, target in CATEGORY_TARGETS.items():
            mask = self.rng.random(len(out)) < rate
            out.loc[mask, col] = target
        return out
