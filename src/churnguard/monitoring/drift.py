"""Détection de dérive : PSI, test de Kolmogorov-Smirnov et test du χ²."""

import numpy as np
import pandas as pd
from scipy import stats

from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

PSI_THRESHOLD = 0.2
SHARE_THRESHOLD = 0.3
EPS = 1e-4


def _psi_from_counts(ref_counts, cur_counts) -> float:
    ref = np.asarray(ref_counts, dtype=float)
    cur = np.asarray(cur_counts, dtype=float)
    ref = np.clip(ref / ref.sum(), EPS, None)
    cur = np.clip(cur / cur.sum(), EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_numeric(reference, current, bins: int = 10) -> float:
    """PSI sur des classes définies par les quantiles de la référence."""
    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    cur = pd.Series(current).dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # variable quasi constante dans la référence
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    return _psi_from_counts(ref_counts, cur_counts)


def _category_counts(reference, current):
    ref = pd.Series(reference).dropna().astype(str)
    cur = pd.Series(current).dropna().astype(str)
    categories = sorted(set(ref) | set(cur))
    ref_counts = ref.value_counts().reindex(categories, fill_value=0)
    cur_counts = cur.value_counts().reindex(categories, fill_value=0)
    return ref_counts.to_numpy(), cur_counts.to_numpy()


def psi_categorical(reference, current) -> float:
    ref_counts, cur_counts = _category_counts(reference, current)
    return _psi_from_counts(ref_counts, cur_counts)


def ks_pvalue(reference, current) -> float:
    ref = pd.Series(reference).dropna()
    cur = pd.Series(current).dropna()
    return float(stats.ks_2samp(ref, cur).pvalue)


def chi2_pvalue(reference, current) -> float:
    ref_counts, cur_counts = _category_counts(reference, current)
    if len(ref_counts) < 2:
        return 1.0
    table = np.vstack([ref_counts, cur_counts])
    return float(stats.chi2_contingency(table)[1])


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Compare chaque variable ; une variable dérive si son PSI dépasse 0,2."""
    features = {}
    for col in NUMERIC_FEATURES:
        psi = psi_numeric(reference[col], current[col])
        features[col] = {
            "type": "numeric",
            "test": "ks",
            "p_value": round(ks_pvalue(reference[col], current[col]), 6),
            "psi": round(psi, 4),
            "drifted": psi >= PSI_THRESHOLD,
        }
    for col in CATEGORICAL_FEATURES:
        psi = psi_categorical(reference[col], current[col])
        features[col] = {
            "type": "categorical",
            "test": "chi2",
            "p_value": round(chi2_pvalue(reference[col], current[col]), 6),
            "psi": round(psi, 4),
            "drifted": psi >= PSI_THRESHOLD,
        }
    drifted = [name for name, info in features.items() if info["drifted"]]
    share = len(drifted) / len(features)
    alert = share >= SHARE_THRESHOLD
    return {
        "drift_share": round(share, 4),
        "drifted_features": drifted,
        "alert": alert,
        "retrain": alert,
        "psi": {name: info["psi"] for name, info in features.items()},
        "features": features,
    }
