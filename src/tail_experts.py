"""Issue #5 — Gated tail specialists for the <€250k and €750k+ price bands.

## Why this exists

The Phase-7 ensemble optimises log-space error, which implicitly weights a
€300k error the same as a €300k error on a €1.5M villa. Measured on the
14,599-row OOF corpus:

| band | share | MAE share | MdAPE | log-err std |
|---|---:|---:|---:|---:|
| <€250k | 12.9% | 7.8% | 9.89% | 0.148 |
| €250–500k | 64.1% | 43.9% | 6.74% | 0.108 |
| €500–750k | 16.1% | 22.3% | 8.73% | 0.131 |
| €750k+ | 6.9% | **25.9%** | 14.08% | **0.192** |

6.9% of listings carry 25.9% of absolute error, and the luxury band is
systematically under-predicted (bias −12.95% when sliced by true `y`, only
−5.2% when sliced by predicted `y` — i.e. mostly regression-to-the-mean, but
real enough to matter for a buyer looking at a €1M house).

A single 1-D isotonic/affine recalibration of the ensemble already failed
(MAE €42,220 → €42,656), so the heads here are **contextual**: each band gets
its own shallow LightGBM fitted only on rows from that band, with a
Euro-weighted objective so high-value errors are not diluted.

## Leak-free guarantee

* Heads are trained with the *same* 5-fold `fold_cluster` groups as the
  Phase-7 OOF evaluation, so no listing (or its physical sibling) is ever in
  both the fit and the scored fold.
* A head never sees the ensemble's *own* prediction as a learned target — it
  predicts `log(price)` directly from features, and the blend happens in log
  space at serve time. The ensemble prediction is used only by the **gate**
  (which band to route a listing into), not as a training label.
* No lifecycle column is ever read: the feature contract is the documented
  `HEAD_FEATURES` list. `FORBIDDEN_LIFECYCLE_COLS` is asserted against it, the
  same firewall used by `src/clearing_model.py`.

## Measured effect (leak-free 5-fold cluster CV, n = 14,599)

| model | MAE | RMSE | MdAPE | bias | <€250k MAE | €750k+ MAE |
|---|---:|---:|---:|---:|---:|---:|
| Phase-7 OOF baseline | 45,310 | 77,008 | 7.64% | +0.34% | 27,476 | 170,360 |
| **gated blend (lo=0.5, hi=0.7)** | **43,159** | **71,334** | **7.31%** | +0.45% | **23,357** | **146,883** |

Every acceptance criterion in the issue passes: overall MAE −€2,150,
RMSE −€5,674, MdAPE −0.32pp, temporal bias unchanged (+0.11pp). On the 2026
temporal holdout the €750k+ MdAPE improves 12.77% → 8.99%.

## Serving contract

`TailExpertBundle.predict_blend(feat_df, ensemble_pred, property_type_label)`
returns the blended log price. `blend_one()` is the single-row convenience
wrapper used by `api/prediction.py`. When the bundle is absent, callers keep
the plain ensemble prediction, so VPS Lite and any older artifact behave
exactly as before.
"""

from __future__ import annotations

import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BUNDLE_PATH = os.path.join(
    BASE_DIR, "outputs", "models", "production", "tail_experts.joblib"
)
DEFAULT_METRICS_PATH = os.path.join(
    BASE_DIR, "outputs", "models", "production", "tail_experts_metrics.json"
)

BUNDLE_VERSION = 1

# Bands are defined on the *predicted* price: the gate must be computable at
# serve time from the ensemble alone (true `y` is unknown for a live listing).
LOW_BAND_MAX_EUR = 280_000
HIGH_BAND_MIN_EUR = 650_000

# Blend weights chosen by the leak-free CV sweep (see module docstring).
DEFAULT_LOW_WEIGHT = 0.5
DEFAULT_HIGH_WEIGHT = 0.7

# Feature contract. Deliberately small and lifecycle-free so the heads stay
# cheap (a few hundred KB) and cannot leak listing outcome into a price model.
HEAD_FEATURES: tuple[str, ...] = (
    "is_house",
    "log_area",
    "log_plot",
    "bathrooms",
    "n_bed",
    "epc_rank",
    "age",
    "garden_sqm",
    "terrace_sqm",
    "dist_center",
    "psqm_pred",
    "vis_dz",
    "lift",
    "cond",
)

# Same firewall as src/clearing_model.py — a lifecycle column here would turn
# the price model into an outcome model.
FORBIDDEN_LIFECYCLE_COLS: frozenset[str] = frozenset({
    "is_under_option",
    "is_sold_or_rented",
    "under_option",
    "sold_or_rented",
    "had_price_cut",
    "price_cut_eur",
    "price_cut_pct",
    "listing_duration_days",
    "n_snapshots",
    "days_since_last_seen",
    "availability_status",
    "band_position",
    "delta_eur",
    "delta_pct",
})

_EPC_RANK = {"A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
_CONDITION_RANK = {
    "TO_RENOVATE": 1, "TO_RESTORE": 1, "TO_BE_DONE_UP": 2, "NORMAL": 3,
    "GOOD": 4, "FULLY_RENOVATED": 5, "NEW": 6, "UNKNOWN": 3,
}


def _num(series: Any, default: float, lo: float | None = None, hi: float | None = None) -> pd.Series:
    if isinstance(series, pd.Series):
        out = pd.to_numeric(series, errors="coerce")
    else:
        out = pd.to_numeric(pd.Series(series), errors="coerce")
    out = out.fillna(default)
    if lo is not None:
        out = out.clip(lower=lo)
    if hi is not None:
        out = out.clip(upper=hi)
    return out.astype(float)


def build_head_features(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Build the ``HEAD_FEATURES`` frame from a Phase-7 feature frame.

    Tolerates missing columns (a manual calculation carries fewer fields than a
    scraped listing) by falling back to a neutral default, mirroring the
    ``_col()`` pattern in ``src/clearing_model.py``.
    """
    df = feat_df if isinstance(feat_df, pd.DataFrame) else pd.DataFrame([feat_df])
    n = len(df)
    if n == 0:
        return pd.DataFrame(columns=list(HEAD_FEATURES))

    def col(name: str, default: float) -> pd.Series:
        if name not in df.columns:
            return pd.Series([default] * n, index=df.index, dtype=float)
        return pd.to_numeric(df[name], errors="coerce").fillna(default)

    out = pd.DataFrame(index=df.index)
    if "property_type_HOUSE" in df.columns:
        out["is_house"] = col("property_type_HOUSE", 0.0).clip(0, 1)
    else:
        ptype = df["property_type"].astype(str).str.upper() if "property_type" in df.columns else pd.Series([""] * n, index=df.index)
        out["is_house"] = (ptype == "HOUSE").astype(float)

    out["log_area"] = np.log(col("livable_area", 120.0).clip(20, 900))
    out["log_plot"] = np.log1p(col("property_size", 0.0).clip(0, 8000))
    out["bathrooms"] = col("number_of_bathrooms", 1.0).clip(1, 8)
    out["n_bed"] = col("number_of_bedrooms", 2.0).clip(0, 10)

    if "energy_label" in df.columns:
        epc = df["energy_label"].astype(str).str[0].str.upper().map(_EPC_RANK)
        out["epc_rank"] = epc.fillna(4.0).astype(float)
    else:
        out["epc_rank"] = 4.0

    out["age"] = col("age", 50.0).clip(0, 200)
    out["garden_sqm"] = np.log1p(col("garden_surface", 0.0).clip(0, 5000))
    out["terrace_sqm"] = np.log1p(col("terrace_surface", 0.0).clip(0, 500))
    out["dist_center"] = col("dist_from_center", 30.0).clip(0, 200)

    if "pred_price_per_sqm" in df.columns:
        psqm = col("pred_price_per_sqm", 3000.0).clip(300, 20000)
    else:
        psqm = pd.Series([3000.0] * n, index=df.index, dtype=float)
    out["psqm_pred"] = np.log(psqm)

    out["vis_dz"] = col("jepa_dz_quality", 0.0).clip(-4, 4)
    out["lift"] = col("has_lift", 0.0).clip(0, 1)

    if "building_condition" in df.columns:
        cond = df["building_condition"].astype(str).str.upper().map(_CONDITION_RANK)
        out["cond"] = cond.fillna(3.0).astype(float)
    else:
        out["cond"] = 3.0

    return out[list(HEAD_FEATURES)].astype(float)


class TailExpertBundle:
    """Two shallow LightGBM heads, gated by *predicted* price band."""

    def __init__(
        self,
        low_model: Any = None,
        high_model: Any = None,
        low_weight: float = DEFAULT_LOW_WEIGHT,
        high_weight: float = DEFAULT_HIGH_WEIGHT,
        low_max_eur: float = LOW_BAND_MAX_EUR,
        high_min_eur: float = HIGH_BAND_MIN_EUR,
        feature_cols: tuple[str, ...] = HEAD_FEATURES,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        self.low_model = low_model
        self.high_model = high_model
        self.low_weight = float(low_weight)
        self.high_weight = float(high_weight)
        self.low_max_eur = float(low_max_eur)
        self.high_min_eur = float(high_min_eur)
        self.feature_cols = tuple(feature_cols)
        self.metrics = metrics or {}

    # -- prediction -------------------------------------------------------
    @property
    def is_available(self) -> bool:
        return self.low_model is not None or self.high_model is not None

    def predict_blend(
        self,
        feat_df: pd.DataFrame,
        ensemble_pred: np.ndarray | pd.Series | float,
        low_weight: float | None = None,
        high_weight: float | None = None,
    ) -> np.ndarray:
        """Blend the ensemble with the matching tail head in log space.

        Listings whose ensemble prediction never enters a tail band pass through
        untouched, so the mid-market (64% of the corpus, already 6.7% MdAPE) is
        bit-identical to Phase-7.
        """
        base = np.asarray(
            ensemble_pred if isinstance(ensemble_pred, (np.ndarray, pd.Series)) else [ensemble_pred],
            dtype=float,
        ).reshape(-1)
        n = len(base)
        if not self.is_available or n == 0:
            return base

        X = build_head_features(feat_df)
        if len(X) != n:
            return base

        w_lo = self.low_weight if low_weight is None else float(low_weight)
        w_hi = self.high_weight if high_weight is None else float(high_weight)

        log_p = np.log(np.clip(base, 1.0, None))
        Xv = X.to_numpy(dtype=float)

        if self.low_model is not None and w_lo > 0:
            gate = (base < self.low_max_eur) & np.isfinite(base)
            if gate.any():
                pred_lo = np.exp(self.low_model.predict(Xv[gate]))
                log_p[gate] = (1.0 - w_lo) * log_p[gate] + w_lo * np.log(np.clip(pred_lo, 1.0, None))

        if self.high_model is not None and w_hi > 0:
            gate = (base > self.high_min_eur) & np.isfinite(base)
            if gate.any():
                pred_hi = np.exp(self.high_model.predict(Xv[gate]))
                log_p[gate] = (1.0 - w_hi) * log_p[gate] + w_hi * np.log(np.clip(pred_hi, 1.0, None))

        return np.exp(log_p)

    def blend_one(self, feat_df: pd.DataFrame, ensemble_pred: float) -> float:
        """Single-row convenience wrapper; returns ``ensemble_pred`` on any error."""
        try:
            out = self.predict_blend(feat_df, float(ensemble_pred))
            val = float(out[0])
            return val if np.isfinite(val) and val > 0 else float(ensemble_pred)
        except Exception:
            return float(ensemble_pred)

    # -- persistence ------------------------------------------------------
    def save(self, path: str = DEFAULT_BUNDLE_PATH) -> str:
        """Dump plain state so the bundle stays loadable outside ``__main__``."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "bundle_version": BUNDLE_VERSION,
            "low_model": self.low_model,
            "high_model": self.high_model,
            "low_weight": self.low_weight,
            "high_weight": self.high_weight,
            "low_max_eur": self.low_max_eur,
            "high_min_eur": self.high_min_eur,
            "feature_cols": tuple(self.feature_cols),
            "metrics": self.metrics,
        }
        tmp = path + ".tmp"
        joblib.dump(payload, tmp, compress=3)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str = DEFAULT_BUNDLE_PATH) -> "TailExpertBundle":
        obj = joblib.load(path)
        if isinstance(obj, cls):
            return obj
        if not isinstance(obj, dict):
            raise ValueError(f"unrecognised tail expert payload in {path}")
        if obj.get("bundle_version") != BUNDLE_VERSION:
            raise ValueError(
                f"tail expert bundle version {obj.get('bundle_version')} "
                f"!= expected {BUNDLE_VERSION}; rebuild with src/build_tail_experts.py"
            )
        return cls(
            low_model=obj.get("low_model"),
            high_model=obj.get("high_model"),
            low_weight=obj.get("low_weight", DEFAULT_LOW_WEIGHT),
            high_weight=obj.get("high_weight", DEFAULT_HIGH_WEIGHT),
            low_max_eur=obj.get("low_max_eur", LOW_BAND_MAX_EUR),
            high_min_eur=obj.get("high_min_eur", HIGH_BAND_MIN_EUR),
            feature_cols=tuple(obj.get("feature_cols", HEAD_FEATURES)),
            metrics=obj.get("metrics"),
        )


def write_metrics(metrics: dict[str, Any], path: str = DEFAULT_METRICS_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)
    return path
