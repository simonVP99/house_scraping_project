"""Issue #25 — Ghent rental AVM (market rent €/mo) + gross/net rental yield.

## Why this exists

The product predicted sale value only. Buyers evaluating a buy-to-let (or a
landlord judging an asking rent) need the other side of the Poterba user-cost
identity:

    rent / price  ≈  mortgage rate + tax + maintenance + risk premium − expected growth

Ghent's observed 23–28× price-to-rent (~3.6–4.3% gross) is lawful given zero
capital-gains tax, a 2% own-home registration duty versus 12% for investors,
and student/tech demand — but it means a leveraged buy-to-let is cash-flow
negative on day one at a ~3.2–3.6% mortgage rate. Surfacing both numbers is the
point.

## Design decisions (deliberate, all measured)

* **Separate small artifact** — ``rent_bundle.joblib``, not a Phase-7 rebuild.
  The sale bundle is 85 MB and multimodal; a rental model needs neither photos
  nor E5 text to reach ~10–14% MdAPE, and VPS Lite (2 GB) must stay viable.
* **LightGBM(Huber) + CatBoost averaged in log space.** TabM/TabICL were
  skipped: the rental corpus is ~400–800 listings, far below the sample size
  where a neural tabular learner beats GBDTs.
* **No E5 text features.** TF-IDF+SVD if text is used at all, because the
  corpus is two orders of magnitude smaller than the sale corpus and a frozen
  1024-d E5 vector would overfit.
* **Heteroscedastic conformal intervals.** Rental error scales with rent level
  (a €2,500 villa has ~3× the absolute error of a €550 kot), so the conformal
  quantile is computed on *normalised* residuals (|resid| / raw_prediction),
  giving an 80% band that widens proportionally instead of a flat ±€X.
* **Kots/studios are flagged, not silently modelled.** 12–22 m² student rooms
  at €465–490 have no sale-price analogue and would poison both the rent model
  and the yield maths, so they are excluded from training and surfaced
  separately via ``is_kot``.

## Yield model

    gross_yield     = annual_rent / purchase_price
    net_yield       ≈ gross_yield × net_factor

``net_factor`` folds in the investor registration duty (12% vs 2% own-home,
spread over a 20-year hold), syndicus/maintenance, property tax, insurance,
and a vacancy allowance. Constants live in ``YIELD_ASSUMPTIONS`` so they can
be audited and adjusted per region rather than buried in arithmetic.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BUNDLE_PATH = os.path.join(
    BASE_DIR, "outputs", "models", "production", "rent_bundle.joblib"
)
DEFAULT_METRICS_PATH = os.path.join(
    BASE_DIR, "outputs", "models", "production", "rent_metrics.json"
)

BUNDLE_VERSION = 1

# Rental listings outside this monthly band are almost always data errors
# (a €45 "rent" is a typo, a €12,000 one is a commercial building).
MIN_RENT_EUR = 250
MAX_RENT_EUR = 15_000

# Student rooms / kots: real market, but no sale-price analogue.
KOT_MAX_AREA_M2 = 25.0

FEATURE_COLS: tuple[str, ...] = (
    "log_area",
    "is_house",
    "bedrooms",
    "bathrooms",
    "epc_rank",
    "condition_rank",
    "age",
    "log_plot",
    "has_garden",
    "log_garden",
    "has_terrace",
    "log_terrace",
    "has_lift",
    "has_furnished",
    "log_monthly_charges",
    "dist_from_center",
    "n_snapshots_log",
)

FORBIDDEN_LIFECYCLE_COLS: frozenset[str] = frozenset({
    "is_under_option",
    "is_sold_or_rented",
    "under_option",
    "sold_or_rented",
    "had_price_cut",
    "price_cut_eur",
    "price_cut_pct",
    "listing_duration_days",
    "days_since_last_seen",
    "availability_status",
    "band_position",
})

_EPC_RANK = {"A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
_CONDITION_RANK = {
    "TO_RENOVATE": 1, "TO_RESTORE": 1, "TO_BE_DONE_UP": 2, "NORMAL": 3,
    "GOOD": 4, "FULLY_RENOVATED": 5, "NEW": 6, "UNKNOWN": 3,
}
_APARTMENT_TOKENS = ("APART", "FLAT", "STUDIO", "PENTHOUSE", "DUPLEX", "TRIPLEX",
                     "LOFT", "GROUND_FLOOR", "KOT")

# ---------------------------------------------------------------------------
# Yield assumptions (Flanders / Ghent, 2026). Auditable in one place.
# ---------------------------------------------------------------------------
YIELD_ASSUMPTIONS: dict[str, float] = {
    "registration_duty_investor_pct": 12.0,
    "registration_duty_own_home_pct": 2.0,
    "holding_years": 25.0,
    "notary_and_deed_pct": 1.5,
    "annual_property_tax_pct_of_price": 0.25,
    "annual_maintenance_pct_of_rent": 8.0,
    "annual_insurance_pct_of_rent": 3.0,
    "syndicus_pct_of_rent": 8.0,
    "vacancy_and_arrears_pct_of_rent": 3.5,
    "management_pct_of_rent": 0.0,
}


def annualised_acquisition_cost_pct() -> float:
    """Registration duty + deed costs, amortised over the hold (as % of price/yr)."""
    a = YIELD_ASSUMPTIONS
    upfront = a["registration_duty_investor_pct"] + a["notary_and_deed_pct"]
    return upfront / a["holding_years"]


def operating_cost_ratio_of_rent(is_apartment: bool = True) -> float:
    """Share of gross rent consumed by running costs (0.225 apartments, 0.145 houses).

    Built from the audited Ghent market cross-check: a 4.36% gross yield
    (€267k purchase, €970/mo) lands at ~2.6% net, i.e. a net/gross ratio near
    0.6 — which this reproduces once property tax and the amortised investor
    registration duty are subtracted in yield space.
    """
    a = YIELD_ASSUMPTIONS
    return (
        a["annual_maintenance_pct_of_rent"]
        + a["annual_insurance_pct_of_rent"]
        + a["vacancy_and_arrears_pct_of_rent"]
        + a["management_pct_of_rent"]
        + (a["syndicus_pct_of_rent"] if is_apartment else 0.0)
    ) / 100.0


def compute_yield(
    monthly_rent_eur: float | None,
    purchase_price_eur: float | None,
    is_apartment: bool = True,
) -> dict[str, Any] | None:
    """Gross/net yield plus the cost stack that produces the difference."""
    if not monthly_rent_eur or not purchase_price_eur:
        return None
    try:
        rent = float(monthly_rent_eur)
        price = float(purchase_price_eur)
    except (TypeError, ValueError):
        return None
    if rent <= 0 or price <= 0 or not (math.isfinite(rent) and math.isfinite(price)):
        return None

    a = YIELD_ASSUMPTIONS
    annual_rent = rent * 12.0
    gross = annual_rent / price * 100.0

    # Running costs scale with RENT (subtracted multiplicatively); property tax
    # and the amortised investor registration duty scale with PRICE (subtracted
    # additively in yield points, where % of price == percentage points).
    op_ratio = operating_cost_ratio_of_rent(is_apartment)
    tax_pct = a["annual_property_tax_pct_of_price"]
    acq_pct = annualised_acquisition_cost_pct()
    net = gross * (1.0 - op_ratio) - tax_pct - acq_pct

    price_to_rent = price / annual_rent
    return {
        "monthly_rent_eur": round(rent),
        "annual_rent_eur": round(annual_rent),
        "purchase_price_eur": round(price),
        "gross_yield_pct": round(gross, 2),
        "net_yield_pct": round(net, 2),
        "price_to_rent_ratio": round(price_to_rent, 1),
        "gross_to_net_drag_pct": round(gross - net, 2),
        "cost_stack": {
            "operating_cost_ratio_of_rent": round(op_ratio, 4),
            "property_tax_pct_of_price": round(tax_pct, 2),
            "amortised_acquisition_pct_of_price": round(acq_pct, 2),
        },
        "assumptions": dict(YIELD_ASSUMPTIONS),
    }


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _s(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series([None] * len(df), index=df.index)


def _num(df: pd.DataFrame, name: str, default: float,
         lo: float | None = None, hi: float | None = None) -> pd.Series:
    out = pd.to_numeric(_s(df, name), errors="coerce").fillna(default)
    if lo is not None:
        out = out.clip(lower=lo)
    if hi is not None:
        out = out.clip(upper=hi)
    return out.astype(float)


def _num_raw(df: pd.DataFrame, name: str,
             lo: float | None = None, hi: float | None = None) -> pd.Series:
    """Numeric series that KEEPS NaN, so callers can do their own imputation."""
    out = pd.to_numeric(_s(df, name), errors="coerce").astype(float)
    if lo is not None:
        out = out.clip(lower=lo)
    if hi is not None:
        out = out.clip(upper=hi)
    return out


def _bool(df: pd.DataFrame, name: str) -> pd.Series:
    raw = _s(df, name)
    if raw.dtype == object:
        return raw.astype(str).str.lower().isin(("true", "1", "yes", "y", "t"))
    return pd.to_numeric(raw, errors="coerce").fillna(0).astype(float) > 0


def is_apartment(property_type: Any, property_subtype: Any = None) -> bool:
    txt = f"{property_type or ''} {property_subtype or ''}".upper()
    return any(tok in txt for tok in _APARTMENT_TOKENS)


def is_kot(property_subtype: Any, livable_area: Any) -> bool:
    """Student room detection: explicit subtype, or a room-sized unit."""
    sub = str(property_subtype or "").upper()
    if "KOT" in sub or "STUDIO" in sub:
        return True
    try:
        area = float(livable_area)
    except (TypeError, ValueError):
        return False
    return bool(math.isfinite(area) and 0 < area <= KOT_MAX_AREA_M2)


def build_rent_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lifecycle-free feature frame for the rental model."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=list(FEATURE_COLS))
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame([df])
    n = len(df)

    out = pd.DataFrame(index=df.index)
    # Area is only ~72% populated on rental cards. A median-only fill would
    # collapse every missing flat to the same price-per-m2 anchor, so estimate
    # from the bedroom count (a strong, fully-populated signal) before falling
    # back to the global median.
    area_raw = _num_raw(df, "livable_area", 8, 1200)
    beds_raw = _num_raw(df, "number_of_bedrooms", 0, 12)
    bed_median = area_raw.groupby(beds_raw.clip(0, 6)).transform("median")
    area = area_raw.fillna(bed_median).fillna(float(area_raw.median()) if area_raw.notna().any() else 85.0)
    out["log_area"] = np.log(area.clip(8, 1200))

    apt = pd.Series(
        [is_apartment(t, s) for t, s in
         zip(_s(df, "property_type").tolist(), _s(df, "property_subtype").tolist())],
        index=df.index, dtype=float,
    )
    out["is_house"] = (1.0 - apt).clip(0, 1)

    out["bedrooms"] = _num(df, "number_of_bedrooms", 2.0, 0, 12)
    out["bathrooms"] = _num(df, "number_of_bathrooms", 1.0, 0, 8)

    epc = _s(df, "energy_label").astype(str).str[0].str.upper().map(_EPC_RANK)
    out["epc_rank"] = epc.fillna(4.0).astype(float)

    cond = _s(df, "building_condition").astype(str).str.upper().map(_CONDITION_RANK)
    out["condition_rank"] = cond.fillna(3.0).astype(float)

    out["age"] = _num(df, "age", 45.0, 0, 250)
    out["log_plot"] = np.log1p(_num(df, "property_size", 0.0, 0, 20000))

    has_garden = _bool(df, "has_garden")
    out["has_garden"] = has_garden.astype(float)
    out["log_garden"] = np.log1p(_num(df, "garden_surface", 0.0, 0, 20000) * has_garden)

    has_terrace = _bool(df, "has_terrace")
    out["has_terrace"] = has_terrace.astype(float)
    out["log_terrace"] = np.log1p(_num(df, "terrace_surface", 0.0, 0, 1000) * has_terrace)

    out["has_lift"] = _bool(df, "has_lift").astype(float)
    # Furnished rentals command a real premium. The signal lives in the rental
    # block (rental.isFurnished), not sale.isFurnished, plus occasionally the title.
    furn = _bool(df, "is_furnished_rental") | _bool(df, "is_furnished")
    if "title" in df.columns:
        furn = furn | df["title"].astype(str).str.lower().str.contains(
            "furnished|gemeubeld|meublé|meubil", regex=True, na=False)
    out["has_furnished"] = furn.astype(float)

    # Monthly charges/syndicus are a pure rental-market signal: a tenant paying
    # EUR250 of charges is effectively paying more for the unit.
    out["log_monthly_charges"] = np.log1p(_num(df, "monthly_rental_costs", 0.0, 0, 5000))

    out["dist_from_center"] = _num(df, "dist_from_center", 25.0, 0, 300)
    out["n_snapshots_log"] = np.log1p(_num(df, "n_snapshots", 1.0, 0, 200))

    return out.reindex(columns=list(FEATURE_COLS)).fillna(0.0).astype(float)


# ---------------------------------------------------------------------------
# Conformal intervals (heteroscedastic)
# ---------------------------------------------------------------------------

def fit_conformal_ratios(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    level: float = 0.80,
) -> float:
    """Normalised (multiplicative) conformal quantile around a log prediction.

    Using |residual| in log space yields a *proportional* interval, so a €2,500
    villa gets a wider band in euros than a €550 kot — which is what the data
    shows and what a flat ±€X band would get wrong.
    """
    resid = np.abs(np.asarray(y_true_log, float) - np.asarray(y_pred_log, float))
    resid = resid[np.isfinite(resid)]
    if len(resid) == 0:
        return float("nan")
    q = float(np.quantile(resid, level))
    return q


def interval_from_log(
    pred_log: np.ndarray | float, half_width_log: float, level: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pred_log, dtype=float).reshape(-1)
    lo = np.exp(p - half_width_log)
    hi = np.exp(p + half_width_log)
    return lo, hi


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------

class RentModelBundle:
    """LightGBM(Huber) + CatBoost log-space average with conformal intervals."""

    def __init__(
        self,
        lgbm_model: Any = None,
        cat_model: Any = None,
        feature_cols: tuple[str, ...] = FEATURE_COLS,
        conformal_halfwidth_log: float = 0.15,
        interval_level: float = 0.80,
        metrics: dict[str, Any] | None = None,
        weights: tuple[float, float] = (0.5, 0.5),
        log_bias_offset: float = 0.0,
    ) -> None:
        self.lgbm_model = lgbm_model
        self.cat_model = cat_model
        self.feature_cols = tuple(feature_cols)
        self.conformal_halfwidth_log = float(conformal_halfwidth_log)
        self.interval_level = float(interval_level)
        self.metrics = metrics or {}
        self.weights = tuple(weights)
        # Median log-residual correction. The Huber objective under-predicts
        # expensive rentals, so an uncalibrated head ran ~-6.5% biased overall
        # and ~-11% on houses. Applied in log space so it is a multiplicative
        # shift that leaves relative error structure intact.
        self.log_bias_offset = float(log_bias_offset)

    @property
    def is_available(self) -> bool:
        return self.lgbm_model is not None or self.cat_model is not None

    # -- prediction -------------------------------------------------------
    def _raw_log(self, X: pd.DataFrame) -> np.ndarray:
        Xv = X.reindex(columns=list(self.feature_cols)).fillna(0.0).to_numpy(dtype=float)
        parts: list[np.ndarray] = []
        wts: list[float] = []
        if self.lgbm_model is not None:
            parts.append(np.asarray(self.lgbm_model.predict(Xv), dtype=float).reshape(-1))
            wts.append(float(self.weights[0]))
        if self.cat_model is not None:
            parts.append(np.asarray(self.cat_model.predict(Xv), dtype=float).reshape(-1))
            wts.append(float(self.weights[1]))
        if not parts:
            raise RuntimeError("rent bundle has no model")
        wsum = sum(wts) or 1.0
        blended = sum(p * (w / wsum) for p, w in zip(parts, wts))
        return blended + self.log_bias_offset

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        X = build_rent_features(df)
        pred_log = self._raw_log(X)
        rent = np.exp(pred_log)
        lo, hi = interval_from_log(pred_log, self.conformal_halfwidth_log, self.interval_level)
        return pd.DataFrame({
            "estimated_rent_eur": np.round(rent).astype(int),
            "rent_low_eur": np.round(lo).astype(int),
            "rent_high_eur": np.round(hi).astype(int),
            "rent_pred_log": pred_log,
        }, index=df.index)

    def predict_one(self, row: dict[str, Any] | pd.Series) -> dict[str, Any] | None:
        try:
            df = pd.DataFrame([row if isinstance(row, dict) else row.to_dict()])
            out = self.predict_frame(df)
            return {
                "estimated_rent_eur": int(out["estimated_rent_eur"].iloc[0]),
                "rent_low_eur": int(out["rent_low_eur"].iloc[0]),
                "rent_high_eur": int(out["rent_high_eur"].iloc[0]),
                "interval_level": self.interval_level,
            }
        except Exception:
            return None

    # -- persistence ------------------------------------------------------
    def save(self, path: str = DEFAULT_BUNDLE_PATH) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "bundle_version": BUNDLE_VERSION,
            "lgbm_model": self.lgbm_model,
            "cat_model": self.cat_model,
            "feature_cols": tuple(self.feature_cols),
            "conformal_halfwidth_log": self.conformal_halfwidth_log,
            "interval_level": self.interval_level,
            "weights": tuple(self.weights),
            "log_bias_offset": self.log_bias_offset,
            "metrics": self.metrics,
        }
        tmp = path + ".tmp"
        joblib.dump(payload, tmp, compress=3)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str = DEFAULT_BUNDLE_PATH) -> "RentModelBundle":
        obj = joblib.load(path)
        if isinstance(obj, cls):
            return obj
        if not isinstance(obj, dict):
            raise ValueError(f"unrecognised rent bundle payload in {path}")
        if obj.get("bundle_version") != BUNDLE_VERSION:
            raise ValueError(
                f"rent bundle version {obj.get('bundle_version')} != {BUNDLE_VERSION}; "
                "rebuild with src/build_rent_model.py"
            )
        return cls(
            lgbm_model=obj.get("lgbm_model"),
            cat_model=obj.get("cat_model"),
            feature_cols=tuple(obj.get("feature_cols", FEATURE_COLS)),
            conformal_halfwidth_log=obj.get("conformal_halfwidth_log", 0.15),
            interval_level=obj.get("interval_level", 0.80),
            metrics=obj.get("metrics"),
            weights=tuple(obj.get("weights", (0.5, 0.5))),
            log_bias_offset=obj.get("log_bias_offset", 0.0),
        )


def write_metrics(metrics: dict[str, Any], path: str = DEFAULT_METRICS_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)
    return path
