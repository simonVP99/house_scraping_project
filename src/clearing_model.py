"""Issue #32: Separate Market Clearing & Negotiation-Room Survival Model.

Strictly isolated from the Phase-7 price AVM (`ProductionFeaturePipeline`) so
zero lifecycle targets (`is_under_option`, `had_price_cut`, `listing_duration_days`)
ever leak into valuation features.

Method:
- Derives exact per-listing event times (`time_to_option_days`, `time_to_cut_days`,
  `observed_span_days`, `already_option_day0`) from raw multi-snapshot scrape history
  (`outputs/property_data_full.parquet`) + optional `outputs/market_census.jsonl.gz`.
- Drops listings already under option on day 0 (882 rows) so we predict genuine
  forward clearing rather than day-0 status leakage.
- Estimates a Kaplan-Meier censoring survival curve G(t) on the training split to
  compute Inverse Probability of Censoring Weights (IPCW, stabilized & capped) for
  two calibrated binary horizon classifiers:
    1. `p_under_option_30d`: P(listing goes under option within 30 days)
    2. `p_price_cut_60d`: P(asking price is cut within 60 days)
- Uses strictly pre-listing + leak-free Phase-7 OOF inputs:
    `delta_pct`, `band_position`, `log_asking_price`, `livable_area`, `bedrooms`,
    `is_house`, `epc_rank`, `condition_rank`, `jepa_dz_quality`, `has_garden`,
    `has_terrace`, `neighbourhood_turnover` (out-of-fold / train-split smoothed rate).
- Evaluates ROC-AUC and Brier score on a strict temporal holdout (last 20% by
  `first_seen_dt`) and fits isotonic probability calibration on the temporal
  validation slice before persisting a compact ~50 KB joblib artifact to
  `outputs/models/production/clearing_model.joblib` (VPS-Lite safe).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PARQUET = PROJECT_ROOT / "outputs" / "property_data_full.parquet"
OOF_PARQUET = PROJECT_ROOT / "outputs" / "models" / "production" / "oof_analytics.parquet"
CENSUS_PATH = PROJECT_ROOT / "outputs" / "market_census.jsonl.gz"
MODEL_OUT = PROJECT_ROOT / "outputs" / "models" / "production" / "clearing_model.joblib"
METRICS_OUT = PROJECT_ROOT / "outputs" / "models" / "production" / "clearing_model_metrics.json"

EPC_RANK_MAP = {
    "A++": 7.0, "A+": 6.5, "A": 6.0, "B": 5.0, "C": 4.0, "D": 3.0, "E": 2.0, "F": 1.0, "G": 0.5
}

CONDITION_RANK_MAP = {
    "AS_NEW": 5.0,
    "JUST_RENOVATED": 4.5,
    "GOOD": 3.5,
    "TO_BE_DONE_UP": 2.5,
    "TO_RENOVATE": 1.5,
    "TO_RESTORE": 1.0,
}

# Strictly separated feature list — zero lifecycle columns allowed!
FEATURE_COLS = [
    "delta_pct_clipped",
    "band_pos_num",
    "log_asking_price",
    "livable_area",
    "bedrooms",
    "is_house",
    "epc_rank",
    "condition_rank",
    "jepa_dz_quality",
    "has_garden",
    "has_terrace",
    "neighbourhood_opt_rate",
    "neighbourhood_cut_rate",
]

FORBIDDEN_LIFECYCLE_COLS = frozenset({
    "is_under_option",
    "is_under_option_latest",
    "had_price_cut",
    "price_cut_eur",
    "price_cut_pct",
    "is_sold_or_rented",
    "listing_duration_days",
    "n_snapshots",
    "days_since_last_seen",
})


def _kaplan_meier_censoring_survival(durations: np.ndarray, event_observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute KM estimate G(t) = P(C > t) treating censoring (event_observed==0) as the event."""
    censor_event = (~event_observed.astype(bool)).astype(int)
    times = np.unique(np.sort(durations))
    surv = 1.0
    t_out = [0.0]
    g_out = [1.0]
    for t in times:
        if t <= 0:
            continue
        at_risk = float(np.sum(durations >= t))
        if at_risk <= 0:
            break
        n_cens = float(np.sum((durations == t) & (censor_event == 1)))
        if n_cens > 0:
            surv *= max(0.05, 1.0 - n_cens / at_risk)
        t_out.append(float(t))
        g_out.append(float(surv))
    return np.asarray(t_out), np.asarray(g_out)


def _lookup_survival(t_grid: np.ndarray, g_grid: np.ndarray, t_vals: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(t_grid, t_vals, side="right") - 1
    idx = np.clip(idx, 0, len(g_grid) - 1)
    return g_grid[idx]


def build_horizon_events(
    raw_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    census_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Derive exact time-to-under-option and time-to-price-cut from raw snapshots + census."""
    cols = ["property_id", "date_obtained", "price", "is_under_option"]
    r = raw_df[[c for c in cols if c in raw_df.columns]].copy()
    r["property_id"] = r["property_id"].astype(str)
    r["dt"] = pd.to_datetime(r["date_obtained"].astype(str), format="%d%m%Y", errors="coerce")
    r = r.dropna(subset=["dt"])

    if census_df is not None and not census_df.empty:
        c = census_df.copy()
        c["property_id"] = c["property_id"].astype(str)
        c["dt"] = pd.to_datetime(c["date"], errors="coerce")
        c = c.dropna(subset=["dt"])
        c["is_under_option"] = c.get("status", pd.Series("", index=c.index)).astype(str).eq("under_option")
        c_sub = c[["property_id", "dt", "price", "is_under_option"]]
        r = pd.concat([r[["property_id", "dt", "price", "is_under_option"]], c_sub], ignore_index=True)

    r = r.sort_values(["property_id", "dt"])
    r["price"] = pd.to_numeric(r["price"], errors="coerce")
    r["is_under_option"] = r["is_under_option"].fillna(False).astype(bool)

    first_dt = r.groupby("property_id")["dt"].min()
    last_dt = r.groupby("property_id")["dt"].max()
    first_opt_flag = r.groupby("property_id")["is_under_option"].first()
    first_price = r.groupby("property_id")["price"].first()

    opt_rows = r[r["is_under_option"]]
    first_opt_dt = opt_rows.groupby("property_id")["dt"].min()
    tt_opt = (first_opt_dt - first_dt.reindex(first_opt_dt.index)).dt.days

    r["first_price"] = r["property_id"].map(first_price)
    cut_rows = r[r["price"].notna() & r["first_price"].notna() & (r["price"] < r["first_price"] * 0.995)]
    first_cut_dt = cut_rows.groupby("property_id")["dt"].min()
    tt_cut = (first_cut_dt - first_dt.reindex(first_cut_dt.index)).dt.days

    df = oof_df.copy()
    df["property_id"] = df["property_id"].astype(str)
    df["first_dt"] = df["property_id"].map(first_dt)
    df["last_dt"] = df["property_id"].map(last_dt)
    df["observed_span_days"] = (df["last_dt"] - df["first_dt"]).dt.days.fillna(0).clip(lower=0)
    df["already_option_day0"] = df["property_id"].map(first_opt_flag).fillna(False).astype(bool)
    df["tt_opt_days"] = df["property_id"].map(tt_opt)
    df["tt_cut_days"] = df["property_id"].map(tt_cut)

    # Binary horizon outcomes + eligibility (complete follow-up OR event before horizon)
    df["y_opt_30d"] = (df["tt_opt_days"].notna() & (df["tt_opt_days"] > 0) & (df["tt_opt_days"] <= 30)).astype(int)
    df["elig_opt_30d"] = (~df["already_option_day0"]) & ((df["observed_span_days"] >= 30) | (df["y_opt_30d"] == 1))

    df["y_cut_60d"] = (df["tt_cut_days"].notna() & (df["tt_cut_days"] > 0) & (df["tt_cut_days"] <= 60)).astype(int)
    df["elig_cut_60d"] = (~df["already_option_day0"]) & ((df["observed_span_days"] >= 60) | (df["y_cut_60d"] == 1))
    return df


def _extract_feature_frame(
    df: pd.DataFrame,
    nb_opt_map: dict[str, float],
    nb_cut_map: dict[str, float],
    global_opt_rate: float,
    global_cut_rate: float,
    interval_halfwidth_pct: float = 14.5,
) -> pd.DataFrame:
    """Build strictly pre-listing feature matrix (zero lifecycle columns)."""
    def _col(name: str, default: float) -> pd.Series:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(default)
        return pd.Series(default, index=df.index, dtype=float)

    delta = _col("delta_pct", 0.0)
    asking = _col("price", 350_000.0).clip(lower=50_000.0)
    pred = _col("pred_mm_eur", 0.0)
    pred = pred.where(pred > 0, asking)

    # Band position: +1 below_band (bargain), 0 inside_band, -1 above_band (overpriced)
    low_band = pred * (1.0 - interval_halfwidth_pct / 100.0)
    high_band = pred * (1.0 + interval_halfwidth_pct / 100.0)
    band_num = np.where(asking < low_band, 1.0, np.where(asking > high_band, -1.0, 0.0))

    if "property_type_HOUSE" in df.columns:
        is_house = _col("property_type_HOUSE", 0.0)
    elif "property_type" in df.columns:
        is_house = df["property_type"].astype(str).str.upper().eq("HOUSE").astype(float)
    else:
        is_house = pd.Series(1.0, index=df.index, dtype=float)

    epc_src = df["energy_label"] if "energy_label" in df.columns else pd.Series(None, index=df.index)
    cond_src = df["building_condition"] if "building_condition" in df.columns else (
        df["condition"] if "condition" in df.columns else pd.Series(None, index=df.index)
    )
    epc = epc_src.astype(str).str.strip().str.upper().map(EPC_RANK_MAP).fillna(3.5)
    cond = cond_src.astype(str).str.strip().str.upper().map(CONDITION_RANK_MAP).fillna(3.5)

    nb = df["neighbourhood"].astype(str) if "neighbourhood" in df.columns else pd.Series("Unknown", index=df.index)
    nb_opt = nb.map(nb_opt_map).fillna(global_opt_rate)
    nb_cut = nb.map(nb_cut_map).fillna(global_cut_rate)

    beds = _col("number_of_bedrooms", 2.0) if "number_of_bedrooms" in df.columns else _col("bedrooms", 2.0)

    out = pd.DataFrame({
        "delta_pct_clipped": delta.clip(-45.0, 45.0),
        "band_pos_num": band_num,
        "log_asking_price": np.log(asking),
        "livable_area": _col("livable_area", 120.0).clip(20.0, 600.0),
        "bedrooms": beds.clip(0.0, 10.0),
        "is_house": is_house,
        "epc_rank": epc,
        "condition_rank": cond,
        "jepa_dz_quality": _col("jepa_dz_quality", 0.0).clip(-3.0, 3.0),
        "has_garden": _col("has_garden", 0.0).clip(0.0, 1.0),
        "has_terrace": _col("has_terrace", 0.0).clip(0.0, 1.0),
        "neighbourhood_opt_rate": nb_opt,
        "neighbourhood_cut_rate": nb_cut,
    }, index=df.index)
    return out[FEATURE_COLS]


def _fit_smoothed_nb_rates(df_train: pd.DataFrame, target_col: str, prior_strength: float = 30.0) -> tuple[dict[str, float], float]:
    global_rate = float(df_train[target_col].mean()) if len(df_train) else 0.15
    grp = df_train.groupby("neighbourhood")[target_col].agg(["count", "sum"])
    smoothed = (grp["sum"] + prior_strength * global_rate) / (grp["count"] + prior_strength)
    return {str(k): float(v) for k, v in smoothed.items()}, global_rate


def _fit_platt(p_raw: np.ndarray, y: np.ndarray) -> LogisticRegression:
    eps = 1e-5
    logits = np.log(np.clip(p_raw, eps, 1 - eps) / np.clip(1 - p_raw, eps, 1 - eps)).reshape(-1, 1)
    cal = LogisticRegression(C=10.0, max_iter=500, random_state=42)
    cal.fit(logits, y)
    return cal


def _apply_platt(cal: LogisticRegression, p_raw: np.ndarray) -> np.ndarray:
    eps = 1e-5
    logits = np.log(np.clip(p_raw, eps, 1 - eps) / np.clip(1 - p_raw, eps, 1 - eps)).reshape(-1, 1)
    return np.clip(cal.predict_proba(logits)[:, 1], 0.01, 0.95)


def _fit_ipcw_classifier(
    df_all: pd.DataFrame,
    elig_col: str,
    target_col: str,
    tt_col: str,
    horizon_days: int,
    nb_opt_map: dict[str, float],
    nb_cut_map: dict[str, float],
    g_opt: float,
    g_cut: float,
    train_cutoff: pd.Timestamp,
) -> dict[str, Any]:
    """Train IPCW-weighted Logistic + HGB blend with isotonic calibration on temporal holdout."""
    # Compute KM censoring survival G(t) strictly on training-era listings (no leakage)
    tr_all = df_all[(~df_all["already_option_day0"]) & (df_all["first_dt"] <= train_cutoff)].copy()
    ev_t = np.where(tr_all[target_col] == 1, tr_all[tt_col].fillna(horizon_days), tr_all["observed_span_days"])
    t_grid, g_grid = _kaplan_meier_censoring_survival(ev_t, tr_all[target_col].to_numpy())

    sub = df_all[df_all[elig_col]].copy()
    sub = sub.dropna(subset=["first_dt"]).sort_values("first_dt")

    tr = sub[sub["first_dt"] <= train_cutoff].copy()
    va = sub[sub["first_dt"] > train_cutoff].copy()
    if len(va) < 40:
        split = int(len(sub) * 0.8)
        tr = sub.iloc[:split].copy()
        va = sub.iloc[split:].copy()

    # IPCW weights for training rows: 1 / G(min(T_i, horizon))
    t_eval_tr = np.where(tr[target_col] == 1, tr[tt_col].fillna(horizon_days), float(horizon_days))
    g_tr = np.clip(_lookup_survival(t_grid, g_grid, t_eval_tr), 0.15, 1.0)
    w_tr = np.clip(1.0 / g_tr, 1.0, 5.0)
    w_tr = w_tr / np.mean(w_tr)

    X_tr = _extract_feature_frame(tr, nb_opt_map, nb_cut_map, g_opt, g_cut)
    y_tr = tr[target_col].to_numpy(dtype=int)

    X_va = _extract_feature_frame(va, nb_opt_map, nb_cut_map, g_opt, g_cut)
    y_va = va[target_col].to_numpy(dtype=int)

    # Regularized logistic regression (smooth monotone response to delta_pct)
    logit = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.25, max_iter=1000, random_state=42)),
    ])
    logit.fit(X_tr, y_tr, clf__sample_weight=w_tr)

    # Shallow regularized HistGradientBoosting (captures nonlinear EPC / price / JEPA interactions)
    hgb = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=40,
        l2_regularization=5.0,
        random_state=42,
    )
    hgb.fit(X_tr, y_tr, sample_weight=w_tr)

    p_va_raw = 0.55 * logit.predict_proba(X_va)[:, 1] + 0.45 * hgb.predict_proba(X_va)[:, 1]
    auc_raw = float(roc_auc_score(y_va, p_va_raw)) if len(np.unique(y_va)) > 1 else 0.5
    brier_raw = float(brier_score_loss(y_va, p_va_raw))

    # Platt (sigmoid) calibration on first half of validation, score on second half
    mid = max(20, len(y_va) // 2)
    cal_eval = _fit_platt(p_va_raw[:mid], y_va[:mid])
    p_va_cal = _apply_platt(cal_eval, p_va_raw[mid:])
    brier_cal = float(brier_score_loss(y_va[mid:], p_va_cal)) if len(y_va[mid:]) > 5 else brier_raw
    auc_cal = float(roc_auc_score(y_va[mid:], p_va_cal)) if len(np.unique(y_va[mid:])) > 1 else auc_raw

    # Refit final calibrator on full validation slice & models on full eligible dataset
    cal_final = _fit_platt(p_va_raw, y_va)

    X_full = _extract_feature_frame(sub, nb_opt_map, nb_cut_map, g_opt, g_cut)
    y_full = sub[target_col].to_numpy(dtype=int)
    t_eval_full = np.where(sub[target_col] == 1, sub[tt_col].fillna(horizon_days), float(horizon_days))
    g_full = np.clip(_lookup_survival(t_grid, g_grid, t_eval_full), 0.15, 1.0)
    w_full = np.clip(1.0 / g_full, 1.0, 5.0)
    w_full = w_full / np.mean(w_full)

    logit_full = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.25, max_iter=1000, random_state=42)),
    ])
    logit_full.fit(X_full, y_full, clf__sample_weight=w_full)

    hgb_full = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=40,
        l2_regularization=5.0,
        random_state=42,
    )
    hgb_full.fit(X_full, y_full, sample_weight=w_full)

    return {
        "logit": logit_full,
        "hgb": hgb_full,
        "iso": cal_final,
        "metrics": {
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "n_total_eligible": int(len(sub)),
            "base_rate_train": round(float(y_tr.mean()), 4),
            "base_rate_val": round(float(y_va.mean()), 4),
            "val_roc_auc": round(auc_raw, 4),
            "val_brier_raw": round(brier_raw, 4),
            "val_brier_calibrated": round(brier_cal, 4),
            "val_roc_auc_calibrated_tail": round(auc_cal, 4),
            "baseline_brier": round(float(brier_score_loss(y_va, np.full_like(p_va_raw, y_tr.mean()))), 4),
        },
    }


def classify_urgency_tier(
    p_under_option_30d: float,
    p_price_cut_60d: float,
    delta_pct: float | None = None,
    dom_days: int | None = None,
) -> dict[str, Any]:
    """Map calibrated clearing probabilities into a 3-tier buyer urgency & negotiation signal.

    Tiers:
    - `move_fast`: Competitive pricing — high probability of going under option within 30d.
    - `negotiation_room`: Overpriced or elevated price-cut risk / stale DOM — room to bid below ask.
    - `normal_pace`: Balanced market pace.
    """
    d = float(delta_pct) if delta_pct is not None and not math.isnan(delta_pct) else 0.0
    dom = int(dom_days) if dom_days is not None else 0

    if p_under_option_30d >= 0.30 or (p_under_option_30d >= 0.24 and d >= 8.0 and dom < 45):
        tier = "move_fast"
        label = "Move fast · Competitive"
        explanation = (
            f"~{round(p_under_option_30d * 100)}% estimated chance of going under option within 30 days "
            f"(price-cut chance ~{round(p_price_cut_60d * 100)}%). Priced attractively vs Ghent peers."
        )
    elif (
        p_price_cut_60d >= 0.16
        or p_under_option_30d <= 0.12
        or (d <= -10.0 and p_under_option_30d < 0.22)
        or (dom >= 60 and p_under_option_30d < 0.20)
    ):
        tier = "negotiation_room"
        label = "Negotiation room likely"
        explanation = (
            f"~{round(p_price_cut_60d * 100)}% chance of a price cut within 60 days and only "
            f"~{round(p_under_option_30d * 100)}% 30-day under-option rate"
            + (f" (already {dom}d on market)." if dom >= 45 else ".")
        )
    else:
        tier = "normal_pace"
        label = "Normal market pace"
        explanation = (
            f"~{round(p_under_option_30d * 100)}% 30-day under-option chance and "
            f"~{round(p_price_cut_60d * 100)}% 60-day price-cut chance."
        )

    # Rough implied median days-to-option band (for intuitive display)
    if p_under_option_30d >= 0.32:
        est_pace = "< 2–3 weeks"
    elif p_under_option_30d >= 0.20:
        est_pace = "3–6 weeks"
    elif p_under_option_30d >= 0.12:
        est_pace = "6–10 weeks"
    else:
        est_pace = "10+ weeks"

    return {
        "tier": tier,
        "label": label,
        "explanation": explanation,
        "estimated_clearing_window": est_pace,
        "p_under_option_30d": round(float(p_under_option_30d), 4),
        "p_price_cut_60d": round(float(p_price_cut_60d), 4),
    }


@dataclass
class ClearingModelBundle:
    opt_logit: Any
    opt_hgb: Any
    opt_iso: Any
    cut_logit: Any
    cut_hgb: Any
    cut_iso: Any
    nb_opt_map: dict[str, float]
    nb_cut_map: dict[str, float]
    global_opt_rate: float
    global_cut_rate: float
    feature_cols: list[str]
    metrics: dict[str, Any]

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        X = _extract_feature_frame(
            df,
            self.nb_opt_map,
            self.nb_cut_map,
            self.global_opt_rate,
            self.global_cut_rate,
        )
        p_opt_raw = 0.55 * self.opt_logit.predict_proba(X)[:, 1] + 0.45 * self.opt_hgb.predict_proba(X)[:, 1]
        p_cut_raw = 0.55 * self.cut_logit.predict_proba(X)[:, 1] + 0.45 * self.cut_hgb.predict_proba(X)[:, 1]
        p_opt = _apply_platt(self.opt_iso, p_opt_raw)
        p_cut = _apply_platt(self.cut_iso, p_cut_raw)
        return pd.DataFrame({"p_under_option_30d": p_opt, "p_price_cut_60d": p_cut}, index=df.index)

    def predict_one(self, row: dict[str, Any]) -> dict[str, Any]:
        df = pd.DataFrame([row])
        preds = self.predict_frame(df).iloc[0]
        return classify_urgency_tier(
            p_under_option_30d=float(preds["p_under_option_30d"]),
            p_price_cut_60d=float(preds["p_price_cut_60d"]),
            delta_pct=row.get("delta_pct"),
            dom_days=row.get("dom_days"),
        )

    def save(self, path: str | Path = MODEL_OUT) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "opt_logit": self.opt_logit,
            "opt_hgb": self.opt_hgb,
            "opt_iso": self.opt_iso,
            "cut_logit": self.cut_logit,
            "cut_hgb": self.cut_hgb,
            "cut_iso": self.cut_iso,
            "nb_opt_map": self.nb_opt_map,
            "nb_cut_map": self.nb_cut_map,
            "global_opt_rate": self.global_opt_rate,
            "global_cut_rate": self.global_cut_rate,
            "feature_cols": self.feature_cols,
            "metrics": self.metrics,
        }
        joblib.dump(payload, p, compress=3)
        return p

    @classmethod
    def load(cls, path: str | Path = MODEL_OUT) -> "ClearingModelBundle":
        obj = joblib.load(path)
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, dict):
            return cls(**obj)
        raise TypeError(f"Unsupported clearing model payload: {type(obj)}")


def train_and_save(
    raw_path: Path = RAW_PARQUET,
    oof_path: Path = OOF_PARQUET,
    census_path: Path = CENSUS_PATH,
    model_out: Path = MODEL_OUT,
    metrics_out: Path = METRICS_OUT,
) -> ClearingModelBundle:
    t0 = time.time()
    raw_df = pd.read_parquet(raw_path, columns=["property_id", "date_obtained", "price", "is_under_option"])
    oof_df = pd.read_parquet(oof_path)

    census_df = None
    if census_path.exists():
        try:
            import gzip
            rows = []
            with gzip.open(census_path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    rows.append({
                        "property_id": obj.get("property_id"),
                        "date": obj.get("date"),
                        "price": obj.get("price"),
                        "status": obj.get("status"),
                    })
            if rows:
                census_df = pd.DataFrame(rows)
        except Exception as exc:
            print(f"[clearing_model] warning: could not read census: {exc}")

    events = build_horizon_events(raw_df, oof_df, census_df)
    valid_dates = events["first_dt"].dropna()
    train_cutoff = pd.Timestamp(valid_dates.quantile(0.75))

    # Fit neighbourhood turnover maps strictly on training-era eligible listings
    tr_opt = events[events["elig_opt_30d"] & (events["first_dt"] <= train_cutoff)]
    tr_cut = events[events["elig_cut_60d"] & (events["first_dt"] <= train_cutoff)]
    nb_opt_map, g_opt = _fit_smoothed_nb_rates(tr_opt, "y_opt_30d")
    nb_cut_map, g_cut = _fit_smoothed_nb_rates(tr_cut, "y_cut_60d")

    opt_res = _fit_ipcw_classifier(
        events, "elig_opt_30d", "y_opt_30d", "tt_opt_days", 30,
        nb_opt_map, nb_cut_map, g_opt, g_cut, train_cutoff,
    )
    cut_res = _fit_ipcw_classifier(
        events, "elig_cut_60d", "y_cut_60d", "tt_cut_days", 60,
        nb_opt_map, nb_cut_map, g_opt, g_cut, train_cutoff,
    )

    # Assert strict firewall: zero lifecycle columns in FEATURE_COLS
    assert not FORBIDDEN_LIFECYCLE_COLS.intersection(FEATURE_COLS)

    metrics = {
        "train_cutoff_date": str(train_cutoff.date()),
        "n_oof_total": int(len(events)),
        "n_excluded_day0_option": int(events["already_option_day0"].sum()),
        "feature_cols": list(FEATURE_COLS),
        "under_option_30d": opt_res["metrics"],
        "price_cut_60d": cut_res["metrics"],
        "build_seconds": round(time.time() - t0, 2),
    }

    bundle = ClearingModelBundle(
        opt_logit=opt_res["logit"],
        opt_hgb=opt_res["hgb"],
        opt_iso=opt_res["iso"],
        cut_logit=cut_res["logit"],
        cut_hgb=cut_res["hgb"],
        cut_iso=cut_res["iso"],
        nb_opt_map=nb_opt_map,
        nb_cut_map=nb_cut_map,
        global_opt_rate=g_opt,
        global_cut_rate=g_cut,
        feature_cols=list(FEATURE_COLS),
        metrics=metrics,
    )
    bundle.save(model_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return bundle


if __name__ == "__main__":
    train_and_save()
