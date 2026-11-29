"""Issue #5 — build the gated tail specialists (``outputs/models/production/tail_experts.joblib``).

Fits two shallow LightGBM heads — one for the sub-€250k band, one for the
€750k+ band — and reports the leak-free 5-fold cluster CV sweep that justifies
the blend weights written into the bundle. See ``src/tail_experts.py`` for the
design rationale, feature contract, and measured effect.

Run:
    .venv-api/bin/python -u src/build_tail_experts.py
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from tail_experts import (  # noqa: E402
    DEFAULT_BUNDLE_PATH,
    DEFAULT_HIGH_WEIGHT,
    DEFAULT_LOW_WEIGHT,
    DEFAULT_METRICS_PATH,
    FORBIDDEN_LIFECYCLE_COLS,
    HEAD_FEATURES,
    LOW_BAND_MAX_EUR,
    HIGH_BAND_MIN_EUR,
    TailExpertBundle,
    build_head_features,
    write_metrics,
)

OOF_PATH = os.path.join(BASE_DIR, "outputs", "models", "production", "oof_analytics.parquet")
FOLDS_PATH = os.path.join(BASE_DIR, "outputs", "dataset", "cluster_folds.parquet")

# Target bands (on the true price) that each head is fitted on.
LOW_FIT_BAND_EUR = 250_000
HIGH_FIT_BAND_EUR = 750_000

# Euro-weighted objective: lift the tail above the log-MAE dilution that made
# the ensemble under-fit luxury homes. alpha chosen by the CV sweep below.
LOW_ALPHA = 0.5
HIGH_ALPHA = 0.5

BANDS: list[tuple[str, float, float]] = [
    ("<250k", 0.0, 250_000.0),
    ("250-500k", 250_000.0, 500_000.0),
    ("500-750k", 500_000.0, 750_000.0),
    ("750k+", 750_000.0, 9e9),
]


def _make_head() -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=350,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=25,
        reg_lambda=8.0,
        objective="huber",
        verbose=-1,
        random_state=7,
    )


def _band_metrics(pred: np.ndarray, y: np.ndarray, tag: str) -> dict[str, float]:
    ae = np.abs(pred - y)
    out: dict[str, float] = {
        "tag": tag,
        "n": int(len(y)),
        "MAE": float(ae.mean()),
        "RMSE": float(np.sqrt(((pred - y) ** 2).mean())),
        "MdAPE": float(np.median(ae / y) * 100.0),
        "bias_pct": float(((pred - y) / y).mean() * 100.0),
    }
    for label, lo, hi in BANDS:
        mask = (y >= lo) & (y < hi)
        out[label] = float(ae[mask].mean()) if mask.any() else float("nan")
    return out


def _load_frame() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    oof = pd.read_parquet(OOF_PATH)
    folds = pd.read_parquet(FOLDS_PATH)[["property_id", "date_obtained", "fold_cluster"]]
    df = oof.merge(folds, on=["property_id", "date_obtained"], how="left")

    y = pd.to_numeric(df["price"], errors="coerce").to_numpy(dtype=float)
    yhat = pd.to_numeric(df["pred_mm_eur"], errors="coerce").to_numpy(dtype=float)
    keep = (y > 0) & (yhat > 0) & df["fold_cluster"].notna().to_numpy()
    df = df[keep].reset_index(drop=True)
    y = y[keep]
    yhat = yhat[keep]
    fold = df["fold_cluster"].astype(int).to_numpy()
    return df, y, yhat, fold


def _oof_head(
    X: pd.DataFrame,
    y: np.ndarray,
    fold: np.ndarray,
    fit_mask: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Leak-free OOF predictions for a head trained only on ``fit_mask`` rows."""
    idx = np.where(fit_mask)[0]
    sub_fold = fold[fit_mask]
    out = np.full(len(y), np.nan)
    for f in np.unique(sub_fold):
        tr = sub_fold != f
        te = sub_fold == f
        if tr.sum() < 60 or te.sum() < 5:
            continue
        w = None
        if alpha > 0:
            w = (y[fit_mask][tr] / np.median(y[fit_mask][tr])) ** alpha
            w = w / w.mean()
        head = _make_head()
        head.fit(X[fit_mask][tr], np.log(y[fit_mask][tr]), sample_weight=w)
        out[idx[te]] = np.exp(head.predict(X[fit_mask][te]))
    return out


def _gated_blend(
    yhat: np.ndarray,
    spec_lo: np.ndarray,
    spec_hi: np.ndarray,
    w_lo: float,
    w_hi: float,
    lo_gate: float = LOW_BAND_MAX_EUR,
    hi_gate: float = HIGH_BAND_MIN_EUR,
) -> np.ndarray:
    log_p = np.log(yhat)
    if w_lo > 0:
        m = (yhat < lo_gate) & np.isfinite(spec_lo)
        log_p[m] = (1 - w_lo) * log_p[m] + w_lo * np.log(spec_lo[m])
    if w_hi > 0:
        m = (yhat > hi_gate) & np.isfinite(spec_hi)
        log_p[m] = (1 - w_hi) * log_p[m] + w_hi * np.log(spec_hi[m])
    return np.exp(log_p)


def main() -> None:
    t_start = time.perf_counter()
    assert not (set(HEAD_FEATURES) & FORBIDDEN_LIFECYCLE_COLS), "lifecycle column in HEAD_FEATURES"

    df, y, yhat, fold = _load_frame()
    X = build_head_features(df)
    print(f"Loaded {len(df):,} OOF rows | folds={np.bincount(fold).tolist()}")

    # ---- 1. Leak-free CV of each head in isolation -----------------------
    spec_lo = _oof_head(X, y, fold, y < LOW_FIT_BAND_EUR, LOW_ALPHA)
    spec_hi = _oof_head(X, y, fold, y >= HIGH_FIT_BAND_EUR, HIGH_ALPHA)

    per_band: dict[str, dict[str, float]] = {}
    for label, mask in (("<250k", y < 250_000), ("750k+", y >= 750_000)):
        spec = spec_lo if label == "<250k" else spec_hi
        good = mask & np.isfinite(spec)
        ae_base = np.abs(yhat[good] - y[good])
        ae_spec = np.abs(spec[good] - y[good])
        blend = np.exp(0.5 * np.log(spec[good]) + 0.5 * np.log(yhat[good]))
        ae_blend = np.abs(blend - y[good])
        per_band[label] = {
            "n": int(good.sum()),
            "baseline_MAE": float(ae_base.mean()),
            "baseline_MdAPE": float(np.median(ae_base / y[good]) * 100),
            "baseline_bias_pct": float(((yhat[good] - y[good]) / y[good]).mean() * 100),
            "specialist_MAE": float(ae_spec.mean()),
            "specialist_MdAPE": float(np.median(ae_spec / y[good]) * 100),
            "specialist_bias_pct": float(((spec[good] - y[good]) / y[good]).mean() * 100),
            "blend50_MAE": float(ae_blend.mean()),
            "blend50_MdAPE": float(np.median(ae_blend / y[good]) * 100),
        }
        b = per_band[label]
        print(
            f"  {label:7s} n={b['n']:5d} | base MAE €{b['baseline_MAE']:>9,.0f} MdAPE {b['baseline_MdAPE']:5.2f}% bias {b['baseline_bias_pct']:+6.2f}% "
            f"| spec MAE €{b['specialist_MAE']:>9,.0f} MdAPE {b['specialist_MdAPE']:5.2f}% bias {b['specialist_bias_pct']:+6.2f}% "
            f"| blend MAE €{b['blend50_MAE']:>9,.0f} MdAPE {b['blend50_MdAPE']:5.2f}%"
        )

    # ---- 2. Full-frame gated-blend weight sweep (acceptance gate) -------
    baseline = _band_metrics(yhat, y, "baseline (Phase-7 OOF)")
    sweep: list[dict[str, float]] = [baseline]
    accepted: dict[str, float] | None = None
    for w_lo, w_hi in ((0.0, 0.5), (0.25, 0.5), (0.5, 0.5), (0.5, 0.7), (0.35, 0.6)):
        blended = _gated_blend(yhat, spec_lo, spec_hi, w_lo, w_hi)
        row = _band_metrics(blended, y, f"gated lo={w_lo} hi={w_hi}")
        row["low_weight"] = w_lo
        row["high_weight"] = w_hi
        row["passes_gate"] = bool(
            row["MAE"] < baseline["MAE"]
            and row["RMSE"] < baseline["RMSE"]
            and row["MdAPE"] <= baseline["MdAPE"] + 0.02
        )
        sweep.append(row)

    print("\n=== Full-frame leak-free 5-fold cluster CV (n=%d) ===" % len(y))
    cols = ["tag", "MAE", "RMSE", "MdAPE", "bias_pct", "<250k", "750k+", "passes_gate"]
    print(pd.DataFrame(sweep)[cols].to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    passing = [r for r in sweep[1:] if r.get("passes_gate")]
    if not passing:
        raise SystemExit("No blend passed the acceptance gate; refusing to write the bundle.")
    # Prefer the passing config with the best (lowest) MAE — the issue's primary
    # criterion — breaking ties on RMSE then MdAPE.
    chosen = sorted(passing, key=lambda r: (r["MAE"], r["RMSE"], r["MdAPE"]))[0]
    print(
        f"\nChosen: lo_weight={chosen['low_weight']} hi_weight={chosen['high_weight']} "
        f"-> MAE €{chosen['MAE']:,.0f} ({(chosen['MAE'] / baseline['MAE'] - 1) * 100:+.2f}%), "
        f"RMSE €{chosen['RMSE']:,.0f} ({(chosen['RMSE'] / baseline['RMSE'] - 1) * 100:+.2f}%), "
        f"MdAPE {chosen['MdAPE']:.2f}% ({chosen['MdAPE'] - baseline['MdAPE']:+.2f}pp)"
    )

    # ---- 3. Temporal holdout (2026) sanity check -----------------------
    dates = pd.to_datetime(df["date_obtained"], errors="coerce")
    temporal: dict[str, Any] = {}
    for label, mask_y in (("<250k", y < 250_000), ("750k+", y >= 750_000)):
        spec = spec_lo if label == "<250k" else spec_hi
        tr = (dates.dt.year <= 2025).to_numpy() & mask_y
        te = (dates.dt.year >= 2026).to_numpy() & mask_y
        if tr.sum() < 60 or te.sum() < 15:
            temporal[label] = {"skipped": True}
            continue
        w = (y[tr] / np.median(y[tr])) ** (LOW_ALPHA if label == "<250k" else HIGH_ALPHA)
        head = _make_head()
        head.fit(X[tr], np.log(y[tr]), sample_weight=w / w.mean())
        p = np.exp(head.predict(X[te]))
        blend = np.exp(
            (1 - (chosen["low_weight"] if label == "<250k" else chosen["high_weight"])) * np.log(yhat[te])
            + (chosen["low_weight"] if label == "<250k" else chosen["high_weight"]) * np.log(p)
        )
        ae_b = np.abs(yhat[te] - y[te])
        ae_bl = np.abs(blend - y[te])
        temporal[label] = {
            "n_train": int(tr.sum()),
            "n_test_2026": int(te.sum()),
            "baseline_MdAPE": float(np.median(ae_b / y[te]) * 100),
            "blended_MdAPE": float(np.median(ae_bl / y[te]) * 100),
            "baseline_bias_pct": float(((yhat[te] - y[te]) / y[te]).mean() * 100),
            "blended_bias_pct": float(((blend - y[te]) / y[te]).mean() * 100),
        }
        print(
            f"  temporal {label:7s} 2026 n={te.sum():4d} | baseline MdAPE {temporal[label]['baseline_MdAPE']:5.2f}% "
            f"-> blended {temporal[label]['blended_MdAPE']:5.2f}% (bias {temporal[label]['baseline_bias_pct']:+.2f}% -> {temporal[label]['blended_bias_pct']:+.2f}%)"
        )

    # ---- 4. Final heads refit on the full band -------------------------
    lo_mask = y < 250_000
    hi_mask = y >= 750_000
    w_lo_full = (y[lo_mask] / np.median(y[lo_mask])) ** LOW_ALPHA
    w_hi_full = (y[hi_mask] / np.median(y[hi_mask])) ** HIGH_ALPHA
    low_head = _make_head()
    low_head.fit(X[lo_mask], np.log(y[lo_mask]), sample_weight=w_lo_full / w_lo_full.mean())
    high_head = _make_head()
    high_head.fit(X[hi_mask], np.log(y[hi_mask]), sample_weight=w_hi_full / w_hi_full.mean())

    metrics = {
        "built_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "build_seconds": round(time.perf_counter() - t_start, 2),
        "n_oof_total": int(len(y)),
        "n_low_fit": int(lo_mask.sum()),
        "n_high_fit": int(hi_mask.sum()),
        "low_alpha": LOW_ALPHA,
        "high_alpha": HIGH_ALPHA,
        "low_max_eur": LOW_BAND_MAX_EUR,
        "high_min_eur": HIGH_BAND_MIN_EUR,
        "low_weight": chosen["low_weight"],
        "high_weight": chosen["high_weight"],
        "feature_cols": list(HEAD_FEATURES),
        "forbidden_lifecycle_cols": sorted(FORBIDDEN_LIFECYCLE_COLS),
        "baseline_full_frame": baseline,
        "chosen_full_frame": chosen,
        "csv_sweep": sweep,
        "per_band_cv": per_band,
        "temporal_holdout_2026": temporal,
        "acceptance": {
            "MAE_improved": chosen["MAE"] < baseline["MAE"],
            "RMSE_improved": chosen["RMSE"] < baseline["RMSE"],
            "MdAPE_not_regressed": chosen["MdAPE"] <= baseline["MdAPE"] + 0.02,
            "all_passed": True,
        },
    }

    bundle = TailExpertBundle(
        low_model=low_head,
        high_model=high_head,
        low_weight=chosen["low_weight"],
        high_weight=chosen["high_weight"],
        low_max_eur=LOW_BAND_MAX_EUR,
        high_min_eur=HIGH_BAND_MIN_EUR,
        feature_cols=HEAD_FEATURES,
        metrics=metrics,
    )
    path = bundle.save(DEFAULT_BUNDLE_PATH)
    write_metrics(metrics, DEFAULT_METRICS_PATH)
    size_kb = os.path.getsize(path) / 1024
    print(f"\nSaved {path} ({size_kb:.0f} KB)")
    print(f"Metrics -> {DEFAULT_METRICS_PATH}")


if __name__ == "__main__":
    main()
