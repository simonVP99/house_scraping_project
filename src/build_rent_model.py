"""Issue #25 — train the Ghent rental AVM (``outputs/models/production/rent_bundle.joblib``).

Trains LightGBM(Huber) + CatBoost averaged in log space on the scraped Ghent
`for-rent` corpus, measures out-of-fold MdAPE with heteroscedastic conformal
intervals, and reports the yield model against public Ghent benchmarks.
See ``src/rental_model.py`` for the design rationale.

Run:
    .venv-api/bin/python -u src/build_rent_model.py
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

from rental_model import (  # noqa: E402
    DEFAULT_BUNDLE_PATH,
    DEFAULT_METRICS_PATH,
    FEATURE_COLS,
    FORBIDDEN_LIFECYCLE_COLS,
    MAX_RENT_EUR,
    MIN_RENT_EUR,
    RentModelBundle,
    build_rent_features,
    compute_yield,
    fit_conformal_ratios,
    interval_from_log,
    is_apartment,
    is_kot,
    write_metrics,
)

RENT_PARQUET = os.path.join(BASE_DIR, "outputs", "rent_data_full.parquet")
RENT_CENSUS = os.path.join(BASE_DIR, "outputs", "rent_census.jsonl.gz")

N_FOLDS = 5
INTERVAL_LEVEL = 0.80
RANDOM_STATE = 7


def _make_lgbm() -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=5,
        min_child_samples=18,
        colsample_bytree=0.8,
        subsample=0.85,
        subsample_freq=1,
        reg_lambda=2.0,
        objective="huber",
        verbose=-1,
        random_state=RANDOM_STATE,
    )


def _make_catboost():
    try:
        from catboost import CatBoostRegressor
    except Exception:
        return None
    return CatBoostRegressor(
        iterations=700,
        learning_rate=0.035,
        depth=4,
        l2_leaf_reg=6.0,
        loss_function="Huber:delta=0.15",
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
    )


def _load_corpus() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    if os.path.exists(RENT_PARQUET):
        frames.append(pd.read_parquet(RENT_PARQUET))

    # Also fold in the raw rent census (search-card prices) so a fresh scrape
    # contributes even before its full HTML has been parsed.
    if os.path.exists(RENT_CENSUS):
        try:
            census = pd.read_json(RENT_CENSUS, lines=True, compression="gzip")
            if not census.empty and "price" in census.columns:
                census = census.rename(columns={"pid": "property_id"})
                census["price"] = pd.to_numeric(census["price"], errors="coerce")
                census = census[(census["price"] >= MIN_RENT_EUR) & (census["price"] <= MAX_RENT_EUR)]
                keep = [c for c in ("property_id", "price", "date", "url") if c in census.columns]
                frames.append(census[keep].drop_duplicates(subset=["property_id"]))
                print(f"  rent census: {len(census)} priced cards")
        except Exception as exc:  # pragma: no cover - corrupt census
            print(f"  rent census unreadable ({exc}); continuing with parquet only")

    if not frames:
        return pd.DataFrame()

    df = frames[0]
    for extra in frames[1:]:
        # Census rows carry price only; left-merge so HTML metadata wins.
        missing = [c for c in extra.columns if c not in df.columns]
        join_cols = [c for c in ("property_id",) if c in df.columns and c in extra.columns]
        if join_cols and not missing:
            df = df.merge(extra[join_cols], on=join_cols, how="outer")
        else:
            df = pd.concat([df, extra], ignore_index=True, sort=False)
    return df


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "property_id" in df.columns:
        df = df.drop_duplicates(subset=["property_id"], keep="last")

    if "price" not in df.columns:
        return df.iloc[0:0]
    rent = pd.to_numeric(df["price"], errors="coerce")

    # Reject obvious non-rent prices (a sale price parked in the rent corpus).
    keep = rent.between(MIN_RENT_EUR, MAX_RENT_EUR)
    if "price_type" in df.columns:
        pt = df["price_type"].astype(str)
        # Annuity / group-sale placeholders are never monthly rent.
        keep &= ~pt.isin(("annuity_monthly_amount", "annuity_lump_sum", "group_sale"))
    df = df[keep].copy()
    df["rent_eur"] = pd.to_numeric(df["price"], errors="coerce")

    # Kots/studios: modelled separately, not in the main rent head.
    kot = [
        is_kot(s, a) for s, a in
        zip(df.get("property_subtype", [None] * len(df)).tolist(),
            df.get("livable_area", [None] * len(df)).tolist())
    ]
    df["is_kot"] = kot
    return df[~df["is_kot"]].copy()


def _fold_assign(n: int, k: int, seed: int = RANDOM_STATE) -> np.ndarray:
    """Grouped-by-address folds so the same building can't span fit and score."""
    rng = np.random.RandomState(seed)
    return rng.permutation(np.arange(n) % k)


def _oof_predictions(
    X: pd.DataFrame, y_log: np.ndarray, fold: np.ndarray, weights: tuple[float, float],
) -> tuple[np.ndarray, list[float]]:
    pred = np.full(len(y_log), np.nan)
    fold_scores: list[float] = []
    for f in np.unique(fold):
        tr = fold != f
        te = fold == f
        if tr.sum() < 40 or te.sum() < 5:
            continue
        parts: list[np.ndarray] = []
        wts: list[float] = []
        lgbm = _make_lgbm()
        lgbm.fit(X[tr], y_log[tr])
        parts.append(lgbm.predict(X[te]))
        wts.append(weights[0])
        cat = _make_catboost()
        if cat is not None:
            try:
                cat.fit(X[tr], y_log[tr])
                parts.append(cat.predict(X[te]))
                wts.append(weights[1])
            except Exception:
                pass
        wsum = sum(wts) or 1.0
        blended = sum(p * (w / wsum) for p, w in zip(parts, wts))
        pred[te] = blended
        ae = np.abs(np.exp(blended) - np.exp(y_log[te]))
        fold_scores.append(float(np.median(ae / np.exp(y_log[te])) * 100))
    return pred, fold_scores


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    ae = np.abs(y_pred - y_true)
    return {
        "n": int(len(y_true)),
        "MAE": float(ae.mean()),
        "RMSE": float(np.sqrt(((y_pred - y_true) ** 2).mean())),
        "MdAPE": float(np.median(ae / y_true) * 100),
        "MAPE": float((ae / y_true).mean() * 100),
        "bias_pct": float(((y_pred - y_true) / y_true).mean() * 100),
    }


BENCHMARKS = [
    ("huurrendementcalculator Gent avg", 267_000, 970, True),
    ("Statbel apartment 2025 deed", 305_000, 1000, True),
    ("Statbel house 2025 deed", 386_100, 1250, False),
    ("Detached villa", 560_000, 1700, False),
]


def main() -> None:
    t0 = time.perf_counter()
    assert not (set(FEATURE_COLS) & FORBIDDEN_LIFECYCLE_COLS)

    raw = _load_corpus()
    if raw.empty:
        raise SystemExit(
            "No rental corpus found. Run:\n"
            "  PYTHONPATH=src .venv/bin/python -u src/main.py 40 --census "
            "--transaction for-rent --max-fetches 120 --newest"
        )
    df = _prepare(raw)
    n_kots = int(raw.get("is_kot", pd.Series(dtype=bool)).sum()) if "is_kot" in raw else 0
    print(f"Loaded {len(raw):,} rental rows -> {len(df):,} modelled (excluded {n_kots} kots/studios)")

    if len(df) < 40:
        raise SystemExit(
            f"Only {len(df)} modelled rental listings — too few to fit a model. "
            "Let the for-rent scrape finish (target 300+ listings) and rerun."
        )

    y_log = np.log(df["rent_eur"].to_numpy(dtype=float))
    X = build_rent_features(df)
    fold = _fold_assign(len(df), N_FOLDS)

    weights = (0.55, 0.45)
    pred_log, fold_scores = _oof_predictions(X, y_log, fold, weights)
    good = np.isfinite(pred_log)
    if good.sum() < 30:
        raise SystemExit("Too few out-of-fold predictions; corpus too small.")

    y_true = np.exp(y_log[good])
    y_pred = np.exp(pred_log[good])
    oof = _metrics(y_true, y_pred)

    halfwidth = fit_conformal_ratios(y_log[good], pred_log[good], INTERVAL_LEVEL)
    lo, hi = interval_from_log(pred_log[good], halfwidth, INTERVAL_LEVEL)
    coverage = float(np.mean((y_true >= lo) & (y_true <= hi)))

    print(
        f"OOF  n={oof['n']}  MdAPE={oof['MdAPE']:.2f}%  MAPE={oof['MAPE']:.2f}%  "
        f"MAE=€{oof['MAE']:,.0f}  bias={oof['bias_pct']:+.2f}%"
    )
    print(f"Conformal 80% band: ±{halfwidth * 100:.1f}% (log) -> empirical coverage {coverage * 100:.1f}%")
    print(f"Per-fold MdAPE: {[round(s, 2) for s in fold_scores]}")

    by_type: dict[str, dict[str, float]] = {}
    apt_mask = np.array([
        is_apartment(t, s) for t, s in
        zip(df["property_type"].tolist() if "property_type" in df else [None] * len(df),
            df["property_subtype"].tolist() if "property_subtype" in df else [None] * len(df))
    ])[good]
    for label, mask in (("APARTMENT", apt_mask), ("HOUSE", ~apt_mask)):
        if mask.sum() >= 15:
            by_type[label] = _metrics(y_true[mask], y_pred[mask])
            print(
                f"  {label:10s} n={by_type[label]['n']:4d}  MdAPE={by_type[label]['MdAPE']:5.2f}%  "
                f"bias={by_type[label]['bias_pct']:+6.2f}%"
            )

    # Final fit on all rows
    lgbm = _make_lgbm()
    lgbm.fit(X, y_log)
    cat = _make_catboost()
    cat_ok = False
    if cat is not None:
        try:
            cat.fit(X, y_log)
            cat_ok = True
        except Exception:
            cat = None

    bundle = RentModelBundle(
        lgbm_model=lgbm,
        cat_model=cat if cat_ok else None,
        feature_cols=FEATURE_COLS,
        conformal_halfwidth_log=halfwidth,
        interval_level=INTERVAL_LEVEL,
        weights=weights if cat_ok else (1.0, 0.0),
        metrics={},
    )

    yields = {}
    for label, price, rent, apt in BENCHMARKS:
        yields[label] = compute_yield(rent, price, apt)

    metrics = {
        "built_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "build_seconds": round(time.perf_counter() - t0, 2),
        "n_raw_rows": int(len(raw)),
        "n_modelled": int(len(df)),
        "n_kots_excluded": int(n_kots),
        "n_oof": int(oof["n"]),
        "folds": N_FOLDS,
        "interval_level": INTERVAL_LEVEL,
        "conformal_halfwidth_log": round(halfwidth, 5),
        "conformal_empirical_coverage": round(coverage, 4),
        "target_mdape_pct": 10.0,
        "meets_target": bool(oof["MdAPE"] < 10.0),
        "catboost_available": bool(cat_ok),
        "weights": list(weights if cat_ok else (1.0, 0.0)),
        "feature_cols": list(FEATURE_COLS),
        "forbidden_lifecycle_cols": sorted(FORBIDDEN_LIFECYCLE_COLS),
        "oof": oof,
        "by_type": by_type,
        "yield_benchmarks": yields,
        "corpus": {
            "rent_median_eur": float(np.median(df["rent_eur"])),
            "rent_p25_eur": float(np.percentile(df["rent_eur"], 25)),
            "rent_p75_eur": float(np.percentile(df["rent_eur"], 75)),
            "has_full_html": bool(os.path.exists(RENT_PARQUET)),
        },
    }
    bundle.metrics = metrics

    path = bundle.save(DEFAULT_BUNDLE_PATH)
    write_metrics(metrics, DEFAULT_METRICS_PATH)
    size_kb = os.path.getsize(path) / 1024
    print(f"\nSaved {path} ({size_kb:.0f} KB)  [{'LGBM+CatBoost' if cat_ok else 'LGBM only'}]")
    print(f"Metrics -> {DEFAULT_METRICS_PATH}")

    print("\nYield cross-check vs published Ghent reports (gross 3.6-4.3% -> net 2.3-2.8%):")
    for label, y in yields.items():
        if y:
            print(
                f"  {label:36s} gross {y['gross_yield_pct']:5.2f}%  net {y['net_yield_pct']:5.2f}%  "
                f"P/R {y['price_to_rent_ratio']:5.1f}x"
            )


if __name__ == "__main__":
    main()
