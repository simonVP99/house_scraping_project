"""Tests for Issue #5 — gated tail specialists (<€250k / €750k+ bands)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
for p in (PROJECT_ROOT, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from tail_experts import (  # noqa: E402
    DEFAULT_BUNDLE_PATH,
    DEFAULT_HIGH_WEIGHT,
    DEFAULT_LOW_WEIGHT,
    DEFAULT_METRICS_PATH,
    FORBIDDEN_LIFECYCLE_COLS,
    HEAD_FEATURES,
    HIGH_BAND_MIN_EUR,
    LOW_BAND_MAX_EUR,
    TailExpertBundle,
    build_head_features,
)

REQUIRED_BUNDLE = os.path.exists(DEFAULT_BUNDLE_PATH)


def test_feature_contract_has_no_lifecycle_columns():
    """The head feature list must stay disjoint from the lifecycle firewall."""
    assert not (set(HEAD_FEATURES) & FORBIDDEN_LIFECYCLE_COLS)
    assert "delta_pct" not in HEAD_FEATURES
    assert "is_under_option" not in HEAD_FEATURES
    assert "last_seen_str" not in HEAD_FEATURES


def test_build_head_features_tolerates_missing_columns():
    """A manual calculation carries far fewer fields than a scraped listing."""
    sparse = pd.DataFrame([{"property_type": "HOUSE"}])
    X = build_head_features(sparse)
    assert list(X.columns) == list(HEAD_FEATURES)
    assert len(X) == 1
    assert np.isfinite(X.to_numpy(dtype=float)).all()

    # property_type_HOUSE wins when both are present (Phase-7 featurised frame)
    both = pd.DataFrame([{"property_type_HOUSE": 0, "property_type": "HOUSE"}])
    assert build_head_features(both)["is_house"].iloc[0] == 0.0


def test_build_head_features_is_purely_pointwise():
    """No cross-row leakage: a row's features must not depend on its neighbours."""
    single = pd.DataFrame([{
        "property_type": "HOUSE", "livable_area": 250, "property_size": 800,
        "number_of_bathrooms": 3, "number_of_bedrooms": 5, "energy_label": "A",
        "age": 8, "garden_surface": 600, "terrace_surface": 0,
        "dist_from_center": 12, "pred_price_per_sqm": 4800,
        "jepa_dz_quality": 0.4, "has_lift": 0, "building_condition": "FULLY_RENOVATED",
    }])
    alone = build_head_features(single)
    batch = pd.concat([single] * 5, ignore_index=True)
    together = build_head_features(batch)
    pd.testing.assert_series_equal(alone.iloc[0], together.iloc[0], check_names=False)


def test_bundle_roundtrip_and_version_guard(tmp_path):
    empty = TailExpertBundle(low_model=None, high_model=None, metrics={"noop": True})
    assert not empty.is_available
    # An unavailable bundle must pass the prediction straight through untouched.
    feat = build_head_features(pd.DataFrame([{"property_type": "HOUSE"}]))
    assert empty.predict_blend(feat, np.array([400_000.0]))[0] == pytest.approx(400_000.0)
    assert empty.blend_one(feat, 400_000.0) == pytest.approx(400_000.0)

    path = str(tmp_path / "tail.joblib")
    empty.save(path)
    assert os.path.exists(path)
    assert not os.path.exists(path + ".tmp")
    loaded = TailExpertBundle.load(path)
    assert isinstance(loaded, TailExpertBundle)
    assert loaded.low_weight == DEFAULT_LOW_WEIGHT
    assert loaded.high_weight == DEFAULT_HIGH_WEIGHT

    import joblib
    joblib.dump({"bundle_version": 999, "low_model": None}, path)
    with pytest.raises(ValueError, match="bundle version"):
        TailExpertBundle.load(path)


def test_gating_leaves_mid_market_untouched():
    """Only listings whose ensemble pred is in a tail band may be adjusted."""
    if not REQUIRED_BUNDLE:
        pytest.skip("tail_experts.joblib not built")

    bundle = TailExpertBundle.load(DEFAULT_BUNDLE_PATH)
    feat = build_head_features(pd.DataFrame([{
        "property_type": "HOUSE", "livable_area": 140, "property_size": 200,
        "number_of_bathrooms": 2, "number_of_bedrooms": 3, "energy_label": "C",
        "age": 40, "dist_from_center": 20, "pred_price_per_sqm": 3200,
        "building_condition": "GOOD",
    }]))
    for mid in (300_000.0, LOW_BAND_MAX_EUR + 1.0, HIGH_BAND_MIN_EUR - 1.0, 500_000.0):
        assert bundle.blend_one(feat, mid) == pytest.approx(mid), f"mid-market {mid} was touched"


def test_trained_bundle_metrics_and_direction():
    if not REQUIRED_BUNDLE or not os.path.exists(DEFAULT_METRICS_PATH):
        pytest.skip("tail_experts artifacts not built")

    bundle = TailExpertBundle.load(DEFAULT_BUNDLE_PATH)
    assert bundle.is_available
    assert bundle.low_model is not None and bundle.high_model is not None

    m = bundle.metrics
    base = m["baseline_full_frame"]
    chosen = m["chosen_full_frame"]

    # Acceptance criteria from Issue #5
    assert chosen["MAE"] < base["MAE"], "MAE did not improve"
    assert chosen["RMSE"] < base["RMSE"], "RMSE did not improve"
    assert chosen["MdAPE"] <= base["MdAPE"] + 0.02, "MdAPE regressed"
    assert abs(chosen["bias_pct"] - base["bias_pct"]) < 1.0, "temporal/overall bias drifted"

    # The tail bands themselves must improve, and the mid-market must be untouched.
    assert chosen["750k+"] < base["750k+"]
    assert chosen["<250k"] < base["<250k"]
    assert chosen["250-500k"] == pytest.approx(base["250-500k"])
    assert chosen["500-750k"] == pytest.approx(base["500-750k"])

    # No lifecycle column may have entered the head contract
    assert not (set(m["feature_cols"]) & set(m["forbidden_lifecycle_cols"]))

    # Every candidate in the sweep was evaluated on the same leak-free folds
    assert len(m["csv_sweep"]) == 6
    assert m["n_oof_total"] == 14_599


def test_luxury_prediction_is_not_systematically_under_predicted():
    """The €750k+ bias must shrink towards zero (regression-to-the-mean fix)."""
    if not REQUIRED_BUNDLE or not os.path.exists(DEFAULT_METRICS_PATH):
        pytest.skip("tail_experts artifacts not built")

    m = TailExpertBundle.load(DEFAULT_BUNDLE_PATH).metrics
    hi = m["per_band_cv"]["750k+"]
    assert hi["specialist_bias_pct"] > hi["baseline_bias_pct"], "specialist did not correct the negative bias"
    assert abs(hi["specialist_bias_pct"]) < abs(hi["baseline_bias_pct"])
    assert hi["specialist_MAE"] < hi["baseline_MAE"]

    lo = m["per_band_cv"]["<250k"]
    assert abs(lo["specialist_bias_pct"]) < abs(lo["baseline_bias_pct"])
    assert lo["specialist_MAE"] < lo["baseline_MAE"]
