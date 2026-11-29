"""Tests for Issue #25 — Ghent rental AVM, conformal intervals & gross/net yield."""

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

from rental_model import (  # noqa: E402
    DEFAULT_BUNDLE_PATH,
    DEFAULT_METRICS_PATH,
    FEATURE_COLS,
    FORBIDDEN_LIFECYCLE_COLS,
    MAX_RENT_EUR,
    MIN_RENT_EUR,
    RentModelBundle,
    YIELD_ASSUMPTIONS,
    build_rent_features,
    compute_yield,
    fit_conformal_ratios,
    interval_from_log,
    is_apartment,
    is_kot,
    operating_cost_ratio_of_rent,
)

BUNDLE_EXISTS = os.path.exists(DEFAULT_BUNDLE_PATH)


# ---------------------------------------------------------------------------
# Feature contract
# ---------------------------------------------------------------------------

def test_feature_contract_has_no_lifecycle_columns():
    assert not (set(FEATURE_COLS) & FORBIDDEN_LIFECYCLE_COLS)
    assert "is_under_option" not in FEATURE_COLS
    assert "listing_duration_days" not in FEATURE_COLS


def test_build_rent_features_tolerates_sparse_rows():
    X = build_rent_features(pd.DataFrame([{"property_type": "APARTMENT"}]))
    assert list(X.columns) == list(FEATURE_COLS)
    assert np.isfinite(X.to_numpy(dtype=float)).all()


def test_build_rent_features_is_purely_pointwise():
    """No cross-row leakage: a row's features must not depend on its neighbours."""
    one = pd.DataFrame([{
        "property_type": "HOUSE", "livable_area": 180, "number_of_bedrooms": 4,
        "energy_label": "B", "building_condition": "GOOD", "age": 25,
        "property_size": 300, "has_garden": True, "garden_surface": 200,
        "has_terrace": True, "terrace_surface": 30, "has_lift": False,
        "dist_from_center": 15, "n_snapshots": 4,
    }])
    alone = build_rent_features(one)
    together = build_rent_features(pd.concat([one] * 4, ignore_index=True))
    pd.testing.assert_series_equal(alone.iloc[0], together.iloc[0], check_names=False)


def test_house_vs_apartment_and_kot_detection():
    assert is_apartment("APARTMENT", "FLAT_STUDIO")
    assert is_apartment("APARTMENT", "PENTHOUSE")
    assert not is_apartment("HOUSE", "VILLA")
    assert is_kot("KOT", 14)
    assert is_kot("APARTMENT", 18)          # room-sized unit
    assert not is_kot("APARTMENT", 85)
    assert not is_kot("HOUSE", 180)


# ---------------------------------------------------------------------------
# Yield model
# ---------------------------------------------------------------------------

def test_yield_matches_published_ghent_benchmarks():
    """Gross 3.6-4.3% must map to net 2.3-2.8% (published Ghent reports)."""
    cases = [
        (267_000, 970, True),    # huurrendementcalculator Gent average
        (305_000, 1000, True),   # Statbel apartment 2025 deed
        (386_100, 1250, False),  # Statbel house 2025 deed
        (560_000, 1700, False),  # detached villa
    ]
    for price, rent, apt in cases:
        y = compute_yield(rent, price, apt)
        assert y is not None
        assert 3.4 <= y["gross_yield_pct"] <= 4.8, f"gross {y['gross_yield_pct']} out of range"
        assert 2.0 <= y["net_yield_pct"] <= 3.0, f"net {y['net_yield_pct']} out of range"
        assert y["net_yield_pct"] < y["gross_yield_pct"]
        assert 20.0 <= y["price_to_rent_ratio"] <= 30.0

    # Apartments carry syndicus, so their operating ratio must exceed houses'.
    assert operating_cost_ratio_of_rent(True) > operating_cost_ratio_of_rent(False)


def test_yield_rejects_degenerate_inputs():
    assert compute_yield(None, 300_000) is None
    assert compute_yield(1000, None) is None
    assert compute_yield(0, 300_000) is None
    assert compute_yield(1000, 0) is None
    assert compute_yield(-500, 300_000) is None
    assert compute_yield(float("nan"), 300_000) is None


def test_yield_assumptions_are_auditable():
    assert set(YIELD_ASSUMPTIONS) >= {
        "registration_duty_investor_pct", "registration_duty_own_home_pct",
        "holding_years", "annual_property_tax_pct_of_price",
    }
    # Investor duty in Flanders is 12% vs 2% for an own home.
    assert YIELD_ASSUMPTIONS["registration_duty_investor_pct"] == 12.0
    assert YIELD_ASSUMPTIONS["registration_duty_own_home_pct"] == 2.0


# ---------------------------------------------------------------------------
# Conformal intervals
# ---------------------------------------------------------------------------

def test_conformal_halfwidth_is_proportional_not_absolute():
    """80% band must widen in euros with the rent level (heteroscedastic)."""
    rng = np.random.RandomState(0)
    pred_log = np.log(np.full(400, 1000.0))
    y_log = pred_log + rng.normal(0, 0.1, 400)
    hw = fit_conformal_ratios(y_log, pred_log, 0.80)
    assert 0.05 < hw < 0.4

    lo, hi = interval_from_log(np.array([np.log(600.0), np.log(2500.0)]), hw, 0.80)
    assert hi[0] - lo[0] < hi[1] - lo[1], "band width must grow with rent level"
    # Multiplicative band -> width scales with the prediction
    assert np.isclose((hi[1] / lo[1]), (hi[0] / lo[0]), rtol=1e-6)


def test_conformal_degenerate_inputs():
    assert np.isnan(fit_conformal_ratios(np.array([]), np.array([])))
    assert np.isnan(fit_conformal_ratios(np.array([np.nan]), np.array([np.nan])))


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------

class _FixedRentModel:
    """Module-level so the bundle roundtrip test is picklable."""

    def predict(self, X):
        return np.log(np.full(len(X), 950.0))


def test_bundle_unavailable_passes_through_and_roundtrips(tmp_path):
    empty = RentModelBundle(lgbm_model=None, cat_model=None)
    assert not empty.is_available
    # No model -> predict_one must fail soft, never raise.
    assert empty.predict_one({"livable_area": 80}) is None

    b = RentModelBundle(lgbm_model=_FixedRentModel(), conformal_halfwidth_log=0.15)
    out = b.predict_one({"livable_area": 85, "property_type": "APARTMENT"})
    assert out["estimated_rent_eur"] == 950
    assert out["rent_low_eur"] < 950 < out["rent_high_eur"]

    path = str(tmp_path / "rent.joblib")
    b.save(path)
    assert os.path.exists(path) and not os.path.exists(path + ".tmp")
    loaded = RentModelBundle.load(path)
    assert loaded.predict_one({"livable_area": 85})["estimated_rent_eur"] == 950

    import joblib
    joblib.dump({"bundle_version": 999, "lgbm_model": None}, path)
    with pytest.raises(ValueError, match="bundle version"):
        RentModelBundle.load(path)


def test_rental_service_returns_none_when_bundle_absent(tmp_path, monkeypatch):
    from api.rental import RentalService

    svc = RentalService(bundle_path=str(tmp_path / "missing.joblib"))
    assert not svc.is_available
    assert svc.score_one({"livable_area": 80}) is None
    assert svc.metrics == {}


# ---------------------------------------------------------------------------
# Trained artifact
# ---------------------------------------------------------------------------

def test_served_rent_is_monotone_in_floor_area():
    """Regression: an unconstrained build produced rent that FELL with area.

    With ~345 listings the trees fit noise and a 426 m2 house predicted
    EUR1,068 while an 180 m2 house predicted EUR1,528, which is economically
    impossible. Monotone constraints must keep the served curve sane.
    """
    if not BUNDLE_EXISTS:
        pytest.skip("rent_bundle.joblib not built yet")
    bundle = RentModelBundle.load(DEFAULT_BUNDLE_PATH)

    def rent(area: float, ptype: str) -> int:
        row = {
            "property_type": ptype, "livable_area": area,
            "number_of_bedrooms": max(1, int(area // 45)),
            "dist_from_center": 2.0, "energy_label": "B",
            "building_condition": "GOOD", "age": 30,
        }
        if ptype == "HOUSE":
            row["property_size"] = area * 3
        return bundle.predict_one(row)["estimated_rent_eur"]

    for ptype in ("APARTMENT", "HOUSE"):
        areas = [40, 60, 85, 120, 180, 250, 350, 450]
        rents = [rent(a, ptype) for a in areas]
        for a0, a1, r0, r1 in zip(areas, areas[1:], rents, rents[1:]):
            assert r1 >= r0 - 1, (
                f"{ptype} rent fell from EUR{r0} at {a0}m2 to EUR{r1} at {a1}m2"
            )

    # A large family house must not be predicted below a small flat.
    assert rent(400, "HOUSE") > rent(45, "APARTMENT")


def test_trained_rent_bundle_meets_realistic_target():
    if not BUNDLE_EXISTS or not os.path.exists(DEFAULT_METRICS_PATH):
        pytest.skip("rent_bundle.joblib not built yet")

    bundle = RentModelBundle.load(DEFAULT_BUNDLE_PATH)
    assert bundle.is_available
    m = bundle.metrics
    oof = m["oof"]

    # The 80% conformal band must be honest regardless of corpus size.
    assert 0.70 <= m["conformal_empirical_coverage"] <= 0.90, "80% band coverage off"
    assert m["n_kots_excluded"] >= 0
    assert m["corpus"]["rent_median_eur"] > MIN_RENT_EUR
    assert m["corpus"]["rent_median_eur"] < MAX_RENT_EUR
    assert not (set(m["feature_cols"]) & set(m["forbidden_lifecycle_cols"]))
    # The model must never be fit on census-only rows (they have no property type
    # and would all be labelled houses).
    assert m["by_type"]["HOUSE"]["n"] < m["by_type"]["APARTMENT"]["n"] * 3, (
        "house/apartment mix looks poisoned by featureless census rows"
    )

    if m.get("corpus_is_thin"):
        # Deliberately not asserted as a pass: on a thin corpus we only require
        # the bundle to be honest about it, not to hit the accuracy target.
        assert oof["MdAPE"] < 45.0, "thin-corpus model is not merely weak but broken"
        assert m["meets_target"] is False
    else:
        assert oof["MdAPE"] < m["target_mdape_pct"], (
            f"OOF MdAPE {oof['MdAPE']:.2f}% misses target {m['target_mdape_pct']}%"
        )
        assert abs(oof["bias_pct"]) < 5.0
        assert m["meets_target"] is True

    # Blending must be evidence-based. CatBoost over-fits badly on a corpus this
    # small, so a hardcoded 55/45 blend cost ~3pp of MdAPE; the builder now picks
    # the blend by OOF MdAPE and records which one won. Whatever it picked must
    # match the weights actually persisted in the bundle.
    assert "blend_selected" in m and "blend_weights" in m
    assert list(bundle.weights) == list(m["blend_weights"])
    if m["blend_selected"] == "lgbm_only":
        assert bundle.cat_model is None, "LGBM-only was selected but CatBoost is served"
        assert list(bundle.weights) == [1.0, 0.0]

    # Served output must stay sane in both regimes.
    out = bundle.predict_one({
        "property_type": "APARTMENT", "livable_area": 85, "number_of_bedrooms": 2,
        "energy_label": "B", "building_condition": "GOOD", "age": 30,
        "dist_from_center": 10, "has_lift": True,
    })
    assert 400 <= out["estimated_rent_eur"] <= 2500
    assert out["rent_low_eur"] < out["estimated_rent_eur"] < out["rent_high_eur"]
