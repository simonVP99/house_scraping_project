"""Tests for Issue #31 — Asking-to-Sold Price Calibration & Statbel NIS5/NIS9 Deed Benchmarks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for p in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from api.closing_calibration import ClosingCalibrationService, DEFAULT_CALIBRATION_PATH  # noqa: E402


def test_closing_calibration_artifact_quality():
    if not DEFAULT_CALIBRATION_PATH.exists():
        pytest.skip("closing_calibration.json not built")

    svc = ClosingCalibrationService(DEFAULT_CALIBRATION_PATH)
    assert svc.is_available

    audit = svc.get_audit_report()
    assert audit is not None
    # Official Statbel NIS9 sector correlation must be high (>0.80) for both houses & apartments
    qual = audit["sector_quality_diagnostics"]
    assert qual["HOUSE"]["pearson_r_phase7_vs_deed"] > 0.80
    assert qual["APARTMENT"]["pearson_r_phase7_vs_deed"] > 0.80
    assert qual["HOUSE"]["n_sectors_with_deed_benchmark"] >= 80
    assert qual["APARTMENT"]["n_sectors_with_deed_benchmark"] >= 40
    # Quarterly NIS5 audit spans 2024-2026
    q_house = audit["quarterly_asking_vs_deed_audit"]["HOUSE"]
    assert any(r["period"].startswith("2026") for r in q_house)


def test_closing_estimate_monotonicity_and_bounds():
    if not DEFAULT_CALIBRATION_PATH.exists():
        pytest.skip("closing_calibration.json not built")

    svc = ClosingCalibrationService(DEFAULT_CALIBRATION_PATH)

    # Fresh EPC B house should have smaller closing discount than stale relisted EPC F house
    fresh = svc.estimate_closing(
        fair_asking_eur=400_000,
        asking_price_eur=400_000,
        property_type="HOUSE",
        energy_label="B",
        dom_days=10,
        statbel_sector="44021A531",
    )
    stale_f = svc.estimate_closing(
        fair_asking_eur=400_000,
        asking_price_eur=440_000,
        property_type="HOUSE",
        energy_label="F",
        dom_days=110,
        is_relisted=True,
        statbel_sector="44021A531",
    )
    assert fresh is not None and stale_f is not None
    assert stale_f["expected_closing_discount_pct"] > fresh["expected_closing_discount_pct"]
    assert stale_f["estimated_closing_price_eur"] < fresh["estimated_closing_price_eur"]
    assert fresh["bid_range_low_eur"] <= fresh["bid_range_high_eur"]
    assert fresh["sector_deed_benchmark"] is not None
    assert fresh["sector_deed_benchmark"]["deed_transactions"] >= 16

    # Genuine bargain asking well below fair value should keep bid range anchored near asking
    bargain = svc.estimate_closing(
        fair_asking_eur=420_000,
        asking_price_eur=340_000,
        property_type="HOUSE",
        energy_label="C",
        dom_days=5,
    )
    assert bargain is not None
    assert bargain["bid_range_low_eur"] < 340_000
    assert bargain["bid_range_high_eur"] <= bargain["estimated_closing_price_eur"]
