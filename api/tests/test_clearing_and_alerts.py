"""Tests for Sprint 2:
- Issue #32: Separate IPCW clearing/price-cut model, zero-leakage firewall, urgency tiers,
  /api/deals & /api/properties/<pid>/dossier integration.
- Issue #33: Saved-search deal alerts (filtering, outlier exclusion, (pid, alert_type, price)
  deduplication, TTL pruning, offline graceful delivery) + /widget iframe CSP headers &
  /api/widget/predict route.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for p in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import clearing_model as cm  # noqa: E402
import deal_alerts  # noqa: E402
from api.security import apply_security_headers  # noqa: E402


# ---------------------------------------------------------------------------
# Issue #32 — Clearing Model & Zero-Leakage Firewall
# ---------------------------------------------------------------------------

def test_clearing_model_zero_lifecycle_leakage_firewall():
    # Clearing model features must never include lifecycle target columns
    assert not cm.FORBIDDEN_LIFECYCLE_COLS.intersection(cm.FEATURE_COLS)

    # Phase-7 price AVM feature sets must never include lifecycle columns
    fsets_path = PROJECT_ROOT / "outputs" / "models" / "phase7" / "phase7_feature_sets.json"
    if fsets_path.exists():
        fsets = json.loads(fsets_path.read_text(encoding="utf-8"))
        for key, cols in fsets.items():
            if isinstance(cols, list):
                overlap = cm.FORBIDDEN_LIFECYCLE_COLS.intersection(cols)
                assert not overlap, f"Lifecycle target leaked into Phase-7 {key}: {overlap}"


def test_clearing_urgency_tier_classification():
    fast = cm.classify_urgency_tier(p_under_option_30d=0.36, p_price_cut_60d=0.05, delta_pct=18.0, dom_days=5)
    assert fast["tier"] == "move_fast"
    assert fast["estimated_clearing_window"] == "< 2–3 weeks"

    nego = cm.classify_urgency_tier(p_under_option_30d=0.09, p_price_cut_60d=0.22, delta_pct=-15.0, dom_days=75)
    assert nego["tier"] == "negotiation_room"

    normal = cm.classify_urgency_tier(p_under_option_30d=0.22, p_price_cut_60d=0.09, delta_pct=2.0, dom_days=20)
    assert normal["tier"] == "normal_pace"


def test_trained_clearing_bundle_monotone_signal_and_metrics():
    if not cm.MODEL_OUT.exists():
        pytest.skip("clearing_model.joblib not built")

    bundle = cm.ClearingModelBundle.load(cm.MODEL_OUT)
    # Metrics must show genuine signal above random on temporal holdout
    assert bundle.metrics["under_option_30d"]["val_roc_auc"] > 0.65
    assert bundle.metrics["price_cut_60d"]["val_roc_auc"] > 0.60
    assert bundle.metrics["under_option_30d"]["val_brier_calibrated"] < bundle.metrics["under_option_30d"]["baseline_brier"]

    bargain = bundle.predict_one({
        "delta_pct": 22.0, "price": 320_000, "pred_mm_eur": 395_000,
        "livable_area": 140, "bedrooms": 3, "property_type": "HOUSE",
        "energy_label": "B", "building_condition": "GOOD", "neighbourhood": "Sint_Amandsberg",
        "jepa_dz_quality": 0.4, "has_garden": 1,
    })
    overpriced = bundle.predict_one({
        "delta_pct": -22.0, "price": 480_000, "pred_mm_eur": 395_000,
        "livable_area": 140, "bedrooms": 3, "property_type": "HOUSE",
        "energy_label": "E", "building_condition": "TO_RENOVATE", "neighbourhood": "Sint_Amandsberg",
        "jepa_dz_quality": -0.5, "has_garden": 0, "dom_days": 80,
    })
    assert bargain["p_under_option_30d"] > overpriced["p_under_option_30d"]
    assert overpriced["p_price_cut_60d"] > bargain["p_price_cut_60d"]
    assert overpriced["tier"] == "negotiation_room"


# ---------------------------------------------------------------------------
# Issue #33 — Saved-Search Deal Alerts & Embeddable Widget Security
# ---------------------------------------------------------------------------

def test_deal_alerts_dedupe_and_outlier_guard(tmp_path):
    csv_path = tmp_path / "preds.csv"
    cfg_path = tmp_path / "searches.json"
    state_path = tmp_path / "sent_alerts.json"
    digest_path = tmp_path / "digest.md"

    pd.DataFrame([
        {
            "property_id": "101", "address": "Good Deal St 1", "neighbourhood": "Binnenstad",
            "property_type": "HOUSE", "asking_price": 350_000, "predicted_price": 430_000,
            "delta_pct": 22.9, "band_position": "below_band", "livable_area": 140,
            "bedrooms": 3, "energy_label": "B", "availability_status": "active_recent",
            "is_under_option": False, "had_price_cut": False, "valuation_source": "oof_holdout",
            "seller_type": "PRIVATE", "agency": None, "price_type": "residential_sale",
        },
        {
            # Outlier annuity row -> must NEVER alert
            "property_id": "102", "address": "Annuity St 2", "neighbourhood": "Binnenstad",
            "property_type": "HOUSE", "asking_price": 95_000, "predicted_price": 420_000,
            "delta_pct": 342.1, "band_position": "below_band", "livable_area": 160,
            "bedrooms": 4, "energy_label": "B", "availability_status": "active_recent",
            "is_under_option": False, "had_price_cut": False, "valuation_source": "oof_holdout",
            "seller_type": "AGENCY", "agency": "Immo", "price_type": "annuity_monthly_amount",
        },
        {
            # Under option -> must NOT alert
            "property_id": "103", "address": "Option St 3", "neighbourhood": "Binnenstad",
            "property_type": "HOUSE", "asking_price": 340_000, "predicted_price": 410_000,
            "delta_pct": 20.6, "band_position": "below_band", "livable_area": 140,
            "bedrooms": 3, "energy_label": "C", "availability_status": "active_recent",
            "is_under_option": True, "had_price_cut": False, "valuation_source": "oof_holdout",
            "seller_type": "AGENCY", "agency": "Immo", "price_type": "residential_sale",
        },
    ]).to_csv(csv_path, index=False)

    cfg_path.write_text(json.dumps({
        "searches": [{
            "name": "Ghent Family House",
            "enabled": True,
            "property_types": ["HOUSE"],
            "max_asking_eur": 500_000,
            "min_bedrooms": 3,
            "min_epc": "D",
            "min_delta_pct": 12.0,
            "below_band_only": True,
        }],
        "notifications": {"macos_notification": False, "telegram_enabled": False, "webhook_enabled": False},
    }), encoding="utf-8")

    # Run 1: alerts on 101 only (102 is outlier, 103 is under option)
    r1 = deal_alerts.run_deal_alerts(
        config_path=cfg_path,
        predictions_csv=csv_path,
        sent_state_path=state_path,
        digest_out=digest_path,
        today=dt.date(2026, 11, 29),
    )
    assert [a["property_id"] for a in r1["alerts"]] == ["101"]
    assert digest_path.exists()
    assert state_path.exists()

    # Run 2 (same day, same price): deduped -> 0 new alerts
    r2 = deal_alerts.run_deal_alerts(
        config_path=cfg_path,
        predictions_csv=csv_path,
        sent_state_path=state_path,
        digest_out=digest_path,
        today=dt.date(2026, 11, 29),
    )
    assert r2["matched"] == 0

    # Run 3: listing 101 cuts its price to €325k -> fires a new `price_cut` alert
    df = pd.read_csv(csv_path)
    df.loc[df["property_id"] == 101, "asking_price"] = 325_000
    df.loc[df["property_id"] == 101, "had_price_cut"] = True
    df.to_csv(csv_path, index=False)

    r3 = deal_alerts.run_deal_alerts(
        config_path=cfg_path,
        predictions_csv=csv_path,
        sent_state_path=state_path,
        digest_out=digest_path,
        today=dt.date(2026, 11, 30),
    )
    assert len(r3["alerts"]) == 1
    assert r3["alerts"][0]["alert_type"] == "price_cut"
    assert r3["alerts"][0]["asking_price"] == 325_000


def test_widget_route_security_headers_allow_iframe_only_on_widget():
    from flask import Flask, Response

    app = Flask(__name__)
    with app.test_request_context("/deals"):
        r_deals = apply_security_headers(Response("ok"), path="/deals")
        assert r_deals.headers.get("X-Frame-Options") == "DENY"
        assert r_deals.headers.get("Content-Security-Policy") == "frame-ancestors 'none'"

    with app.test_request_context("/widget"):
        r_widget = apply_security_headers(Response("ok"), path="/widget")
        assert "X-Frame-Options" not in r_widget.headers
        assert r_widget.headers.get("Content-Security-Policy") == "frame-ancestors *"
