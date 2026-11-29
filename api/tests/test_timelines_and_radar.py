"""Tests for Issues #26 (Cross-Listing Parcel Timeline) & #27 (FSBO, Stale, Outlier Radar).

Covers:
1. Relist timeline builder guardrails:
   - Tier-1 apartments require matching normalized box + subtype + Δarea <= 5%
   - Apartments without a box fail closed (never merged across units)
   - Temporal exclusivity veto blocks merging concurrently active units
   - Project-address quarantine disables stitching on homogeneous multi-unit projects
   - Same-pid round-trip episodes split on >45d absence
2. ParcelTimelineIndex + PredictionService._lookup_oof_holdout catches relisted
   duplicates under brand-new property_ids while skipping quarantined buckets.
3. Seller classification (FSBO / notary_auction / agency / developer) and
   sanity_flags (non-asking price types, Biddit opening bid, micro_unit,
   placeholder_price, delta_implausible).
4. LiveListingsService.get_deals filtering (seller_type, min_dom_days,
   expired_only, relisted_only, include_outliers).
5. Agency-blind invariant: production metadata has agency_blind=True and none of
   the post-valuation enrichment columns enter ProductionFeaturePipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import build_relist_timelines as tl_builder  # noqa: E402
from api.live_listings import (  # noqa: E402
    LiveListingsService,
    classify_seller_type,
    compute_sanity_flags,
)
from api.prediction import PredictionService  # noqa: E402
from api.timelines import ParcelTimelineIndex  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Cross-Listing Timeline Builder (#26)
# ---------------------------------------------------------------------------

def _make_raw_row(
    pid,
    date_str,
    price,
    area=120.0,
    ptype="HOUSE",
    subtype="HOUSE",
    street="Kortrijksesteenweg",
    hnr="42",
    box=None,
    postal="9000",
    agency="Immo Gent",
    lat=51.040,
    lon=3.715,
):
    return {
        "property_id": str(pid),
        "date_obtained": date_str,
        "price": price,
        "livable_area": area,
        "postal_code": postal,
        "street": street,
        "house_number": hnr,
        "box": box,
        "property_type": ptype,
        "property_subtype": subtype,
        "latitude": lat,
        "longitude": lon,
        "immo_office_name": agency,
        "seller_type": "AGENCY" if agency else "PRIVATE",
        "is_under_option": False,
        "is_sold_or_rented": False,
    }


def test_timeline_stitches_house_relist_and_tracks_price_cut():
    raw = pd.DataFrame([
        _make_raw_row("1001", "01012026", 420_000, area=150, agency="Agency A"),
        _make_raw_row("1001", "15012026", 420_000, area=150, agency="Agency A"),
        # Relisted 20 days later under a brand-new pid & new agency with -€25k cut
        _make_raw_row("2002", "04022026", 395_000, area=152, agency="Agency B"),
        _make_raw_row("2002", "20022026", 395_000, area=152, agency="Agency B"),
    ])
    pid_df, ep_df = tl_builder.build_pid_episodes(raw)
    tl_df, _quar, summary = tl_builder.stitch_timelines(pid_df, ep_df)

    assert summary["n_multi_pid_timelines"] == 1
    assert tl_df["timeline_id"].nunique() == 1
    assert int(tl_df["timeline_n_pids"].iloc[0]) == 2
    assert float(tl_df["cumulative_price_change_eur"].iloc[0]) == -25_000.0
    assert float(tl_df["cumulative_price_change_pct"].iloc[0]) == pytest.approx(-5.95, abs=0.05)


def test_timeline_temporal_exclusivity_veto_blocks_overlapping_units():
    raw = pd.DataFrame([
        _make_raw_row("1001", "01012026", 350_000, area=110),
        _make_raw_row("1001", "20012026", 350_000, area=110),
        # Overlapping active window -> must stay separate timelines
        _make_raw_row("1002", "10012026", 355_000, area=110),
        _make_raw_row("1002", "25012026", 355_000, area=110),
    ])
    pid_df, ep_df = tl_builder.build_pid_episodes(raw)
    tl_df, _, summary = tl_builder.stitch_timelines(pid_df, ep_df)

    assert summary["n_multi_pid_timelines"] == 0
    assert tl_df["timeline_id"].nunique() == 2


def test_timeline_apartments_require_matching_box_and_fail_closed_without_box():
    raw = pd.DataFrame([
        # Same building, box 0102 vs bus 102 -> normalized identical -> stitched
        _make_raw_row("3001", "01012026", 310_000, area=85, ptype="APARTMENT", subtype="APARTMENT", box="0102"),
        _make_raw_row("3002", "15022026", 295_000, area=86, ptype="APARTMENT", subtype="APARTMENT", box="bus 102"),
        # Different box 201 -> MUST NOT merge with box 102
        _make_raw_row("3003", "20032026", 300_000, area=85, ptype="APARTMENT", subtype="APARTMENT", box="201"),
        # Missing box on both -> MUST fail closed (never merge unboxed flats)
        _make_raw_row("3004", "01012026", 280_000, area=80, ptype="APARTMENT", subtype="APARTMENT", box=None),
        _make_raw_row("3005", "01022026", 275_000, area=80, ptype="APARTMENT", subtype="APARTMENT", box=None),
    ])
    pid_df, ep_df = tl_builder.build_pid_episodes(raw)
    tl_df, _, _ = tl_builder.stitch_timelines(pid_df, ep_df)

    tl_by_pid = dict(zip(tl_df["property_id"], tl_df["timeline_id"]))
    assert tl_by_pid["3001"] == tl_by_pid["3002"]
    assert tl_by_pid["3003"] != tl_by_pid["3001"]
    assert tl_by_pid["3004"] != tl_by_pid["3005"]


def test_timeline_quarantines_project_address_bucket():
    # 6 distinct pids at same address with identical area and no box -> quarantined
    rows = [
        _make_raw_row(f"400{i}", f"0{i}012026", 380_000, area=140, street="Heerwegzuid", hnr="193", box=None)
        for i in range(1, 7)
    ]
    pid_df, ep_df = tl_builder.build_pid_episodes(pd.DataFrame(rows))
    tl_df, quar_df, summary = tl_builder.stitch_timelines(pid_df, ep_df)

    assert summary["n_quarantined_buckets"] == 1
    assert len(quar_df) == 1
    assert tl_df["is_quarantined"].all()
    assert tl_df["timeline_id"].nunique() == 6


def test_timeline_splits_same_pid_roundtrip_episode():
    raw = pd.DataFrame([
        _make_raw_row("5001", "01012026", 400_000),
        _make_raw_row("5001", "10012026", 400_000),
        # Absent for > 45 days, then returns at lower price
        _make_raw_row("5001", "15042026", 375_000),
    ])
    pid_df, ep_df = tl_builder.build_pid_episodes(raw)
    tl_df, _, summary = tl_builder.stitch_timelines(pid_df, ep_df)

    assert len(tl_df) == 2
    assert summary["n_multi_episode_timelines"] == 1
    assert float(tl_df["cumulative_price_change_eur"].iloc[0]) == -25_000.0


def test_oof_holdout_lookup_catches_relist_sibling_and_skips_quarantined(tmp_path, monkeypatch):
    # Build a tiny timeline parquet with one real relist pair (1001 -> 2002) and one quarantined pid (9001)
    raw = pd.DataFrame([
        _make_raw_row("1001", "01012026", 420_000, area=150),
        _make_raw_row("2002", "01022026", 395_000, area=150),
    ] + [
        _make_raw_row(f"900{i}", f"0{i}012026", 350_000, area=120, street="Projectlaan", hnr="99")
        for i in range(1, 7)
    ])
    pid_df, ep_df = tl_builder.build_pid_episodes(raw)
    tl_df, _, _ = tl_builder.stitch_timelines(pid_df, ep_df)
    pq_path = tmp_path / "parcel_timelines.parquet"
    tl_df.to_parquet(pq_path, index=False)

    idx = ParcelTimelineIndex(str(pq_path))
    assert idx.get_sibling_pids("2002") == ["1001"]
    assert idx.get_sibling_pids("9001") == []  # quarantined must return no siblings

    import api.timelines as tl_mod
    monkeypatch.setattr(tl_mod, "get_timeline_index", lambda: idx)

    class _FakeLoader:
        analytics_df = pd.DataFrame([
            {"property_id": "1001", "pred_mm_eur": 410_000.0, "pred_tt_eur": 405_000.0},
            {"property_id": "9002", "pred_mm_eur": 340_000.0, "pred_tt_eur": 335_000.0},
        ])

    svc = PredictionService.__new__(PredictionService)
    svc.data_loader = _FakeLoader()

    # Brand-new relist pid 2002 hits sibling 1001's leak-free OOF prediction
    hit = svc._lookup_oof_holdout("2002")
    assert hit is not None
    assert hit["mm"] == 410_000.0
    assert hit["matched_via_relist_sibling"] is True
    assert hit["matched_sibling_pid"] == "1001"

    # Quarantined pid 9001 must NOT borrow 9002's OOF prediction
    assert svc._lookup_oof_holdout("9001") is None


# ---------------------------------------------------------------------------
# 2. FSBO / Seller Classification, Sanity Clamping & Deal Filtering (#27)
# ---------------------------------------------------------------------------

def test_classify_seller_type_rules():
    assert classify_seller_type(seller_type="PRIVATE", immo_office_name=None) == "private"
    assert classify_seller_type(seller_type="AGENCY", immo_office_name="Trevi Gent") == "agency"
    assert classify_seller_type(seller_type="PROPERTY_DEVELOPER", immo_office_name="Matexi") == "developer"
    assert classify_seller_type(seller_type="NOTARY", immo_office_name="Notaris X") == "notary_auction"
    assert classify_seller_type(seller_type="AGENCY", is_biddit_sale=True) == "notary_auction"
    assert classify_seller_type(seller_type="AGENCY", price_type="first_session_with_reserve_price") == "notary_auction"
    assert classify_seller_type(seller_type="COMPANY") == "company"


def test_compute_sanity_flags_catches_all_outlier_classes():
    assert "non_asking_price" in compute_sanity_flags(
        asking_price=97_500, livable_area=180, delta_pct=524.0, price_type="annuity_monthly_amount"
    )
    assert "auction_opening_bid" in compute_sanity_flags(
        asking_price=250_000, livable_area=140, delta_pct=55.0, seller_class="notary_auction"
    )
    assert "micro_unit" in compute_sanity_flags(
        asking_price=105_000, livable_area=19.0, delta_pct=40.0, price_type="residential_sale"
    )
    assert "placeholder_price" in compute_sanity_flags(
        asking_price=75_000, livable_area=95.0, delta_pct=45.0, price_type="residential_sale"
    )
    assert "delta_implausible" in compute_sanity_flags(
        asking_price=150_000, livable_area=120.0, delta_pct=85.0, price_type="residential_sale"
    )
    assert compute_sanity_flags(
        asking_price=340_000, livable_area=135.0, delta_pct=18.0, price_type="residential_sale", seller_class="private"
    ) == []


def test_get_deals_filters_fsbo_stale_expired_and_outliers(monkeypatch):
    import api.live_listings as ll_mod

    monkeypatch.setattr(ll_mod, "_load_census_summary", lambda: ({}, None))
    monkeypatch.setattr(ll_mod, "_load_raw_seller_meta", lambda: {})
    monkeypatch.setattr(ll_mod, "_load_agency_bias_map", lambda: {"overprice immo": 5.4})

    svc = LiveListingsService(None, None, auto_load=False)
    svc.date_used = "2026-11-29"
    svc.listings_df = pd.DataFrame([
        {
            "property_id": "1", "address": "A", "url": "u1", "asking_price": 320_000,
            "predicted_price": 380_000, "low_eur": 330_000, "high_eur": 430_000,
            "interval_halfwidth_pct": 14.5, "band_position": "below_band",
            "delta_eur": 60_000, "delta_pct": 18.8, "livable_area": 140.0,
            "bedrooms": 3, "condition": "GOOD", "energy_label": "B",
            "property_type": "HOUSE", "neighbourhood": "Binnenstad",
            "date_obtained": "2026-11-29", "seller_type": "PRIVATE", "agency": None,
            "price_type": "residential_sale", "listing_duration_days": 15,
            "availability_status": "active_recent", "is_under_option": False,
        },
        {
            "property_id": "2", "address": "B", "url": "u2", "asking_price": 360_000,
            "predicted_price": 400_000, "low_eur": 350_000, "high_eur": 450_000,
            "interval_halfwidth_pct": 14.5, "band_position": "inside_band",
            "delta_eur": 40_000, "delta_pct": 11.1, "livable_area": 150.0,
            "bedrooms": 3, "condition": "GOOD", "energy_label": "C",
            "property_type": "HOUSE", "neighbourhood": "Binnenstad",
            "date_obtained": "2026-11-29", "seller_type": "AGENCY", "agency": "Overprice Immo",
            "price_type": "residential_sale", "listing_duration_days": 85,
            "availability_status": "likely_gone", "is_under_option": False,
        },
        {
            # Degenerate life-annuity outlier
            "property_id": "3", "address": "C", "url": "u3", "asking_price": 97_500,
            "predicted_price": 608_000, "low_eur": 520_000, "high_eur": 690_000,
            "interval_halfwidth_pct": 14.5, "band_position": "below_band",
            "delta_eur": 510_500, "delta_pct": 523.6, "livable_area": 180.0,
            "bedrooms": 4, "condition": "GOOD", "energy_label": "B",
            "property_type": "HOUSE", "neighbourhood": "Binnenstad",
            "date_obtained": "2026-11-29", "seller_type": "AGENCY", "agency": "Immo X",
            "price_type": "annuity_monthly_amount", "listing_duration_days": 5,
            "availability_status": "active_recent", "is_under_option": False,
        },
    ])

    # Default hides outlier #3
    res_default = svc.get_deals()
    assert [d["property_id"] for d in res_default["deals"]] == ["1", "2"]
    assert res_default["outliers_hidden"] == 1

    # include_outliers=True brings #3 back with sanity_flags
    res_all = svc.get_deals(include_outliers=True)
    assert len(res_all["deals"]) == 3
    flagged = next(d for d in res_all["deals"] if d["property_id"] == "3")
    assert flagged["is_outlier_flagged"] is True
    assert "non_asking_price" in (flagged["sanity_flags"] or "")

    # FSBO filter
    res_fsbo = svc.get_deals(seller_type="private")
    assert [d["property_id"] for d in res_fsbo["deals"]] == ["1"]

    # Stale >60d + agency overpricing bias enrichment
    res_stale = svc.get_deals(min_dom_days=60)
    assert [d["property_id"] for d in res_stale["deals"]] == ["2"]
    assert res_stale["deals"][0]["agency_overpricing_bias_pct"] == 5.4

    # Expired filter
    res_exp = svc.get_deals(expired_only=True)
    assert [d["property_id"] for d in res_exp["deals"]] == ["2"]


# ---------------------------------------------------------------------------
# 3. Agency-Blind & Zero-Leakage Firewall Regression (#27)
# ---------------------------------------------------------------------------

def test_production_bundle_remains_agency_blind_and_free_of_enrichment_cols():
    meta_path = PROJECT_ROOT / "outputs" / "models" / "production" / "metadata.json"
    if not meta_path.exists():
        pytest.skip("Production metadata.json not present in this environment")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta.get("agency_blind") is True

    fsets_path = PROJECT_ROOT / "outputs" / "models" / "phase7" / "phase7_feature_sets.json"
    if fsets_path.exists():
        fsets = json.loads(fsets_path.read_text(encoding="utf-8"))
        forbidden = {
            "immo_office_name", "agency_clean", "seller_class", "dom_days",
            "sanity_flags", "recently_expired", "agency_overpricing_bias_pct",
            "relist_count", "cumulative_price_cut_pct",
        }
        for key, cols in fsets.items():
            if isinstance(cols, list):
                overlap = forbidden.intersection(cols)
                assert not overlap, f"Forbidden enrichment columns leaked into {key}: {overlap}"
