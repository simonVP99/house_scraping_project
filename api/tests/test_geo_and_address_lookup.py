"""Tests for Sprint 3:
- Issue #28: GRB parcel geometry (facade width, parcel width/depth, garden orientation),
  Gewestplan zoning normalization, OVAM soil severity classification, and dossier exposure.
- Issue #30: Off-market Ghent address FTS5 search (<100ms), profile prefill generation,
  and /api/address/search + /api/address/profile routes.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import pytest
from shapely.geometry import LineString, box

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for p in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fetch_flanders_wave3_geometry_legal as w3  # noqa: E402
from api.address_index import DEFAULT_DB_PATH, GhentAddressIndex, _clean_fts_query, _estimate_livable_area  # noqa: E402


# ---------------------------------------------------------------------------
# Issue #28 — Pure Geometry & Legal Classifiers
# ---------------------------------------------------------------------------

def test_parcel_geometry_south_facing_terraced_house():
    # Road runs East-West along y = 100.
    # Parcel sits south of the road: x in [0, 6] (6m wide), y in [70, 98] (28m deep).
    # Building sits at the northern (street) front: x in [0, 6], y in [86, 98] (6m facade × 12m deep).
    # Unbuilt garden sits behind it to the SOUTH: x in [0, 6], y in [70, 86].
    road = LineString([(-20, 100), (40, 100)])
    parcel = box(0, 70, 6, 98)
    bldg = box(0, 86, 6, 98)

    m = w3.compute_parcel_geometry_metrics(parcel, bldg, road)
    assert m["grb_facade_width_m"] == pytest.approx(6.0, abs=0.1)
    assert m["grb_parcel_width_m"] == pytest.approx(6.0, abs=0.1)
    assert m["grb_parcel_depth_m"] == pytest.approx(28.0, abs=0.1)
    assert m["grb_unbuilt_area_m2"] == pytest.approx(96.0, abs=0.5)
    assert m["grb_garden_orientation"] == "S"
    assert m["grb_garden_south_facing"] == 1.0
    assert m["grb_garden_orientation_deg"] == pytest.approx(180.0, abs=1.0)


def test_parcel_geometry_north_facing_garden():
    # Road runs East-West along y = 0; building sits near road y in [2, 12]; garden extends NORTH y in [12, 30]
    road = LineString([(-20, 0), (40, 0)])
    parcel = box(0, 2, 8, 30)
    bldg = box(0, 2, 8, 12)

    m = w3.compute_parcel_geometry_metrics(parcel, bldg, road)
    assert m["grb_facade_width_m"] == pytest.approx(8.0, abs=0.1)
    assert m["grb_parcel_depth_m"] == pytest.approx(28.0, abs=0.1)
    assert m["grb_garden_orientation"] == "N"
    assert m["grb_garden_south_facing"] == 0.0


def test_gewestplan_and_ovam_normalization():
    assert w3.normalize_gewestplan_zone("woongebieden") == "woongebied"
    assert w3.normalize_gewestplan_zone("woongebieden met culturele, historische en/of esthetische waarde") == "woongebied_cultureel"
    assert w3.normalize_gewestplan_zone("industriegebieden") == "industrie_ambacht"
    assert w3.normalize_gewestplan_zone("agrarische gebieden") == "agrarisch"
    assert w3.normalize_gewestplan_zone("parkgebieden") == "park_groen"

    assert w3.classify_ovam_uitspraak("Aanwezige bodemverontreiniging vraagt verder onderzoek/sanering") == "remediation_required"
    assert w3.classify_ovam_uitspraak("Er is een oriënterend bodemonderzoek nodig") == "investigation_needed"
    assert w3.classify_ovam_uitspraak("Aanwezige bodemverontreiniging vraagt geen verder onderzoek/sanering") == "contamination_no_action"
    assert w3.classify_ovam_uitspraak("Laatste bodemonderzoek ontdekte geen bodemverontreiniging") == "clean_tested"
    assert w3.classify_ovam_uitspraak(None) == "no_record"


def test_enriched_coord_parquet_has_wave3_coverage():
    if not w3.ENR_PATH.exists():
        pytest.skip("ghent_coord_enrichment.parquet missing")
    df = pd.read_parquet(w3.ENR_PATH)
    for col in (
        "grb_facade_width_m",
        "grb_parcel_width_m",
        "grb_parcel_depth_m",
        "grb_garden_orientation",
        "fl_gewestplan_zone",
        "fl_ovam_soil_status",
    ):
        assert col in df.columns
        assert df[col].notna().mean() > 0.90, f"Low coverage for {col}: {df[col].notna().mean():.2%}"


# ---------------------------------------------------------------------------
# Issue #30 — Ghent Off-Market Address FTS5 Index & Prefill
# ---------------------------------------------------------------------------

def test_fts_query_cleaning_and_area_estimator():
    assert _clean_fts_query("Coupure 10, 9000!") == '"coupure"* "10"* "9000"*'
    assert _clean_fts_query("Églantierlaan 5") == '"eglantierlaan"* "5"*'
    assert _clean_fts_query("") == ""

    area_hist, src_hist = _estimate_livable_area(70.0, 2.0, 1, 162.0)
    assert area_hist == 162.0 and src_hist == "historical_listing"

    area_grb, src_grb = _estimate_livable_area(75.0, 2.0, 1, None)
    assert 120.0 <= area_grb <= 150.0 and src_grb == "grb_footprint_terraced"


def test_ghent_address_index_fast_search_and_profile():
    if not DEFAULT_DB_PATH.exists():
        pytest.skip("ghent_addresses.sqlite not built")

    idx = GhentAddressIndex(DEFAULT_DB_PATH)
    assert idx.is_available

    t0 = time.perf_counter()
    hits = idx.search("korenlei 1", limit=8)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert len(hits) >= 1
    assert elapsed_ms < 100.0, f"Autocomplete too slow: {elapsed_ms:.1f} ms"
    assert any(h["postal_code"] == "9000" for h in hits)

    # Profile without live WFS network call (deterministic unit test)
    profile = idx.get_profile(addr_id=hits[0]["id"], live_grb=False)
    assert profile is not None
    assert profile["prefill"]["latitude"] == pytest.approx(hits[0]["lat"], abs=1e-5)
    assert profile["prefill"]["property_type"] in ("HOUSE", "APARTMENT")
    assert profile["legal_and_environment"]["ovam_soil_status"] in w3.OVAM_SEVERITY_ORDER
