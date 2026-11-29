"""Issue #30 — Fast Off-Market Ghent Address Lookup Service (SQLite FTS5 + Live GRB).

Memory footprint: ~2-5 MB RAM (read-only SQLite connection per thread, no GeoDataFrames
loaded into memory) — fully compatible with the 2 GB VPS Lite container.

Capabilities:
  - `search(query, limit=10)`: <10 ms FTS5 prefix autocomplete across all 136k+ official
    Ghent buildings (postcodes 9000–9052).
  - `get_profile(addr_id_or_key, live_grb=True)`: returns rich off-market building/parcel
    context, live-enriched via Digitaal Vlaanderen GRB WFS (`GRB:ADP` + `GRB:GBG`) when a
    building isn't already in the pre-cached 31k GRB subset, plus ready-to-submit
    `prefill` payload for `PredictionService.predict_manual()`.
"""

from __future__ import annotations

import io
import math
import os
import re
import sqlite3
import threading
import unicodedata
from pathlib import Path
from typing import Any

import requests

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = BASE_DIR / "external_data" / "flanders" / "ghent_addresses.sqlite"

# Empirical median implied floors for Ghent houses by detachment (from GRB vs livable_area)
IMPLIED_FLOORS_BY_DETACHMENT = {
    "detached": 1.45,
    "semi_detached": 1.84,
    "terraced": 2.11,
}


def _clean_fts_query(raw: str) -> str:
    """Turn free-form user input into a safe FTS5 prefix query."""
    if not raw:
        return ""
    norm = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii").lower()
    tokens = [t for t in re.findall(r"[a-z0-9]+", norm) if t]
    if not tokens:
        return ""
    # Every token becomes a prefix match so partial street + house number ("korenl 1") matches cleanly
    return " ".join(f'"{t}"*' for t in tokens[:8])


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _detachment_from_adjoining(adj: float | None) -> str | None:
    if adj is None:
        return None
    if adj <= 0.5:
        return "detached"
    if adj <= 1.5:
        return "semi_detached"
    return "terraced"


def _estimate_livable_area(
    footprint_m2: float | None,
    adjoining_bldgs: float | None,
    unit_count: int,
    last_livable_area: float | None,
) -> tuple[float | None, str]:
    """Estimate habitable floor area (m²), preferring real historical scraped area when known."""
    if last_livable_area is not None and 20.0 <= last_livable_area <= 1500.0:
        return round(last_livable_area, 0), "historical_listing"
    if footprint_m2 is None or footprint_m2 <= 10.0:
        return (85.0 if unit_count >= 3 else 145.0), "ghent_median"
    if unit_count >= 3:
        # Apartment building: typical Ghent apartment ~80-95 m²
        est = min(130.0, max(55.0, (footprint_m2 * 2.5) / max(unit_count, 2)))
        return round(est, 0), "grb_apartment_estimate"
    det = _detachment_from_adjoining(adjoining_bldgs) or "terraced"
    mult = IMPLIED_FLOORS_BY_DETACHMENT[det]
    # Net usable ratio ~0.85 of gross footprint * floors
    est = min(550.0, max(55.0, footprint_m2 * mult * 0.85))
    return round(est, 0), f"grb_footprint_{det}"


def _fetch_live_grb_for_point(x_31370: float, y_31370: float, timeout: float = 4.0) -> dict[str, Any]:
    """On-demand 40m bbox GRB lookup for an off-market address not in the pre-cached 31k set.

    Uses pure shapely + JSON parsing (no GeoPandas overhead) so it runs cleanly on VPS Lite.
    """
    from shapely.geometry import Point, shape as shp_shape

    pt = Point(x_31370, y_31370)
    bbox = f"{x_31370 - 35:.1f},{y_31370 - 35:.1f},{x_31370 + 35:.1f},{y_31370 + 35:.1f},EPSG:31370"
    out: dict[str, Any] = {}
    parcel_geom = None
    bldg_geom = None

    for key, tn in (("adp", "GRB:ADP"), ("gbg", "GRB:GBG")):
        try:
            r = requests.get(
                "https://geo.api.vlaanderen.be/GRB/wfs",
                params={
                    "service": "WFS",
                    "version": "2.0.0",
                    "request": "GetFeature",
                    "typeNames": tn,
                    "bbox": bbox,
                    "outputFormat": "application/json",
                    "count": 40,
                },
                timeout=timeout,
            )
            if r.status_code != 200:
                continue
            feats = r.json().get("features", [])
            geoms = [shp_shape(f["geometry"]) for f in feats if f.get("geometry")]
            if not geoms:
                continue
            if key == "adp":
                containing = [g for g in geoms if g.contains(pt)]
                parcel_geom = containing[0] if containing else min(geoms, key=lambda g: g.distance(pt))
                if parcel_geom.distance(pt) > 15.0:
                    parcel_geom = None
                else:
                    out["grb_parcel_area"] = round(float(parcel_geom.area), 1)
            else:
                nearest_b = min(geoms, key=lambda g: g.distance(pt))
                if nearest_b.distance(pt) <= 20.0:
                    bldg_geom = nearest_b
                    out["grb_bldg_footprint"] = round(float(bldg_geom.area), 1)
                    touch = sum(1 for g in geoms if g is not bldg_geom and g.distance(bldg_geom) <= 0.6)
                    out["grb_adjoining_bldgs"] = float(touch)
        except Exception:
            continue

    if parcel_geom is not None or bldg_geom is not None:
        try:
            import sys
            src_dir = str(BASE_DIR / "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            from fetch_flanders_wave3_geometry_legal import compute_parcel_geometry_metrics
            m = compute_parcel_geometry_metrics(parcel_geom, bldg_geom, road_geom=None)
            for k in (
                "grb_facade_width_m",
                "grb_parcel_width_m",
                "grb_parcel_depth_m",
                "grb_garden_orientation",
                "grb_garden_south_facing",
                "grb_unbuilt_area_m2",
            ):
                val = m.get(k)
                if val is not None and not (isinstance(val, float) and not math.isfinite(val)):
                    out[k] = val
        except Exception:
            pass

    return out


class GhentAddressIndex:
    """Thread-safe read-only SQLite FTS5 service for Ghent off-market addresses."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._local = threading.local()

    @property
    def is_available(self) -> bool:
        return self.db_path.exists() and self.db_path.stat().st_size > 1024

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Autocomplete Ghent addresses in <10 ms via FTS5."""
        if not self.is_available:
            return []
        fts_q = _clean_fts_query(query)
        if not fts_q:
            return []
        lim = max(1, min(int(limit), 25))
        conn = self._conn()
        try:
            rows = conn.execute(
                """
                SELECT a.id, a.addr_key, a.display_address, a.street, a.house_number,
                       a.postal_code, a.neighbourhood, a.unit_count, a.lat, a.lon,
                       a.last_property_id, a.last_asking_eur, a.last_listed_date
                FROM addresses_fts f
                JOIN addresses a ON a.id = f.rowid
                WHERE addresses_fts MATCH ?
                ORDER BY LENGTH(a.house_number), a.house_number, bm25(addresses_fts)
                LIMIT ?
                """,
                (fts_q, lim),
            ).fetchall()
        except sqlite3.OperationalError:
            return []

        return [
            {
                "id": int(r["id"]),
                "addr_key": r["addr_key"],
                "display_address": r["display_address"],
                "street": r["street"],
                "house_number": r["house_number"],
                "postal_code": r["postal_code"],
                "neighbourhood": r["neighbourhood"],
                "unit_count": int(r["unit_count"] or 1),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "has_listing_history": bool(r["last_property_id"]),
                "last_property_id": r["last_property_id"],
                "last_asking_eur": _safe_float(r["last_asking_eur"]),
                "last_listed_date": r["last_listed_date"],
            }
            for r in rows
        ]

    def get_profile(
        self,
        addr_id: int | None = None,
        addr_key: str | None = None,
        live_grb: bool = True,
    ) -> dict[str, Any] | None:
        """Fetch full off-market parcel context + Manual Calculator prefill payload."""
        if not self.is_available:
            return None
        conn = self._conn()
        row = None
        if addr_id is not None:
            row = conn.execute("SELECT * FROM addresses WHERE id = ?", (int(addr_id),)).fetchone()
        elif addr_key:
            row = conn.execute("SELECT * FROM addresses WHERE addr_key = ?", (str(addr_key).strip(),)).fetchone()
        if row is None:
            return None

        rec = dict(row)
        unit_count = int(rec.get("unit_count") or 1)
        parcel_area = _safe_float(rec.get("grb_parcel_area"))
        footprint = _safe_float(rec.get("grb_bldg_footprint"))
        adjoining = _safe_float(rec.get("grb_adjoining_bldgs"))
        facade_w = _safe_float(rec.get("grb_facade_width_m"))
        parcel_w = _safe_float(rec.get("grb_parcel_width_m"))
        parcel_d = _safe_float(rec.get("grb_parcel_depth_m"))
        garden_orient = rec.get("grb_garden_orientation")
        garden_south = _safe_float(rec.get("grb_garden_south_facing"))
        grb_source = "cached"

        # Live GRB lookup fallback for off-market addresses not in the 31k cached set
        if live_grb and (footprint is None or parcel_area is None):
            live = _fetch_live_grb_for_point(float(rec["x_31370"]), float(rec["y_31370"]))
            if live:
                grb_source = "live_wfs"
                parcel_area = parcel_area if parcel_area is not None else _safe_float(live.get("grb_parcel_area"))
                footprint = footprint if footprint is not None else _safe_float(live.get("grb_bldg_footprint"))
                adjoining = adjoining if adjoining is not None else _safe_float(live.get("grb_adjoining_bldgs"))
                facade_w = facade_w if facade_w is not None else _safe_float(live.get("grb_facade_width_m"))
                parcel_w = parcel_w if parcel_w is not None else _safe_float(live.get("grb_parcel_width_m"))
                parcel_d = parcel_d if parcel_d is not None else _safe_float(live.get("grb_parcel_depth_m"))
                garden_orient = garden_orient or live.get("grb_garden_orientation")
                garden_south = garden_south if garden_south is not None else _safe_float(live.get("grb_garden_south_facing"))

        detachment = _detachment_from_adjoining(adjoining)
        last_type = (rec.get("last_property_type") or "").upper()
        if last_type in ("HOUSE", "APARTMENT"):
            inferred_type = last_type
        else:
            inferred_type = "APARTMENT" if unit_count >= 3 else "HOUSE"

        est_area, area_source = _estimate_livable_area(
            footprint, adjoining, unit_count, _safe_float(rec.get("last_livable_area"))
        )
        est_beds = _safe_float(rec.get("last_bedrooms"))
        if est_beds is None:
            if inferred_type == "APARTMENT":
                est_beds = 2.0
            elif est_area is not None and est_area >= 170:
                est_beds = 4.0
            elif est_area is not None and est_area >= 120:
                est_beds = 3.0
            else:
                est_beds = 2.0

        unbuilt_m2 = (
            round(max(0.0, parcel_area - footprint), 1)
            if (parcel_area is not None and footprint is not None)
            else None
        )
        has_garden = bool(
            inferred_type == "HOUSE" and unbuilt_m2 is not None and unbuilt_m2 >= 20.0
        )

        # Ready-to-submit prefill payload for ManualEntry & PredictionService.predict_manual()
        prefill = {
            "property_type": inferred_type,
            "neighbourhood": rec.get("neighbourhood") or "Binnenstad",
            "postal_code": rec.get("postal_code"),
            "street": rec.get("street"),
            "house_number": rec.get("house_number"),
            "latitude": float(rec["lat"]),
            "longitude": float(rec["lon"]),
            "livable_area": est_area,
            "property_size": round(parcel_area, 0) if (parcel_area is not None and inferred_type == "HOUSE") else None,
            "number_of_bedrooms": int(round(est_beds)),
            "energy_label": rec.get("last_energy_label") or "C",
            "building_condition": rec.get("last_condition") or "GOOD",
            "year_built": int(round(rec["last_year_built"])) if _safe_float(rec.get("last_year_built")) else None,
            "has_garden": has_garden,
            "has_terrace": True if inferred_type == "APARTMENT" else has_garden,
        }

        return {
            "id": int(rec["id"]),
            "addr_key": rec["addr_key"],
            "display_address": rec["display_address"],
            "street": rec["street"],
            "house_number": rec["house_number"],
            "postal_code": rec["postal_code"],
            "neighbourhood": rec.get("neighbourhood"),
            "unit_count": unit_count,
            "lat": float(rec["lat"]),
            "lon": float(rec["lon"]),
            "cadastral": {
                "source": grb_source,
                "parcel_area_m2": parcel_area,
                "building_footprint_m2": footprint,
                "unbuilt_area_m2": unbuilt_m2,
                "adjoining_buildings": adjoining,
                "detachment": detachment,
                "facade_width_m": facade_w,
                "parcel_width_m": parcel_w,
                "parcel_depth_m": parcel_d,
                "garden_orientation": garden_orient,
                "garden_south_facing": bool(garden_south == 1.0) if garden_south is not None else None,
                "estimated_livable_area_m2": est_area,
                "area_estimate_source": area_source,
            },
            "legal_and_environment": {
                "mobiscore": _safe_float(rec.get("mobiscore")),
                "gewestplan_zone": rec.get("gewestplan_zone"),
                "gewestplan_label": rec.get("gewestplan_label"),
                "ovam_soil_status": rec.get("ovam_soil_status") or "no_record",
                "ovam_risico_inrichting": bool(rec.get("ovam_risico")),
                "in_lez": bool(rec.get("in_lez")),
                "is_protected_monument": bool(rec.get("is_protected_monument")),
                "is_heritage_inventory": bool(rec.get("is_heritage_inventory")),
            },
            "historical_listing": (
                {
                    "property_id": rec["last_property_id"],
                    "last_listed_date": rec["last_listed_date"],
                    "last_asking_eur": _safe_float(rec.get("last_asking_eur")),
                    "property_type": rec.get("last_property_type"),
                    "livable_area": _safe_float(rec.get("last_livable_area")),
                    "bedrooms": _safe_float(rec.get("last_bedrooms")),
                    "energy_label": rec.get("last_energy_label"),
                    "condition": rec.get("last_condition"),
                    "year_built": _safe_float(rec.get("last_year_built")),
                }
                if rec.get("last_property_id")
                else None
            ),
            "prefill": prefill,
        }


_ADDRESS_INDEX_SINGLETON: GhentAddressIndex | None = None


def get_address_index() -> GhentAddressIndex:
    global _ADDRESS_INDEX_SINGLETON
    if _ADDRESS_INDEX_SINGLETON is None:
        env_path = os.environ.get("GHENT_ADDRESS_DB_PATH")
        _ADDRESS_INDEX_SINGLETON = GhentAddressIndex(env_path or DEFAULT_DB_PATH)
    return _ADDRESS_INDEX_SINGLETON
