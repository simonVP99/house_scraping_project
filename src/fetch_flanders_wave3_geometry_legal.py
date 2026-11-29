"""Issue #28 — GRB Parcel Geometry (Facade Width, Parcel Depth, Garden Orientation)
& Flemish Legal Layers (Gewestplan Zoning + OVAM Soil Status).

Computes deterministic cadastral geometry and official legal checks for every
unique `(lat_r5, lon_r5)` in `external_data/flanders/ghent_coord_enrichment.parquet`
and merges them cleanly (keyed by `(lat_r5, lon_r5)`, never by row position!).

1. **GRB Parcel Geometry** (Digitaal Vlaanderen `GRB:ADP` + `GRB:GBG` + local OSMnx street edges):
   - `grb_facade_width_m`: street-facing frontage of the building/parcel (m)
   - `grb_parcel_width_m`: parcel width parallel to the street frontage (m)
   - `grb_parcel_depth_m`: parcel depth perpendicular to the street frontage (m)
   - `grb_garden_orientation_deg`: compass bearing (0°=N, 90°=E, 180°=S, 270°=W) from
     building centroid toward the unbuilt rear-parcel / garden centroid
   - `grb_garden_orientation`: 8-point cardinal bucket (`N/NE/E/SE/S/SW/W/NW`)
   - `grb_garden_south_facing`: 1 if `grb_garden_orientation in {'S','SE','SW'}` else 0
   - `grb_unbuilt_area_m2`: unbuilt parcel area (`parcel - building`, m²)
   - Also refreshes & caches `(lat_r5, lon_r5)`-keyed GRB polygon attributes!

2. **Gewestplan Zoning** (`mercator.vlaanderen.be` WFS `lu:lu_gwp_gv`, EPSG:31370):
   - `fl_gewestplan_zone`: normalized zoning category (`woongebied`, `woongebied_cultureel`,
     `woonuitbreidingsgebied`, `park_groen`, `agrarisch`, `industrie_ambacht`,
     `recreatie`, `gemeenschapsvoorziening`, `overig`)
   - `fl_gewestplan_label`: official Dutch `svnaam` label from Gewestplan Gentse & Kanaalzone

3. **OVAM Soil Status** (`dov.vlaanderen.be` WFS `ovam:uitspraak_bodemonderzoeken`):
   - `fl_ovam_soil_status`: severity-ranked status (`no_record`, `clean_tested`,
     `contamination_no_action`, `investigation_needed`, `remediation_required`, `pending`)
   - `fl_ovam_soil_label`: raw Dutch `uitspraak` verdict
   - `fl_ovam_risico_inrichting`: 1 if parcel is flagged as a historical risk site

Outputs:
  - `external_data/flanders/wave3/gewestplan_ghent.geojson`
  - `external_data/flanders/wave3/ovam_ghent.geojson`
  - `external_data/flanders/wave3/grb_geometry_and_legal.parquet` (keyed on `lat_r5, lon_r5`)
  - Updates `external_data/flanders/ghent_coord_enrichment.parquet` in place (keyed join!)

Usage:
    .venv-api/bin/python -u src/fetch_flanders_wave3_geometry_legal.py
"""

from __future__ import annotations

import io
import json
import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import requests
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import nearest_points
from shapely.strtree import STRtree

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[1]
FLANDERS_DIR = BASE_DIR / "external_data" / "flanders"
W3_DIR = FLANDERS_DIR / "wave3"
W3_DIR.mkdir(parents=True, exist_ok=True)

ENR_PATH = FLANDERS_DIR / "ghent_coord_enrichment.parquet"
W3_PARQUET = W3_DIR / "grb_geometry_and_legal.parquet"
ROAD_GRAPH_PATH = BASE_DIR / "external_data" / "ghent_region_network.graphml"

GHENT_BBOX_31370 = (94000, 184000, 117000, 207000)

CARDINALS_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def bearing_to_cardinal(deg: float | None) -> str | None:
    if deg is None or not math.isfinite(deg):
        return None
    idx = int(((deg % 360.0) + 22.5) // 45.0) % 8
    return CARDINALS_8[idx]


def normalize_gewestplan_zone(svnaam: str | None) -> str:
    if not svnaam or not isinstance(svnaam, str):
        return "unknown"
    s = svnaam.lower().strip()
    if "woongebied met culture" in s or "woongebieden met culture" in s or "cultureel, historische" in s or "culturele, historische" in s:
        return "woongebied_cultureel"
    if "woonuitbreiding" in s:
        return "woonuitbreidingsgebied"
    if "woonpark" in s:
        return "woonpark"
    if "woongebied" in s:
        return "woongebied"
    if "parkgebied" in s or "natuur" in s or "groen" in s or "bos" in s or "buffer" in s:
        return "park_groen"
    if "agrarisch" in s or "landbouw" in s:
        return "agrarisch"
    if "industrie" in s or "ambacht" in s or "kmo" in s or "bedrijv" in s:
        return "industrie_ambacht"
    if "recreatie" in s or "dagrecreatie" in s or "verblijfsrecreatie" in s:
        return "recreatie"
    if "gemeenschapsvoorziening" in s or "openbaar nut" in s:
        return "gemeenschapsvoorziening"
    if "waterweg" in s:
        return "waterweg"
    return "overig"


OVAM_SEVERITY_ORDER = {
    "remediation_required": 5,
    "investigation_needed": 4,
    "pending": 3,
    "contamination_no_action": 2,
    "clean_tested": 1,
    "no_record": 0,
}


def classify_ovam_uitspraak(text: str | None) -> str:
    if not text or not isinstance(text, str):
        return "no_record"
    s = text.lower()
    if "vraagt verder onderzoek" in s or "sanering" in s and "geen verder" not in s:
        return "remediation_required"
    if "bodemonderzoek nodig" in s or "oriënterend" in s:
        return "investigation_needed"
    if "nog niet verwerkt" in s or "lopend" in s:
        return "pending"
    if "geen verder onderzoek" in s or "vraagt geen" in s:
        return "contamination_no_action"
    if "ontdekte geen bodemverontreiniging" in s or "geen verontreiniging" in s:
        return "clean_tested"
    return "pending"


def _project_extent(geom, origin_xy: tuple[float, float], unit_vec: tuple[float, float]) -> float:
    """Span (max - min) of all exterior coordinates of `geom` projected onto `unit_vec`."""
    ox0, oy0 = origin_xy
    ux, uy = unit_vec
    coords = []
    if geom is None or geom.is_empty:
        return float("nan")
    if geom.geom_type == "Polygon":
        coords = list(geom.exterior.coords)
    elif geom.geom_type == "MultiPolygon":
        for p in geom.geoms:
            coords.extend(list(p.exterior.coords))
    else:
        return float("nan")
    if len(coords) < 3:
        return float("nan")
    xs = np.fromiter((c[0] - ox0 for c in coords), dtype=np.float64)
    ys = np.fromiter((c[1] - oy0 for c in coords), dtype=np.float64)
    proj = xs * ux + ys * uy
    return float(proj.max() - proj.min())


def compute_parcel_geometry_metrics(
    parcel_geom,
    bldg_geom,
    road_geom=None,
) -> dict[str, Any]:
    """Pure, deterministic geometry extractor in Belgian Lambert-72 (meters).

    Given a parcel polygon (`GRB:ADP`), building footprint (`GRB:GBG`), and optional
    nearest road LineString:
      - Determines the street-facing tangent vector `t` (unit) and inward normal `n`
        pointing from the road into the parcel.
      - Projects building and parcel onto `(t, n)` to get facade width, parcel width,
        and parcel depth.
      - Computes the rear unbuilt garden polygon `parcel.difference(building)`, takes
        the largest unbuilt lobe (or centroid vector from building centroid to unbuilt
        centroid), and derives compass bearing (0°=N, 90°=E, 180°=S, 270°=W).
    """
    res: dict[str, Any] = {
        "grb_facade_width_m": np.nan,
        "grb_parcel_width_m": np.nan,
        "grb_parcel_depth_m": np.nan,
        "grb_garden_orientation_deg": np.nan,
        "grb_garden_orientation": None,
        "grb_garden_south_facing": np.nan,
        "grb_unbuilt_area_m2": np.nan,
    }

    ref_geom = parcel_geom if (parcel_geom is not None and not parcel_geom.is_empty) else bldg_geom
    if ref_geom is None or ref_geom.is_empty:
        return res

    ref_c = ref_geom.centroid
    b_c = bldg_geom.centroid if (bldg_geom is not None and not bldg_geom.is_empty) else ref_c

    # 1. Determine street tangent & inward normal
    tx, ty = np.nan, np.nan
    nx, ny = np.nan, np.nan

    if road_geom is not None and not road_geom.is_empty:
        try:
            p_on_road, _ = nearest_points(road_geom, b_c)
            dx = b_c.x - p_on_road.x
            dy = b_c.y - p_on_road.y
            norm = math.hypot(dx, dy)
            if norm > 0.2:
                # Normal points from street into the building/parcel
                nx, ny = dx / norm, dy / norm
                # Tangent is perpendicular to normal
                tx, ty = -ny, nx
        except Exception:
            pass

    # Fallback: use minimum rotated rectangle of parcel/building (shorter side = frontage)
    if not math.isfinite(tx):
        try:
            mrr = ref_geom.minimum_rotated_rectangle
            if mrr.geom_type == "Polygon":
                ring = list(mrr.exterior.coords)
                if len(ring) >= 4:
                    e1 = (ring[1][0] - ring[0][0], ring[1][1] - ring[0][1])
                    e2 = (ring[2][0] - ring[1][0], ring[2][1] - ring[1][1])
                    l1 = math.hypot(*e1)
                    l2 = math.hypot(*e2)
                    if l1 > 0.1 and l2 > 0.1:
                        # Shorter edge is frontage (tangent), longer edge is depth (normal)
                        if l1 <= l2:
                            tx, ty = e1[0] / l1, e1[1] / l1
                            nx, ny = e2[0] / l2, e2[1] / l2
                        else:
                            tx, ty = e2[0] / l2, e2[1] / l2
                            nx, ny = e1[0] / l1, e1[1] / l1
        except Exception:
            pass

    if math.isfinite(tx):
        origin = (ref_c.x, ref_c.y)
        if parcel_geom is not None and not parcel_geom.is_empty:
            pw = _project_extent(parcel_geom, origin, (tx, ty))
            pd_ = _project_extent(parcel_geom, origin, (nx, ny))
            if math.isfinite(pw) and 1.5 <= pw <= 250.0:
                res["grb_parcel_width_m"] = round(pw, 2)
            if math.isfinite(pd_) and 2.0 <= pd_ <= 400.0:
                res["grb_parcel_depth_m"] = round(pd_, 2)

        if bldg_geom is not None and not bldg_geom.is_empty:
            fw = _project_extent(bldg_geom, (b_c.x, b_c.y), (tx, ty))
            if math.isfinite(fw) and 1.5 <= fw <= 150.0:
                res["grb_facade_width_m"] = round(fw, 2)
        elif math.isfinite(res["grb_parcel_width_m"]):
            res["grb_facade_width_m"] = res["grb_parcel_width_m"]

    # 2. Rear garden / unbuilt parcel orientation
    if parcel_geom is not None and not parcel_geom.is_empty and bldg_geom is not None and not bldg_geom.is_empty:
        try:
            unbuilt = parcel_geom.difference(bldg_geom)
            unbuilt_area = float(unbuilt.area) if not unbuilt.is_empty else 0.0
            res["grb_unbuilt_area_m2"] = round(max(0.0, unbuilt_area), 1)

            if unbuilt_area >= 4.0:
                # Choose the rear-most significant polygon lobe (aligned with inward normal `n` if known)
                parts = []
                if unbuilt.geom_type == "Polygon":
                    parts = [unbuilt]
                elif unbuilt.geom_type in ("MultiPolygon", "GeometryCollection"):
                    parts = [g for g in unbuilt.geoms if g.geom_type == "Polygon" and g.area >= 3.0]

                chosen = None
                if parts:
                    if math.isfinite(nx):
                        # Prefer lobes behind the building (positive dot product with inward normal)
                        rear_parts = [
                            p for p in parts
                            if ((p.centroid.x - b_c.x) * nx + (p.centroid.y - b_c.y) * ny) > 0.0
                        ]
                        pool = rear_parts if rear_parts else parts
                        chosen = max(pool, key=lambda p: p.area)
                    else:
                        chosen = max(parts, key=lambda p: p.area)

                target_pt = chosen.centroid if chosen is not None else unbuilt.centroid
                vx = target_pt.x - b_c.x
                vy = target_pt.y - b_c.y
                if math.hypot(vx, vy) >= 0.5:
                    # Compass bearing: 0° = North (+Y), 90° = East (+X), 180° = South (-Y), 270° = West (-X)
                    deg = (math.degrees(math.atan2(vx, vy)) + 360.0) % 360.0
                    card = bearing_to_cardinal(deg)
                    res["grb_garden_orientation_deg"] = round(deg, 1)
                    res["grb_garden_orientation"] = card
                    res["grb_garden_south_facing"] = 1.0 if card in ("S", "SE", "SW") else 0.0
        except Exception:
            pass

    # Fallback orientation: if building fills whole parcel (no garden), use inward normal from street
    if res["grb_garden_orientation"] is None and math.isfinite(nx):
        deg = (math.degrees(math.atan2(nx, ny)) + 360.0) % 360.0
        card = bearing_to_cardinal(deg)
        res["grb_garden_orientation_deg"] = round(deg, 1)
        res["grb_garden_orientation"] = card
        res["grb_garden_south_facing"] = 1.0 if card in ("S", "SE", "SW") else 0.0

    return res


def _load_road_tree() -> tuple[STRtree | None, list[LineString]]:
    """Build a fast STRtree of Ghent street centerlines in EPSG:31370 from local OSMnx graph."""
    if not ROAD_GRAPH_PATH.exists():
        print("  [warn] Road graph missing; falling back to MRR orientation", flush=True)
        return None, []
    t0 = time.perf_counter()
    G = ox.load_graphml(ROAD_GRAPH_PATH)
    edges_gdf = ox.graph_to_gdfs(G, nodes=False, edges=True)
    if edges_gdf.crs is None:
        edges_gdf = edges_gdf.set_crs(epsg=4326)
    edges_31370 = edges_gdf.to_crs(epsg=31370)
    lines = [g for g in edges_31370.geometry if g is not None and not g.is_empty]
    tree = STRtree(lines)
    print(f"  Loaded {len(lines):,} road segments into STRtree in {time.perf_counter()-t0:.2f}s", flush=True)
    return tree, lines


def fetch_gewestplan_layer() -> gpd.GeoDataFrame:
    """Download Mercator Gewestplan (`lu:lu_gwp_gv`) for Ghent in EPSG:31370."""
    dest = W3_DIR / "gewestplan_ghent.geojson"
    if dest.exists() and dest.stat().st_size > 1000:
        gdf = gpd.read_file(dest)
        if gdf.crs is None or gdf.crs.to_epsg() != 31370:
            gdf = gdf.to_crs(epsg=31370)
        print(f"  [cached] Gewestplan Ghent: {len(gdf):,} polygons", flush=True)
        return gdf

    t0 = time.perf_counter()
    x0, y0, x1, y1 = GHENT_BBOX_31370
    url = "https://www.mercator.vlaanderen.be/raadpleegdienstenmercatorpubliek/wfs"
    all_features: list[dict] = []
    start = 0
    page_size = 1000
    while True:
        params = {
            "service": "WFS",
            "version": "2.0.0",
            "request": "GetFeature",
            "typeNames": "lu:lu_gwp_gv",
            "bbox": f"{x0},{y0},{x1},{y1},EPSG:31370",
            "srsName": "EPSG:31370",
            "outputFormat": "application/json",
            "count": page_size,
            "startIndex": start,
        }
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        js = r.json()
        feats = js.get("features", [])
        if not feats:
            break
        all_features.extend(feats)
        if len(feats) < page_size:
            break
        start += page_size

    fc = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:31370"}}, "features": all_features}
    dest.write_text(json.dumps(fc), encoding="utf-8")
    gdf = gpd.read_file(dest)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=31370)
    elif gdf.crs.to_epsg() != 31370:
        gdf = gdf.to_crs(epsg=31370)
    print(f"  [fetched] Gewestplan Ghent: {len(gdf):,} polygons in {time.perf_counter()-t0:.1f}s", flush=True)
    return gdf


def fetch_ovam_layer() -> gpd.GeoDataFrame:
    """Download OVAM `uitspraak_bodemonderzoeken` for Ghent in EPSG:31370 (paged WFS)."""
    dest = W3_DIR / "ovam_ghent.geojson"
    if dest.exists() and dest.stat().st_size > 1000:
        gdf = gpd.read_file(dest)
        if gdf.crs is None or gdf.crs.to_epsg() != 31370:
            gdf = gdf.to_crs(epsg=31370)
        print(f"  [cached] OVAM soil verdicts Ghent: {len(gdf):,} polygons", flush=True)
        return gdf

    t0 = time.perf_counter()
    x0, y0, x1, y1 = GHENT_BBOX_31370
    url = "https://www.dov.vlaanderen.be/geoserver/ovam/wfs"
    all_features: list[dict] = []
    start = 0
    page_size = 5000
    while True:
        params = {
            "service": "WFS",
            "version": "2.0.0",
            "request": "GetFeature",
            "typeNames": "ovam:uitspraak_bodemonderzoeken",
            "bbox": f"{x0},{y0},{x1},{y1},EPSG:31370",
            "srsName": "EPSG:31370",
            "outputFormat": "application/json",
            "propertyName": "uitspraak,risico_inrichting,bodeminfo,geom",
            "count": page_size,
            "startIndex": start,
        }
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        js = r.json()
        feats = js.get("features", [])
        if not feats:
            break
        all_features.extend(feats)
        print(f"    OVAM page start={start}: +{len(feats)} (total {len(all_features):,})", flush=True)
        if len(feats) < page_size:
            break
        start += page_size

    fc = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:31370"}}, "features": all_features}
    dest.write_text(json.dumps(fc), encoding="utf-8")
    gdf = gpd.read_file(dest)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=31370)
    elif gdf.crs.to_epsg() != 31370:
        gdf = gdf.to_crs(epsg=31370)
    print(f"  [fetched] OVAM soil verdicts Ghent: {len(gdf):,} polygons in {time.perf_counter()-t0:.1f}s", flush=True)
    return gdf


def fetch_grb_geometry_for_coords(
    pts_31370: gpd.GeoDataFrame,
    road_tree: STRtree | None,
    road_lines: list[LineString],
) -> pd.DataFrame:
    """Query GRB ADP + GBG across populated 600m tiles and compute parcel geometry metrics."""
    xs = pts_31370.geometry.x.to_numpy()
    ys = pts_31370.geometry.y.to_numpy()
    tile_size = 600.0
    tx = np.floor(xs / tile_size).astype(int)
    ty = np.floor(ys / tile_size).astype(int)
    tile_keys = sorted(set(zip(tx, ty)))
    print(f"  Querying GRB:ADP + GRB:GBG across {len(tile_keys)} populated 600m tiles...", flush=True)

    tile_to_idx: dict[tuple[int, int], list[int]] = {}
    for i, tk in enumerate(zip(tx, ty)):
        tile_to_idx.setdefault(tk, []).append(i)

    def _fetch_tile(tile: tuple[int, int]) -> dict[str, Any]:
        ix, iy = tile
        x0, y0 = ix * tile_size - 30, iy * tile_size - 30
        x1, y1 = (ix + 1) * tile_size + 30, (iy + 1) * tile_size + 30
        bbox = f"{x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f},EPSG:31370"
        out_t: dict[str, Any] = {"tile": tile, "adp": None, "gbg": None}
        for key, tn in (("adp", "GRB:ADP"), ("gbg", "GRB:GBG")):
            url = (
                "https://geo.api.vlaanderen.be/GRB/wfs"
                f"?service=WFS&version=2.0.0&request=GetFeature&typeNames={tn}"
                f"&bbox={bbox}&outputFormat=application/json&count=2500"
            )
            for attempt in range(3):
                try:
                    r = requests.get(url, timeout=25)
                    if r.status_code == 200 and len(r.content) > 80:
                        gdf = gpd.read_file(io.BytesIO(r.content))
                        if len(gdf) > 0:
                            if gdf.crs is None:
                                gdf = gdf.set_crs(epsg=31370)
                            elif gdf.crs.to_epsg() != 31370:
                                gdf = gdf.to_crs(epsg=31370)
                            out_t[key] = gdf[["geometry"]].copy()
                    break
                except Exception:
                    time.sleep(0.5 * (attempt + 1))
        return out_t

    n = len(pts_31370)
    cols_num = {
        "grb_facade_width_m": np.full(n, np.nan, dtype=np.float32),
        "grb_parcel_width_m": np.full(n, np.nan, dtype=np.float32),
        "grb_parcel_depth_m": np.full(n, np.nan, dtype=np.float32),
        "grb_garden_orientation_deg": np.full(n, np.nan, dtype=np.float32),
        "grb_garden_south_facing": np.full(n, np.nan, dtype=np.float32),
        "grb_unbuilt_area_m2": np.full(n, np.nan, dtype=np.float32),
    }
    orient_str = np.full(n, None, dtype=object)

    t0 = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_fetch_tile, tk): tk for tk in tile_keys}
        for fut in as_completed(futs):
            done += 1
            rt = fut.result()
            idxs = tile_to_idx[rt["tile"]]
            sub_pts = pts_31370.iloc[idxs]

            adp = rt["adp"]
            gbg = rt["gbg"]

            # Match each point to its parcel (within first, fallback nearest <=15m)
            parcel_by_i: dict[int, Any] = {}
            if adp is not None and len(adp) > 0:
                j_in = gpd.sjoin(sub_pts[["geometry"]], adp, how="left", predicate="within")
                j_in = j_in[~j_in.index.duplicated(keep="first")]
                missing_idxs = []
                for orig_i, r_idx in zip(idxs, j_in["index_right"].to_numpy()):
                    if pd.notna(r_idx):
                        parcel_by_i[orig_i] = adp.geometry.iloc[int(r_idx)]
                    else:
                        missing_idxs.append(orig_i)
                if missing_idxs:
                    j_near = gpd.sjoin_nearest(
                        pts_31370.iloc[missing_idxs][["geometry"]],
                        adp,
                        how="left",
                        max_distance=15.0,
                    )
                    j_near = j_near[~j_near.index.duplicated(keep="first")]
                    for orig_i, r_idx in zip(missing_idxs, j_near["index_right"].to_numpy()):
                        if pd.notna(r_idx):
                            parcel_by_i[orig_i] = adp.geometry.iloc[int(r_idx)]

            # Match each point to nearest building footprint within 25m
            bldg_by_i: dict[int, Any] = {}
            if gbg is not None and len(gbg) > 0:
                j_b = gpd.sjoin_nearest(sub_pts[["geometry"]], gbg, how="left", max_distance=25.0)
                j_b = j_b[~j_b.index.duplicated(keep="first")]
                for orig_i, r_idx in zip(idxs, j_b["index_right"].to_numpy()):
                    if pd.notna(r_idx):
                        bldg_by_i[orig_i] = gbg.geometry.iloc[int(r_idx)]

            for orig_i in idxs:
                p_geom = parcel_by_i.get(orig_i)
                b_geom = bldg_by_i.get(orig_i)
                if p_geom is None and b_geom is None:
                    continue

                road_geom = None
                if road_tree is not None:
                    pt = pts_31370.geometry.iloc[orig_i]
                    nearest_idx = road_tree.nearest(pt)
                    cand_road = road_lines[int(nearest_idx)]
                    if cand_road.distance(pt) <= 80.0:
                        road_geom = cand_road

                m = compute_parcel_geometry_metrics(p_geom, b_geom, road_geom)
                for k, arr in cols_num.items():
                    v = m[k]
                    if v is not None and math.isfinite(v):
                        arr[orig_i] = float(v)
                orient_str[orig_i] = m["grb_garden_orientation"]

            if done % 40 == 0 or done == len(tile_keys):
                cov_f = float(np.isfinite(cols_num["grb_facade_width_m"]).mean() * 100)
                cov_o = float(pd.notna(orient_str).mean() * 100)
                print(
                    f"    GRB geometry progress: {done}/{len(tile_keys)} tiles "
                    f"({time.perf_counter()-t0:.1f}s) | facade={cov_f:.1f}% orient={cov_o:.1f}%",
                    flush=True,
                )

    out = pd.DataFrame(cols_num)
    out["grb_garden_orientation"] = orient_str
    return out


def enrich_legal_layers(
    pts_31370: gpd.GeoDataFrame,
    gwp: gpd.GeoDataFrame,
    ovam: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Spatially join Gewestplan zoning and OVAM soil verdicts onto points."""
    n = len(pts_31370)
    out = pd.DataFrame(index=range(n))

    # 1. Gewestplan
    if len(gwp) > 0:
        j_gwp = gpd.sjoin(pts_31370[["geometry"]], gwp[["svnaam", "geometry"]], how="left", predicate="within")
        j_gwp = j_gwp[~j_gwp.index.duplicated(keep="first")]
        sv = j_gwp["svnaam"].reindex(range(n))
        # Nearest fallback within 30m for boundary points
        miss = sv.isna()
        if miss.any():
            j_near = gpd.sjoin_nearest(
                pts_31370.loc[miss, ["geometry"]],
                gwp[["svnaam", "geometry"]],
                how="left",
                max_distance=30.0,
            )
            j_near = j_near[~j_near.index.duplicated(keep="first")]
            sv.loc[j_near.index] = j_near["svnaam"].to_numpy()
        out["fl_gewestplan_label"] = sv.astype(object)
        out["fl_gewestplan_zone"] = sv.map(normalize_gewestplan_zone).astype(object)
    else:
        out["fl_gewestplan_label"] = None
        out["fl_gewestplan_zone"] = "unknown"

    # 2. OVAM soil status (take highest-severity verdict if multiple polygons cover a parcel)
    if len(ovam) > 0:
        ov = ovam[["uitspraak", "risico_inrichting", "geometry"]].copy()
        ov["_status"] = ov["uitspraak"].map(classify_ovam_uitspraak)
        ov["_sev"] = ov["_status"].map(OVAM_SEVERITY_ORDER).fillna(0).astype(int)
        j_ov = gpd.sjoin(pts_31370[["geometry"]], ov, how="left", predicate="within")
        # Sort by severity descending per point index so worst status wins
        j_ov = j_ov.sort_values("_sev", ascending=False)
        j_ov = j_ov[~j_ov.index.duplicated(keep="first")].reindex(range(n))
        out["fl_ovam_soil_status"] = j_ov["_status"].fillna("no_record").astype(object)
        out["fl_ovam_soil_label"] = j_ov["uitspraak"].astype(object)
        out["fl_ovam_risico_inrichting"] = (
            j_ov["risico_inrichting"].fillna(False).astype(bool).astype(np.int8)
        )
    else:
        out["fl_ovam_soil_status"] = "no_record"
        out["fl_ovam_soil_label"] = None
        out["fl_ovam_risico_inrichting"] = np.int8(0)

    return out


def main() -> None:
    t0 = time.perf_counter()
    if not ENR_PATH.exists():
        raise FileNotFoundError(f"Missing {ENR_PATH}")

    enr = pd.read_parquet(ENR_PATH)
    print(f"Loaded {ENR_PATH.name}: {enr.shape[0]:,} coords × {enr.shape[1]} cols", flush=True)

    pts_4326 = gpd.GeoDataFrame(
        enr[["lat_r5", "lon_r5"]].reset_index(drop=True),
        geometry=gpd.points_from_xy(enr["lon_r5"], enr["lat_r5"]),
        crs=4326,
    )
    pts_31370 = pts_4326.to_crs(epsg=31370)

    print("\n[1/3] Fetching Gewestplan & OVAM legal layers...", flush=True)
    gwp = fetch_gewestplan_layer()
    ovam = fetch_ovam_layer()
    legal_df = enrich_legal_layers(pts_31370, gwp, ovam)
    print("  Gewestplan zones:", legal_df["fl_gewestplan_zone"].value_counts().head(8).to_dict(), flush=True)
    print("  OVAM soil status:", legal_df["fl_ovam_soil_status"].value_counts().to_dict(), flush=True)

    print("\n[2/3] Computing GRB parcel geometry (facade width, depth, garden orientation)...", flush=True)
    road_tree, road_lines = _load_road_tree()
    geom_df = fetch_grb_geometry_for_coords(pts_31370, road_tree, road_lines)

    w3 = pd.concat(
        [
            enr[["lat_r5", "lon_r5"]].reset_index(drop=True),
            geom_df.reset_index(drop=True),
            legal_df.reset_index(drop=True),
        ],
        axis=1,
    )
    w3.to_parquet(W3_PARQUET, index=False)
    print(f"\n[3/3] Saved {W3_PARQUET} ({len(w3):,} × {w3.shape[1]})", flush=True)

    # Keyed merge back into ghent_coord_enrichment.parquet (never positional!)
    new_cols = [c for c in w3.columns if c not in ("lat_r5", "lon_r5")]
    base = enr.drop(columns=[c for c in new_cols if c in enr.columns])
    merged = base.merge(w3, on=["lat_r5", "lon_r5"], how="left", validate="one_to_one")
    tmp = ENR_PATH.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp, index=False)
    os.replace(tmp, ENR_PATH)

    print(f"\nUpdated {ENR_PATH.name}: {merged.shape[0]:,} × {merged.shape[1]} in {time.perf_counter()-t0:.1f}s")
    for col in [
        "grb_facade_width_m",
        "grb_parcel_width_m",
        "grb_parcel_depth_m",
        "grb_garden_orientation",
        "grb_garden_south_facing",
        "fl_gewestplan_zone",
        "fl_ovam_soil_status",
    ]:
        cov = merged[col].notna().mean() * 100
        if pd.api.types.is_numeric_dtype(merged[col]):
            print(f"  {col}: coverage={cov:.1f}%, median={merged[col].median():.2f}")
        else:
            print(f"  {col}: coverage={cov:.1f}%, top={merged[col].value_counts().head(4).to_dict()}")


if __name__ == "__main__":
    main()
