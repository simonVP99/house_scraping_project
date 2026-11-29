"""Issue #30 — Build the Off-Market Ghent Address Autocomplete & Parcel Context SQLite DB.

Ingests all official `InGebruik` addresses in Ghent (postcodes 9000–9052) from the
Flemish Adressenregister WFS (`geo.api.vlaanderen.be/Adressenregister/wfs`), joins
each address with:
  - WGS84 `(lat, lon)` + Belgian Lambert-72 `(x_31370, y_31370)`
  - Ghent neighbourhood (`stadswijken-gent`) & Statbel sector
  - Official Flemish/Gent environmental & legal layers from local rasters/GeoJSONs:
    - Mobiscore (`mobiscore_ghent.tif`)
    - Gewestplan zoning (`wave3/gewestplan_ghent.geojson`)
    - OVAM soil verdict (`wave3/ovam_ghent.geojson`)
    - Heritage / Protected Monument / Townscape (`oe_bes_monument.geojson`, `oe_vast_be.geojson`, `oe_bes_sd_gezicht.geojson`)
    - LEZ / Kotzone / Parking zone / Noise Lden (`gent_*.geojson`)
  - Nearest historical Immoweb listing match from `outputs/property_data_full.parquet`
    (exact normalized `postal|street|house_number` match, capturing last scraped specs
    & property_id so previously listed homes pre-fill with real history!)

Outputs:
  `external_data/flanders/ghent_addresses.sqlite` (~20-28 MB, read-only SQLite with
  FTS5 `unicode61 remove_diacritics 2` index -> <10 ms autocomplete, ~5 MB RAM on VPS Lite!).

Usage:
    .venv-api/bin/python -u src/build_ghent_address_index.py
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import unicodedata
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from PIL import Image
from pyproj import Transformer
from shapely.geometry import Point

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[1]
FLANDERS_DIR = BASE_DIR / "external_data" / "flanders"
W3_DIR = FLANDERS_DIR / "wave3"
RAW_CACHE = W3_DIR / "adressenregister_gent_raw.parquet"
DB_OUT = FLANDERS_DIR / "ghent_addresses.sqlite"

GHENT_POSTCODES = ("9000", "9030", "9031", "9032", "9040", "9041", "9042", "9050", "9051", "9052")

# Reuse normalizers from wave3 script
import sys
if str(BASE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "src"))
from fetch_flanders_wave3_geometry_legal import (
    OVAM_SEVERITY_ORDER,
    classify_ovam_uitspraak,
    normalize_gewestplan_zone,
)


def normalize_text(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    raw = unicodedata.normalize("NFKD", str(s))
    ascii_s = raw.encode("ascii", "ignore").decode("ascii").lower().strip()
    return re.sub(r"[^a-z0-9]+", " ", ascii_s).strip()


def normalize_house_num(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    cleaned = re.sub(r"\s+", "", str(s).strip().lower())
    return cleaned


def make_addr_key(postal: Any, street: Any, house_number: Any) -> str:
    p = str(postal or "").strip()
    st = re.sub(r"[^a-z0-9]", "", normalize_text(street))
    hn = normalize_house_num(house_number)
    if not p or not st or not hn:
        return ""
    return f"{p}|{st}|{hn}"


def fetch_adressenregister_gent() -> pd.DataFrame:
    """Download all active (`InGebruik`) Ghent addresses via paged WFS per postcode in parallel."""
    if RAW_CACHE.exists() and RAW_CACHE.stat().st_size > 100_000:
        df = pd.read_parquet(RAW_CACHE)
        print(f"  [cached] Adressenregister Ghent: {len(df):,} rows", flush=True)
        return df

    url = "https://geo.api.vlaanderen.be/Adressenregister/wfs"
    page_size = 5000

    def _fetch_postcode(pc: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        start = 0
        while True:
            params = {
                "service": "WFS",
                "version": "2.0.0",
                "request": "GetFeature",
                "typeNames": "Adressenregister:Adres",
                "CQL_FILTER": f"PostinfoObjectId='{pc}' AND AdresStatus='InGebruik'",
                "outputFormat": "application/json",
                "count": page_size,
                "startIndex": start,
            }
            feats = []
            for attempt in range(4):
                try:
                    r = requests.get(url, params=params, timeout=60)
                    r.raise_for_status()
                    js = r.json()
                    feats = js.get("features", [])
                    break
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError(f"Adressenregister failed pc={pc} start={start}: {exc}") from exc
                    time.sleep(1.0 * (attempt + 1))

            if not feats:
                break
            for f in feats:
                props = f.get("properties") or {}
                geom = f.get("geometry") or {}
                coords = geom.get("coordinates") or [None, None]
                if not isinstance(coords, list) or len(coords) < 2 or coords[0] is None:
                    continue
                rows.append({
                    "object_id": int(props.get("ObjectId") or 0),
                    "street": str(props.get("Straatnaam") or "").strip(),
                    "house_number": str(props.get("Huisnummer") or "").strip(),
                    "box": str(props.get("Busnummer") or "").strip() or None,
                    "postal_code": str(props.get("PostinfoObjectId") or pc).strip(),
                    "full_address": str(props.get("VolledigAdres") or "").strip(),
                    "x_31370": float(coords[0]),
                    "y_31370": float(coords[1]),
                })
            if len(feats) < page_size:
                break
            start += page_size
        return rows

    t0 = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(_fetch_postcode, pc): pc for pc in GHENT_POSTCODES}
        for fut in as_completed(futs):
            pc = futs[fut]
            pc_rows = fut.result()
            all_rows.extend(pc_rows)
            print(f"    postcode {pc}: {len(pc_rows):,} addresses ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    # Deduplicate by (postal_code, street, house_number, box) keeping first
    df = df.drop_duplicates(subset=["postal_code", "street", "house_number", "box"]).reset_index(drop=True)
    # Transform EPSG:31370 -> WGS84 (lat, lon)
    tr = Transformer.from_crs(31370, 4326, always_xy=True)
    lons, lats = tr.transform(df["x_31370"].to_numpy(), df["y_31370"].to_numpy())
    df["lat"] = np.round(lats, 6)
    df["lon"] = np.round(lons, 6)

    W3_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_CACHE, index=False)
    print(f"  [fetched] Total unique Ghent addresses: {len(df):,} in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def _sample_mobiscore_tif(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    tif = FLANDERS_DIR / "mobiscore_ghent.tif"
    if not tif.exists():
        return np.full(len(xs), np.nan, dtype=np.float32)
    img = Image.open(tif)
    arr = np.asarray(img, dtype=np.float32)
    tags = img.tag_v2
    if 34264 in tags:
        m = tags[34264]
        sx, x0 = float(m[0]), float(m[3])
        sy, y0 = float(abs(m[5])), float(m[7])
    else:
        sx, sy = float(tags[33550][0]), float(tags[33550][1])
        tp = tags[33922]
        x0, y0 = float(tp[3]), float(tp[4])
    cols = np.floor((xs - x0) / sx).astype(int)
    rows = np.floor((y0 - ys) / sy).astype(int)
    h, w = arr.shape[:2]
    ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    out = np.full(len(xs), np.nan, dtype=np.float32)
    if arr.ndim == 2:
        out[ok] = arr[rows[ok], cols[ok]]
    else:
        out[ok] = arr[rows[ok], cols[ok], 0]
    out = np.where((out >= 0) & (out <= 10.5), out, np.nan)
    return np.round(out, 2)


def build_building_level_table(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group multi-box apartment addresses onto their parent building address while keeping
    per-box unit counts so autocomplete stays crisp (1 entry per street+number, showing
    `N units` for apartment buildings, plus exact box search support)."""
    df = raw_df.copy()
    df["addr_key"] = [
        make_addr_key(p, s, h)
        for p, s, h in zip(df["postal_code"], df["street"], df["house_number"])
    ]
    df = df[df["addr_key"] != ""].reset_index(drop=True)

    # Count units per building address (postal|street|house_number)
    unit_counts = df.groupby("addr_key").size().rename("unit_count")

    # Collapse to building-level primary row (prefer row without box, else first)
    df["_has_box"] = df["box"].notna().astype(int)
    bldg = (
        df.sort_values(["addr_key", "_has_box", "box"], na_position="first")
        .drop_duplicates("addr_key", keep="first")
        .drop(columns=["_has_box"])
        .copy()
    )
    bldg["unit_count"] = bldg["addr_key"].map(unit_counts).astype(int)
    # Clean full_address without box suffix for building-level display
    bldg["display_address"] = (
        bldg["street"] + " " + bldg["house_number"] + ", " + bldg["postal_code"] + " Gent"
    )
    bldg["search_text"] = (
        bldg["street"].map(normalize_text)
        + " "
        + bldg["house_number"].map(normalize_house_num)
        + " "
        + bldg["postal_code"].astype(str)
        + " gent"
    )
    bldg = bldg.reset_index(drop=True)
    return bldg, df


def attach_context_layers(bldg: pd.DataFrame) -> pd.DataFrame:
    """Attach neighbourhood, Mobiscore, Gewestplan, OVAM, Heritage, LEZ, and historical Immoweb match."""
    t0 = time.perf_counter()
    n = len(bldg)
    xs = bldg["x_31370"].to_numpy(dtype=np.float64)
    ys = bldg["y_31370"].to_numpy(dtype=np.float64)
    pts = gpd.GeoDataFrame(
        {"idx": np.arange(n)},
        geometry=gpd.points_from_xy(xs, ys),
        crs=31370,
    )

    # 1. Mobiscore raster (instant vectorized)
    bldg["mobiscore"] = _sample_mobiscore_tif(xs, ys)

    # 2. Neighbourhood from Stadswijken Gent (CSV with GeoJSON `Geometry` column)
    wijk_csv = BASE_DIR / "external_data" / "stadswijken-gent.csv"
    nbh = pd.Series([None] * n, dtype=object)
    if wijk_csv.exists():
        try:
            wdf = pd.read_csv(wijk_csv, sep=";")
            shape_col = next((c for c in wdf.columns if c.lower() in ("geometry", "geo shape") or "geom" in c.lower()), None)
            name_col = next((c for c in wdf.columns if c.lower() == "wijk"), None) or next((c for c in wdf.columns if c.lower() == "naam"), None)
            if shape_col and name_col:
                from shapely.geometry import shape as shp_shape
                geoms = []
                names = []
                for _, row in wdf.iterrows():
                    raw_g = row.get(shape_col)
                    if pd.isna(raw_g):
                        continue
                    try:
                        geoms.append(shp_shape(json.loads(str(raw_g))))
                        names.append(str(row[name_col]).strip())
                    except Exception:
                        continue
                wgdf = gpd.GeoDataFrame({"wijk": names}, geometry=geoms, crs=4326).to_crs(31370)
                j = gpd.sjoin(pts[["geometry"]], wgdf, how="left", predicate="within")
                j = j[~j.index.duplicated(keep="first")]
                nbh = j["wijk"].reindex(range(n)).astype(object)
                # Nearest fallback within 150m for border addresses
                miss = nbh.isna()
                if miss.any():
                    jn = gpd.sjoin_nearest(pts.loc[miss, ["geometry"]], wgdf, how="left", max_distance=150.0)
                    jn = jn[~jn.index.duplicated(keep="first")]
                    nbh.loc[jn.index] = jn["wijk"].to_numpy()
                print(f"  Stadswijken matched: {nbh.notna().mean()*100:.1f}%", flush=True)
        except Exception as exc:
            print(f"  [warn] stadswijken join failed: {exc}", flush=True)
    bldg["neighbourhood"] = nbh.to_numpy()
    # Include neighbourhood in search_text so queries like 'sint amandsberg' work
    bldg["search_text"] = (
        bldg["street"].map(normalize_text)
        + " "
        + bldg["house_number"].map(normalize_house_num)
        + " "
        + bldg["postal_code"].astype(str)
        + " "
        + bldg["neighbourhood"].fillna("").map(normalize_text)
        + " gent"
    )

    # 3. Gewestplan
    gwp_p = W3_DIR / "gewestplan_ghent.geojson"
    if gwp_p.exists():
        gwp = gpd.read_file(gwp_p).to_crs(31370)
        j = gpd.sjoin(pts[["geometry"]], gwp[["svnaam", "geometry"]], how="left", predicate="within")
        j = j[~j.index.duplicated(keep="first")]
        sv = j["svnaam"].reindex(range(n))
        bldg["gewestplan_label"] = sv.astype(object).to_numpy()
        bldg["gewestplan_zone"] = sv.map(normalize_gewestplan_zone).astype(object).to_numpy()
    else:
        bldg["gewestplan_label"] = None
        bldg["gewestplan_zone"] = None

    # 4. OVAM soil status
    ovam_p = W3_DIR / "ovam_ghent.geojson"
    if ovam_p.exists():
        ov = gpd.read_file(ovam_p).to_crs(31370)[["uitspraak", "risico_inrichting", "geometry"]].copy()
        ov["_status"] = ov["uitspraak"].map(classify_ovam_uitspraak)
        ov["_sev"] = ov["_status"].map(OVAM_SEVERITY_ORDER).fillna(0).astype(int)
        j = gpd.sjoin(pts[["geometry"]], ov, how="left", predicate="within")
        j = j.sort_values("_sev", ascending=False)
        j = j[~j.index.duplicated(keep="first")].reindex(range(n))
        bldg["ovam_soil_status"] = j["_status"].fillna("no_record").astype(object).to_numpy()
        bldg["ovam_risico"] = j["risico_inrichting"].fillna(False).astype(bool).astype(int).to_numpy()
    else:
        bldg["ovam_soil_status"] = "no_record"
        bldg["ovam_risico"] = 0

    # 5. LEZ & Protected Monument / Heritage
    for fname, col_out in (
        ("gent_lage-emissie-zone-gent.geojson", "in_lez"),
        ("oe_bes_monument.geojson", "is_protected_monument"),
        ("oe_vast_be.geojson", "is_heritage_inventory"),
    ):
        fp = FLANDERS_DIR / fname
        if fp.exists():
            gdf = gpd.read_file(fp)
            if gdf.crs is None:
                gdf = gdf.set_crs(epsg=4326 if "gent_" in fname else 31370)
            gdf = gdf.to_crs(31370)
            j = gpd.sjoin(pts[["geometry"]], gdf[["geometry"]], how="left", predicate="within")
            j = j[~j.index.duplicated(keep="first")]
            bldg[col_out] = j["index_right"].notna().reindex(range(n), fill_value=False).astype(int).to_numpy()
        else:
            bldg[col_out] = 0

    # 6. Historical Immoweb listing match (latest scraped specs per normalized address key)
    raw_immo_p = BASE_DIR / "outputs" / "property_data_full.parquet"
    hist_cols = {
        "last_property_id": None,
        "last_listed_date": None,
        "last_asking_eur": np.nan,
        "last_property_type": None,
        "last_livable_area": np.nan,
        "last_bedrooms": np.nan,
        "last_energy_label": None,
        "last_condition": None,
        "last_year_built": np.nan,
    }
    for k, v in hist_cols.items():
        bldg[k] = v

    if raw_immo_p.exists():
        want = [
            "property_id", "date_obtained", "postal_code", "street", "house_number",
            "price", "property_type", "livable_area", "number_of_bedrooms",
            "energy_label", "building_condition", "year_built",
        ]
        avail = pd.read_parquet(raw_immo_p, columns=[c for c in want])
        avail["_dt"] = pd.to_datetime(avail["date_obtained"], format="%d%m%Y", errors="coerce")
        avail["addr_key"] = [
            make_addr_key(p, s, h)
            for p, s, h in zip(avail["postal_code"], avail["street"], avail["house_number"])
        ]
        avail = avail[avail["addr_key"] != ""].sort_values("_dt").drop_duplicates("addr_key", keep="last")
        hist_map = avail.set_index("addr_key")
        matched_keys = bldg["addr_key"].isin(hist_map.index)
        if matched_keys.any():
            m = hist_map.reindex(bldg.loc[matched_keys, "addr_key"])
            bldg.loc[matched_keys, "last_property_id"] = m["property_id"].astype(str).to_numpy()
            bldg.loc[matched_keys, "last_listed_date"] = m["_dt"].dt.strftime("%Y-%m-%d").to_numpy()
            bldg.loc[matched_keys, "last_asking_eur"] = pd.to_numeric(m["price"], errors="coerce").to_numpy()
            bldg.loc[matched_keys, "last_property_type"] = m["property_type"].astype(object).to_numpy()
            bldg.loc[matched_keys, "last_livable_area"] = pd.to_numeric(m["livable_area"], errors="coerce").to_numpy()
            bldg.loc[matched_keys, "last_bedrooms"] = pd.to_numeric(m["number_of_bedrooms"], errors="coerce").to_numpy()
            bldg.loc[matched_keys, "last_energy_label"] = m["energy_label"].astype(object).to_numpy()
            bldg.loc[matched_keys, "last_condition"] = m["building_condition"].astype(object).to_numpy()
            bldg.loc[matched_keys, "last_year_built"] = pd.to_numeric(m["year_built"], errors="coerce").to_numpy()
        print(f"  Historical Immoweb matches: {int(matched_keys.sum()):,} / {n:,} buildings", flush=True)

    # 7. Attach nearest known GRB footprint/parcel/geometry from ghent_coord_enrichment.parquet (within 15m only!)
    enr_p = FLANDERS_DIR / "ghent_coord_enrichment.parquet"
    for c in (
        "grb_parcel_area", "grb_bldg_footprint", "grb_adjoining_bldgs",
        "grb_facade_width_m", "grb_parcel_width_m", "grb_parcel_depth_m",
        "grb_garden_orientation", "grb_garden_south_facing",
    ):
        bldg[c] = np.nan if c != "grb_garden_orientation" else None

    if enr_p.exists():
        enr = pd.read_parquet(enr_p)
        enr_pts = gpd.GeoDataFrame(
            enr,
            geometry=gpd.points_from_xy(enr["lon_r5"], enr["lat_r5"]),
            crs=4326,
        ).to_crs(31370)
        from scipy.spatial import cKDTree
        enr_xy = np.column_stack([enr_pts.geometry.x.to_numpy(), enr_pts.geometry.y.to_numpy()])
        tree = cKDTree(enr_xy)
        dists, idxs = tree.query(np.column_stack([xs, ys]), k=1)
        close = dists <= 12.0
        for c in (
            "grb_parcel_area", "grb_bldg_footprint", "grb_adjoining_bldgs",
            "grb_facade_width_m", "grb_parcel_width_m", "grb_parcel_depth_m",
            "grb_garden_orientation", "grb_garden_south_facing",
        ):
            if c in enr.columns:
                bldg.loc[close, c] = enr[c].iloc[idxs[close]].to_numpy()
        print(f"  Pre-cached GRB geometry attached (<=12m): {int(close.sum()):,} buildings", flush=True)

    print(f"  Context layers attached in {time.perf_counter()-t0:.1f}s", flush=True)
    return bldg


def write_sqlite_index(bldg: pd.DataFrame, db_path: Path = DB_OUT) -> Path:
    """Write compact SQLite DB with FTS5 autocomplete table (`detail=column`, prefix index)."""
    t0 = time.perf_counter()
    tmp_path = db_path.with_suffix(".sqlite.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA temp_store = MEMORY;")

    conn.execute("""
        CREATE TABLE addresses (
            id INTEGER PRIMARY KEY,
            object_id INTEGER,
            addr_key TEXT NOT NULL,
            street TEXT NOT NULL,
            house_number TEXT NOT NULL,
            postal_code TEXT NOT NULL,
            display_address TEXT NOT NULL,
            search_text TEXT NOT NULL,
            unit_count INTEGER NOT NULL DEFAULT 1,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            x_31370 REAL NOT NULL,
            y_31370 REAL NOT NULL,
            neighbourhood TEXT,
            mobiscore REAL,
            gewestplan_zone TEXT,
            gewestplan_label TEXT,
            ovam_soil_status TEXT,
            ovam_risico INTEGER,
            in_lez INTEGER,
            is_protected_monument INTEGER,
            is_heritage_inventory INTEGER,
            grb_parcel_area REAL,
            grb_bldg_footprint REAL,
            grb_adjoining_bldgs REAL,
            grb_facade_width_m REAL,
            grb_parcel_width_m REAL,
            grb_parcel_depth_m REAL,
            grb_garden_orientation TEXT,
            grb_garden_south_facing REAL,
            last_property_id TEXT,
            last_listed_date TEXT,
            last_asking_eur REAL,
            last_property_type TEXT,
            last_livable_area REAL,
            last_bedrooms REAL,
            last_energy_label TEXT,
            last_condition TEXT,
            last_year_built REAL
        );
    """)

    def _val(v):
        if v is None:
            return None
        if isinstance(v, (float, np.floating)):
            return None if not np.isfinite(v) else float(v)
        if isinstance(v, (int, np.integer)):
            return int(v)
        if pd.isna(v):
            return None
        return str(v)

    cols = [
        "object_id", "addr_key", "street", "house_number", "postal_code",
        "display_address", "search_text", "unit_count", "lat", "lon", "x_31370", "y_31370",
        "neighbourhood", "mobiscore", "gewestplan_zone", "gewestplan_label",
        "ovam_soil_status", "ovam_risico", "in_lez", "is_protected_monument", "is_heritage_inventory",
        "grb_parcel_area", "grb_bldg_footprint", "grb_adjoining_bldgs",
        "grb_facade_width_m", "grb_parcel_width_m", "grb_parcel_depth_m",
        "grb_garden_orientation", "grb_garden_south_facing",
        "last_property_id", "last_listed_date", "last_asking_eur",
        "last_property_type", "last_livable_area", "last_bedrooms",
        "last_energy_label", "last_condition", "last_year_built",
    ]
    placeholders = ",".join("?" for _ in cols)
    sql = f"INSERT INTO addresses ({','.join(cols)}) VALUES ({placeholders})"

    rows_iter = (tuple(_val(r) for r in row) for row in bldg[cols].itertuples(index=False, name=None))
    conn.executemany(sql, rows_iter)

    conn.execute("CREATE UNIQUE INDEX idx_addresses_key ON addresses(addr_key);")
    conn.execute("CREATE INDEX idx_addresses_postal ON addresses(postal_code);")

    # Contentless external-content FTS5 table for ultra-fast <10ms prefix autocomplete
    conn.execute("""
        CREATE VIRTUAL TABLE addresses_fts USING fts5(
            search_text,
            content='addresses',
            content_rowid='id',
            tokenize="unicode61 remove_diacritics 2",
            detail=column
        );
    """)
    conn.execute("INSERT INTO addresses_fts(addresses_fts) VALUES ('rebuild');")
    conn.execute("INSERT INTO addresses_fts(addresses_fts) VALUES ('optimize');")
    conn.commit()
    conn.execute("VACUUM;")
    conn.close()

    os.replace(tmp_path, db_path)
    mb = db_path.stat().st_size / (1024 * 1024)
    print(f"  Wrote {db_path.name}: {len(bldg):,} buildings, {mb:.2f} MB in {time.perf_counter()-t0:.1f}s", flush=True)
    return db_path


def main() -> None:
    t0 = time.perf_counter()
    print("[1/3] Fetching Flemish Adressenregister for Ghent (9000–9052)...", flush=True)
    raw = fetch_adressenregister_gent()

    print("\n[2/3] Collapsing to building-level index & joining context layers...", flush=True)
    bldg, _ = build_building_level_table(raw)
    print(f"  Collapsed {len(raw):,} address units -> {len(bldg):,} distinct building addresses", flush=True)
    bldg = attach_context_layers(bldg)

    print("\n[3/3] Writing FTS5 SQLite index...", flush=True)
    db_path = write_sqlite_index(bldg)

    # Quick latency benchmark
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    for q in ("korenlei 1*", "coupure* 10*", "sint* amands* 9040*", "aaigemstraat 94*"):
        tq = time.perf_counter()
        hits = conn.execute(
            "SELECT a.display_address, a.neighbourhood, a.unit_count, a.last_property_id "
            "FROM addresses_fts f JOIN addresses a ON a.id = f.rowid "
            "WHERE addresses_fts MATCH ? LIMIT 8",
            (q,),
        ).fetchall()
        ms = (time.perf_counter() - tq) * 1000
        print(f"  FTS query {q!r}: {len(hits)} hits in {ms:.2f} ms | top={hits[0] if hits else None}")
    conn.close()
    print(f"\nDone in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
