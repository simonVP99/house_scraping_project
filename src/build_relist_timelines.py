"""Issue #26 — Cross-Listing Parcel & Address History Timeline Builder.

Stitches together chronological listing episodes across distinct Immoweb
``property_id``s that represent the **same physical dwelling** (exposing stealth
relists, agency switches, cumulative price cuts, and true time-on-market), while
strictly guarding against false merges in multi-unit apartment buildings and
new-build projects.

Design & guardrails (verified on Ghent 145k-snapshot corpus):
  - **Tier-0 hard key:** normalized ``postal|street|house_number`` (rejects
    placeholders ``""``, ``"0"``, ``"1"``).
  - **Project-address quarantine:** address buckets with >= 5 distinct pids,
    one dominant area mode (>= 50% share), and box coverage < 10% are flagged
    as multi-unit/project addresses whose cross-pid stitching is disabled.
  - **Tier-1 (Apartments):** same address key + same normalized non-empty
    ``box`` + same subtype family + Δarea <= 5%. Fails closed when ``box`` is
    absent so different flats in the same building are never merged.
  - **Tier-2 (Houses):** same address key + Δarea <= 10%.
  - **Tier-3 (Spatial fallback, houses only without usable address key):**
    distance <= 15 m + Δarea <= 5%, never bridging across two known address
    buckets.
  - **Temporal exclusivity veto:** two pids whose active intervals overlap in
    time are distinct units and are never linked (even if area/address match).
  - **Max relink gap & cap:** relink edges require a non-overlapping gap
    <= ``MAX_RELINK_GAP_DAYS`` (default 120d) and timelines are capped at
    ``MAX_TIMELINE_PIDS`` (default 8) to fail safe against degenerate chains.
  - **Same-pid round-trip episodes:** if a single ``property_id`` vanishes for
    > ``ROUNDTRIP_GAP_DAYS`` (default 45d) and reappears, split into separate
    chronological episodes so even un-stitched listings surface relists.

Outputs:
  - ``outputs/dataset/parcel_timelines.parquet`` — per-episode rows
  - ``outputs/dataset/parcel_timeline_index.json`` — compact metadata & summary
  - ``outputs/dataset/parcel_quarantine.csv`` — audit of quarantined project buckets

Usage:
    .venv-api/bin/python -u src/build_relist_timelines.py
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PARQUET = BASE_DIR / "outputs" / "property_data_full.parquet"
CENSUS_PATH = BASE_DIR / "outputs" / "market_census.jsonl.gz"
OUT_DIR = BASE_DIR / "outputs" / "dataset"
OUT_PARQUET = OUT_DIR / "parcel_timelines.parquet"
OUT_INDEX_JSON = OUT_DIR / "parcel_timeline_index.json"
OUT_QUARANTINE_CSV = OUT_DIR / "parcel_quarantine.csv"

PLACEHOLDER_HOUSE_NUMBERS = frozenset({"", "0", "1", "00", "nan", "none", "null"})
MAX_RELINK_GAP_DAYS = 120
ROUNDTRIP_GAP_DAYS = 45
MAX_TIMELINE_PIDS = 8
QUARANTINE_MIN_PIDS = 5
QUARANTINE_MODE_SHARE = 0.50
QUARANTINE_MAX_BOX_COV = 0.10


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_street(street: Any) -> str:
    if street is None or (isinstance(street, float) and math.isnan(street)):
        return ""
    s = _strip_accents(str(street).strip().lower())
    if s in ("nan", "none", "null", "-"):
        return ""
    return re.sub(r"[^a-z0-9]", "", s)


def normalize_house_number(hnr: Any) -> str:
    if hnr is None or (isinstance(hnr, float) and math.isnan(hnr)):
        return ""
    raw = str(hnr).strip().lower()
    if raw in ("nan", "none", "null"):
        return ""
    # Handle float-like "12.0"
    if raw.endswith(".0") and raw[:-2].isdigit():
        raw = raw[:-2]
    cleaned = re.sub(r"[^a-z0-9]", "", _strip_accents(raw))
    if cleaned in PLACEHOLDER_HOUSE_NUMBERS:
        return ""
    return cleaned


def normalize_box(box: Any) -> str:
    if box is None or (isinstance(box, float) and math.isnan(box)):
        return ""
    raw = str(box).strip().lower()
    if raw in ("nan", "none", "null", "-", "0", "00"):
        return ""
    if raw.endswith(".0") and raw[:-2].isdigit():
        raw = raw[:-2]
    # Strip common Dutch/French prefixes like "bus ", "b ", "app ", "boite "
    raw = re.sub(r"^(?:bus|boite|boîte|app|apt|unit|lot|b)\s*\.?\s*", "", raw)
    cleaned = re.sub(r"[^a-z0-9]", "", _strip_accents(raw))
    # Strip leading zeros on pure numeric boxes ("0102" -> "102", "0001" -> "1")
    if cleaned.isdigit():
        cleaned = cleaned.lstrip("0")
    return cleaned


def normalize_postal(postal: Any) -> str:
    if postal is None or (isinstance(postal, float) and math.isnan(postal)):
        return ""
    raw = str(postal).strip()
    if raw.endswith(".0") and raw[:-2].isdigit():
        raw = raw[:-2]
    return re.sub(r"[^0-9]", "", raw)


def make_address_key(postal: Any, street: Any, house_number: Any) -> str:
    p = normalize_postal(postal)
    s = normalize_street(street)
    h = normalize_house_number(house_number)
    if not p or not s or not h:
        return ""
    return f"{p}|{s}|{h}"


def subtype_family(ptype: Any, subtype: Any) -> str:
    pt = str(ptype or "").strip().upper()
    st = str(subtype or "").strip().upper()
    if pt == "HOUSE":
        return "HOUSE"
    if st in ("PENTHOUSE", "DUPLEX", "TRIPLEX", "LOFT"):
        return "APT_SPECIAL"
    if st in ("FLAT_STUDIO", "STUDIO", "KOT"):
        return "APT_STUDIO"
    if st in ("GROUND_FLOOR",):
        return "APT_GROUND"
    return "APARTMENT"


def _load_census_episodes(census_path: Path) -> pd.DataFrame:
    """Load census observations into minimal snapshot rows (pid, dt, price, is_under_option)."""
    if not census_path.exists():
        return pd.DataFrame()
    rows = []
    try:
        with gzip.open(census_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                pid = str(rec.get("property_id") or "").strip()
                sd = rec.get("scrape_date")
                if not pid or not sd:
                    continue
                rows.append({
                    "property_id": pid,
                    "dt": pd.to_datetime(sd, errors="coerce"),
                    "price": pd.to_numeric(rec.get("price"), errors="coerce"),
                    "is_under_option": bool(rec.get("is_under_option", False)),
                })
    except Exception:
        return pd.DataFrame()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df[df["dt"].notna()].copy()


def build_pid_episodes(
    raw_df: pd.DataFrame,
    census_df: pd.DataFrame | None = None,
    roundtrip_gap_days: int = ROUNDTRIP_GAP_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-pid summaries and split same-pid round-trip episodes.

    Returns ``(pid_summary_df, episode_rows_df)``.
    """
    df = raw_df.copy()
    df["property_id"] = df["property_id"].astype(str).str.strip()
    if "dt" not in df.columns:
        df["dt"] = pd.to_datetime(df["date_obtained"], format="%d%m%Y", errors="coerce")
        missing_dt = df["dt"].isna()
        if missing_dt.any():
            df.loc[missing_dt, "dt"] = pd.to_datetime(df.loc[missing_dt, "date_obtained"], errors="coerce")
    df = df[df["dt"].notna()].copy()

    if census_df is not None and not census_df.empty:
        # Attach latest census price/status observations for pids already known in raw_df
        # so active census price cuts & dates extend each pid's latest episode cleanly.
        known_pids = set(df["property_id"].unique())
        csub = census_df[census_df["property_id"].isin(known_pids)].copy()
        if not csub.empty:
            meta_latest = (
                df.sort_values("dt")
                .drop_duplicates(subset=["property_id"], keep="last")
                .drop(columns=["dt", "price", "is_under_option"], errors="ignore")
            )
            cmerged = csub.merge(meta_latest, on="property_id", how="left")
            df = pd.concat([df, cmerged], ignore_index=True, sort=False)

    df = df.sort_values(["property_id", "dt"]).reset_index(drop=True)
    # Deduplicate same pid + same calendar day keeping latest
    df["dt_day"] = df["dt"].dt.normalize()
    df = df.drop_duplicates(subset=["property_id", "dt_day"], keep="last")

    # Normalize key fields once into flat Python lists / NumPy arrays
    # (avoids 300k+ pandas Series allocations from groupby + dropna().iloc[-1])
    n_rows = len(df)
    if n_rows == 0:
        return pd.DataFrame(), pd.DataFrame()

    pids_col = df["property_id"].tolist()
    dts_col = df["dt_day"].tolist()
    prices_col = pd.to_numeric(df["price"], errors="coerce").to_numpy(dtype=float)
    areas_col = pd.to_numeric(df["livable_area"], errors="coerce").to_numpy(dtype=float)
    lats_col = (
        pd.to_numeric(df["latitude"], errors="coerce").to_numpy(dtype=float)
        if "latitude" in df.columns
        else np.full(n_rows, np.nan, dtype=float)
    )
    lons_col = (
        pd.to_numeric(df["longitude"], errors="coerce").to_numpy(dtype=float)
        if "longitude" in df.columns
        else np.full(n_rows, np.nan, dtype=float)
    )

    def _opt_list(col_name: str) -> list[Any]:
        return df[col_name].tolist() if col_name in df.columns else [None] * n_rows

    agencies_col = _opt_list("immo_office_name")
    seller_types_col = _opt_list("seller_type")
    opts_col = _opt_list("is_under_option")
    solds_col = _opt_list("is_sold_or_rented")
    postal_col = _opt_list("postal_code")
    street_col = _opt_list("street")
    hnr_col = _opt_list("house_number")
    box_col = _opt_list("box")
    ptype_col = _opt_list("property_type")
    subtype_col = _opt_list("property_subtype")

    def _last_valid_obj(col_list: list[Any], start: int, end: int) -> Any:
        for i in range(end - 1, start - 1, -1):
            v = col_list[i]
            if v is not None and v == v:
                return v
        return None

    def _last_valid_float(arr: np.ndarray, start: int, end: int) -> float:
        for i in range(end - 1, start - 1, -1):
            v = float(arr[i])
            if v == v:  # fast NaN check
                return v
        return float("nan")

    episodes: list[dict[str, Any]] = []
    pid_rows: list[dict[str, Any]] = []

    # Linear scan over contiguous runs of equal property_id (df is already sorted)
    g_start = 0
    while g_start < n_rows:
        pid = pids_col[g_start]
        g_end = g_start + 1
        while g_end < n_rows and pids_col[g_end] == pid:
            g_end += 1

        postal = _last_valid_obj(postal_col, g_start, g_end)
        street = _last_valid_obj(street_col, g_start, g_end)
        hnr = _last_valid_obj(hnr_col, g_start, g_end)
        box = _last_valid_obj(box_col, g_start, g_end)
        ptype = _last_valid_obj(ptype_col, g_start, g_end)
        subtype = _last_valid_obj(subtype_col, g_start, g_end)
        area = _last_valid_float(areas_col, g_start, g_end)
        lat = _last_valid_float(lats_col, g_start, g_end)
        lon = _last_valid_float(lons_col, g_start, g_end)

        addr_key = make_address_key(postal, street, hnr)
        box_norm = normalize_box(box)
        sfam = subtype_family(ptype, subtype)

        # Split same-pid observations into round-trip episodes when gap > roundtrip_gap_days
        ep_slices: list[tuple[int, int]] = []
        s_i = g_start
        for idx in range(g_start + 1, g_end):
            if (dts_col[idx] - dts_col[idx - 1]).days > roundtrip_gap_days:
                ep_slices.append((s_i, idx))
                s_i = idx
        ep_slices.append((s_i, g_end))

        first_valid_p: float | None = None
        last_valid_p: float | None = None

        for ep_idx, (es, ee) in enumerate(ep_slices):
            init_p: float | None = None
            last_p: float | None = None
            ep_opt = False
            ep_sold = False

            for idx in range(es, ee):
                p = float(prices_col[idx])
                if p == p and p > 0.0:
                    if init_p is None:
                        init_p = p
                    last_p = p
                    if first_valid_p is None:
                        first_valid_p = p
                    last_valid_p = p
                if not ep_opt:
                    o = opts_col[idx]
                    if o is not None and o == o and bool(o):
                        ep_opt = True
                if not ep_sold:
                    s = solds_col[idx]
                    if s is not None and s == s and bool(s):
                        ep_sold = True

            p_chg_pct = (
                round((last_p - init_p) / init_p * 100.0, 2)
                if (init_p and last_p and init_p > 0.0)
                else 0.0
            )

            ep_ag: str | None = None
            for idx in range(ee - 1, es - 1, -1):
                a = agencies_col[idx]
                if a is not None and a == a:
                    sa = str(a).strip()
                    if sa:
                        ep_ag = sa
                        break

            ep_st: str | None = None
            for idx in range(ee - 1, es - 1, -1):
                st = seller_types_col[idx]
                if st is not None and st == st:
                    sst = str(st).strip()
                    if sst:
                        ep_st = sst
                        break

            status = "sold_or_rented" if ep_sold else ("under_option" if ep_opt else "listed")
            dt_first = dts_col[es]
            dt_last = dts_col[ee - 1]
            episodes.append({
                "property_id": pid,
                "pid_episode_idx": ep_idx,
                "first_seen": dt_first,
                "last_seen": dt_last,
                "duration_days": int((dt_last - dt_first).days),
                "n_snapshots": int(ee - es),
                "initial_price": round(init_p) if init_p is not None else None,
                "latest_price": round(last_p) if last_p is not None else None,
                "price_change_pct": p_chg_pct,
                "agency": ep_ag,
                "seller_type": ep_st,
                "status": status,
                "is_under_option": ep_opt,
            })

        pid_rows.append({
            "property_id": pid,
            "first_seen": dts_col[g_start],
            "last_seen": dts_col[g_end - 1],
            "n_pid_episodes": len(ep_slices),
            "initial_price": round(first_valid_p) if first_valid_p is not None else None,
            "latest_price": round(last_valid_p) if last_valid_p is not None else None,
            "addr_key": addr_key,
            "box_norm": box_norm,
            "property_type": str(ptype or "").strip().upper(),
            "subtype_family": sfam,
            "livable_area": area,
            "latitude": lat,
            "longitude": lon,
            "postal_code": normalize_postal(postal),
            "street": str(street).strip() if street is not None else None,
            "house_number": str(hnr).strip() if hnr is not None else None,
            "box": str(box).strip() if box is not None else None,
        })

        g_start = g_end

    return pd.DataFrame(pid_rows), pd.DataFrame(episodes)


def _area_close(a: float, b: float, max_rel_diff: float) -> bool:
    if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
        return False
    return abs(a - b) / max(a, b) <= max_rel_diff


def _intervals_overlap(s1: pd.Timestamp, e1: pd.Timestamp, s2: pd.Timestamp, e2: pd.Timestamp) -> bool:
    """True if two active listing intervals overlap (inclusive on dates, >0 days strictly overlapping)."""
    return max(s1, s2) <= min(e1, e2)


def _chronological_gap_days(s1: pd.Timestamp, e1: pd.Timestamp, s2: pd.Timestamp, e2: pd.Timestamp) -> int:
    """Non-negative gap in days between non-overlapping intervals; -1 if they overlap."""
    if _intervals_overlap(s1, e1, s2, e2):
        return -1
    if e1 < s2:
        return int((s2 - e1).days)
    return int((s1 - e2).days)


def stitch_timelines(
    pid_df: pd.DataFrame,
    ep_df: pd.DataFrame,
    *,
    max_relink_gap_days: int = MAX_RELINK_GAP_DAYS,
    max_timeline_pids: int = MAX_TIMELINE_PIDS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Stitch physical-dwelling timelines with strict anti-chaining guardrails.

    Returns ``(timelines_df, quarantine_df, summary_dict)``.
    """
    n = len(pid_df)
    if n == 0:
        return pd.DataFrame(), pd.DataFrame(), {"n_pids": 0, "n_timelines": 0}

    pid_df = pid_df.reset_index(drop=True)

    # 1. Identify quarantined project addresses (bucket >= 5 pids, mode area >= 50%, box cov < 10%)
    quarantined_buckets: set[str] = set()
    quarantine_records: list[dict[str, Any]] = []

    addr_buckets: dict[str, list[int]] = defaultdict(list)
    for i, ak in enumerate(pid_df["addr_key"].tolist()):
        if ak:
            addr_buckets[ak].append(i)

    for ak, idxs in addr_buckets.items():
        if len(idxs) < QUARANTINE_MIN_PIDS:
            continue
        sub = pid_df.iloc[idxs]
        box_cov = float((sub["box_norm"] != "").mean())
        areas = sub["livable_area"].dropna().round().astype(int).tolist()
        mode_share = (Counter(areas).most_common(1)[0][1] / len(idxs)) if areas else 0.0
        if mode_share >= QUARANTINE_MODE_SHARE and box_cov < QUARANTINE_MAX_BOX_COV:
            quarantined_buckets.add(ak)
            quarantine_records.append({
                "addr_key": ak,
                "n_pids": len(idxs),
                "mode_area_share": round(mode_share, 3),
                "box_coverage": round(box_cov, 3),
                "reason": "project_address_quarantine",
            })

    # 2. Build candidate directed chronological edges ONLY within local buckets
    # (never global connected components across buckets).
    # Each node gets at most one immediate successor (earliest non-overlapping match
    # within max_relink_gap_days) to form clean linear chronological chains!
    first_seen = pid_df["first_seen"].tolist()
    last_seen = pid_df["last_seen"].tolist()
    areas = pid_df["livable_area"].to_numpy(float)
    ptypes = pid_df["property_type"].tolist()
    sfams = pid_df["subtype_family"].tolist()
    boxes = pid_df["box_norm"].tolist()
    addr_keys = pid_df["addr_key"].tolist()

    def _link_group(idxs: list[int], match_tier: str) -> list[list[int]]:
        """Chain non-overlapping chronological pids inside one vetted candidate group."""
        if len(idxs) <= 1:
            return [[i] for i in idxs]
        # Order chronologically by (first_seen, last_seen, pid_idx)
        ordered = sorted(idxs, key=lambda i: (first_seen[i], last_seen[i], i))
        chains: list[list[int]] = []
        for idx in ordered:
            # Find the best existing chain whose tail ends strictly before idx starts
            # and satisfies area + gap + cap constraints.
            best_chain_i = None
            best_score = (1.0, max_relink_gap_days + 1)
            for c_i, ch in enumerate(chains):
                if len(ch) >= max_timeline_pids:
                    continue
                tail = ch[-1]
                # Temporal exclusivity veto against EVERY member of the chain
                if any(_intervals_overlap(first_seen[m], last_seen[m], first_seen[idx], last_seen[idx]) for m in ch):
                    continue
                gap = _chronological_gap_days(first_seen[tail], last_seen[tail], first_seen[idx], last_seen[idx])
                if gap < 0 or gap > max_relink_gap_days:
                    continue
                # Must be strictly chronological (tail ends before idx starts)
                if not (last_seen[tail] < first_seen[idx]):
                    continue
                rel_tol = 0.05 if match_tier in ("tier1_apt_box", "tier3_spatial_house") else 0.10
                if not _area_close(areas[tail], areas[idx], rel_tol):
                    continue
                area_diff = abs(areas[tail] - areas[idx]) / max(areas[tail], areas[idx], 1.0)
                score = (round(area_diff, 4), gap)
                if score < best_score:
                    best_score = score
                    best_chain_i = c_i
            if best_chain_i is not None:
                chains[best_chain_i].append(idx)
            else:
                chains.append([idx])
        return chains

    assigned_chains: list[tuple[list[int], str, bool]] = []  # (indices, tier, quarantined)
    assigned_mask = np.zeros(n, dtype=bool)

    # Process non-quarantined address buckets (Tier-1 apartments & Tier-2 houses)
    for ak, idxs in addr_buckets.items():
        if ak in quarantined_buckets:
            for i in idxs:
                assigned_chains.append(([i], "quarantined", True))
                assigned_mask[i] = True
            continue

        # Split by HOUSE vs APARTMENT; apartments MUST have a non-empty normalized box
        house_idxs = [i for i in idxs if ptypes[i] == "HOUSE"]
        apt_by_box: dict[tuple[str, str], list[int]] = defaultdict(list)
        apt_no_box: list[int] = []
        other_idxs: list[int] = []

        for i in idxs:
            if ptypes[i] == "HOUSE":
                continue
            elif ptypes[i] == "APARTMENT":
                if boxes[i]:
                    apt_by_box[(boxes[i], sfams[i])].append(i)
                else:
                    apt_no_box.append(i)
            else:
                other_idxs.append(i)

        for ch in _link_group(house_idxs, "tier2_house_addr"):
            tier = "tier2_house_addr" if len(ch) > 1 else "single_pid"
            assigned_chains.append((ch, tier, False))
            for i in ch:
                assigned_mask[i] = True

        for (_bx, _sf), b_idxs in apt_by_box.items():
            for ch in _link_group(b_idxs, "tier1_apt_box"):
                tier = "tier1_apt_box" if len(ch) > 1 else "single_pid"
                assigned_chains.append((ch, tier, False))
                for i in ch:
                    assigned_mask[i] = True

        # Fail closed when apartment box is absent (never merge unboxed flats)
        for i in apt_no_box + other_idxs:
            assigned_chains.append(([i], "single_pid_no_box" if i in apt_no_box else "single_pid", False))
            assigned_mask[i] = True

    # Tier-3: Spatial fallback (<= 15 m, houses only, NO usable address key)
    unassigned_houses = [
        i for i in range(n)
        if not assigned_mask[i]
        and ptypes[i] == "HOUSE"
        and math.isfinite(pid_df["latitude"].iloc[i])
        and math.isfinite(pid_df["longitude"].iloc[i])
    ]
    if len(unassigned_houses) >= 2:
        lat0 = 51.0531
        lats = pid_df["latitude"].iloc[unassigned_houses].to_numpy(float)
        lons = pid_df["longitude"].iloc[unassigned_houses].to_numpy(float)
        xy = np.column_stack([
            (lons - 3.7265) * 111_320.0 * math.cos(math.radians(lat0)),
            (lats - lat0) * 111_320.0,
        ])
        tree = cKDTree(xy)
        adj: dict[int, set[int]] = defaultdict(set)
        for a_loc, b_loc in tree.query_pairs(r=15.0):
            ia = unassigned_houses[a_loc]
            ib = unassigned_houses[b_loc]
            if _area_close(areas[ia], areas[ib], 0.05):
                adj[ia].add(ib)
                adj[ib].add(ia)

        visited: set[int] = set()
        for start in unassigned_houses:
            if start in visited:
                continue
            comp = []
            stack = [start]
            visited.add(start)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj.get(cur, ()):
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            for ch in _link_group(comp, "tier3_spatial_house"):
                tier = "tier3_spatial_house" if len(ch) > 1 else "single_pid"
                assigned_chains.append((ch, tier, False))
                for i in ch:
                    assigned_mask[i] = True

    # Any remaining unassigned pids become single-pid timelines
    for i in range(n):
        if not assigned_mask[i]:
            assigned_chains.append(([i], "single_pid", False))
            assigned_mask[i] = True

    # 3. Materialize per-episode timeline DataFrame
    pid_to_meta: dict[str, dict[str, Any]] = {}
    for tl_idx, (ch_idxs, tier, is_quar) in enumerate(assigned_chains):
        tl_id = f"tl_{tl_idx:06d}"
        ch_pids = [pid_df["property_id"].iloc[i] for i in ch_idxs]
        n_pids = len(ch_pids)
        for rank, pid in enumerate(ch_pids):
            pid_to_meta[pid] = {
                "timeline_id": tl_id,
                "match_tier": tier,
                "is_quarantined": is_quar,
                "timeline_n_pids": n_pids,
                "pid_rank_in_timeline": rank,
            }

    out = ep_df.copy()
    out["timeline_id"] = out["property_id"].map(lambda p: pid_to_meta[p]["timeline_id"])
    out["match_tier"] = out["property_id"].map(lambda p: pid_to_meta[p]["match_tier"])
    out["is_quarantined"] = out["property_id"].map(lambda p: pid_to_meta[p]["is_quarantined"])
    out["timeline_n_pids"] = out["property_id"].map(lambda p: pid_to_meta[p]["timeline_n_pids"])

    # Sort episodes chronologically inside every timeline and compute cumulative stats
    out = out.sort_values(["timeline_id", "first_seen", "last_seen", "property_id"]).reset_index(drop=True)

    tl_first_price = out.groupby("timeline_id")["initial_price"].transform("first")
    tl_last_price = out.groupby("timeline_id")["latest_price"].transform("last")
    tl_first_seen = out.groupby("timeline_id")["first_seen"].transform("min")
    tl_last_seen = out.groupby("timeline_id")["last_seen"].transform("max")
    tl_n_episodes = out.groupby("timeline_id")["property_id"].transform("size")

    out["timeline_n_episodes"] = tl_n_episodes.astype(int)
    out["timeline_first_seen"] = tl_first_seen
    out["timeline_last_seen"] = tl_last_seen
    out["timeline_total_span_days"] = (tl_last_seen - tl_first_seen).dt.days.astype(int)
    out["timeline_initial_price"] = tl_first_price
    out["timeline_latest_price"] = tl_last_price

    # Cumulative price change across entire physical-dwelling timeline
    cum_chg_eur = out["timeline_latest_price"] - out["timeline_initial_price"]
    cum_chg_pct = np.where(
        (out["timeline_initial_price"].notna()) & (out["timeline_initial_price"] > 0),
        (cum_chg_eur / out["timeline_initial_price"]) * 100.0,
        np.nan,
    )
    out["cumulative_price_change_eur"] = np.where(np.isfinite(cum_chg_eur), np.round(cum_chg_eur), np.nan)
    out["cumulative_price_change_pct"] = np.where(np.isfinite(cum_chg_pct), np.round(cum_chg_pct, 2), np.nan)

    # Gap in days from previous episode in the same timeline
    prev_last = out.groupby("timeline_id")["last_seen"].shift(1)
    out["gap_from_prev_days"] = (out["first_seen"] - prev_last).dt.days

    # Format timestamps cleanly as YYYY-MM-DD strings for compact parquet + JSON consumers
    for col in ("first_seen", "last_seen", "timeline_first_seen", "timeline_last_seen"):
        out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")

    quarantine_df = pd.DataFrame(quarantine_records)

    # Audit summary
    multi_pid_tl = out[out["timeline_n_pids"] > 1]
    multi_ep_tl = out[out["timeline_n_episodes"] > 1]
    tier_counts = out.drop_duplicates("timeline_id")["match_tier"].value_counts().to_dict()
    relist_drops = multi_pid_tl.drop_duplicates("timeline_id")["cumulative_price_change_pct"].dropna()
    summary = {
        "n_pids": int(out["property_id"].nunique()),
        "n_episodes": int(len(out)),
        "n_timelines": int(out["timeline_id"].nunique()),
        "n_multi_pid_timelines": int(multi_pid_tl["timeline_id"].nunique()),
        "n_multi_pid_pids": int(multi_pid_tl["property_id"].nunique()),
        "n_multi_episode_timelines": int(multi_ep_tl["timeline_id"].nunique()),
        "n_quarantined_buckets": int(len(quarantined_buckets)),
        "n_quarantined_pids": int(out.loc[out["is_quarantined"], "property_id"].nunique()),
        "max_pids_per_timeline": int(out["timeline_n_pids"].max()) if len(out) else 0,
        "median_multi_pid_price_change_pct": round(float(relist_drops.median()), 2) if len(relist_drops) else None,
        "tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
    }
    return out, quarantine_df, summary


def build_and_save(
    raw_parquet: Path = RAW_PARQUET,
    census_path: Path = CENSUS_PATH,
    out_parquet: Path = OUT_PARQUET,
    out_index_json: Path = OUT_INDEX_JSON,
    out_quarantine_csv: Path = OUT_QUARANTINE_CSV,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cols = [
        "property_id", "date_obtained", "price", "livable_area",
        "postal_code", "street", "house_number", "box",
        "property_type", "property_subtype", "latitude", "longitude",
        "immo_office_name", "seller_type", "is_under_option", "is_sold_or_rented",
    ]
    raw_df = pd.read_parquet(raw_parquet, columns=cols)
    census_df = _load_census_episodes(census_path)
    pid_df, ep_df = build_pid_episodes(raw_df, census_df=census_df)
    timelines_df, quarantine_df, summary = stitch_timelines(pid_df, ep_df)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    timelines_df.to_parquet(out_parquet, index=False)
    if not quarantine_df.empty:
        quarantine_df.to_csv(out_quarantine_csv, index=False)
    else:
        pd.DataFrame(columns=["addr_key", "n_pids", "mode_area_share", "box_coverage", "reason"]).to_csv(
            out_quarantine_csv, index=False
        )

    summary["built_seconds"] = round(time.perf_counter() - t0, 2)
    summary["parquet_bytes"] = int(out_parquet.stat().st_size)
    with open(out_index_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"=== PARCEL RELIST TIMELINES BUILT IN {summary['built_seconds']}s ===")
    print(f"  PIDs: {summary['n_pids']:,} | Episodes: {summary['n_episodes']:,} | Timelines: {summary['n_timelines']:,}")
    print(
        f"  Multi-PID timelines: {summary['n_multi_pid_timelines']:,} "
        f"({summary['n_multi_pid_pids']:,} pids, max {summary['max_pids_per_timeline']} pids/timeline)"
    )
    print(f"  Multi-episode timelines (incl. same-pid round-trips): {summary['n_multi_episode_timelines']:,}")
    print(f"  Quarantined project buckets: {summary['n_quarantined_buckets']:,} ({summary['n_quarantined_pids']:,} pids)")
    print(f"  Median multi-PID cumulative price change: {summary['median_multi_pid_price_change_pct']}%")
    print(f"  Tier breakdown: {summary['tier_counts']}")
    print(f"  Output: {out_parquet} ({summary['parquet_bytes'] / 1024 / 1024:.2f} MB)")
    return summary


if __name__ == "__main__":
    build_and_save()
