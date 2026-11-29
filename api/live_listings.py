"""Live listings service — parse today's HTML files via `src/parser.py`, batch-score via Phase-7 bundle, cache to CSV."""
from __future__ import annotations

import glob
import json
import math
import os
import re
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from api.config import PROJECT_DIR

CACHE_CSV = os.path.join(PROJECT_DIR, "outputs", "today_predictions.csv")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
CENSUS_PATH = os.path.join(PROJECT_DIR, "outputs", "market_census.jsonl.gz")
RAW_META_PARQUET = os.path.join(PROJECT_DIR, "outputs", "property_data_full.parquet")
MARKET_INSIGHTS_JSON = os.path.join(PROJECT_DIR, "outputs", "models", "production", "market_insights.json")
_HTML_DATE_RE = re.compile(r"^full_source_(\d{8})\.html$", re.IGNORECASE)
_DEFAULT_LIVE_WINDOW_DAYS = 14

_NON_ASKING_PRICE_TYPES = frozenset({
    "annuity_monthly_amount",
    "annuity_lump_sum",
    "group_sale",
    "residential_monthly_rent",
    "commercial_monthly_rent",
    "commercial_sale",
})


def classify_seller_type(
    *,
    seller_type: Any = None,
    immo_office_name: Any = None,
    price_type: Any = None,
    is_biddit_sale: Any = None,
    is_public_sale: Any = None,
) -> str:
    """Strictly post-valuation seller classification (never an AVM feature).

    Returns one of: ``'private'``, ``'notary_auction'``, ``'developer'``,
    ``'agency'``, ``'company'``, ``'unknown'``.
    """
    st = str(seller_type or "").strip().upper()
    pt = str(price_type or "").strip().lower()
    office = str(immo_office_name or "").strip()
    if office.lower() in ("nan", "none", "null"):
        office = ""

    def _is_true(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
            return bool(int(v))
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes")
        return False

    if (
        st == "NOTARY"
        or _is_true(is_biddit_sale)
        or _is_true(is_public_sale)
        or pt == "first_session_with_reserve_price"
    ):
        return "notary_auction"

    if st == "PRIVATE" and not office:
        return "private"

    if st == "PROPERTY_DEVELOPER":
        return "developer"

    if st in ("AGENCY", "REAL_ESTATE_AGENCY", "AGENCY_PAYING_WITH_OGONE") or office:
        return "agency"

    if st in ("COMPANY", "COMPANY_PAYING_WITH_OGONE"):
        return "company"

    if st == "PRIVATE":
        return "private"

    return "unknown"


def compute_sanity_flags(
    *,
    asking_price: Any = None,
    livable_area: Any = None,
    delta_pct: Any = None,
    price_type: Any = None,
    seller_class: str | None = None,
    is_biddit_sale: Any = None,
    is_public_sale: Any = None,
) -> list[str]:
    """Identify degenerate/non-comparable ask rows (pipe-joined into ``sanity_flags``).

    Rows are never deleted — callers default-filter them out while allowing
    ``include_outliers=True`` to inspect them transparently.
    """
    flags: list[str] = []
    pt = str(price_type or "").strip().lower()
    if pt in _NON_ASKING_PRICE_TYPES:
        flags.append("non_asking_price")

    is_auction = (
        seller_class == "notary_auction"
        or pt == "first_session_with_reserve_price"
        or bool(is_biddit_sale is True)
        or bool(is_public_sale is True)
    )
    if is_auction:
        flags.append("auction_opening_bid")

    try:
        area = float(livable_area) if livable_area is not None else float("nan")
        if math.isfinite(area) and 0 < area < 25.0:
            flags.append("micro_unit")
    except (TypeError, ValueError):
        pass

    try:
        ask = float(asking_price) if asking_price is not None else float("nan")
        if math.isfinite(ask) and 0 < ask < 100_000.0:
            flags.append("placeholder_price")
    except (TypeError, ValueError):
        pass

    try:
        dp = float(delta_pct) if delta_pct is not None else float("nan")
        if math.isfinite(dp) and abs(dp) > 60.0:
            flags.append("delta_implausible")
    except (TypeError, ValueError):
        pass

    return flags


def _compute_dom_days(
    *,
    publication_date: Any = None,
    listing_duration_days: Any = None,
    first_seen: Any = None,
    ref_date: str | None = None,
) -> int | None:
    """Best-effort days-on-market: max of observed duration and age since publication_date."""
    candidates: list[int] = []
    try:
        ld = float(listing_duration_days) if listing_duration_days is not None else float("nan")
        if math.isfinite(ld) and ld >= 0:
            candidates.append(int(round(ld)))
    except (TypeError, ValueError):
        pass

    ref_ts = pd.to_datetime(ref_date, errors="coerce") if ref_date else pd.Timestamp.today()
    if pd.isna(ref_ts):
        ref_ts = pd.Timestamp.today()
    ref_ts = ref_ts.tz_localize(None) if getattr(ref_ts, "tzinfo", None) else ref_ts

    for col_val in (publication_date, first_seen):
        if col_val is None or (isinstance(col_val, float) and math.isnan(col_val)):
            continue
        ts = pd.to_datetime(col_val, errors="coerce", utc=True)
        if pd.notna(ts):
            ts_naive = ts.tz_localize(None)
            days = int((ref_ts - ts_naive).days)
            if 0 <= days <= 1500:
                candidates.append(days)

    return max(candidates) if candidates else None


_RAW_SELLER_META_CACHE: dict[str, dict[str, Any]] | None = None
_AGENCY_BIAS_CACHE: dict[str, float] | None = None


def _load_agency_bias_map(insights_path: str = MARKET_INSIGHTS_JSON) -> dict[str, float]:
    """Map lowercased agency name -> median_premium_pct from market_insights.json."""
    global _AGENCY_BIAS_CACHE
    if _AGENCY_BIAS_CACHE is not None:
        return _AGENCY_BIAS_CACHE
    out: dict[str, float] = {}
    if os.path.exists(insights_path):
        try:
            with open(insights_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            for row in data.get("agency_audit") or []:
                ag = str(row.get("agency") or "").strip().lower()
                prem = row.get("median_premium_pct")
                if ag and prem is not None:
                    out[ag] = round(float(prem), 2)
        except Exception:
            pass
    _AGENCY_BIAS_CACHE = out
    return out


def _load_raw_seller_meta(raw_parquet: str = RAW_META_PARQUET) -> dict[str, dict[str, Any]]:
    """Cheap one-time per-pid lookup of seller/price_type/publication_date from property_data_full.parquet."""
    global _RAW_SELLER_META_CACHE
    if _RAW_SELLER_META_CACHE is not None:
        return _RAW_SELLER_META_CACHE
    out: dict[str, dict[str, Any]] = {}
    if not os.path.exists(raw_parquet):
        _RAW_SELLER_META_CACHE = out
        return out
    try:
        cols = [
            "property_id", "date_obtained", "seller_type", "immo_office_name",
            "price_type", "is_biddit_sale", "is_public_sale", "publication_date",
        ]
        rdf = pd.read_parquet(raw_parquet, columns=cols)
        rdf["property_id"] = rdf["property_id"].astype(str)
        rdf["_dt"] = pd.to_datetime(rdf["date_obtained"], format="%d%m%Y", errors="coerce")
        rdf = rdf.sort_values("_dt").drop_duplicates(subset=["property_id"], keep="last")
        for r in rdf.to_dict(orient="records"):
            pid = str(r["property_id"])
            out[pid] = {
                "seller_type": r.get("seller_type"),
                "immo_office_name": r.get("immo_office_name"),
                "price_type": r.get("price_type"),
                "is_biddit_sale": r.get("is_biddit_sale"),
                "is_public_sale": r.get("is_public_sale"),
                "publication_date": r.get("publication_date"),
            }
    except Exception:
        pass
    _RAW_SELLER_META_CACHE = out
    return out


def _load_census_summary(census_path: str = CENSUS_PATH):
    """Best-effort load of per-property lifecycle summary from market_census.jsonl.gz."""
    try:
        from market_census import summarize_census_lifecycle
        return summarize_census_lifecycle(census_path)
    except Exception:
        return {}, None


class LiveListingsService:
    def __init__(self, prediction_service, data_loader, auto_load: bool = True):
        self.prediction_service = prediction_service
        self.data_loader = data_loader
        self.listings_df = None
        self.date_used = None
        if auto_load:
            self.load_or_generate()

    def load_or_generate(self):
        """Load from CSV cache if fresh, otherwise parse + predict (falling back to latest cache when no local HTML)."""
        cached_df = None
        cached_date = None
        if os.path.exists(CACHE_CSV):
            try:
                df = pd.read_csv(CACHE_CSV)
                if "date_obtained" in df.columns and len(df) > 0:
                    cached_df = df
                    cached_date = str(df["date_obtained"].iloc[0])
                    if cached_date == str(date.today()):
                        self.listings_df = df
                        self.date_used = cached_date
                        print(f"Live listings: loaded {len(df)} from cache ({cached_date})")
                        return
            except Exception as e:
                print(f"Live listings: failed reading cache {CACHE_CSV}: {e}")

        self._generate()
        if (self.listings_df is None or len(self.listings_df) == 0) and cached_df is not None:
            self.listings_df = cached_df
            self.date_used = cached_date
            print(f"Live listings: no local HTML scrape; using synced cache ({len(cached_df)} listings from {cached_date})")

    def refresh(self):
        """Force re-parse + re-predict, or reload synced CSV cache when no local HTML files exist."""
        html_files, _ = self._find_html_files()
        if html_files:
            self._generate()
        elif os.path.exists(CACHE_CSV):
            df = pd.read_csv(CACHE_CSV)
            self.listings_df = df
            self.date_used = str(df["date_obtained"].iloc[0]) if ("date_obtained" in df.columns and len(df) > 0) else None
            print(f"Live listings: reloaded synced cache ({len(df)} listings, {self.date_used})")
        else:
            self._generate()
        return {"count": len(self.listings_df) if self.listings_df is not None else 0, "date_used": self.date_used}

    def _generate(self):
        """Scan HTML files, parse with canonical `src/parser.py`, batch-score with Phase-7 bundle, cache CSV."""
        html_files, date_tag = self._find_html_files()
        if not html_files:
            print("Live listings: no HTML files found in last 7 days")
            self.listings_df = pd.DataFrame()
            self.date_used = None
            return

        if self.prediction_service is None or getattr(self.prediction_service, "bundle", None) is None:
            print("Live listings: production bundle not loaded; skipping scoring")
            self.listings_df = pd.DataFrame()
            self.date_used = None
            return

        iso_date = f"{date_tag[4:8]}-{date_tag[2:4]}-{date_tag[0:2]}"
        self.date_used = iso_date
        total = len(html_files)
        print(f"Live listings: processing {total} files from {iso_date}...")

        parsed_rows = []
        meta_rows = []
        parse_errors = 0

        for i, (html_path, property_id) in enumerate(html_files):
            if (i + 1) % 100 == 0:
                print(f"  Parsing {i + 1}/{total}...")
            try:
                with open(html_path, "r", encoding="utf-8", errors="replace") as f:
                    html = f.read()
                fake_url = f"https://www.immoweb.be/nl/zoekertje/property/te-koop/gent/9000/{property_id}"
                parsed = self.prediction_service.parse_immoweb_html(html, fake_url)
                asking = parsed.get("price")
                area = parsed.get("livable_area")
                if not asking or not area or float(asking) <= 0 or float(area) <= 0:
                    continue
                parsed_rows.append(parsed)

                street = str(parsed.get("street") or "").strip()
                house_num = str(parsed.get("house_number") or "").strip()
                postal = str(parsed.get("postal_code") or "").strip()
                city = str(parsed.get("city") or "").strip()
                addr_left = f"{street} {house_num}".strip()
                addr_right = f"{postal} {city}".strip()
                address = ", ".join(p for p in (addr_left, addr_right) if p)

                meta_rows.append({
                    "property_id": str(property_id),
                    "address": address,
                    "url": fake_url,
                    "asking_price_eur": float(asking),
                    "livable_area": float(area),
                    "bedrooms": parsed.get("number_of_bedrooms"),
                    "condition": parsed.get("building_condition"),
                    "energy_label": parsed.get("energy_label"),
                    "property_type": parsed.get("property_type"),
                    "latitude": parsed.get("latitude"),
                    "longitude": parsed.get("longitude"),
                    "seller_type": parsed.get("seller_type"),
                    "agency": parsed.get("immo_office_name"),
                    "price_type": parsed.get("price_type"),
                    "is_biddit_sale": parsed.get("is_biddit_sale"),
                    "is_public_sale": parsed.get("is_public_sale"),
                    "publication_date": parsed.get("publication_date"),
                })
            except Exception:
                parse_errors += 1

        if not parsed_rows:
            print(f"Live listings: no valid properties parsed ({parse_errors} errors)")
            self.listings_df = pd.DataFrame()
            return

        print(f"  Parsed {len(parsed_rows)} properties ({parse_errors} errors). Batch scoring...")
        pred_out = self.prediction_service.predict_batch_parsed(parsed_rows)
        feat_df = pred_out["feat_df"]

        # Leak-free OOF lookup for any listing that was part of the training corpus:
        # avoids full-fit memorization shrinking genuine deals by ~40%.
        oof_lookup: dict[str, tuple[float, float]] = {}
        adf = getattr(self.data_loader, "analytics_df", None) if self.data_loader is not None else None
        if isinstance(adf, pd.DataFrame) and not adf.empty and "property_id" in adf.columns:
            has_mm = "pred_mm_eur" in adf.columns
            has_tt = "pred_tt_eur" in adf.columns
            if has_mm or has_tt:
                for _, orow in adf.iterrows():
                    opid = str(orow["property_id"])
                    p_mm = pd.to_numeric(orow.get("pred_mm_eur"), errors="coerce") if has_mm else float("nan")
                    p_tt = pd.to_numeric(orow.get("pred_tt_eur"), errors="coerce") if has_tt else float("nan")
                    best_oof = float(p_mm) if pd.notna(p_mm) and p_mm > 0 else (float(p_tt) if pd.notna(p_tt) and p_tt > 0 else None)
                    if best_oof is not None:
                        oof_lookup[opid] = (best_oof, 14.5 if (pd.notna(p_mm) and p_mm > 0) else 15.8)

        oof_routed = 0
        census_map, latest_census_iso = _load_census_summary()
        output_rows = []
        for i, meta in enumerate(meta_rows):
            predicted_eur = float(pred_out["predicted_eur"][i])
            low_eur = float(pred_out["low_eur"][i])
            high_eur = float(pred_out["high_eur"][i])
            hw_pct = float(pred_out["interval_halfwidth_pct"][i])
            val_source = "live_inference"

            oof_hit = oof_lookup.get(meta["property_id"])
            if oof_hit is not None:
                oof_pred, default_hw_pct = oof_hit
                ratio = oof_pred / max(predicted_eur, 1.0)
                predicted_eur = oof_pred
                if low_eur > 0 and high_eur > 0 and ratio > 0:
                    # Preserve heteroscedastic conformal half-width around the leak-free OOF point estimate
                    low_eur = low_eur * ratio
                    high_eur = high_eur * ratio
                else:
                    hw_frac = default_hw_pct / 100.0
                    low_eur = predicted_eur / (1.0 + hw_frac)
                    high_eur = predicted_eur * (1.0 + hw_frac)
                    hw_pct = default_hw_pct
                val_source = "oof_holdout"
                oof_routed += 1

            # If census captured an even newer asking price (e.g. price cut detected on search page),
            # use it so delta & price-cut badges stay immediately up to date!
            cinfo = census_map.get(meta["property_id"])
            asking_eur = meta["asking_price_eur"]
            if cinfo and cinfo.get("latest_price"):
                asking_eur = float(cinfo["latest_price"])

            delta_eur = predicted_eur - asking_eur
            delta_pct = (delta_eur / asking_eur * 100.0) if asking_eur else 0.0
            if asking_eur < low_eur:
                band_position = "below_band"
            elif asking_eur > high_eur:
                band_position = "above_band"
            else:
                band_position = "inside_band"

            nbh = None
            if "neighbourhood" in feat_df.columns and pd.notna(feat_df["neighbourhood"].iloc[i]):
                cand = str(feat_df["neighbourhood"].iloc[i])
                if cand and cand != "Unknown":
                    nbh = cand
            if not nbh and meta["latitude"] and meta["longitude"] and self.data_loader:
                nbh = self.data_loader.get_neighbourhood_spatial(float(meta["latitude"]), float(meta["longitude"]))

            row_out = {
                "property_id": meta["property_id"],
                "address": meta["address"],
                "url": meta["url"],
                "asking_price": round(asking_eur),
                "predicted_price": round(predicted_eur),
                "low_eur": round(low_eur),
                "high_eur": round(high_eur),
                "interval_halfwidth_pct": round(hw_pct, 1),
                "band_position": band_position,
                "delta_eur": round(delta_eur),
                "delta_pct": round(float(delta_pct), 1),
                "livable_area": meta["livable_area"],
                "bedrooms": meta["bedrooms"],
                "condition": meta["condition"],
                "energy_label": meta["energy_label"],
                "property_type": meta["property_type"],
                "neighbourhood": nbh,
                "date_obtained": iso_date,
                "valuation_source": val_source,
                "seller_type": meta.get("seller_type"),
                "agency": meta.get("agency"),
                "price_type": meta.get("price_type"),
                "is_biddit_sale": meta.get("is_biddit_sale"),
                "is_public_sale": meta.get("is_public_sale"),
                "publication_date": meta.get("publication_date"),
                "source": "live",
            }
            if cinfo:
                row_out.update({
                    "first_seen": cinfo["first_seen"],
                    "last_seen": cinfo["last_seen"],
                    "days_since_last_seen": cinfo["days_since_last_seen"],
                    "latest_scrape_date": latest_census_iso or iso_date,
                    "listing_duration_days": cinfo["listing_duration_days"],
                    "had_price_cut": cinfo["had_price_cut"],
                    "price_cut_eur": cinfo["price_cut_eur"],
                    "price_cut_pct": cinfo["price_cut_pct"],
                    "is_under_option": cinfo["is_under_option"],
                    "availability_status": cinfo["availability_status"],
                })
            elif census_map:
                # We have a full-Ghent census from today, and this older HTML listing is NOT in it
                # -> it was removed / sold / out-of-Ghent since its HTML was scraped.
                row_out.update({
                    "latest_scrape_date": latest_census_iso or iso_date,
                    "had_price_cut": False,
                    "is_under_option": False,
                    "availability_status": "likely_gone",
                })
            output_rows.append(row_out)

        self.listings_df = pd.DataFrame(output_rows)
        os.makedirs(os.path.dirname(CACHE_CSV), exist_ok=True)
        self.listings_df.to_csv(CACHE_CSV, index=False)
        print(
            f"Live listings: scored & cached {len(self.listings_df)} listings ({iso_date}; "
            f"{oof_routed} OOF-holdout, {len(self.listings_df) - oof_routed} unseen live)"
        )

    def _find_html_files(self, window_days: int = _DEFAULT_LIVE_WINDOW_DAYS, data_dir: str | None = None):
        """Find scraped HTML files from the rolling last ``window_days`` days (latest file per property).

        Supports both the canonical scraper layout ``data/<pid>/full_source_<DDMMYYYY>.html``
        and the legacy nested layout ``data/*/*/<pid>_<DDMMYYYY>.html``.
        """
        root = data_dir or DATA_DIR
        if not os.path.isdir(root):
            return [], None

        today = date.today()
        seen: dict[str, str] = {}
        latest_tag: str | None = None

        # Scan newest date first so each property keeps its freshest HTML across the rolling window
        for days_ago in range(window_days):
            d = today - timedelta(days=days_ago)
            date_tag = d.strftime("%d%m%Y")

            canonical_matches = glob.glob(os.path.join(root, "*", f"full_source_{date_tag}.html"))
            for path in canonical_matches:
                pid = os.path.basename(os.path.dirname(path))
                if pid.isdigit() and pid not in seen:
                    seen[pid] = path
                    if latest_tag is None:
                        latest_tag = date_tag

            # Backward compatibility with legacy nested layout
            legacy_matches = glob.glob(os.path.join(root, "*", "*", f"*_{date_tag}.html"))
            for path in legacy_matches:
                basename = os.path.basename(path)
                pid = basename.rsplit("_", 1)[0]
                if pid.isdigit() and pid not in seen:
                    seen[pid] = path
                    if latest_tag is None:
                        latest_tag = date_tag

        if not seen:
            return [], None
        return [(path, pid) for pid, path in seen.items()], latest_tag

    def get_listings(self, neighbourhood=None):
        """Return list of live listing dicts, optionally filtered by neighbourhood."""
        if self.listings_df is None or len(self.listings_df) == 0:
            return []

        df = self.listings_df
        if neighbourhood:
            def _normalize(s):
                return str(s).lower().replace("_", " ").replace("-", " ").strip()
            target = _normalize(neighbourhood)
            mask = df["neighbourhood"].dropna().apply(lambda x: _normalize(x) == target)
            df = df.loc[mask[mask].index]

        df = df.sort_values("delta_pct", ascending=False)
        records = df.to_dict(orient="records")
        for rec in records:
            for k, v in rec.items():
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    rec[k] = None
        return records

    def get_deals(
        self,
        *,
        neighbourhood: str | None = None,
        property_type: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        min_predicted: float | None = None,
        max_predicted: float | None = None,
        min_epc: str | None = None,
        min_condition: str | None = None,
        min_area: float | None = None,
        min_bedrooms: int | None = None,
        regime: str | None = None,
        has_garden: bool = False,
        has_terrace: bool = False,
        price_cut_only: bool = False,
        min_jepa_dz: float | None = None,
        search: str | None = None,
        include_archive: bool = False,
        min_delta_pct: float | None = None,
        below_band_only: bool = False,
        available_only: bool = False,
        seller_type: str | None = None,
        min_dom_days: int | None = None,
        expired_only: bool = False,
        relisted_only: bool = False,
        include_outliers: bool = False,
        min_yield_pct: float | None = None,
        limit: int = 200,
    ) -> dict:
        """City-wide deal feed: uses live scraped listings when fresh, otherwise falls back
        to local Phase-7 OOF scored corpus listings (no Immoweb requests needed).
        """
        EPC_RANK = {"F": 0, "E": 1, "D": 2, "C": 3, "B": 4, "A": 5, "A+": 6, "A++": 7}
        COND_RANK = {
            "TO_RESTORE": 0,
            "TO_RENOVATE": 1,
            "TO_REFURBISH": 1,
            "TO_BE_DONE_UP": 2,
            "GOOD": 3,
            "FIRST_TIME_USED": 4,
            "JUST_RENOVATED": 4,
            "AS_NEW": 5,
        }

        if not include_archive and self.listings_df is not None and len(self.listings_df) > 0:
            df = self.listings_df.copy()
            source = "live_scrape"
            date_used = self.date_used

            # Overlay freshest census lifecycle fields if available (days on market, price cuts, under option, gone)
            census_map, latest_census_iso = _load_census_summary()
            if census_map and "property_id" in df.columns:
                pids_str = df["property_id"].astype(str)
                for col, key in (
                    ("first_seen", "first_seen"),
                    ("last_seen", "last_seen"),
                    ("days_since_last_seen", "days_since_last_seen"),
                    ("listing_duration_days", "listing_duration_days"),
                    ("had_price_cut", "had_price_cut"),
                    ("price_cut_eur", "price_cut_eur"),
                    ("price_cut_pct", "price_cut_pct"),
                    ("is_under_option", "is_under_option"),
                    ("availability_status", "availability_status"),
                ):
                    mapped = pids_str.map(lambda p, _k=key: census_map[p][_k] if p in census_map else None)
                    if col in df.columns:
                        df[col] = mapped.combine_first(df[col])
                    else:
                        df[col] = mapped
                if latest_census_iso:
                    df["latest_scrape_date"] = latest_census_iso
                    date_used = max(str(date_used or ""), latest_census_iso)

            if "band_position" not in df.columns and {"asking_price", "low_eur", "high_eur"}.issubset(df.columns):
                df["band_position"] = df.apply(
                    lambda r: (
                        "below_band" if r["asking_price"] < r["low_eur"]
                        else ("above_band" if r["asking_price"] > r["high_eur"] else "inside_band")
                    ),
                    axis=1,
                )
            if "availability_status" not in df.columns:
                df["availability_status"] = "active_recent"
                df["last_seen"] = self.date_used
                df["days_since_last_seen"] = 0
                df["latest_scrape_date"] = self.date_used
            else:
                df["availability_status"] = df["availability_status"].fillna("active_recent")
                if "days_since_last_seen" not in df.columns:
                    df["days_since_last_seen"] = 0
                else:
                    df["days_since_last_seen"] = df["days_since_last_seen"].fillna(0)
                if "last_seen" not in df.columns:
                    df["last_seen"] = self.date_used
                else:
                    df["last_seen"] = df["last_seen"].fillna(self.date_used)
                if "latest_scrape_date" not in df.columns:
                    df["latest_scrape_date"] = date_used
        else:
            source = "corpus_full" if include_archive else "corpus_recent"
            date_used = None
            adf = getattr(self.data_loader, "analytics_df", None) if self.data_loader is not None else None
            if not isinstance(adf, pd.DataFrame) or adf.empty or "pred_mm_eur" not in adf.columns:
                return {"deals": [], "source": "empty", "date_used": None, "total": 0}

            sub = adf.copy()
            if "date_obtained" in sub.columns:
                sub["_dt"] = pd.to_datetime(sub["date_obtained"], errors="coerce")
                # Prefer last_seen_str if present so listings first seen earlier but STILL active
                # in the latest scrape stay included in the recent deal pool!
                if "last_seen_str" in sub.columns:
                    sub["_last_dt"] = pd.to_datetime(sub["last_seen_str"], errors="coerce").fillna(sub["_dt"])
                else:
                    sub["_last_dt"] = sub["_dt"]
                max_dt = sub["_last_dt"].max()
                if pd.notna(max_dt):
                    date_used = max_dt.strftime("%Y-%m-%d")
                    if not include_archive:
                        cutoff = max_dt - pd.Timedelta(days=90)
                        recent = sub[sub["_last_dt"] >= cutoff]
                        if len(recent) >= 100:
                            sub = recent
            if "normal_mask" in sub.columns:
                sub = sub[sub["normal_mask"].fillna(True).astype(bool)]

            # Deduplicate identical physical listings (same neighbourhood + asking + area + beds + EPC)
            dedup_cols = [c for c in ("neighbourhood", "price_eur", "livable_area", "number_of_bedrooms", "energy_label") if c in sub.columns]
            if len(dedup_cols) >= 3:
                sort_col = "_last_dt" if "_last_dt" in sub.columns else ("_dt" if "_dt" in sub.columns else "property_id")
                sub = sub.sort_values(sort_col).drop_duplicates(subset=dedup_cols, keep="last")

            asking = pd.to_numeric(sub["price_eur"] if "price_eur" in sub.columns else sub["price"] * 1000.0, errors="coerce")
            pred = pd.to_numeric(sub["pred_mm_eur"], errors="coerce")
            valid = asking.notna() & pred.notna() & (asking > 0) & (pred > 0)
            sub = sub.loc[valid].copy()
            asking = asking.loc[valid]
            pred = pred.loc[valid]

            # Calibrated ~14.5% median 80% conformal half-width on multimodal OOF
            hw_frac = 0.145
            low_eur = pred / (1.0 + hw_frac)
            high_eur = pred * (1.0 + hw_frac)
            delta_eur = pred - asking
            delta_pct = delta_eur / asking * 100.0
            band_pos = pd.Series("inside_band", index=sub.index)
            band_pos = band_pos.mask(asking < low_eur, "below_band")
            band_pos = band_pos.mask(asking > high_eur, "above_band")

            nbh_col = "neighbourhood_display" if "neighbourhood_display" in sub.columns else "neighbourhood"
            pids = sub["property_id"].astype(str)
            ptype = (
                sub["property_type_label"]
                if "property_type_label" in sub.columns
                else sub["property_type_HOUSE"].map(lambda x: "HOUSE" if int(x or 0) == 1 else "APARTMENT")
            )

            # Build human-readable street address when available
            def _make_addr(r):
                st = str(r.get("street") or "").strip()
                hn = str(r.get("house_number") or "").strip()
                pc = str(r.get("postal_code") or "9000").strip()
                nb = str(r.get(nbh_col) or "").strip()
                if st and st.lower() not in ("nan", "none"):
                    left = f"{st} {hn}".strip() if hn and hn.lower() not in ("nan", "none") else st
                    return f"{left}, {pc} Gent"
                return f"{nb} · {pc} Gent"

            # Availability status derived from latest scrape snapshot
            days_ago = pd.to_numeric(sub["days_since_last_seen"], errors="coerce").fillna(999).astype(int) if "days_since_last_seen" in sub.columns else pd.Series(999, index=sub.index)
            is_opt = sub["is_under_option_latest"].fillna(False).astype(bool) if "is_under_option_latest" in sub.columns else (sub["is_under_option"].fillna(False).astype(bool) if "is_under_option" in sub.columns else pd.Series(False, index=sub.index))
            is_sold = sub["is_sold_or_rented"].fillna(False).astype(bool) if "is_sold_or_rented" in sub.columns else pd.Series(False, index=sub.index)
            avail_status = pd.Series("likely_gone", index=sub.index)
            avail_status = avail_status.mask(days_ago <= 14, "seen_recently")
            avail_status = avail_status.mask(days_ago <= 3, "active_recent")
            avail_status = avail_status.mask(is_opt, "under_option")
            avail_status = avail_status.mask(is_sold, "sold_or_rented")

            def _col(name, default=None):
                return sub[name] if name in sub.columns else default

            def _bool_col(name):
                if name not in sub.columns:
                    return False
                return sub[name].fillna(False).astype(bool)

            def _num_col(name, ndigits=None):
                if name not in sub.columns:
                    return None
                s = pd.to_numeric(sub[name], errors="coerce")
                return s.round(ndigits) if ndigits is not None else s

            df = pd.DataFrame({
                "property_id": pids,
                "address": sub.apply(_make_addr, axis=1),
                "url": "https://www.immoweb.be/nl/zoekertje/property/te-koop/gent/9000/" + pids,
                "asking_price": asking.round().astype(int),
                "predicted_price": pred.round().astype(int),
                "low_eur": low_eur.round().astype(int),
                "high_eur": high_eur.round().astype(int),
                "interval_halfwidth_pct": 14.5,
                "band_position": band_pos,
                "delta_eur": delta_eur.round().astype(int),
                "delta_pct": delta_pct.round(1),
                "livable_area": _num_col("livable_area"),
                "property_size": _num_col("property_size"),
                "bedrooms": _num_col("number_of_bedrooms"),
                "bathrooms": _num_col("number_of_bathrooms"),
                "year_built": _num_col("year_built"),
                "condition": sub["building_condition"],
                "energy_label": sub["energy_label"],
                "primary_energy_consumption": _num_col("primary_energy_consumption"),
                "property_type": ptype,
                "property_subtype": _col("property_subtype"),
                "neighbourhood": sub[nbh_col],
                "neighbourhood_key": sub["neighbourhood"],
                "postal_code": _col("postal_code"),
                "dist_from_center": _num_col("dist_from_center", 2),
                "has_garden": _bool_col("has_garden"),
                "garden_surface": _num_col("garden_surface"),
                "has_terrace": _bool_col("has_terrace"),
                "terrace_surface": _num_col("terrace_surface"),
                "has_lift": _bool_col("has_lift"),
                "has_photovoltaic_panels": _bool_col("has_photovoltaic_panels"),
                "has_heat_pump": _bool_col("has_heat_pump"),
                "cadastral_income": _num_col("cadastral_income"),
                "date_obtained": sub["_dt"].dt.strftime("%Y-%m-%d") if "_dt" in sub.columns else None,
                "first_seen": _col("first_seen_str"),
                "last_seen": _col("last_seen_str"),
                "days_since_last_seen": days_ago,
                "latest_scrape_date": _col("latest_scrape_date", date_used),
                "availability_status": avail_status,
                "listing_duration_days": _num_col("listing_duration_days"),
                "n_snapshots": _num_col("n_snapshots"),
                "is_under_option": is_opt,
                "had_price_cut": _bool_col("had_price_cut"),
                "price_cut_eur": _num_col("price_cut_eur", 0),
                "price_cut_pct": _num_col("price_cut_pct", 1),
                "agency": _col("agency_clean"),
                "title": _col("title"),
                "description_snippet": _col("description_snippet"),
                "vision_delta_eur": _num_col("vision_delta_eur", 0),
                "vision_delta_pct": _num_col("vision_delta_pct", 1),
                "property_regime": sub["property_regime"].fillna("residential") if "property_regime" in sub.columns else "residential",
                "jepa_dz_quality": _num_col("jepa_dz_quality", 2),
                "jepa_energy_sym": _num_col("jepa_energy_sym", 2),
                "vis_pct_any_render": (_num_col("vis_pct_any_render") * 100.0).round(0) if "vis_pct_any_render" in sub.columns else None,
                "has_renders": _bool_col("has_renders"),
                "has_condition_mislabel": _bool_col("has_condition_mislabel"),
                "has_text_under_option": _bool_col("has_text_under_option"),
                "caveat_codes": _col("caveat_codes"),
                "source": source,
            })

        # --- Post-valuation enrichment (Issues #26 & #27) ---
        # Strictly downstream of Phase-7 predictions (agency_blind=true invariant intact).
        raw_meta = _load_raw_seller_meta()
        agency_bias = _load_agency_bias_map()
        try:
            from api.timelines import get_timeline_index
            tl_index = get_timeline_index()
        except Exception:
            tl_index = None

        seller_classes: list[str] = []
        raw_seller_types: list[str | None] = []
        agency_names: list[str | None] = []
        agency_biases: list[float | None] = []
        dom_days_list: list[int | None] = []
        recently_expired_list: list[bool] = []
        sanity_flags_list: list[str | None] = []
        is_flagged_list: list[bool] = []
        is_relisted_list: list[bool] = []
        relist_count_list: list[int] = []
        total_episodes_list: list[int] = []
        cum_cut_eur_list: list[int | None] = []
        cum_cut_pct_list: list[float | None] = []
        tl_first_seen_list: list[str | None] = []
        agency_switches_list: list[int] = []

        for r in df.to_dict(orient="records"):
            pid = str(r.get("property_id") or "")
            rm = raw_meta.get(pid) or {}

            st = r.get("seller_type")
            if st is None or (isinstance(st, float) and math.isnan(st)):
                st = rm.get("seller_type")
            ag = r.get("agency")
            if ag is None or (isinstance(ag, float) and math.isnan(ag)) or str(ag).strip() == "":
                ag = rm.get("immo_office_name")
            if isinstance(ag, float) and math.isnan(ag):
                ag = None
            pt = r.get("price_type")
            if pt is None or (isinstance(pt, float) and math.isnan(pt)):
                pt = rm.get("price_type")
            biddit = r.get("is_biddit_sale") if "is_biddit_sale" in r else rm.get("is_biddit_sale")
            pub_sale = r.get("is_public_sale") if "is_public_sale" in r else rm.get("is_public_sale")
            pub_date = r.get("publication_date") if "publication_date" in r else rm.get("publication_date")

            s_class = classify_seller_type(
                seller_type=st,
                immo_office_name=ag,
                price_type=pt,
                is_biddit_sale=biddit,
                is_public_sale=pub_sale,
            )
            seller_classes.append(s_class)
            raw_seller_types.append(str(st).strip() if st and not (isinstance(st, float) and math.isnan(st)) else None)
            ag_clean = str(ag).strip() if ag and str(ag).strip().lower() not in ("nan", "none", "null") else None
            agency_names.append(ag_clean)
            agency_biases.append(agency_bias.get(ag_clean.lower()) if ag_clean else None)

            dom = _compute_dom_days(
                publication_date=pub_date,
                listing_duration_days=r.get("listing_duration_days"),
                first_seen=r.get("first_seen"),
                ref_date=str(r.get("latest_scrape_date") or date_used or "") or None,
            )

            tl_sum = tl_index.get_summary_for_pid(pid) if tl_index is not None else None
            if tl_sum and tl_sum.get("timeline_span_days") is not None:
                # True market age across relist episodes if larger than single-pid DOM
                span_d = int(tl_sum["timeline_span_days"])
                if dom is None or span_d > dom:
                    dom = span_d

            dom_days_list.append(dom)

            avail = str(r.get("availability_status") or "")
            is_opt_row = bool(r.get("is_under_option") is True)
            recently_expired_list.append(avail == "likely_gone" and not is_opt_row)

            s_flags = compute_sanity_flags(
                asking_price=r.get("asking_price"),
                livable_area=r.get("livable_area"),
                delta_pct=r.get("delta_pct"),
                price_type=pt,
                seller_class=s_class,
                is_biddit_sale=biddit,
                is_public_sale=pub_sale,
            )
            sanity_flags_list.append("|".join(s_flags) if s_flags else None)
            is_flagged_list.append(len(s_flags) > 0)

            if tl_sum:
                is_relisted_list.append(bool(tl_sum.get("is_relisted")))
                relist_count_list.append(int(tl_sum.get("relist_count") or 0))
                total_episodes_list.append(int(tl_sum.get("total_episodes") or 1))
                cum_cut_eur_list.append(tl_sum.get("cumulative_price_cut_eur"))
                cum_cut_pct_list.append(tl_sum.get("cumulative_price_cut_pct"))
                tl_first_seen_list.append(tl_sum.get("timeline_first_seen"))
                agency_switches_list.append(int(tl_sum.get("agency_switches") or 0))
            else:
                is_relisted_list.append(False)
                relist_count_list.append(0)
                total_episodes_list.append(1)
                cum_cut_eur_list.append(None)
                cum_cut_pct_list.append(None)
                tl_first_seen_list.append(None)
                agency_switches_list.append(0)

        df["seller_class"] = seller_classes
        df["seller_type"] = raw_seller_types
        df["agency"] = agency_names
        df["agency_overpricing_bias_pct"] = agency_biases
        df["dom_days"] = dom_days_list
        df["recently_expired"] = recently_expired_list
        df["sanity_flags"] = sanity_flags_list
        df["is_outlier_flagged"] = is_flagged_list
        df["is_relisted"] = is_relisted_list
        df["relist_count"] = relist_count_list
        df["total_episodes"] = total_episodes_list
        df["cumulative_price_cut_eur"] = cum_cut_eur_list
        df["cumulative_price_cut_pct"] = cum_cut_pct_list
        df["timeline_first_seen"] = tl_first_seen_list
        df["agency_switches"] = agency_switches_list

        # Issue #32 — Separate survival/clearing probabilities + buyer urgency badge
        try:
            from api.clearing import classify_urgency_tier, get_clearing_service
            clearing_svc = get_clearing_service()
            clearing_preds = clearing_svc.score_frame(df)
        except Exception:
            clearing_preds = None
            classify_urgency_tier = None  # type: ignore[assignment]

        if clearing_preds is not None and len(clearing_preds) == len(df) and classify_urgency_tier is not None:
            p_opt_col = clearing_preds["p_under_option_30d"].to_numpy()
            p_cut_col = clearing_preds["p_price_cut_60d"].to_numpy()
            deltas_arr = pd.to_numeric(df["delta_pct"], errors="coerce").to_numpy()
            tiers, labels, windows = [], [], []
            for p_o, p_c, d_val, dom_v in zip(p_opt_col, p_cut_col, deltas_arr, dom_days_list):
                info = classify_urgency_tier(
                    float(p_o),
                    float(p_c),
                    delta_pct=None if (isinstance(d_val, float) and math.isnan(d_val)) else float(d_val),
                    dom_days=dom_v,
                )
                tiers.append(info["tier"])
                labels.append(info["label"])
                windows.append(info["estimated_clearing_window"])
            df["p_under_option_30d"] = [round(float(x), 4) for x in p_opt_col]
            df["p_price_cut_60d"] = [round(float(x), 4) for x in p_cut_col]
            df["urgency_tier"] = tiers
            df["urgency_label"] = labels
            df["estimated_clearing_window"] = windows
        else:
            df["p_under_option_30d"] = None
            df["p_price_cut_60d"] = None
            df["urgency_tier"] = None
            df["urgency_label"] = None
            df["estimated_clearing_window"] = None

        # Issue #31 — Post-hoc Statbel Asking-to-Sold Closing Calibration (fair asking -> expected closing & bid band)
        try:
            from api.closing_calibration import get_closing_calibration_service
            cal_svc = get_closing_calibration_service()
            if cal_svc.is_available:
                closing_est_list: list[int | None] = []
                closing_disc_list: list[float | None] = []
                bid_low_list: list[int | None] = []
                bid_high_list: list[int | None] = []
                pred_vals = pd.to_numeric(df["predicted_price"], errors="coerce").to_numpy()
                ask_vals = pd.to_numeric(df["asking_price"], errors="coerce").to_numpy()
                ptype_vals = df["property_type"].astype(str).tolist()
                epc_vals = df["energy_label"].tolist() if "energy_label" in df.columns else [None] * len(df)
                cut_vals = df["had_price_cut"].tolist() if "had_price_cut" in df.columns else [False] * len(df)
                for p_v, a_v, pt_v, epc_v, dom_v, cut_v, rel_v in zip(
                    pred_vals, ask_vals, ptype_vals, epc_vals, dom_days_list, cut_vals, is_relisted_list
                ):
                    est = cal_svc.estimate_closing(
                        fair_asking_eur=None if (isinstance(p_v, float) and math.isnan(p_v)) else float(p_v),
                        asking_price_eur=None if (isinstance(a_v, float) and math.isnan(a_v)) else float(a_v),
                        property_type=pt_v,
                        energy_label=None if (isinstance(epc_v, float) and math.isnan(epc_v)) else epc_v,
                        dom_days=dom_v,
                        had_price_cut=bool(cut_v) if cut_v is not None else False,
                        is_relisted=bool(rel_v),
                    )
                    if est:
                        closing_est_list.append(est["estimated_closing_price_eur"])
                        closing_disc_list.append(est["expected_closing_discount_pct"])
                        bid_low_list.append(est["bid_range_low_eur"])
                        bid_high_list.append(est["bid_range_high_eur"])
                    else:
                        closing_est_list.append(None)
                        closing_disc_list.append(None)
                        bid_low_list.append(None)
                        bid_high_list.append(None)
                df["estimated_closing_price_eur"] = closing_est_list
                df["expected_closing_discount_pct"] = closing_disc_list
                df["bid_range_low_eur"] = bid_low_list
                df["bid_range_high_eur"] = bid_high_list
            else:
                df["estimated_closing_price_eur"] = None
                df["expected_closing_discount_pct"] = None
                df["bid_range_low_eur"] = None
                df["bid_range_high_eur"] = None
        except Exception:
            df["estimated_closing_price_eur"] = None
            df["expected_closing_discount_pct"] = None
            df["bid_range_low_eur"] = None
            df["bid_range_high_eur"] = None

        # Issue #25 — Rental AVM & yield overlay (independent artifact; absent on Lite).
        try:
            from api.rental import get_rental_service
            rent_svc = get_rental_service()
            rent_df = rent_svc.score_frame(df) if rent_svc.is_available else None
            if rent_df is not None and len(rent_df) == len(df):
                for col in ("estimated_rent_eur", "rent_low_eur", "rent_high_eur",
                            "gross_yield_pct", "net_yield_pct"):
                    df[col] = rent_df[col].reindex(df.index).values
            else:
                for col in ("estimated_rent_eur", "rent_low_eur", "rent_high_eur",
                            "gross_yield_pct", "net_yield_pct"):
                    df[col] = None
        except Exception:
            for col in ("estimated_rent_eur", "rent_low_eur", "rent_high_eur",
                        "gross_yield_pct", "net_yield_pct"):
                df[col] = None

        # Issue #25 — min_yield_pct filter (gross yield, investor screen).
        if min_yield_pct is not None:
            y = pd.to_numeric(df.get("gross_yield_pct"), errors="coerce")
            df = df[y.notna() & (y >= float(min_yield_pct))].copy()

        # Apply user filters
        def _norm(s):
            return str(s).lower().replace("_", " ").replace("-", " ").replace("–", " ").strip()

        if neighbourhood and neighbourhood.lower() not in ("all", "any"):
            target = _norm(neighbourhood)
            m_nbh = df["neighbourhood"].fillna("").apply(lambda x: target in _norm(x))
            if "neighbourhood_key" in df.columns:
                m_nbh |= df["neighbourhood_key"].fillna("").apply(lambda x: target == _norm(x))
            df = df[m_nbh]

        if property_type and property_type.upper() in ("HOUSE", "APARTMENT"):
            df = df[df["property_type"].astype(str).str.upper() == property_type.upper()]

        if min_price is not None and min_price > 0:
            df = df[pd.to_numeric(df["asking_price"], errors="coerce") >= min_price]

        if max_price is not None and max_price > 0:
            df = df[pd.to_numeric(df["asking_price"], errors="coerce") <= max_price]

        if min_predicted is not None and min_predicted > 0:
            df = df[pd.to_numeric(df["predicted_price"], errors="coerce") >= min_predicted]

        if max_predicted is not None and max_predicted > 0:
            df = df[pd.to_numeric(df["predicted_price"], errors="coerce") <= max_predicted]

        if min_epc and min_epc.upper().rstrip("+") in EPC_RANK:
            min_rank = EPC_RANK[min_epc.upper().rstrip("+")]
            df = df[df["energy_label"].astype(str).str.upper().map(EPC_RANK).fillna(-1) >= min_rank]

        if min_condition and min_condition.upper().rstrip("+") in COND_RANK:
            min_cr = COND_RANK[min_condition.upper().rstrip("+")]
            df = df[df["condition"].astype(str).str.upper().map(COND_RANK).fillna(-1) >= min_cr]

        if min_area is not None and min_area > 0:
            df = df[pd.to_numeric(df["livable_area"], errors="coerce") >= min_area]

        if min_bedrooms is not None and min_bedrooms > 0:
            df = df[pd.to_numeric(df["bedrooms"], errors="coerce") >= min_bedrooms]

        if regime and regime.lower() not in ("all", "any"):
            if "property_regime" in df.columns:
                if regime.lower() == "non_standard":
                    df = df[df["property_regime"].fillna("residential") != "residential"]
                else:
                    df = df[df["property_regime"].fillna("residential") == regime.lower()]

        if has_garden and "has_garden" in df.columns:
            df = df[df["has_garden"].fillna(False).astype(bool)]

        if has_terrace and "has_terrace" in df.columns:
            df = df[df["has_terrace"].fillna(False).astype(bool)]

        if price_cut_only and "had_price_cut" in df.columns:
            df = df[df["had_price_cut"].fillna(False).astype(bool)]

        if min_jepa_dz is not None and "jepa_dz_quality" in df.columns:
            df = df[pd.to_numeric(df["jepa_dz_quality"], errors="coerce") >= min_jepa_dz]

        if search and search.strip():
            q = search.strip().lower()
            cols_to_search = [c for c in ("address", "neighbourhood", "title", "description_snippet", "agency", "property_id") if c in df.columns]
            if cols_to_search:
                m_q = pd.Series(False, index=df.index)
                for col in cols_to_search:
                    m_q |= df[col].fillna("").astype(str).str.lower().str.contains(q, regex=False)
                df = df[m_q]

        if min_delta_pct is not None:
            df = df[pd.to_numeric(df["delta_pct"], errors="coerce") >= min_delta_pct]

        if below_band_only and "band_position" in df.columns:
            df = df[df["band_position"] == "below_band"]

        if available_only and "availability_status" in df.columns:
            df = df[df["availability_status"].isin(["active_recent", "seen_recently"])]

        if seller_type and seller_type.lower() not in ("all", "any"):
            target_st = seller_type.strip().lower()
            if target_st in ("fsbo", "private_seller"):
                target_st = "private"
            elif target_st in ("notary", "auction", "public_sale"):
                target_st = "notary_auction"
            df = df[df["seller_class"].astype(str).str.lower() == target_st]

        if min_dom_days is not None and min_dom_days > 0:
            df = df[pd.to_numeric(df["dom_days"], errors="coerce").fillna(-1) >= min_dom_days]

        if expired_only:
            df = df[df["recently_expired"].fillna(False).astype(bool)]

        if relisted_only:
            df = df[df["is_relisted"].fillna(False).astype(bool)]

        n_outliers_hidden = 0
        if not include_outliers and "is_outlier_flagged" in df.columns:
            outlier_mask = df["is_outlier_flagged"].fillna(False).astype(bool)
            n_outliers_hidden = int(outlier_mask.sum())
            df = df[~outlier_mask]

        df = df.sort_values("delta_pct", ascending=False)
        total_matched = len(df)
        records = df.head(max(1, min(int(limit), 500))).to_dict(orient="records")
        for rec in records:
            for k, v in rec.items():
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    rec[k] = None
        return {
            "deals": records,
            "total": total_matched,
            "outliers_hidden": n_outliers_hidden,
            "source": source,
            "date_used": date_used,
        }

    def get_count(self):
        count = len(self.listings_df) if self.listings_df is not None else 0
        return {"count": count, "date_used": self.date_used}
