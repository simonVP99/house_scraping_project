"""Lazy singleton loader for Issue #26 cross-listing parcel/address timelines.

Reads the compact pre-built ``outputs/dataset/parcel_timelines.parquet`` (~0.95 MB,
~10 MB resident in RAM — safe for VPS Lite 2 GB budget) and exposes:
  - ``get_timeline(property_id)`` -> chronological episodes + summary metadata
  - ``get_summary_for_pid(property_id)`` -> compact deal-row fields
  - ``get_sibling_pids(property_id)`` -> non-quarantined physical-entity sibling pids
    (used by ``api/prediction.py::_lookup_oof_holdout`` to catch relisted duplicates
    under brand-new Immoweb IDs)
"""
from __future__ import annotations

import math
import os
from typing import Any

import pandas as pd

from api.config import PROJECT_DIR

TIMELINES_PARQUET_PATH = os.path.join(
    PROJECT_DIR, "outputs", "dataset", "parcel_timelines.parquet"
)


def _clean_num(val: Any, as_int: bool = False, ndigits: int = 2):
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return int(round(f)) if as_int else round(f, ndigits)
    except Exception:
        return None


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    s = str(val).strip()
    return s if s and s.lower() not in ("nan", "none", "null") else None


class ParcelTimelineIndex:
    """In-memory index over ``parcel_timelines.parquet``."""

    def __init__(self, parquet_path: str = TIMELINES_PARQUET_PATH):
        self.parquet_path = parquet_path
        self._loaded = False
        self._pid_to_tl: dict[str, str] = {}
        self._tl_episodes: dict[str, list[dict[str, Any]]] = {}
        self._tl_meta: dict[str, dict[str, Any]] = {}
        self._tl_pids: dict[str, list[str]] = {}

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.parquet_path or not os.path.exists(self.parquet_path):
            return
        try:
            df = pd.read_parquet(self.parquet_path)
        except Exception as exc:
            print(f"ParcelTimelineIndex: failed loading {self.parquet_path}: {exc}")
            return
        if df.empty or "timeline_id" not in df.columns or "property_id" not in df.columns:
            return

        # Build lightweight dicts in a single pass
        for row in df.to_dict(orient="records"):
            tl_id = str(row["timeline_id"])
            pid = str(row["property_id"])
            self._pid_to_tl[pid] = tl_id

            ep = {
                "property_id": pid,
                "first_seen": _clean_str(row.get("first_seen")),
                "last_seen": _clean_str(row.get("last_seen")),
                "duration_days": _clean_num(row.get("duration_days"), as_int=True) or 0,
                "n_snapshots": _clean_num(row.get("n_snapshots"), as_int=True) or 1,
                "initial_price": _clean_num(row.get("initial_price"), as_int=True),
                "latest_price": _clean_num(row.get("latest_price"), as_int=True),
                "price_change_pct": _clean_num(row.get("price_change_pct"), ndigits=1) or 0.0,
                "agency": _clean_str(row.get("agency")),
                "seller_type": _clean_str(row.get("seller_type")),
                "status": _clean_str(row.get("status")) or "listed",
                "gap_from_prev_days": _clean_num(row.get("gap_from_prev_days"), as_int=True),
            }
            self._tl_episodes.setdefault(tl_id, []).append(ep)

            pids_list = self._tl_pids.setdefault(tl_id, [])
            if pid not in pids_list:
                pids_list.append(pid)

            if tl_id not in self._tl_meta:
                self._tl_meta[tl_id] = {
                    "timeline_id": tl_id,
                    "match_tier": _clean_str(row.get("match_tier")) or "single_pid",
                    "is_quarantined": bool(row.get("is_quarantined", False)),
                    "total_pids": _clean_num(row.get("timeline_n_pids"), as_int=True) or 1,
                    "total_episodes": _clean_num(row.get("timeline_n_episodes"), as_int=True) or 1,
                    "first_seen": _clean_str(row.get("timeline_first_seen")),
                    "last_seen": _clean_str(row.get("timeline_last_seen")),
                    "total_span_days": _clean_num(row.get("timeline_total_span_days"), as_int=True) or 0,
                    "initial_price": _clean_num(row.get("timeline_initial_price"), as_int=True),
                    "latest_price": _clean_num(row.get("timeline_latest_price"), as_int=True),
                    "cumulative_price_change_eur": _clean_num(row.get("cumulative_price_change_eur"), as_int=True),
                    "cumulative_price_change_pct": _clean_num(row.get("cumulative_price_change_pct"), ndigits=1),
                }

        # Compute agency_switches per timeline once
        for tl_id, eps in self._tl_episodes.items():
            agencies = []
            for e in eps:
                ag = (e.get("agency") or "").strip()
                if ag and (not agencies or agencies[-1].lower() != ag.lower()):
                    agencies.append(ag)
            self._tl_meta[tl_id]["agency_switches"] = max(len(agencies) - 1, 0)
            self._tl_meta[tl_id]["agencies"] = agencies

    def get_timeline(self, property_id: str) -> dict[str, Any] | None:
        """Return full chronological timeline dict for ``property_id`` (or None if unseen)."""
        self._ensure_loaded()
        pid = str(property_id or "").strip()
        tl_id = self._pid_to_tl.get(pid)
        if not tl_id:
            return None
        meta = dict(self._tl_meta[tl_id])
        eps = [
            {**e, "is_current": (e["property_id"] == pid)}
            for e in self._tl_episodes.get(tl_id, [])
        ]
        relist_count = max(int(meta.get("total_episodes", 1)) - 1, 0)
        distinct_pid_relists = max(int(meta.get("total_pids", 1)) - 1, 0)
        return {
            **meta,
            "is_relisted": relist_count > 0 and not meta.get("is_quarantined", False),
            "relist_count": relist_count,
            "distinct_pid_relists": distinct_pid_relists,
            "episodes": eps,
        }

    def get_summary_for_pid(self, property_id: str) -> dict[str, Any] | None:
        """Compact summary for Deal Hunter rows & URL prediction responses."""
        self._ensure_loaded()
        pid = str(property_id or "").strip()
        tl_id = self._pid_to_tl.get(pid)
        if not tl_id:
            return None
        meta = self._tl_meta[tl_id]
        is_quar = bool(meta.get("is_quarantined", False))
        total_ep = int(meta.get("total_episodes", 1))
        total_pids = int(meta.get("total_pids", 1))
        relist_count = max(total_ep - 1, 0) if not is_quar else 0
        cum_eur = meta.get("cumulative_price_change_eur")
        cum_pct = meta.get("cumulative_price_change_pct")
        return {
            "timeline_id": tl_id,
            "is_relisted": relist_count > 0,
            "relist_count": relist_count,
            "total_episodes": total_ep,
            "total_pids": total_pids,
            "timeline_first_seen": meta.get("first_seen"),
            "timeline_span_days": meta.get("total_span_days"),
            "cumulative_price_cut_eur": int(-cum_eur) if (cum_eur is not None and cum_eur < 0) else None,
            "cumulative_price_cut_pct": round(float(-cum_pct), 1) if (cum_pct is not None and cum_pct < 0) else None,
            "cumulative_price_change_eur": cum_eur,
            "cumulative_price_change_pct": cum_pct,
            "agency_switches": int(meta.get("agency_switches", 0)),
            "is_quarantined": is_quar,
        }

    def get_sibling_pids(self, property_id: str) -> list[str]:
        """Return other ``property_id``s belonging to the same non-quarantined physical dwelling."""
        self._ensure_loaded()
        pid = str(property_id or "").strip()
        tl_id = self._pid_to_tl.get(pid)
        if not tl_id:
            return []
        meta = self._tl_meta.get(tl_id, {})
        if meta.get("is_quarantined"):
            return []
        return [p for p in self._tl_pids.get(tl_id, []) if p != pid]


_SINGLETON: ParcelTimelineIndex | None = None


def get_timeline_index() -> ParcelTimelineIndex:
    """Return process-wide lazy singleton :class:`ParcelTimelineIndex`."""
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = ParcelTimelineIndex()
    return _SINGLETON
