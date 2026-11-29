"""Issue #31 — Post-hoc Asking-to-Sold Closing Calibration & Statbel Deed Benchmark Service.

Lightweight (~97 KB JSON, <1 MB RAM, VPS-Lite safe) service reading
``outputs/models/production/closing_calibration.json`` (built by
``src/build_closing_calibration.py``) to estimate for any Ghent property:
  - ``estimated_closing_price_eur``: calibrated expected deed/closing price
  - ``expected_closing_discount_pct``: % below Phase-7 Fair Asking Value
  - ``expected_discount_vs_asking_pct``: % below current Asking Price (when known)
  - ``bid_range_low_eur`` / ``bid_range_high_eur``: practical buyer bid strategy band
  - ``sector_deed_benchmark``: official Statbel NIS9 statistical-sector realized
    deed quartiles (Q25/Q50/Q75, indexed to latest 2026 Gent NIS5 level) when the
    sector has >=16 deeds, plus Gent citywide NIS5 realized benchmark fallback.

Strictly post-hoc: never modifies or leaks into the core Phase-7 asking-price AVM.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION_PATH = (
    PROJECT_ROOT / "outputs" / "models" / "production" / "closing_calibration.json"
)


def _norm_ptype(raw: Any) -> str:
    s = str(raw or "").strip().upper()
    if "APART" in s or "FLAT" in s or "STUDIO" in s or "PENTHOUSE" in s or "DUPLEX" in s:
        return "APARTMENT"
    return "HOUSE"


def _norm_epc(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if not s:
        return None
    ch = s[0]
    return ch if ch in ("A", "B", "C", "D", "E", "F") else None


def _round_500(val: float) -> int:
    return int(round(val / 500.0) * 500)


class ClosingCalibrationService:
    """Thread-safe read-only loader for Statbel + clearing-signal closing calibration."""

    def __init__(self, artifact_path: Path | str | None = None):
        env_path = os.environ.get("GHENT_CLOSING_CAL_PATH")
        self.artifact_path = Path(artifact_path or env_path or DEFAULT_CALIBRATION_PATH)
        self._data: dict[str, Any] | None = None
        self._load_attempted = False

    def _ensure_loaded(self) -> dict[str, Any] | None:
        if self._load_attempted:
            return self._data
        self._load_attempted = True
        if not self.artifact_path.exists():
            return None
        try:
            with open(self.artifact_path, "r", encoding="utf-8") as f:
                self._data = json.load(f)
        except Exception:
            self._data = None
        return self._data

    @property
    def is_available(self) -> bool:
        return self._ensure_loaded() is not None

    def get_audit_report(self) -> dict[str, Any] | None:
        """Return full Statbel asking-vs-deed audit report (for Insights / API)."""
        data = self._ensure_loaded()
        if not data:
            return None
        return {
            "built_at": data.get("built_at"),
            "methodology": data.get("methodology"),
            "nis5_ghent_deed_benchmarks": data.get("nis5_ghent_deed_benchmarks"),
            "quarterly_asking_vs_deed_audit": data.get("quarterly_asking_vs_deed_audit"),
            "sector_quality_diagnostics": data.get("sector_quality_diagnostics"),
            "clearing_discount_params": data.get("clearing_discount_params"),
            "clearing_weight_ablation": data.get("clearing_weight_ablation"),
        }

    def get_sector_benchmark(
        self,
        statbel_sector: str | None,
        property_type: str | None = "HOUSE",
    ) -> dict[str, Any] | None:
        data = self._ensure_loaded()
        if not data or not statbel_sector:
            return None
        ptype = _norm_ptype(property_type)
        sec_map = (data.get("sector_deed_benchmarks") or {}).get(ptype) or {}
        return sec_map.get(str(statbel_sector).strip())

    def estimate_closing(
        self,
        *,
        fair_asking_eur: float | None,
        asking_price_eur: float | None = None,
        property_type: str | None = "HOUSE",
        energy_label: str | None = None,
        dom_days: float | None = None,
        statbel_sector: str | None = None,
        had_price_cut: bool = False,
        is_relisted: bool = False,
    ) -> dict[str, Any] | None:
        """Estimate calibrated closing/deed price, discount %, and buyer bid strategy range."""
        data = self._ensure_loaded()
        if not data or fair_asking_eur is None or not math.isfinite(float(fair_asking_eur)):
            return None
        fair = float(fair_asking_eur)
        if fair <= 0:
            return None

        ptype = _norm_ptype(property_type)
        epc = _norm_epc(energy_label)
        params = (data.get("clearing_discount_params") or {}).get(ptype) or {}

        base_disc = float(params.get("base_closing_discount_vs_fair_pct", 3.9 if ptype == "HOUSE" else 5.7))
        epc_adj = float((params.get("epc_discount_adjustment_pct") or {}).get(epc or "", 0.0))

        # Stale DOM / relist / overpricing negotiation leverage adjustments (conservative, bounded)
        dom_adj = 0.0
        if dom_days is not None and math.isfinite(float(dom_days)):
            d = float(dom_days)
            if d >= 90:
                dom_adj = 2.0
            elif d >= 60:
                dom_adj = 1.2
            elif d >= 30:
                dom_adj = 0.5
        if is_relisted:
            dom_adj += 0.8
        if had_price_cut:
            # Already cut asking — seller is actively moving toward market, slightly less incremental cut vs fair
            dom_adj += 0.4

        # Total expected closing discount below Fair Asking Value (bounded to realistic 1.0% - 14.0%)
        disc_vs_fair = float(np.clip(base_disc + epc_adj + dom_adj, 1.0, 14.0))
        closing_est = fair * (1.0 - disc_vs_fair / 100.0)

        # If asking price is below our calibrated closing estimate (genuine bargain!),
        # closing price won't magically exceed asking unless bidding war, so anchor bid range cleanly
        ask = float(asking_price_eur) if (asking_price_eur is not None and math.isfinite(float(asking_price_eur)) and float(asking_price_eur) > 0) else None

        # Practical buyer bid range around estimated closing value
        if ask is not None and ask < closing_est * 0.99:
            # Asking is already priced to clear fast — expect offers near/at asking
            bid_low = _round_500(ask * 0.975)
            bid_high = _round_500(min(closing_est, ask * 1.02))
            bid_guidance = "Priced below typical closing level — limited discount room; move decisively near asking."
        elif ask is not None and ask > fair * 1.08:
            # Overpriced listing — strong negotiation room back toward closing estimate
            bid_low = _round_500(closing_est * 0.96)
            bid_high = _round_500(closing_est * 1.02)
            bid_guidance = "Listed well above fair value — anchor your opening bid near the calibrated closing band."
        else:
            bid_low = _round_500(closing_est * 0.965)
            bid_high = _round_500(closing_est * 1.02)
            if ask is not None:
                bid_high = min(bid_high, _round_500(ask))
            bid_guidance = "Typical Ghent secondary-market negotiation band based on Statbel deeds & clearing history."

        if bid_low > bid_high:
            bid_low = _round_500(bid_high * 0.96)

        disc_vs_ask = round((1.0 - closing_est / ask) * 100.0, 1) if ask else None

        sector_bench = self.get_sector_benchmark(statbel_sector, ptype)
        city_bench = (data.get("nis5_ghent_deed_benchmarks") or {}).get(ptype)

        return {
            "estimated_closing_price_eur": _round_500(closing_est),
            "expected_closing_discount_pct": round(disc_vs_fair, 1),
            "expected_discount_vs_asking_pct": disc_vs_ask,
            "bid_range_low_eur": bid_low,
            "bid_range_high_eur": bid_high,
            "bid_guidance": bid_guidance,
            "components": {
                "base_segment_discount_pct": round(base_disc, 1),
                "epc_adjustment_pct": round(epc_adj, 1),
                "dom_relist_adjustment_pct": round(dom_adj, 1),
            },
            "sector_deed_benchmark": sector_bench,
            "city_deed_benchmark": (
                {
                    "period": city_bench.get("latest_period"),
                    "p25_eur": city_bench.get("latest_p25"),
                    "p50_eur": city_bench.get("latest_p50"),
                    "p75_eur": city_bench.get("latest_p75"),
                }
                if city_bench
                else None
            ),
        }


_SINGLETON: ClosingCalibrationService | None = None


def get_closing_calibration_service() -> ClosingCalibrationService:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = ClosingCalibrationService()
    return _SINGLETON
