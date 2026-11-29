"""Issue #25 — API service wrapping the rental AVM bundle.

Lazy singleton so the ~200 KB ``rent_bundle.joblib`` is only loaded when a
rental number is actually requested, keeping VPS Lite startup fast and letting
the API run unchanged when the artifact is absent.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

PRODUCTION_BUNDLE_DIR = os.path.join(BASE_DIR, "outputs", "models", "production")
DEFAULT_BUNDLE_PATH = os.environ.get(
    "GHENT_RENT_BUNDLE_PATH", os.path.join(PRODUCTION_BUNDLE_DIR, "rent_bundle.joblib")
)

_SERVICE: "RentalService | None" = None


class RentalService:
    """Predicts monthly market rent, an 80% interval, and gross/net yield."""

    def __init__(self, bundle_path: str = DEFAULT_BUNDLE_PATH) -> None:
        self.bundle_path = bundle_path
        self._bundle = None
        self._load_attempted = False

    # -- lifecycle --------------------------------------------------------
    def _ensure_loaded(self) -> bool:
        if self._load_attempted:
            return self._bundle is not None
        self._load_attempted = True
        try:
            from rental_model import RentModelBundle
            if os.path.exists(self.bundle_path):
                self._bundle = RentModelBundle.load(self.bundle_path)
        except Exception:
            self._bundle = None
        return self._bundle is not None

    @property
    def is_available(self) -> bool:
        return self._ensure_loaded()

    @property
    def metrics(self) -> dict[str, Any]:
        if not self._ensure_loaded():
            return {}
        return dict(getattr(self._bundle, "metrics", {}) or {})

    # -- prediction -------------------------------------------------------
    def score_one(self, row: dict[str, Any]) -> dict[str, Any] | None:
        """Rent estimate + yield for a single property row (``None`` on any error)."""
        if not self._ensure_loaded():
            return None
        try:
            from rental_model import compute_yield, is_apartment, is_kot

            out = self._bundle.predict_one(row)
            if not out:
                return None

            ptype = row.get("property_type")
            subtype = row.get("property_subtype")
            area = row.get("livable_area")
            apt = is_apartment(ptype, subtype)

            # Kots are a genuinely different market; flag rather than pretend.
            if is_kot(subtype, area):
                out["is_kot"] = True
                out["note"] = (
                    "Student room (kot): rent is modelled from the general rental "
                    "distribution and is less reliable than a full dwelling."
                )
            else:
                out["is_kot"] = False

            price = row.get("price") or row.get("asking_price")
            if price is None:
                price = row.get("pred_mm_eur") or row.get("predicted_price")
            out["yield"] = compute_yield(out["estimated_rent_eur"], price, apt)
            out["rent_per_sqm_eur"] = (
                round(out["estimated_rent_eur"] / float(area), 2)
                if area and float(area) > 0 else None
            )
            return out
        except Exception:
            return None

    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame | None:
        """Vectorised rent + yield for a deal-frame; ``None`` if unavailable."""
        if not self._ensure_loaded() or df is None or len(df) == 0:
            return None
        try:
            from rental_model import compute_yield, is_apartment

            # The deal frame uses its own column names; map them onto the rental
            # model's contract. Without this the beds signal was silently lost
            # and every apartment was scored as an un-bedroom'd 140 m2 unit.
            rent_input = df.copy()
            if "number_of_bedrooms" not in rent_input.columns and "bedrooms" in rent_input.columns:
                rent_input["number_of_bedrooms"] = rent_input["bedrooms"]
            if "price" not in rent_input.columns and "asking_price" in rent_input.columns:
                rent_input["price"] = rent_input["asking_price"]

            base = self._bundle.predict_frame(rent_input)
            out = pd.DataFrame(index=df.index)
            out["estimated_rent_eur"] = base["estimated_rent_eur"]
            out["rent_low_eur"] = base["rent_low_eur"]
            out["rent_high_eur"] = base["rent_high_eur"]

            price = pd.to_numeric(
                df["asking_price"] if "asking_price" in df.columns else df.get("price"),
                errors="coerce",
            )
            apt_mask = pd.Series([
                is_apartment(t, s) for t, s in
                zip(df.get("property_type", pd.Series([None] * len(df))).tolist(),
                    df.get("property_subtype", pd.Series([None] * len(df))).tolist())
            ], index=df.index)

            gross = []
            net = []
            for rent, p, apt in zip(out["estimated_rent_eur"].tolist(), price.tolist(), apt_mask.tolist()):
                y = compute_yield(rent, p, bool(apt))
                gross.append(y["gross_yield_pct"] if y else None)
                net.append(y["net_yield_pct"] if y else None)
            out["gross_yield_pct"] = gross
            out["net_yield_pct"] = net
            return out
        except Exception:
            return None


def get_rental_service() -> RentalService:
    """Process-wide singleton (thread-safe enough: load is idempotent)."""
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = RentalService()
    return _SERVICE
