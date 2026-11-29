"""Lazy singleton loader & scoring wrapper for the Issue #32 Clearing / Survival Model."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

from api.config import PRODUCTION_BUNDLE_DIR

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clearing_model import ClearingModelBundle, classify_urgency_tier  # noqa: E402

DEFAULT_CLEARING_PATH = Path(PRODUCTION_BUNDLE_DIR) / "clearing_model.joblib"


class ClearingService:
    """Lazy wrapper around `ClearingModelBundle` (~67 KB joblib, VPS-Lite safe)."""

    def __init__(self, model_path: str | Path = DEFAULT_CLEARING_PATH) -> None:
        self.model_path = Path(model_path)
        self._bundle: ClearingModelBundle | None = None
        self._loaded = False

    def _ensure_loaded(self) -> ClearingModelBundle | None:
        if self._loaded:
            return self._bundle
        self._loaded = True
        if not self.model_path.exists():
            return None
        try:
            self._bundle = ClearingModelBundle.load(self.model_path)
        except Exception as exc:
            print(f"[clearing] warning: failed to load {self.model_path}: {exc}")
            self._bundle = None
        return self._bundle

    @property
    def is_available(self) -> bool:
        return self._ensure_loaded() is not None

    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame | None:
        bundle = self._ensure_loaded()
        if bundle is None or df.empty:
            return None
        work = df.copy()
        if "price" not in work.columns and "asking_price" in work.columns:
            work["price"] = work["asking_price"]
        if "pred_mm_eur" not in work.columns and "predicted_price" in work.columns:
            work["pred_mm_eur"] = work["predicted_price"]
        return bundle.predict_frame(work)

    def score_one(self, row: dict[str, Any]) -> dict[str, Any] | None:
        bundle = self._ensure_loaded()
        if bundle is None:
            return None
        work = dict(row)
        if "price" not in work and "asking_price" in work:
            work["price"] = work["asking_price"]
        if "pred_mm_eur" not in work and "predicted_price" in work:
            work["pred_mm_eur"] = work["predicted_price"]
        try:
            return bundle.predict_one(work)
        except Exception:
            return None


_SINGLETON: ClearingService | None = None


def get_clearing_service() -> ClearingService:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = ClearingService()
    return _SINGLETON


__all__ = ["ClearingService", "get_clearing_service", "classify_urgency_tier"]
