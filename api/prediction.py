"""Unified Prediction Service — delegates parsing to `src/parser.py` and inference to `src/production_pipeline.py`."""
from __future__ import annotations

import os
import re
import sys
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import requests

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_PROJECT_DIR, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from parser import build_row, extract_classified_json  # noqa: E402
from live_vision import LiveVisionEncoder, extract_photo_urls_from_classified  # noqa: E402
from jepa_inspector import CrossModalJEPAInspector, DEFAULT_JEPA_PATH, detect_property_regime  # noqa: E402
from api.security import (  # noqa: E402
    ALLOWED_IMMOWEB_HOSTS,
    HEAVY_INFERENCE_SEMAPHORE,
    is_safe_public_photo_url,
    validate_immoweb_url,
)


SHAP_LABEL_MAP = {
    "livable_area": "Livable area",
    "number_of_bedrooms": "Bedrooms",
    "number_of_bathrooms": "Bathrooms",
    "number_of_rooms": "Rooms",
    "number_of_toilets": "Toilets",
    "age": "Age",
    "year_built": "Year built",
    "building_condition": "Condition",
    "condition_ordinal": "Condition",
    "condition_x_area": "Condition × area",
    "age_x_condition": "Age × condition",
    "energy_label": "Energy label",
    "epc_ordinal": "Energy label",
    "epc_ef_area_penalty": "Low EPC area penalty",
    "primary_energy_consumption": "Energy consumption",
    "dist_from_center": "Distance from center",
    "neighbourhood": "Neighbourhood",
    "property_type_HOUSE": "Property type",
    "property_subtype": "Subtype",
    "postal_code": "Postal code",
    "has_garden": "Garden",
    "garden_surface": "Garden area",
    "has_terrace": "Terrace",
    "terrace_surface": "Terrace area",
    "outdoor_surface_total": "Outdoor surface",
    "log_outdoor_surface": "Outdoor surface",
    "has_swimming_pool": "Swimming pool",
    "parking_indoor": "Indoor parking",
    "parking_outdoor": "Outdoor parking",
    "total_parking": "Parking spaces",
    "facade_count": "Facades",
    "total_floors": "Total floors",
    "has_lift": "Lift",
    "has_double_glazing": "Double glazing",
    "has_photovoltaic_panels": "Solar panels",
    "has_heat_pump": "Heat pump",
    "cadastral_income": "Cadastral income",
    "log_cadastral_income": "Cadastral income",
    "ki_per_sqm": "Cadastral income / m²",
    "kitchen_type": "Kitchen type",
    "kitchen_surface": "Kitchen area",
    "living_room_surface": "Living room area",
    "heating_type": "Heating type",
    "street_type": "Street type",
    "property_size": "Plot size",
    "log_property_size_p1": "Plot size",
    "street_facade_width": "Street facade width",
    "floor_number": "Floor number",
    "monthly_costs": "Monthly costs",
    "is_newly_built": "Newly built",
    "has_basement": "Basement",
    "has_attic": "Attic",
    "flood_zone_type": "Flood zone",
    "renovation_obligation": "Renovation obligation",
    "fl_mobiscore": "Mobiscore",
    "fl_mobiscore_x_area": "Mobiscore × area",
    "fl_heritage_count_150m": "Heritage surroundings",
    "fl_dist_monument_m": "Distance to monument",
    "fl_dist_navigable_water_m": "Distance to water",
    "fl_dist_park_m": "Distance to park",
    "fl_dist_primary_school_m": "Distance to school",
    "fl_no2_2025_ugm3": "Air quality (NO₂)",
    "grb_bldg_footprint": "Building footprint (GRB)",
    "grb_parcel_area": "Parcel area (GRB)",
    "grb_log_parcel_area": "Parcel area (GRB)",
    "grb_open_plot_area": "Open plot area (GRB)",
    "grb_implied_floors": "Implied floors (GRB)",
    "grb_adjoining_bldgs": "Building detachment (GRB)",
    "sp_prior_price": "Local comparable price",
    "sp_log_prior_price": "Local comparable price",
    "sp_idw_price_k15": "Nearby property prices (15-NN)",
    "sp_idw_price_k5": "Immediate property prices (5-NN)",
    "sp_idw_price_k40": "Area property prices (40-NN)",
    "sp_same_type_idw_psqm_k15": "Nearby same-type €/m²",
    "sp_same_type_idw_psqm_k5": "Immediate same-type €/m²",
    "sp_same_type_idw_psqm_k40": "Area same-type €/m²",
    "sp_idw_psqm_k15": "Local neighbourhood €/m²",
    "sp_idw_psqm_k5": "Immediate €/m²",
    "sp_idw_psqm_k40": "Wider area €/m²",
    "sp_type_wijk_psqm": "Neighbourhood €/m²",
    "sp_type_sector_psqm": "Statistical sector €/m²",
    "sp_type_postal_psqm": "Postal code €/m²",
    "oof_neighbourhood_median_price_sqm": "Neighbourhood median €/m²",
    "oof_sector_median_price_sqm": "Sector median €/m²",
    "gent_parking_zone": "Parking zone",
    "gent_parking_zone_ord": "Parking zone",
    "gent_wijk_crime_3yr": "Neighbourhood crime rate",
    "gent_wijk_crime_log": "Neighbourhood crime rate",
    "gent_dist_park_m": "Distance to park",
    "gent_dist_school_m": "Distance to school",
    "gent_dist_transit_m": "Distance to transit",
    "gent_transit_stops_400m": "Nearby transit stops",
    "gent_in_lez": "Low-emission zone (LEZ)",
    "gent_in_kotzone": "Student kot zone",
    "te_street_log_psqm": "Street price level",
    "sector_median_income": "Sector median income",
    "log_sector_income_x_area": "Sector income × area",
    "txt_tab_plus_text_psqm": "Description signal",
    "txt_blend_psqm": "Description signal",
    "txt_super_tabresid": "Description quality signal",
    "txt_e5l_a5_price": "Description semantic signal",
    "txt_e5l_a12_psqm": "Description semantic signal",
    "txt_tfidf_a2_price": "Description keyword signal",
    "txt_tfidf_a14_psqm": "Description keyword signal",
    "txt_tfidf_spresid": "Description vs location signal",
    "txt_tfidf_tabresid": "Description quality signal",
    "txt_e5l_tabresid": "Description quality signal",
    "txt_sgd_psqm": "Description signal",
    "vis_blend_psqm": "Photo visual appeal",
    "vis_blend_tabtxt_resid": "Photo condition adjustment",
    "section_exterior": "Listing exterior photos",
    "section_interior": "Listing interior photos",
    "pictures_per_bedroom": "Photo coverage",
}


def _extract_property_id(url: str | None) -> str | None:
    if not url:
        return None
    m = re.search(r"/(\d+)(?:\?|$|#)", str(url))
    return m.group(1) if m else None


def _is_latent_feature(name: str, hide_listing_meta: bool = False) -> bool:
    if (
        name.startswith("e5l_pca_")
        or name.startswith("tfidf_svd_")
        or name.startswith("vis_sig_pca_")
        or name.startswith("vis_q_")
        or name.startswith("vis_so_q_")
        or name.startswith("coord_rot_")
        or name.startswith("belgian_")
        or name.startswith("euribor")
        or name in ("be_mortgage_rate_avg", "yield_curve_slope", "pub_month_sin", "pub_month_cos")
    ):
        return True
    if hide_listing_meta and (
        name.startswith("section_")
        or name.startswith("txt_")
        or name in ("pictures_per_bedroom", "picture_count", "description_length", "title_length")
    ):
        return True
    return False


def format_shap_payload(shap_raw: dict[str, Any] | None, *, is_manual: bool = False) -> dict[str, Any] | None:
    """Convert raw TreeSHAP EUR contributions from `TrackBundle.explain_row_shap` to API schema."""
    if not shap_raw:
        return None
    feature_names = shap_raw["feature_names"]
    eur_vals = shap_raw["shap_eur"]
    base_eur = float(shap_raw["base_value_eur"])

    pairs = []
    latent_text_sum = 0.0
    latent_geo_macro_sum = 0.0
    latent_vis_sum = 0.0

    for feat, val in zip(feature_names, eur_vals):
        v = float(val)
        if _is_latent_feature(feat, hide_listing_meta=is_manual):
            if feat.startswith("e5l_pca_") or feat.startswith("tfidf_svd_") or feat.startswith("txt_"):
                latent_text_sum += v
            elif feat.startswith("vis_") or feat.startswith("section_") or "picture" in feat:
                latent_vis_sum += v
            else:
                latent_geo_macro_sum += v
        else:
            pairs.append((feat, v))

    # Merge contributions that share the same human-readable label (e.g., energy_label + epc_ordinal)
    merged: dict[str, tuple[str, float]] = {}
    for feat, val in pairs:
        label = SHAP_LABEL_MAP.get(feat, feat.replace("_", " ").title())
        if label in merged:
            rep_key, cur_val = merged[label]
            # Keep the key with larger absolute contribution as representative
            merged[label] = (feat if abs(val) > abs(cur_val) else rep_key, cur_val + val)
        else:
            merged[label] = (feat, val)

    ranked = sorted(
        [(label, rep_key, val) for label, (rep_key, val) in merged.items()],
        key=lambda x: abs(x[2]),
        reverse=True,
    )
    shap_items = []
    for label, feat, val in ranked[:15]:
        shap_items.append({
            "feature": label,
            "feature_key": feat,
            "value_k": round(val / 1000.0, 2),
            "value_eur": round(val),
        })

    # Remaining non-top-15 + latent buckets so contributions sum cleanly
    tail_sum = sum(v for _, _, v in ranked[15:]) + latent_text_sum + latent_geo_macro_sum + latent_vis_sum
    if abs(tail_sum) >= 500:
        shap_items.append({
            "feature": "Other & latent signals",
            "feature_key": "_other",
            "value_k": round(tail_sum / 1000.0, 2),
            "value_eur": round(tail_sum),
        })

    return {
        "base_value_k": round(base_eur / 1000.0, 1),
        "base_value_eur": round(base_eur),
        "features": shap_items,
    }


def _clean_json_value(v: Any) -> Any:
    if isinstance(v, (np.floating, float)):
        return None if (np.isnan(v) or np.isinf(v)) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _clean_form_dict(d: dict[str, Any]) -> dict[str, Any]:
    return {k: _clean_json_value(v) for k, v in d.items()}


class PredictionService:
    """Unified prediction service backed by the Phase-7 Lean-5 `ProductionBundle`."""

    def __init__(
        self,
        bundle=None,
        data_loader=None,
        vision_encoder: LiveVisionEncoder | None = None,
        jepa_inspector: CrossModalJEPAInspector | None = None,
    ):
        self.bundle = bundle
        self.data_loader = data_loader
        self.vision_encoder = vision_encoder if vision_encoder is not None else LiveVisionEncoder()
        if jepa_inspector is not None:
            self.jepa_inspector = jepa_inspector
        else:
            try:
                self.jepa_inspector = CrossModalJEPAInspector.load(DEFAULT_JEPA_PATH)
            except Exception:
                self.jepa_inspector = None
        self._tail_experts_loaded = False
        self._tail_experts = None

    def _get_tail_experts(self):
        """Lazily load the Issue #5 gated tail specialists (~271 KB, VPS-Lite safe)."""
        if not self._tail_experts_loaded:
            self._tail_experts_loaded = True
            try:
                from tail_experts import DEFAULT_BUNDLE_PATH as TAIL_BUNDLE_PATH
                from tail_experts import TailExpertBundle

                if os.path.exists(TAIL_BUNDLE_PATH):
                    self._tail_experts = TailExpertBundle.load(TAIL_BUNDLE_PATH)
            except Exception:
                self._tail_experts = None
        return self._tail_experts

    @staticmethod
    def _build_ensemble_breakdown(
        track_bundle: Any,
        member_preds_eur: np.ndarray | None,
        ens_std_log: float | None,
        predicted_eur: float,
    ) -> dict[str, Any] | None:
        """Expose individual Lean-5 member valuations + Huber blend weights + agreement tier."""
        if track_bundle is None or member_preds_eur is None:
            return None
        preds = np.asarray(member_preds_eur, dtype=np.float64).reshape(-1)
        names = list(getattr(track_bundle, "member_names", []))
        if len(preds) == 0 or len(names) != len(preds):
            return None
        raw_coefs = np.asarray(getattr(getattr(track_bundle, "huber_stacker", None), "coef_", []), dtype=np.float64)
        coef_sum = float(np.sum(np.maximum(raw_coefs, 0.0))) if len(raw_coefs) == len(preds) else 0.0
        labels = {
            "lgbmxt_price_hub": ("LightGBM ExtraTrees", "Gradient boosted trees (Huber loss on price)"),
            "spec_lgbm_price_hub": ("Type Specialist LightGBM", "Dedicated House-only or Apartment-only GBDT"),
            "cb_tuned_price_l2": ("CatBoost Tuned", "Oblivious decision trees on native categoricals"),
            "tabm_perm170_price_4s": ("TabM Neural (Price)", "4-seed batch-ensemble MLP on log price"),
            "tabm_perm170_psqm_4s": ("TabM Neural (€/m²)", "4-seed batch-ensemble MLP on log €/m²"),
        }
        members = []
        for idx, (key, val) in enumerate(zip(names, preds)):
            lbl, desc = labels.get(key, (key, ""))
            w = float(max(raw_coefs[idx], 0.0) / coef_sum) if coef_sum > 0 else round(1.0 / len(preds), 3)
            members.append({
                "key": key,
                "label": lbl,
                "description": desc,
                "predicted_eur": round(float(val)),
                "weight_pct": round(w * 100.0, 1),
                "delta_vs_ensemble_eur": round(float(val) - predicted_eur),
            })
        spread_eur = round(float(np.max(preds) - np.min(preds)))
        spread_pct = round(float((np.max(preds) - np.min(preds)) / max(predicted_eur, 1.0) * 100.0), 1)
        std_pct = round(float(np.expm1(ens_std_log) * 100.0), 1) if ens_std_log is not None else None
        if spread_pct <= 7.0:
            agreement = {"tier": "high", "label": "High agreement", "summary": "All 5 diverse model families closely agree on this valuation."}
        elif spread_pct <= 14.0:
            agreement = {"tier": "moderate", "label": "Moderate spread", "summary": "Tree and neural models show normal variation for this property profile."}
        else:
            agreement = {"tier": "low", "label": "Higher disagreement", "summary": "Unusual feature combination — inspect the 80% range and comparables carefully."}
        return {
            "members": members,
            "min_eur": round(float(np.min(preds))),
            "max_eur": round(float(np.max(preds))),
            "spread_eur": spread_eur,
            "spread_pct": spread_pct,
            "ens_std_pct": std_pct,
            "agreement": agreement,
        }

    @staticmethod
    def _build_environment_snapshot(feat_df: pd.DataFrame) -> dict[str, Any]:
        """Extract key Flanders open-data, GRB cadastral, and spatial priors used by the model."""
        if feat_df is None or len(feat_df) == 0:
            return {}
        r = feat_df.iloc[0]

        def _num(col: str, ndigits: int | None = 1):
            if col not in feat_df.columns:
                return None
            v = r[col]
            if v is None or pd.isna(v):
                return None
            try:
                fv = float(v)
                if np.isnan(fv) or np.isinf(fv):
                    return None
                return round(fv) if ndigits == 0 else round(fv, ndigits)
            except (TypeError, ValueError):
                return None

        def _bool(col: str):
            v = _num(col, 0)
            return None if v is None else bool(v >= 1)

        def _str(col: str):
            if col not in feat_df.columns:
                return None
            v = r[col]
            if v is None or pd.isna(v):
                return None
            s = str(v).strip()
            return s if s and s.lower() not in ("nan", "none", "unknown") else None

        adj = _num("grb_adjoining_bldgs", 0)
        detachment = (
            "Detached (0 adjoining)" if adj == 0
            else "Semi-detached (1 adjoining)" if adj == 1
            else f"Terraced ({adj} adjoining)" if adj is not None
            else None
        )

        return {
            "mobiscore": _num("fl_mobiscore", 1),
            "dist_center_km": _num("dist_from_center", 2),
            "dist_sint_pieters_km": _num("dist_sint_pieters_km", 2),
            "dist_dampoort_km": _num("dist_dampoort_km", 2),
            "dist_park_m": _num("gent_dist_park_m", 0),
            "dist_school_m": _num("gent_dist_school_m", 0),
            "dist_transit_m": _num("gent_dist_transit_m", 0),
            "transit_stops_400m": _num("gent_transit_stops_400m", 0),
            "dist_water_m": _num("fl_dist_navigable_water_m", 0),
            "no2_ugm3": _num("fl_no2_2025_ugm3", 1),
            "pm25_ugm3": _num("fl_pm25_2025_ugm3", 1),
            "noise_day_db": _num("gent_noise_total_lden_db", 1),
            "noise_night_db": _num("gent_noise_night_db", 1),
            "in_lez": _bool("gent_in_lez"),
            "in_kotzone": _bool("gent_in_kotzone"),
            "parking_zone": _str("gent_parking_zone"),
            "heritage_inventory": _bool("fl_is_heritage_inventory"),
            "protected_monument": _bool("fl_is_protected_monument"),
            "protected_townscape": _bool("fl_in_protected_townscape"),
            "heritage_count_150m": _num("fl_heritage_count_150m", 0),
            "grb_footprint_m2": _num("grb_bldg_footprint", 0),
            "grb_parcel_m2": _num("grb_parcel_area", 0),
            "grb_open_plot_m2": _num("grb_open_plot_area", 0),
            "grb_implied_floors": _num("grb_implied_floors", 1),
            "grb_detachment": detachment,
            "grb_facade_width_m": _num("grb_facade_width_m", 1),
            "grb_parcel_width_m": _num("grb_parcel_width_m", 1),
            "grb_parcel_depth_m": _num("grb_parcel_depth_m", 1),
            "grb_garden_orientation": _str("grb_garden_orientation"),
            "grb_garden_south_facing": _bool("grb_garden_south_facing"),
            "gewestplan_zone": _str("fl_gewestplan_zone"),
            "gewestplan_label": _str("fl_gewestplan_label"),
            "ovam_soil_status": _str("fl_ovam_soil_status"),
            "ovam_risico_inrichting": _bool("fl_ovam_risico_inrichting"),
            "sector_median_income": _num("sector_median_income", 0),
            "sector_pop_density": _num("sector_pop_density", 0),
            "sp_idw_psqm_k15": _num("sp_idw_psqm_k15", 0),
            "sp_same_type_idw_psqm_k15": _num("sp_same_type_idw_psqm_k15", 0),
            "sp_type_wijk_psqm": _num("sp_type_wijk_psqm", 0),
            "sp_dist_10nn_m": round(float(r["sp_dist_10nn_km"]) * 1000) if _num("sp_dist_10nn_km", 4) is not None else None,
        }

    @staticmethod
    def _build_valuation_narrative(
        *,
        predicted_eur: float,
        low_eur: float,
        high_eur: float,
        asking_price: float | None,
        delta_eur: float | None,
        delta_pct: float | None,
        band_position: str | None,
        track_used: str,
        has_photos: bool,
        n_photos_used: int,
        has_text: bool,
        used_e5: bool,
        vision_shift_eur: int | None,
        shap_payload: dict[str, Any] | None,
        ensemble: dict[str, Any] | None,
        environment: dict[str, Any],
        deflator: float | None,
        nbh: str | None,
    ) -> dict[str, Any]:
        """Build a concise, human-readable 'How & Why' explanation tailored to this exact valuation."""
        nbh_pretty = nbh.replace("_", " ") if nbh else "Ghent"

        # 1. Headline verdict
        if asking_price and delta_eur is not None and delta_pct is not None:
            if band_position == "below_band":
                headline = f"Asking €{asking_price:,.0f} sits below the 80% fair-value range ({delta_pct:+.1f}% vs estimate) — strong apparent value."
            elif band_position == "above_band":
                headline = f"Asking €{asking_price:,.0f} sits above the 80% fair-value range ({delta_pct:+.1f}% vs estimate) — priced at a premium."
            elif delta_pct >= 5:
                headline = f"Asking €{asking_price:,.0f} is modestly below fair value ({delta_pct:+.1f}%), inside the normal 80% range."
            elif delta_pct <= -5:
                headline = f"Asking €{asking_price:,.0f} is modestly above fair value ({delta_pct:+.1f}%), inside the normal 80% range."
            else:
                headline = f"Asking €{asking_price:,.0f} is right in line with Ghent market value ({delta_pct:+.1f}%)."
        else:
            headline = f"Estimated fair market value in {nbh_pretty} is €{round(predicted_eur):,} (80% range €{round(low_eur):,} – €{round(high_eur):,})."

        # 2. Top positive & negative drivers from TreeSHAP
        feats = (shap_payload or {}).get("features") or []
        non_other = [f for f in feats if f.get("feature_key") != "_other"]
        pos = [f for f in non_other if f.get("value_eur", 0) >= 1500][:3]
        neg = [f for f in non_other if f.get("value_eur", 0) <= -1500][:3]

        why_bullets: list[str] = []
        if pos:
            parts = ", ".join(f"{f['feature']} (+€{abs(f['value_eur']):,})" for f in pos)
            why_bullets.append(f"Biggest upward drivers: {parts}.")
        if neg:
            parts = ", ".join(f"{f['feature']} (−€{abs(f['value_eur']):,})" for f in neg)
            why_bullets.append(f"Biggest downward drags: {parts}.")
        if vision_shift_eur is not None and abs(vision_shift_eur) >= 1500:
            direction = "lifted" if vision_shift_eur > 0 else "pulled down"
            why_bullets.append(
                f"Photo analysis ({n_photos_used} photos) {direction} the valuation by "
                f"{'+' if vision_shift_eur > 0 else '−'}€{abs(vision_shift_eur):,} compared to specs & text alone."
            )
        if environment.get("sp_same_type_idw_psqm_k15"):
            dist_txt = f" (10 nearest within ~{environment['sp_dist_10nn_m']} m)" if environment.get("sp_dist_10nn_m") else ""
            why_bullets.append(
                f"Nearby same-type benchmark is €{environment['sp_same_type_idw_psqm_k15']:,}/m²{dist_txt}"
                + (f", Mobiscore {environment['mobiscore']}/10." if environment.get("mobiscore") else ".")
            )

        # 3. Pipeline stages ('How this estimate was built')
        steps = [
            {
                "stage": "Location & open data",
                "active": True,
                "detail": (
                    f"Matched to {nbh_pretty}"
                    + (f" · Mobiscore {environment['mobiscore']}" if environment.get("mobiscore") else "")
                    + (f" · GRB parcel {environment['grb_parcel_m2']} m²" if environment.get("grb_parcel_m2") else "")
                    + (f" · local €{environment['sp_same_type_idw_psqm_k15']:,}/m²" if environment.get("sp_same_type_idw_psqm_k15") else "")
                ),
            },
            {
                "stage": "Listing text",
                "active": has_text,
                "detail": (
                    "TF-IDF + multilingual E5-large semantic embeddings"
                    if (has_text and used_e5)
                    else "Word + character TF-IDF keywords (Lite mode, E5 skipped)"
                    if has_text
                    else "No description provided — neutralized to pure property & location signals"
                ),
            },
            {
                "stage": "Listing photos",
                "active": has_photos,
                "detail": (
                    f"SigLIP2-base + SO400M-384 encoded {n_photos_used} photos + JEPA honesty check"
                    if has_photos
                    else "Not used — routed to dedicated Tabular+Text track (7.70% MdAPE)"
                ),
            },
            {
                "stage": "5-model ensemble & conformal band",
                "active": True,
                "detail": (
                    f"Huber-blended 3 GBDTs + 2 TabM neural nets"
                    + (f" · {ensemble['agreement']['label'].lower()} (spread €{ensemble['spread_eur']:,})" if ensemble else "")
                    + (f" · CPI/HPI deflator ×{deflator:.3f}" if deflator else "")
                ),
            },
        ]

        return {
            "headline": headline,
            "why_bullets": why_bullets,
            "pipeline_steps": steps,
        }

    @staticmethod
    def parse_immoweb_html(html: str, url: str | None = None) -> dict[str, Any]:
        """Parse Immoweb HTML using the canonical `src/parser.py` JSON decoder + row builder."""
        data = extract_classified_json(html)
        if not data:
            raise ValueError("Could not find property data on this page.")
        pid = _extract_property_id(url) or str(data.get("id") or "")
        date_str = datetime.now().strftime("%d%m%Y")
        row = build_row(data, pid, date_str)
        # Preserve listing URL, photo URLs for live multimodal scoring, & clean NaNs
        row["url"] = url
        photo_urls = extract_photo_urls_from_classified(data)
        cleaned = _clean_form_dict(row)
        cleaned["_photo_urls"] = photo_urls
        return cleaned

    # Alias for legacy callers/tests
    def _parse_immoweb_html(self, html: str, url: str | None = None) -> dict[str, Any]:
        return self.parse_immoweb_html(html, url)

    def _fetch_page(self, url: str) -> str:
        from urllib.parse import urljoin, urlparse

        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept-Language": "nl-BE,nl;q=0.9,en;q=0.8",
        }
        current = url
        for _ in range(5):
            parsed = urlparse(current)
            host = (parsed.hostname or "").lower().rstrip(".")
            if parsed.scheme.lower() != "https" or host not in ALLOWED_IMMOWEB_HOSTS:
                raise ValueError("Blocked redirect outside immoweb.be")
            resp = requests.get(current, headers=headers, timeout=15, allow_redirects=False)
            if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                if not loc:
                    break
                current = urljoin(current, loc)
                continue
            resp.raise_for_status()
            return resp.text
        raise ValueError("Too many redirects fetching Immoweb listing")

    def _normalize_form_row(self, form_data: dict[str, Any]) -> dict[str, Any]:
        """Normalize user form/manual dict into a raw row compatible with `prepare_base_dataframe`."""
        row = dict(form_data or {})
        # Harmonize optional aliases from manual forms
        if "bedrooms" in row and "number_of_bedrooms" not in row:
            row["number_of_bedrooms"] = row["bedrooms"]
        if "condition" in row and "building_condition" not in row:
            row["building_condition"] = row["condition"]
        if not row.get("property_type"):
            if row.get("property_type_HOUSE") == 1:
                row["property_type"] = "HOUSE"
            elif row.get("property_type_HOUSE") == 0:
                row["property_type"] = "APARTMENT"
            else:
                row["property_type"] = "HOUSE"
        if not row.get("property_subtype"):
            row["property_subtype"] = row["property_type"]
        if not row.get("date_obtained"):
            row["date_obtained"] = datetime.now().strftime("%d%m%Y")
        # Convert numeric strings safely
        for num_col in (
            "price", "livable_area", "property_size", "latitude", "longitude",
            "number_of_bedrooms", "number_of_bathrooms", "number_of_rooms",
            "number_of_toilets", "year_built", "cadastral_income", "garden_surface",
            "terrace_surface", "kitchen_surface", "living_room_surface",
            "primary_energy_consumption", "facade_count", "floor_number",
            "total_floors", "street_facade_width", "parking_indoor", "parking_outdoor",
            "monthly_costs", "picture_count",
        ):
            if num_col in row and isinstance(row[num_col], str):
                s = row[num_col].strip()
                row[num_col] = float(s) if s != "" else None
        return row

    def _lookup_oof_holdout(self, property_id: str | None) -> dict[str, Any] | None:
        """Return leak-free 5-fold OOF predictions for a listing already in the training corpus.

        Checks exact ``property_id`` first; on miss, falls back to non-quarantined
        physical-entity sibling ``property_id``s from ``api/timelines.py`` (Issue #26)
        so stealth relists under brand-new Immoweb IDs also receive leak-free OOF
        valuations rather than memorized full-fit predictions.
        """
        if not property_id or self.data_loader is None:
            return None
        adf = getattr(self.data_loader, "analytics_df", None)
        if not isinstance(adf, pd.DataFrame) or adf.empty or "property_id" not in adf.columns:
            return None
        pid = str(property_id).strip()
        if not pid:
            return None

        pids_col = adf["property_id"].astype(str)
        m = pids_col == pid
        matched_via_sibling = False
        if not m.any():
            try:
                from api.timelines import get_timeline_index
                siblings = get_timeline_index().get_sibling_pids(pid)
                if siblings:
                    m = pids_col.isin(siblings)
                    matched_via_sibling = bool(m.any())
            except Exception:
                pass
        if not m.any():
            return None

        orow = adf.loc[m].iloc[-1]
        out: dict[str, Any] = {}
        for col, key in (("pred_mm_eur", "mm"), ("pred_tt_eur", "tt")):
            if col in orow.index:
                val = pd.to_numeric(orow[col], errors="coerce")
                if pd.notna(val) and float(val) > 0:
                    out[key] = float(val)
        if not out:
            return None
        if matched_via_sibling:
            out["matched_via_relist_sibling"] = True
            out["matched_sibling_pid"] = str(orow["property_id"])
        return out

    def _score_single_row(
        self,
        row: dict[str, Any],
        vis_bundle: dict[str, Any] | None = None,
        use_oof_guard: bool = False,
    ) -> dict[str, Any]:
        """Run Phase-7 production bundle on 1 row and build the unified API response."""
        photo_urls = list(row.get("_photo_urls") or [])[:6]
        clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
        asking_price = clean_row.get("price")
        if asking_price is not None:
            try:
                asking_price = float(asking_price)
                if np.isnan(asking_price) or asking_price <= 0:
                    asking_price = None
            except (TypeError, ValueError):
                asking_price = None

        raw_df = pd.DataFrame([clean_row])
        pred_out = self.bundle.predict_raw(raw_df, vis_bundle=vis_bundle, include_shap=True)

        predicted_eur = float(pred_out["predicted_eur"][0])
        low_eur = float(pred_out["low_eur"][0])
        high_eur = float(pred_out["high_eur"][0])
        low_90_eur = float(pred_out["low_90_eur"][0])
        high_90_eur = float(pred_out["high_90_eur"][0])
        hw_pct = float(pred_out["interval_halfwidth_pct"][0])
        track_used = str(pred_out["track_used"][0])
        has_photos = bool(pred_out["has_photos"][0])
        deflator_val = float(pred_out["deflator"][0]) if "deflator" in pred_out else None

        # Zero-retrain training-set leakage guard: when scoring an unmodified Immoweb listing
        # that already existed in the training corpus, serve its cluster-clean 5-fold OOF
        # valuation instead of the full-fit in-sample prediction (which shrinks deals by ~40%).
        # Issue #5 — gated tail specialists for the <€250k / €750k+ bands.
        # Applied BEFORE the OOF guard so the OOF target (a cluster-clean ensemble
        # value) is rescaled consistently, and before the conformal band is derived
        # so the interval keeps tracking the served point estimate.
        tail_blend_applied = False
        tail_ensemble_eur = predicted_eur
        try:
            tail_bundle = self._get_tail_experts()
            if tail_bundle is not None and tail_bundle.is_available:
                blended = float(tail_bundle.blend_one(pred_out["feat_df"], predicted_eur))
                if np.isfinite(blended) and blended > 0 and abs(blended - predicted_eur) > 1.0:
                    scale = blended / max(predicted_eur, 1.0)
                    predicted_eur = blended
                    low_eur *= scale
                    high_eur *= scale
                    low_90_eur *= scale
                    high_90_eur *= scale
                    tail_blend_applied = True
        except Exception:
            tail_blend_applied = False

        valuation_source = "live_inference"
        oof_hit = self._lookup_oof_holdout(clean_row.get("property_id")) if use_oof_guard else None
        if oof_hit:
            oof_target = oof_hit.get("mm") if (has_photos and "mm" in oof_hit) else oof_hit.get("tt") or oof_hit.get("mm")
            if oof_target and oof_target > 0:
                ratio = oof_target / max(predicted_eur, 1.0)
                predicted_eur = oof_target
                low_eur = low_eur * ratio
                high_eur = high_eur * ratio
                low_90_eur = low_90_eur * ratio
                high_90_eur = high_90_eur * ratio
                valuation_source = "oof_holdout"
                # Re-allocate SHAP EUR impacts so the waterfall still sums cleanly to predicted_eur - base_value_eur
                shap_raw = pred_out.get("shap_raw")
                if isinstance(shap_raw, dict) and "shap_log" in shap_raw and "base_value_eur" in shap_raw:
                    sv = np.asarray(shap_raw["shap_log"], dtype=np.float64)
                    total_log = float(sv.sum())
                    total_eur_delta = float(predicted_eur - float(shap_raw["base_value_eur"]))
                    if abs(total_log) > 1e-9:
                        shap_raw["shap_eur"] = sv * (total_eur_delta / total_log)
                        shap_raw["predicted_eur"] = float(predicted_eur)

        primary_track = (
            self.bundle.multimodal
            if (track_used == "multimodal" and getattr(self.bundle, "multimodal", None) is not None)
            else self.bundle.tabular_text
        )
        member_preds = pred_out.get("member_preds_eur")
        ens_std_log = float(pred_out["ens_std_log"][0]) if "ens_std_log" in pred_out else None
        ensemble_breakdown = self._build_ensemble_breakdown(
            primary_track,
            member_preds[0] if member_preds is not None and len(member_preds) > 0 else None,
            ens_std_log,
            predicted_eur,
        )

        # Compute vision-vs-tabular shift when multimodal track ran so the UI can show photo impact
        vision_shift_eur = None
        vision_shift_pct = None
        if valuation_source == "oof_holdout" and oof_hit and "mm" in oof_hit and "tt" in oof_hit:
            vision_shift_eur = round(oof_hit["mm"] - oof_hit["tt"])
            vision_shift_pct = round((oof_hit["mm"] - oof_hit["tt"]) / max(oof_hit["tt"], 1.0) * 100.0, 1)
        elif has_photos and vis_bundle is not None and getattr(self.bundle, "tabular_text", None) is not None:
            try:
                tt_out = self.bundle.tabular_text.predict(pred_out["feat_df"], pred_out["deflator"])
                tt_eur = float(tt_out["predicted_eur"][0])
                vision_shift_eur = round(predicted_eur - tt_eur)
                vision_shift_pct = round((predicted_eur - tt_eur) / max(tt_eur, 1.0) * 100.0, 1)
            except Exception:
                pass

        delta_eur = round(predicted_eur - asking_price) if asking_price else None
        delta_pct = round(float((predicted_eur - asking_price) / asking_price * 100.0), 1) if asking_price else None

        # Band position relative to asking price
        band_position = None
        if asking_price is not None:
            if asking_price < low_eur:
                band_position = "below_band"
            elif asking_price > high_eur:
                band_position = "above_band"
            else:
                band_position = "inside_band"

        feat_df = pred_out["feat_df"]
        nbh = None
        if "neighbourhood" in feat_df.columns and pd.notna(feat_df["neighbourhood"].iloc[0]):
            cand = str(feat_df["neighbourhood"].iloc[0])
            if cand and cand != "Unknown":
                nbh = cand
        if not nbh and clean_row.get("latitude") and clean_row.get("longitude") and self.data_loader:
            nbh = self.data_loader.get_neighbourhood_spatial(float(clean_row["latitude"]), float(clean_row["longitude"]))

        address_parts = " ".join(p for p in [str(clean_row.get("street") or "").strip(), str(clean_row.get("house_number") or "").strip()] if p)
        city_parts = " ".join(p for p in [str(clean_row.get("postal_code") or "").strip(), str(clean_row.get("city") or "").strip()] if p)
        address = ", ".join(p for p in [address_parts, city_parts] if p)

        has_text = bool((clean_row.get("description") or "").strip() or (clean_row.get("description_nl") or "").strip())
        disable_e5 = os.environ.get("GHENT_DISABLE_E5", "").lower() in ("1", "true", "yes")
        used_e5 = bool(has_text and not disable_e5)
        shap_payload = format_shap_payload(pred_out.get("shap_raw"), is_manual=not has_text)
        environment_snapshot = self._build_environment_snapshot(feat_df)

        # Cross-Modal JEPA Photo-vs-Specs Honesty diagnostics (when photos ran)
        jepa_diag = None
        if has_photos and vis_bundle is not None and self.jepa_inspector is not None:
            try:
                e5_vec = None
                if has_text and getattr(self.bundle, "e5_encoder", None) is not None:
                    from production_pipeline import build_text_strings
                    texts = build_text_strings(raw_df)
                    e5_vec = self.bundle.e5_encoder.encode(texts)[0]
                jepa_diag = self.jepa_inspector.score_single(
                    feat_df=feat_df,
                    e5_vec=e5_vec,
                    vis_bundle=vis_bundle,
                    claimed_condition=clean_row.get("building_condition"),
                    delta_pct=delta_pct,
                    title=clean_row.get("title"),
                    description=clean_row.get("description"),
                    description_nl=clean_row.get("description_nl"),
                    energy_label=clean_row.get("energy_label"),
                )
            except Exception:
                jepa_diag = None

        # Detect non-standard commercial / mixed-use / investment property regimes
        property_regime = detect_property_regime(
            property_subtype=clean_row.get("property_subtype"),
            title=clean_row.get("title"),
            description=clean_row.get("description"),
            description_nl=clean_row.get("description_nl"),
        )

        n_photos_used = int(vis_bundle.get("n_photos_used", 0)) if (has_photos and vis_bundle) else 0
        narrative = self._build_valuation_narrative(
            predicted_eur=predicted_eur,
            low_eur=low_eur,
            high_eur=high_eur,
            asking_price=asking_price,
            delta_eur=delta_eur,
            delta_pct=delta_pct,
            band_position=band_position,
            track_used=track_used,
            has_photos=has_photos,
            n_photos_used=n_photos_used,
            has_text=has_text,
            used_e5=used_e5,
            vision_shift_eur=vision_shift_eur,
            shap_payload=shap_payload,
            ensemble=ensemble_breakdown,
            environment=environment_snapshot,
            deflator=deflator_val,
            nbh=nbh,
        )

        # Keep photo_urls in form_data so What-If re-predict preserves thumbnails
        form_out = _clean_form_dict(clean_row)
        if photo_urls:
            form_out["photo_urls"] = photo_urls

        # Issue #25 — Rental AVM & yield (separate artifact; absent -> None).
        rental_snapshot = None
        try:
            from api.rental import get_rental_service
            rent_svc = get_rental_service()
            if rent_svc.is_available:
                rent_row = dict(clean_row)
                rent_row.setdefault("price", asking_price)
                if "pred_price_per_sqm" in feat_df.columns:
                    rent_row["pred_price_per_sqm"] = feat_df["pred_price_per_sqm"].iloc[0]
                if "dist_from_center" in feat_df.columns:
                    rent_row["dist_from_center"] = feat_df["dist_from_center"].iloc[0]
                if "age" in feat_df.columns:
                    rent_row["age"] = feat_df["age"].iloc[0]
                if "n_snapshots" in feat_df.columns:
                    rent_row["n_snapshots"] = feat_df["n_snapshots"].iloc[0]
                rent_row["price"] = asking_price if asking_price else predicted_eur
                rental_snapshot = rent_svc.score_one(rent_row)
        except Exception:
            rental_snapshot = None

        # Attach cross-listing parcel timeline summary when known (Issue #26)
        timeline_summary = None
        pid_for_tl = clean_row.get("property_id")
        if pid_for_tl:
            try:
                from api.timelines import get_timeline_index
                timeline_summary = get_timeline_index().get_summary_for_pid(str(pid_for_tl))
            except Exception:
                timeline_summary = None

        # Attach Issue #31 post-hoc Statbel Asking-to-Sold Closing Calibration
        closing_cal = None
        try:
            from api.closing_calibration import get_closing_calibration_service
            sector_val = None
            if "statbel_sector" in feat_df.columns and pd.notna(feat_df["statbel_sector"].iloc[0]):
                cand_sec = str(feat_df["statbel_sector"].iloc[0]).strip()
                if cand_sec and cand_sec.lower() not in ("unknown", "nan", "none"):
                    sector_val = cand_sec
            elif isinstance(clean_row.get("statbel_sector"), str):
                sector_val = clean_row.get("statbel_sector")
            closing_cal = get_closing_calibration_service().estimate_closing(
                fair_asking_eur=predicted_eur,
                asking_price_eur=asking_price,
                property_type=clean_row.get("property_type"),
                energy_label=clean_row.get("energy_label"),
                dom_days=timeline_summary.get("timeline_span_days") if isinstance(timeline_summary, dict) else None,
                statbel_sector=sector_val,
                is_relisted=bool(timeline_summary and timeline_summary.get("is_relisted")),
            )
        except Exception:
            closing_cal = None

        result = {
            "property": {
                "property_id": clean_row.get("property_id"),
                "address": address,
                "url": clean_row.get("url"),
                "title": clean_row.get("title"),
                "price": asking_price,
                "livable_area": clean_row.get("livable_area"),
                "bedrooms": clean_row.get("number_of_bedrooms"),
                "year_built": clean_row.get("year_built"),
                "condition": clean_row.get("building_condition"),
                "energy_label": clean_row.get("energy_label"),
                "property_type": clean_row.get("property_type"),
                "property_subtype": clean_row.get("property_subtype"),
                "neighbourhood": nbh,
                "latitude": clean_row.get("latitude"),
                "longitude": clean_row.get("longitude"),
                "photo_urls": photo_urls,
                "regime": property_regime,
                "timeline": timeline_summary,
            },
            "prediction": {
                "predicted_price": round(predicted_eur),
                "predicted_eur": round(predicted_eur),
                "low_eur": round(low_eur),
                "high_eur": round(high_eur),
                "low_90_eur": round(low_90_eur),
                "high_90_eur": round(high_90_eur),
                "interval_halfwidth_pct": round(hw_pct, 1),
                "confidence_level": 0.80,
                "band_position": band_position,
                "delta_eur": delta_eur,
                "delta_pct": delta_pct,
                "track": track_used,
                "has_photos": has_photos,
                "n_photos_used": n_photos_used,
                "vision_source": str(vis_bundle.get("source")) if (has_photos and vis_bundle) else None,
                "vision_shift_eur": vision_shift_eur,
                "vision_shift_pct": vision_shift_pct,
                "jepa": jepa_diag,
                "deflator": round(deflator_val, 4) if deflator_val is not None else None,
                "valuation_source": valuation_source,
                "served_by": "mac_full" if (getattr(self.bundle, "multimodal", None) is not None and not disable_e5) else "vps_lite",
                "used_e5": used_e5,
                "ensemble": ensemble_breakdown,
                "narrative": narrative,
                "tail_experts": {
                    "applied": bool(tail_blend_applied),
                    "band": (
                        "low" if tail_blend_applied and tail_ensemble_eur < 280_000
                        else "high" if tail_blend_applied and tail_ensemble_eur > 650_000
                        else None
                    ),
                    "ensemble_eur": round(tail_ensemble_eur),
                    "shift_eur": round(predicted_eur - tail_ensemble_eur) if tail_blend_applied else 0,
                    "shift_pct": (
                        round((predicted_eur / tail_ensemble_eur - 1.0) * 100.0, 2)
                        if tail_blend_applied and tail_ensemble_eur > 0 else 0.0
                    ),
                },
                "closing_calibration": closing_cal,
                "rental": rental_snapshot,
                "model_version": self.bundle.metadata.get("model_version", "phase7-lean5"),
            },
            "environment": environment_snapshot,
            "form_data": form_out,
            "shap": shap_payload,
        }

        self._add_explainability(result, clean_row)
        return result

    def _extract_live_vision(self, parsed: dict[str, Any]) -> dict[str, Any] | None:
        """Attempt live SigLIP2+SO400M photo encoding; return None gracefully on any error."""
        if not self.vision_encoder or not getattr(self.bundle, "multimodal", None):
            return None
        pid = parsed.get("property_id")
        photo_urls = parsed.get("_photo_urls") or []
        if not pid and not photo_urls:
            return None
        try:
            return self.vision_encoder.extract_for_listing(
                property_id=str(pid) if pid else None,
                photo_urls=photo_urls,
            )
        except Exception as e:
            print(f"Live vision fallback to tabular_text ({type(e).__name__}: {e})")
            return None

    def predict_from_url(self, url: str | None):
        """Fetch Immoweb URL (or bare numeric Immoweb ID), parse via `src/parser.py`, encode photos if available,
        and predict with the Phase-7 bundle.

        When `GHENT_MAC_PROXY_URL` is configured (e.g. on a datacenter VPS where Immoweb blocks IP),
        forwards `/api/predict/url` to the home Mac over Tailscale for full multimodal scoring first,
        falling back to local fetch if the Mac is asleep/unreachable.
        """
        normalized_url, err = validate_immoweb_url(url)
        if err or not normalized_url:
            return {"error": err or "Please enter a valid Immoweb URL or listing ID"}, 400
        url = normalized_url
        if self.bundle is None:
            return {"error": "Production model bundle not loaded"}, 503

        mac_proxy = os.environ.get("GHENT_MAC_PROXY_URL", "").rstrip("/")
        if mac_proxy:
            try:
                # Short connect timeout (2s) so sleeping Mac fails fast; generous read timeout (45s)
                # for cold-loading SigLIP2 + SO400M + E5 + JEPA on Apple Silicon MPS.
                proxied = requests.get(
                    f"{mac_proxy}/api/predict/url",
                    params={"url": url},
                    timeout=(2, 45),
                )
                if proxied.status_code in (200, 400, 422, 429):
                    return proxied.json(), proxied.status_code
            except Exception as e:
                print(f"Mac URL proxy unavailable ({type(e).__name__}), trying local fetch")

        try:
            html = self._fetch_page(url)
            parsed = self.parse_immoweb_html(html, url)
            # Filter photo URLs to public HTTPS only (blocks any forged internal photo link)
            if isinstance(parsed.get("_photo_urls"), list):
                parsed["_photo_urls"] = [u for u in parsed["_photo_urls"] if is_safe_public_photo_url(str(u))]
            acquired = HEAVY_INFERENCE_SEMAPHORE.acquire(timeout=35)
            if not acquired:
                return {"error": "Server is busy scoring another listing. Please retry in a few seconds."}, 503
            try:
                vis_bundle = self._extract_live_vision(parsed)
                result = self._score_single_row(parsed, vis_bundle=vis_bundle, use_oof_guard=True)
            finally:
                HEAVY_INFERENCE_SEMAPHORE.release()
            return result, 200
        except requests.exceptions.HTTPError as e:
            if hasattr(e, "response") and e.response is not None and e.response.status_code == 403:
                return {
                    "error": (
                        "Immoweb blocked the cloud server IP (403) and the home Mac worker is currently offline. "
                        "Use the Manual Calculator tab, or browse pre-scored listings in Deals / Explore."
                    )
                }, 403
            return {"error": f"HTTP error: {e}"}, 502
        except ValueError as e:
            return {"error": str(e)}, 422
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}, 500

    def predict_from_form_data(self, form_data: dict[str, Any] | None):
        """Predict from edited listing form or manual property details (reuses cached vision if property_id matches)."""
        if self.bundle is None:
            return {"error": "Production model bundle not loaded"}, 503
        if not form_data or not isinstance(form_data, dict):
            return {"error": "Invalid property payload"}, 400

        # Hybrid consistency: if running in VPS Lite mode and the form carries a property_id or text
        # (e.g. What-If simulation after a URL valuation), forward to the Mac so the exact same
        # multimodal + E5 track runs and Before/After deltas stay apples-to-apples.
        mac_proxy = os.environ.get("GHENT_MAC_PROXY_URL", "").rstrip("/")
        if mac_proxy and (
            form_data.get("property_id")
            or (form_data.get("description") or "").strip()
            or (form_data.get("description_nl") or "").strip()
        ):
            try:
                proxied = requests.post(
                    f"{mac_proxy}/api/predict/form",
                    json=form_data,
                    timeout=(2, 20),
                )
                if proxied.status_code == 200:
                    return proxied.json(), 200
            except Exception:
                pass

        try:
            row = self._normalize_form_row(form_data)
            # Preserve photo thumbnails if passed back from a previous URL valuation (public HTTPS only)
            if isinstance(form_data.get("photo_urls"), list) and "_photo_urls" not in row:
                row["_photo_urls"] = [
                    u for u in form_data["photo_urls"][:6]
                    if isinstance(u, str) and is_safe_public_photo_url(u)
                ]
            # If user selected a neighbourhood without geocoding an address, fill centroid lat/lon
            if (not row.get("latitude") or not row.get("longitude")) and row.get("neighbourhood") and self.data_loader:
                centroid = self.data_loader.get_neighbourhood_centroid(str(row["neighbourhood"]))
                if centroid is not None:
                    row["latitude"], row["longitude"] = centroid
            # Reuse cached vision embeddings (zero download) if this form came from a scored Immoweb URL
            vis_bundle = None
            pid = row.get("property_id")
            if pid and self.vision_encoder and getattr(self.bundle, "multimodal", None):
                try:
                    vis_bundle = self.vision_encoder._lookup_cached(str(pid))
                except Exception:
                    vis_bundle = None
            result = self._score_single_row(row, vis_bundle=vis_bundle)
            return result, 200
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}, 500

    def predict_manual(self, form_data: dict[str, Any] | None):
        """Manual prediction endpoint — routed through the unified Phase-7 tabular+text bundle (fixes legacy 503!)."""
        result, status = self.predict_from_form_data(form_data)
        if status == 200:
            # Keep top-level `predicted_price` for backward-compatible clients alongside full structured response
            result["predicted_price"] = result["prediction"]["predicted_price"]
        return result, status

    def predict_batch_parsed(self, parsed_rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Batch prediction for `LiveListingsService` using the unified Phase-7 bundle."""
        if self.bundle is None:
            raise RuntimeError("Production model bundle not loaded")
        raw_df = pd.DataFrame([self._normalize_form_row(r) for r in parsed_rows])
        return self.bundle.predict_raw(raw_df, include_shap=False)

    def _add_explainability(self, result: dict[str, Any], parsed: dict[str, Any]) -> None:
        if not self.data_loader:
            return
        nbh = result["property"].get("neighbourhood")
        prop = {
            "neighbourhood": nbh,
            "postal_code": parsed.get("postal_code"),
            "latitude": parsed.get("latitude"),
            "longitude": parsed.get("longitude"),
            "property_id": parsed.get("property_id"),
            "livable_area": parsed.get("livable_area"),
            "number_of_bedrooms": parsed.get("number_of_bedrooms"),
            "property_type": parsed.get("property_type"),
            "property_type_HOUSE": 1 if parsed.get("property_type") == "HOUSE" else 0,
            "building_condition": parsed.get("building_condition"),
            "energy_label": parsed.get("energy_label"),
            "year_built": parsed.get("year_built"),
            "age": (datetime.now().year - parsed["year_built"]) if parsed.get("year_built") else None,
            "price": parsed.get("price"),
            "garden_surface": parsed.get("garden_surface"),
            "terrace_surface": parsed.get("terrace_surface"),
            "cadastral_income": parsed.get("cadastral_income"),
            "has_garden": parsed.get("has_garden"),
            "has_terrace": parsed.get("has_terrace"),
            "has_swimming_pool": parsed.get("has_swimming_pool"),
            "has_lift": parsed.get("has_lift"),
            "has_double_glazing": parsed.get("has_double_glazing"),
            "has_photovoltaic_panels": parsed.get("has_photovoltaic_panels"),
            "has_heat_pump": parsed.get("has_heat_pump"),
            "parking_indoor": parsed.get("parking_indoor"),
            "parking_outdoor": parsed.get("parking_outdoor"),
        }
        try:
            result["comparables"] = self.data_loader.find_comparables(prop)
        except Exception:
            result["comparables"] = None
        try:
            result["context"] = self.data_loader.get_feature_context(prop)
        except Exception:
            result["context"] = []
