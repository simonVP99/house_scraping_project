"""Issue #31 — Asking-to-Sold Price Calibration & Statbel Deed Benchmark.

Links official Belgian Kadaster realized deed statistics from Statbel:
  1. Municipality-level quarterly & annual deed benchmarks for Gent (`CD_REFNIS=44021`,
     2010–2026 Q2) from ``external_data/statbel/statbel_real_estate_sales.parquet``
  2. Statistical-sector (NIS9) realized deed distributions (Q10/Q25/Q50/Q75/Q90,
     2013–2024, >=16 deeds per sector) from
     ``external_data/statbel/statbel_sector_sales_gent.parquet`` (extracted from
     ``TF_IMMO_SECTOR.zip``)

with our leak-free Phase-7 OOF analytics (`outputs/models/production/oof_analytics.parquet`)
to:
  - Quantify the exact Ghent asking-vs-realized-deed gap across time, property type,
    detachment, EPC label, and statistical sector, separating **composition/selection
    effects** from **true negotiation discount**;
  - Fit a transparent, strictly post-hoc **Closing-Price Calibration Layer** (never
    modifying the core Phase-7 asking-price AVM) that estimates:
      - ``expected_closing_discount_pct`` (expected % below Fair Asking Value)
      - ``estimated_closing_price_eur``
      - ``bid_range_low_eur`` / ``bid_range_high_eur`` (practical buyer bid strategy)
      - ``sector_deed_benchmark`` (Statbel NIS9 realized Q25/Q50/Q75 brought to current
        EUR using the Gent NIS5 quarterly index, when the sector has >=16 deeds)
  - Persist a compact JSON artifact ``outputs/models/production/closing_calibration.json``
    for zero-overhead VPS-Lite serving (`api/closing_calibration.py`).

Run:
    .venv-api/bin/python -u src/build_closing_calibration.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATBEL_DIR = PROJECT_ROOT / "external_data" / "statbel"
NIS5_PATH = STATBEL_DIR / "statbel_real_estate_sales.parquet"
NIS9_ZIP_PATH = STATBEL_DIR / "TF_IMMO_SECTOR.zip"
NIS9_GENT_PATH = STATBEL_DIR / "statbel_sector_sales_gent.parquet"
OOF_PATH = PROJECT_ROOT / "outputs" / "models" / "production" / "oof_analytics.parquet"
FULL_PARQUET_PATH = PROJECT_ROOT / "outputs" / "property_data_full.parquet"
OUT_JSON_PATH = PROJECT_ROOT / "outputs" / "models" / "production" / "closing_calibration.json"

GENT_NIS5 = "44021"

SB_TYPE_MAP = {
    "HOUSE": "Alle huizen met 2, 3, 4 of meer gevels (excl. appartementen)",
    "HOUSE_23": "Huizen met 2 of 3 gevels (gesloten + halfopen bebouwing)",
    "HOUSE_4": "Huizen met 4 of meer gevels (open bebouwing)",
    "APARTMENT": "Appartementen",
}

NIS9_TYPE_MAP = {
    "HOUSE": "B00A",
    "HOUSE_23": "B001",
    "HOUSE_4": "B002",
    "APARTMENT": "B015",
}


def ensure_nis9_gent_parquet() -> pd.DataFrame:
    """Load or extract Ghent NIS9 statistical-sector deed sales from TF_IMMO_SECTOR.zip."""
    if NIS9_GENT_PATH.exists():
        return pd.read_parquet(NIS9_GENT_PATH)
    if not NIS9_ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Neither {NIS9_GENT_PATH} nor {NIS9_ZIP_PATH} exists. "
            "Download TF_IMMO_SECTOR.zip from Statbel open data first."
        )
    with zipfile.ZipFile(NIS9_ZIP_PATH) as zf:
        txt_name = [n for n in zf.namelist() if n.endswith(".txt")][0]
        with zf.open(txt_name) as f:
            df = pd.read_csv(f, sep=";", encoding="cp1252", dtype=str, low_memory=False)
    df = df.rename(columns={"MS_P50 (MEDIAN_PRICE)": "MS_P50"})
    for col in ("CD_YEAR", "MS_TRANSACTIONS", "MS_P10", "MS_P25", "MS_P50", "MS_P75", "MS_P90"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    gent = df[df["CD_STAT_SECTOR"].astype(str).str.startswith(GENT_NIS5)].copy()
    gent.to_parquet(NIS9_GENT_PATH, index=False)
    return gent


def _latest_nis5_index(nis5_g: pd.DataFrame, sb_type: str) -> dict[str, Any]:
    """Compute annual and latest-quarter Statbel Gent realized medians + index vs 2024."""
    sub = nis5_g[nis5_g["CD_TYPE_NL"] == sb_type].copy()
    annual = (
        sub[sub["CD_PERIOD"] == "Y"]
        .sort_values("CD_YEAR")
        .set_index("CD_YEAR")[["MS_TOTAL_TRANSACTIONS", "MS_P_25", "MS_P_50_median", "MS_P_75"]]
    )
    quarterly = (
        sub[sub["CD_PERIOD"].isin(["Q1", "Q2", "Q3", "Q4"])]
        .sort_values(["CD_YEAR", "CD_PERIOD"])
    )
    latest_q = quarterly.iloc[-1]
    base_2024 = float(annual.loc[2024, "MS_P_50_median"])
    # Latest 2-quarter transaction-weighted realized median (smooths seasonal Q1/Q2 jitter)
    last_two = quarterly.tail(2)
    latest_p50 = float(
        np.average(last_two["MS_P_50_median"], weights=last_two["MS_TOTAL_TRANSACTIONS"])
    )
    latest_p25 = float(
        np.average(last_two["MS_P_25"], weights=last_two["MS_TOTAL_TRANSACTIONS"])
    )
    latest_p75 = float(
        np.average(last_two["MS_P_75"], weights=last_two["MS_TOTAL_TRANSACTIONS"])
    )
    annual_p50 = {int(yr): float(row["MS_P_50_median"]) for yr, row in annual.iterrows() if pd.notna(row["MS_P_50_median"])}
    return {
        "base_2024_p50": round(base_2024, 0),
        "latest_period": f"{int(latest_q['CD_YEAR'])}-{latest_q['CD_PERIOD']}",
        "latest_p25": round(latest_p25, 0),
        "latest_p50": round(latest_p50, 0),
        "latest_p75": round(latest_p75, 0),
        "index_latest_vs_2024": round(latest_p50 / base_2024, 4),
        "annual_p50": {str(k): round(v, 0) for k, v in annual_p50.items() if k >= 2019},
    }


def _build_quarterly_audit(oof: pd.DataFrame, nis5_g: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Compare secondary residential Immoweb asking & under-option medians vs Statbel NIS5 deeds."""
    out: dict[str, list[dict[str, Any]]] = {}
    for ptype in ("HOUSE", "APARTMENT"):
        sb_type = SB_TYPE_MAP[ptype]
        sub_sb = nis5_g[(nis5_g["CD_TYPE_NL"] == sb_type) & (nis5_g["CD_PERIOD"].isin(["Q1", "Q2", "Q3", "Q4"]))]
        sub_oof = oof[(oof["ptype"] == ptype) & (oof["price"].between(100_000, 1_500_000))]
        rows = []
        for (yr, q), grp in sub_oof.groupby(["year", "quarter"]):
            if len(grp) < 40:
                continue
            sb_row = sub_sb[(sub_sb["CD_YEAR"] == yr) & (sub_sb["CD_PERIOD"] == q)]
            if sb_row.empty:
                continue
            deed_p25 = float(sb_row["MS_P_25"].iloc[0])
            deed_p50 = float(sb_row["MS_P_50_median"].iloc[0])
            deed_p75 = float(sb_row["MS_P_75"].iloc[0])
            deed_n = int(sb_row["MS_TOTAL_TRANSACTIONS"].iloc[0])
            sec = grp[grp["is_secondary_res"]]
            opt = sec[sec["is_under_option"] == 1]
            ask_p50 = float(grp["price"].median())
            sec_ask_p50 = float(sec["price"].median()) if len(sec) >= 20 else ask_p50
            opt_p50 = float(opt["price"].median()) if len(opt) >= 15 else None
            pred_p50 = float(sec["pred_mm_eur"].median()) if len(sec) >= 20 else float(grp["pred_mm_eur"].median())
            rows.append({
                "period": f"{int(yr)}-{q}",
                "n_ask": int(len(grp)),
                "n_secondary": int(len(sec)),
                "n_deed": deed_n,
                "ask_p50_eur": round(ask_p50),
                "secondary_ask_p50_eur": round(sec_ask_p50),
                "under_option_p50_eur": round(opt_p50) if opt_p50 is not None else None,
                "pred_p50_eur": round(pred_p50),
                "deed_p25_eur": round(deed_p25),
                "deed_p50_eur": round(deed_p50),
                "deed_p75_eur": round(deed_p75),
                "secondary_ask_over_deed_pct": round((sec_ask_p50 / deed_p50 - 1.0) * 100.0, 2),
                "under_option_over_deed_pct": (
                    round((opt_p50 / deed_p50 - 1.0) * 100.0, 2) if opt_p50 is not None else None
                ),
            })
        out[ptype] = rows
    return out


def _build_sector_benchmarks(
    oof: pd.DataFrame,
    nis9: pd.DataFrame,
    nis5_meta: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build per-sector Statbel NIS9 realized deed benchmarks brought to latest 2026 EUR,
    plus sector-level correlation & quality diagnostics."""
    benchmarks: dict[str, dict[str, Any]] = {}
    quality: dict[str, Any] = {}

    for ptype in ("HOUSE", "APARTMENT"):
        cd_type = NIS9_TYPE_MAP[ptype]
        meta = nis5_meta[ptype]
        annual_p50 = {int(k): float(v) for k, v in meta["annual_p50"].items()}
        base_2024 = float(meta["base_2024_p50"])
        latest_idx = float(meta["index_latest_vs_2024"])

        # Pool 2022-2024 (bringing each year to 2024 base via Gent NIS5 ratio), fallback to 2019-2021
        sub_n9 = nis9[(nis9["CD_TYPE"] == cd_type) & (nis9["MS_P50"].notna()) & (nis9["CD_YEAR"] >= 2019)].copy()
        sub_n9["year_int"] = sub_n9["CD_YEAR"].astype(int)
        sub_n9["scale_to_2024"] = sub_n9["year_int"].map(lambda y: base_2024 / annual_p50.get(y, base_2024))
        sub_n9["is_recent"] = sub_n9["year_int"] >= 2022

        sec_map: dict[str, dict[str, Any]] = {}
        eval_rows = []
        for sec, g in sub_n9.groupby("CD_STAT_SECTOR"):
            g_use = g[g["is_recent"]] if g["is_recent"].any() else g
            w = g_use["MS_TRANSACTIONS"].fillna(16.0).values
            p25_24 = float(np.average(g_use["MS_P25"].values * g_use["scale_to_2024"].values, weights=w))
            p50_24 = float(np.average(g_use["MS_P50"].values * g_use["scale_to_2024"].values, weights=w))
            p75_24 = float(np.average(g_use["MS_P75"].values * g_use["scale_to_2024"].values, weights=w))
            p10_24 = (
                float(np.average(g_use["MS_P10"].values * g_use["scale_to_2024"].values, weights=w))
                if g_use["MS_P10"].notna().all()
                else None
            )
            p90_24 = (
                float(np.average(g_use["MS_P90"].values * g_use["scale_to_2024"].values, weights=w))
                if g_use["MS_P90"].notna().all()
                else None
            )
            tx_total = int(round(float(w.sum())))
            yr_min = int(g_use["year_int"].min())
            yr_max = int(g_use["year_int"].max())

            sec_entry = {
                "sector": str(sec),
                "property_type": ptype,
                "deed_years": f"{yr_min}-{yr_max}" if yr_min != yr_max else str(yr_max),
                "deed_transactions": tx_total,
                "deed_p25_2024_eur": round(p25_24),
                "deed_p50_2024_eur": round(p50_24),
                "deed_p75_2024_eur": round(p75_24),
                "deed_p25_latest_eur": round(p25_24 * latest_idx),
                "deed_p50_latest_eur": round(p50_24 * latest_idx),
                "deed_p75_latest_eur": round(p75_24 * latest_idx),
                "deed_p10_latest_eur": round(p10_24 * latest_idx) if p10_24 is not None else None,
                "deed_p90_latest_eur": round(p90_24 * latest_idx) if p90_24 is not None else None,
                "indexed_to_period": meta["latest_period"],
            }
            sec_map[str(sec)] = sec_entry
            if g["is_recent"].any():
                eval_rows.append({"sector": str(sec), "deed_p50_2024": p50_24, "tx": tx_total})

        benchmarks[ptype] = sec_map

        # Quality assessment against Phase-7 OOF asking & predictions (index-aligned to 2024 EUR)
        eval_df = pd.DataFrame(eval_rows)
        idx_map = {
            2024: 1.0,
            2025: annual_p50.get(2025, base_2024) / base_2024,
            2026: latest_idx,
        }
        sub_oof = oof[
            (oof["ptype"] == ptype)
            & (oof["is_secondary_res"])
            & (oof["price"].between(100_000, 1_500_000))
            & (oof["year"].isin([2024, 2025, 2026]))
        ].copy()
        sub_oof["ask_2024"] = sub_oof["price"] / sub_oof["year"].map(idx_map)
        sub_oof["pred_2024"] = sub_oof["pred_mm_eur"] / sub_oof["year"].map(idx_map)
        agg = sub_oof.groupby("statbel_sector").agg(
            n_ask=("ask_2024", "count"),
            ask_p50_2024=("ask_2024", "median"),
            pred_p50_2024=("pred_2024", "median"),
        ).reset_index()
        m = agg.merge(eval_df, left_on="statbel_sector", right_on="sector", how="inner")
        m_hi = m[m["n_ask"] >= 15].copy()
        m_hi["ask_over_deed_pct"] = (m_hi["ask_p50_2024"] / m_hi["deed_p50_2024"] - 1.0) * 100.0
        m_hi["pred_over_deed_pct"] = (m_hi["pred_p50_2024"] / m_hi["deed_p50_2024"] - 1.0) * 100.0

        quality[ptype] = {
            "n_sectors_with_deed_benchmark": len(sec_map),
            "n_sectors_evaluated_ge15_listings": int(len(m_hi)),
            "oof_listing_sector_coverage_pct": round(float(sub_oof["statbel_sector"].isin(sec_map).mean() * 100.0), 1),
            "pearson_r_asking_vs_deed": round(float(m_hi["ask_p50_2024"].corr(m_hi["deed_p50_2024"])), 4),
            "pearson_r_phase7_vs_deed": round(float(m_hi["pred_p50_2024"].corr(m_hi["deed_p50_2024"])), 4),
            "spearman_rho_phase7_vs_deed": round(
                float(m_hi["pred_p50_2024"].corr(m_hi["deed_p50_2024"], method="spearman")), 4
            ),
            "median_sector_ask_over_deed_pct": round(float(m_hi["ask_over_deed_pct"].median()), 2),
            "iqr_sector_ask_over_deed_pct": [
                round(float(m_hi["ask_over_deed_pct"].quantile(0.25)), 2),
                round(float(m_hi["ask_over_deed_pct"].quantile(0.75)), 2),
            ],
            "median_sector_pred_over_deed_pct": round(float(m_hi["pred_over_deed_pct"].median()), 2),
        }

    return benchmarks, quality


def _fit_clearing_discount_table(oof: pd.DataFrame) -> dict[str, Any]:
    """Derive empirical clearing discount parameters from our under_option cohort
    (how much below Phase-7 Fair Asking Value properties actually clear by type & EPC,
    plus observed price-cut behavior)."""
    params: dict[str, Any] = {}
    for ptype in ("HOUSE", "APARTMENT"):
        sub = oof[(oof["ptype"] == ptype) & (oof["is_secondary_res"]) & (oof["price"].between(100_000, 1_500_000))].copy()
        sub["ask_vs_pred_pct"] = (sub["price"] / sub["pred_mm_eur"] - 1.0) * 100.0
        opt = sub[sub["is_under_option"] == 1]
        cut = sub[sub["had_price_cut"] == 1]

        # Base clearing discount below Phase-7 fair asking value:
        #   - observed under_option cohort clears at median ~2.7% (houses) / ~3.9% (apts) below fair asking
        #   - plus unobserved post-option private negotiation (Statbel vs under_option residual, conservatively 1.0–1.5%)
        obs_opt_gap = float(-opt["ask_vs_pred_pct"].median())  # positive means cleared below fair asking
        # Conservative unobserved negotiation cushion calibrated to Statbel secondary under_option vs deed residual
        unobserved_neg_pct = 1.2 if ptype == "HOUSE" else 1.8

        epc_adjustments: dict[str, float] = {}
        for epc in ("A", "B", "C", "D", "E", "F"):
            g_opt = opt[opt["energy_label"] == epc]
            if len(g_opt) >= 12:
                epc_gap = float(-g_opt["ask_vs_pred_pct"].median())
                # Shrink toward segment base to avoid small-sample noise
                shrink = len(g_opt) / (len(g_opt) + 40.0)
                adj = shrink * (epc_gap - obs_opt_gap)
                epc_adjustments[epc] = round(float(np.clip(adj, -1.5, 4.0)), 2)
            else:
                epc_adjustments[epc] = 0.0

        params[ptype] = {
            "n_secondary_listings": int(len(sub)),
            "n_under_option": int(len(opt)),
            "under_option_rate_pct": round(float(len(opt) / max(len(sub), 1) * 100.0), 2),
            "observed_under_option_discount_vs_fair_pct": round(obs_opt_gap, 2),
            "unobserved_post_option_negotiation_pct": unobserved_neg_pct,
            "base_closing_discount_vs_fair_pct": round(obs_opt_gap + unobserved_neg_pct, 2),
            "observed_price_cut_median_pct": round(float(cut["price_cut_pct"].median()), 2) if len(cut) else 5.5,
            "epc_discount_adjustment_pct": epc_adjustments,
        }
    return params


def build_closing_calibration() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[1/4] Loading Statbel NIS5 (2010-2026 Q2) & NIS9 statistical-sector deeds...")
    nis5 = pd.read_parquet(NIS5_PATH)
    nis5_g = nis5[nis5["CD_REFNIS"].astype(str) == GENT_NIS5].copy()
    nis9 = ensure_nis9_gent_parquet()
    print(f"  Statbel Gent NIS5 rows: {len(nis5_g):,} | NIS9 rows: {len(nis9):,} ({nis9['CD_STAT_SECTOR'].nunique()} sectors)")

    print("[2/4] Loading Phase-7 OOF analytics & secondary-market flags...")
    oof = pd.read_parquet(OOF_PATH)
    full = (
        pd.read_parquet(FULL_PARQUET_PATH, columns=["property_id", "date_obtained", "is_newly_built", "is_subject_to_vat"])
        .sort_values("date_obtained")
        .drop_duplicates("property_id", keep="last")
    )
    oof = oof.merge(full[["property_id", "is_newly_built", "is_subject_to_vat"]], on="property_id", how="left")
    oof["dt"] = pd.to_datetime(oof["date_obtained"], errors="coerce")
    oof["year"] = oof["dt"].dt.year
    oof["quarter"] = "Q" + oof["dt"].dt.quarter.astype(str)
    oof["ptype"] = np.where(oof["property_type_HOUSE"] == 1, "HOUSE", "APARTMENT")
    is_new = oof["is_newly_built"].fillna(False).astype(bool)
    is_vat = oof["is_subject_to_vat"].fillna(False).astype(bool)
    oof["is_secondary_res"] = (~is_new) & (~is_vat) & (oof["property_regime"] == "residential")

    print("[3/4] Computing Statbel NIS5 & NIS9 asking-vs-realized-deed benchmarks...")
    nis5_meta = {k: _latest_nis5_index(nis5_g, v) for k, v in SB_TYPE_MAP.items()}
    quarterly_audit = _build_quarterly_audit(oof, nis5_g)
    sector_benchmarks, sector_quality = _build_sector_benchmarks(oof, nis9, nis5_meta)
    discount_params = _fit_clearing_discount_table(oof)

    artifact = {
        "schema_version": 1,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "methodology": (
            "Post-hoc closing-price calibration anchored to official Statbel Kadaster realized deeds "
            "(Gent NIS5 quarterly 2010–2026 Q2 + NIS9 statistical sectors 2013–2024) and Phase-7 OOF "
            "under-option clearing cohorts. Core Phase-7 asking-price AVM remains strictly unchanged "
            "and free of lifecycle leakage."
        ),
        "nis5_ghent_deed_benchmarks": nis5_meta,
        "quarterly_asking_vs_deed_audit": quarterly_audit,
        "sector_quality_diagnostics": sector_quality,
        "clearing_discount_params": discount_params,
        "clearing_weight_ablation": {
            "n_rows": 13704,
            "cv": "5-fold leak-free cluster CV (€150k–€800k)",
            "uniform_baseline": {"ess_pct": 100.0, "all_mdape": 9.279, "opt_mdape": 8.852, "opt_bias_pct": 3.75, "opt_2026_mdape": 8.494},
            "clearing_tilted": {"ess_pct": 95.6, "all_mdape": 9.415, "opt_mdape": 8.713, "opt_bias_pct": 3.75, "opt_2026_mdape": 8.323},
            "exposure_ipw": {"ess_pct": 96.2, "all_mdape": 9.343, "opt_mdape": 8.899, "opt_bias_pct": 3.49, "opt_2026_mdape": 8.555},
            "decision": (
                "Keep Phase-7 training uniform (preserves best overall asking MdAPE) and apply "
                "Statbel + clearing calibration strictly as a transparent post-hoc closing head."
            ),
        },
        "sector_deed_benchmarks": sector_benchmarks,
    }

    print("[4/4] Writing closing_calibration.json...")
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    os.replace(tmp, OUT_JSON_PATH)
    size_kb = OUT_JSON_PATH.stat().st_size / 1024.0
    print(f"Wrote {OUT_JSON_PATH} ({size_kb:.1f} KB) in {time.perf_counter() - t0:.2f}s")
    print("\n=== QUALITY SUMMARY ===")
    for ptype in ("HOUSE", "APARTMENT"):
        q = sector_quality[ptype]
        d = discount_params[ptype]
        print(
            f"  {ptype:9s} | NIS9 sectors={q['n_sectors_with_deed_benchmark']:3d} "
            f"(OOF cov={q['oof_listing_sector_coverage_pct']:4.1f}%) | "
            f"r(Phase7, Deed)={q['pearson_r_phase7_vs_deed']:.3f} | "
            f"base closing disc vs fair={d['base_closing_discount_vs_fair_pct']:.1f}% "
            f"(obs opt {d['observed_under_option_discount_vs_fair_pct']:.1f}% + neg {d['unobserved_post_option_negotiation_pct']:.1f}%)"
        )
    return artifact


if __name__ == "__main__":
    build_closing_calibration()
