"""Issue #33 (Phase 1): Saved-Search Daily Deal Alert Digest.

Evaluates `outputs/today_predictions.csv` (already leak-free Phase-7 scored)
against saved-search criteria in `config/saved_searches.json`.

Design guardrails:
- Applies the same outlier sanity filter (`compute_sanity_flags`) as Deal Hunter
  so Biddit opening bids, annuity monthly prices, <25 m² micro-studios, and
  |delta| > 60% artifacts never trigger alerts.
- Requires active lifecycle status (`active_recent` or `seen_recently`) and
  excludes listings already under option or sold.
- Classifies each match as `price_cut` (observed asking price drop) or
  `new_listing`.
- Deduplicates via `outputs/sent_alerts.json` keyed by
  `"<property_id>|<alert_type>|<int(asking_price)>"` with atomic write and
  180-day TTL pruning so the same listing never spams twice unless its price
  actually changes.
- Delivers digest via:
    1. Always writes `outputs/latest_deal_alerts.md` (human-readable digest)
    2. macOS notification (best-effort via `osascript` when enabled)
    3. Optional Telegram Bot (`GHENT_TELEGRAM_BOT_TOKEN` + `GHENT_TELEGRAM_CHAT_ID`)
    4. Optional Webhook (`GHENT_ALERT_WEBHOOK_URL`)
  All network deliveries fail gracefully with a warning if offline.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from api.live_listings import (  # noqa: E402
    _load_raw_seller_meta,
    classify_seller_type,
    compute_sanity_flags,
)

EPC_RANK = {"A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "saved_searches.json"
DEFAULT_PREDICTIONS_CSV = PROJECT_ROOT / "outputs" / "today_predictions.csv"
DEFAULT_SENT_STATE_PATH = PROJECT_ROOT / "outputs" / "sent_alerts.json"
DEFAULT_DIGEST_OUT = PROJECT_ROOT / "outputs" / "latest_deal_alerts.md"
ALERT_TTL_DAYS = 180
ACTIVE_STATUSES = frozenset({"active_recent", "seen_recently", ""})


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def load_sent_state(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("sent"), dict):
            return {str(k): str(v) for k, v in data["sent"].items()}
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def prune_sent_state(sent: dict[str, str], today: dt.date, ttl_days: int = ALERT_TTL_DAYS) -> dict[str, str]:
    cutoff = today - dt.timedelta(days=ttl_days)
    kept: dict[str, str] = {}
    for k, ts in sent.items():
        try:
            d = dt.date.fromisoformat(str(ts)[:10])
            if d >= cutoff:
                kept[k] = ts
        except ValueError:
            kept[k] = ts
    return kept


def make_dedupe_key(property_id: str, alert_type: str, asking_price: float) -> str:
    return f"{str(property_id).strip()}|{alert_type}|{int(round(float(asking_price)))}"


def _norm_text(s: Any) -> str:
    return str(s or "").strip().lower().replace("_", " ").replace("-", " ")


def _epc_meets(label: Any, min_epc: str | None) -> bool:
    if not min_epc:
        return True
    req = EPC_RANK.get(str(min_epc).strip().upper().rstrip("+"))
    if req is None:
        return True
    cur = EPC_RANK.get(str(label or "").strip().upper().rstrip("+"))
    if cur is None:
        return False
    return cur >= req


def evaluate_alerts(
    df: pd.DataFrame,
    config: dict[str, Any],
    sent_state: dict[str, str],
    raw_seller_meta: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return new, deduplicated deal alerts matching enabled saved searches."""
    if df.empty:
        return []

    searches = [s for s in config.get("searches", []) if s.get("enabled", True)]
    if not searches:
        return []

    if raw_seller_meta is None:
        raw_seller_meta = _load_raw_seller_meta()

    matches: list[dict[str, Any]] = []
    seen_in_run: set[str] = set()

    for _, r in df.iterrows():
        pid = str(r.get("property_id", "")).strip()
        if not pid:
            continue

        # Lifecycle gate: only active listings, never under option / sold
        avail = str(r.get("availability_status") or "").strip().lower()
        if avail and avail not in ACTIVE_STATUSES:
            continue
        if bool(r.get("is_under_option") is True):
            continue

        asking = pd.to_numeric(r.get("asking_price"), errors="coerce")
        pred = pd.to_numeric(r.get("predicted_price"), errors="coerce")
        delta_pct = pd.to_numeric(r.get("delta_pct"), errors="coerce")
        area = pd.to_numeric(r.get("livable_area"), errors="coerce")
        beds = pd.to_numeric(r.get("bedrooms"), errors="coerce")
        if pd.isna(asking) or pd.isna(pred) or asking <= 0 or pred <= 0:
            continue

        # Enrich seller_class & run outlier sanity guard
        rm = raw_seller_meta.get(pid, {})
        st = r.get("seller_type") if pd.notna(r.get("seller_type")) else rm.get("seller_type")
        ag = r.get("agency") if pd.notna(r.get("agency")) else rm.get("immo_office_name")
        pt = r.get("price_type") if pd.notna(r.get("price_type")) else rm.get("price_type")
        biddit = r.get("is_biddit_sale") if "is_biddit_sale" in r else rm.get("is_biddit_sale")
        pub_sale = r.get("is_public_sale") if "is_public_sale" in r else rm.get("is_public_sale")
        seller_class = classify_seller_type(
            seller_type=st,
            immo_office_name=ag,
            price_type=pt,
            is_biddit_sale=biddit,
            is_public_sale=pub_sale,
        )
        flags = compute_sanity_flags(
            asking_price=float(asking),
            livable_area=None if pd.isna(area) else float(area),
            delta_pct=None if pd.isna(delta_pct) else float(delta_pct),
            price_type=pt,
            seller_class=seller_class,
            is_biddit_sale=biddit,
            is_public_sale=pub_sale,
        )
        if flags:
            continue

        had_cut = bool(r.get("had_price_cut") is True)
        alert_type = "price_cut" if had_cut else "new_listing"
        dedupe_key = make_dedupe_key(pid, alert_type, float(asking))
        if dedupe_key in sent_state or dedupe_key in seen_in_run:
            continue

        band_pos = str(r.get("band_position") or "")
        val_src = str(r.get("valuation_source") or "")
        prop_type = str(r.get("property_type") or "").upper()
        nbh = _norm_text(r.get("neighbourhood"))

        matched_searches: list[str] = []
        for s in searches:
            if s.get("require_oof") and val_src != "oof_holdout":
                continue
            if s.get("below_band_only") and band_pos != "below_band":
                continue
            if not s.get("include_price_cuts", True) and alert_type == "price_cut":
                continue
            ptypes = [str(x).upper() for x in (s.get("property_types") or [])]
            if ptypes and prop_type not in ptypes:
                continue
            nbhs = [_norm_text(x) for x in (s.get("neighbourhoods") or [])]
            if nbhs and not any(n in nbh for n in nbhs):
                continue
            if s.get("max_asking_eur") and float(asking) > float(s["max_asking_eur"]):
                continue
            if s.get("min_asking_eur") and float(asking) < float(s["min_asking_eur"]):
                continue
            if s.get("min_bedrooms") and (pd.isna(beds) or float(beds) < float(s["min_bedrooms"])):
                continue
            if s.get("min_area_sqm") and (pd.isna(area) or float(area) < float(s["min_area_sqm"])):
                continue
            if not _epc_meets(r.get("energy_label"), s.get("min_epc")):
                continue
            if s.get("min_delta_pct") is not None and (pd.isna(delta_pct) or float(delta_pct) < float(s["min_delta_pct"])):
                continue
            s_classes = [str(x).lower() for x in (s.get("seller_classes") or [])]
            if s_classes and seller_class not in s_classes:
                continue
            matched_searches.append(str(s.get("name") or "Saved search"))

        if matched_searches:
            seen_in_run.add(dedupe_key)
            matches.append({
                "dedupe_key": dedupe_key,
                "property_id": pid,
                "alert_type": alert_type,
                "matched_searches": matched_searches,
                "address": str(r.get("address") or r.get("neighbourhood") or f"Immoweb #{pid}"),
                "neighbourhood": str(r.get("neighbourhood") or "Ghent"),
                "property_type": prop_type,
                "seller_class": seller_class,
                "asking_price": int(round(float(asking))),
                "predicted_price": int(round(float(pred))),
                "delta_pct": round(float(delta_pct), 1) if pd.notna(delta_pct) else 0.0,
                "livable_area": None if pd.isna(area) else int(round(float(area))),
                "bedrooms": None if pd.isna(beds) else int(round(float(beds))),
                "energy_label": str(r.get("energy_label") or "?"),
                "band_position": band_pos,
                "url": str(r.get("url") or f"https://www.immoweb.be/nl/zoekertje/property/te-koop/gent/9000/{pid}"),
            })

    matches.sort(key=lambda m: (m["alert_type"] == "price_cut", m["delta_pct"]), reverse=True)
    return matches


def format_digest_markdown(alerts: list[dict[str, Any]], today_iso: str, max_items: int = 12) -> str:
    if not alerts:
        return f"# Ghent Deal Alerts ({today_iso})\n\nNo new matching listings today.\n"

    lines = [f"# Ghent Deal Alerts ({today_iso}) — {len(alerts)} new match(es)", ""]
    for a in alerts[:max_items]:
        tag = "PRICE CUT" if a["alert_type"] == "price_cut" else "NEW"
        fsbo = " · FSBO" if a["seller_class"] == "private" else ""
        specs = []
        if a.get("livable_area"):
            specs.append(f"{a['livable_area']} m²")
        if a.get("bedrooms"):
            specs.append(f"{a['bedrooms']} bd")
        if a.get("energy_label"):
            specs.append(f"EPC {a['energy_label']}")
        spec_str = " · ".join(specs)
        lines.append(
            f"- **[{tag}{fsbo}] {a['address']}** ({a['neighbourhood']}) — "
            f"Ask €{a['asking_price']:,} vs Fair €{a['predicted_price']:,} (**+{a['delta_pct']:.1f}%**) "
            f"[{spec_str}] — {', '.join(a['matched_searches'])} — {a['url']}"
        )
    if len(alerts) > max_items:
        lines.append(f"\n_...and {len(alerts) - max_items} more matching listings._")
    lines.append("")
    return "\n".join(lines)


def _send_macos_notification(title: str, body: str) -> None:
    if sys.platform != "darwin":
        return
    try:
        safe_title = title.replace('"', "'")
        safe_body = body.replace('"', "'")
        subprocess.run(
            ["osascript", "-e", f'display notification "{safe_body}" with title "{safe_title}"'],
            check=False,
            timeout=5,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def _post_json(url: str, payload: dict[str, Any], timeout: float = 8.0) -> bool:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[deal_alerts] warning: delivery to {url[:45]}... failed (offline?): {exc}")
        return False


def deliver_alerts(alerts: list[dict[str, Any]], digest_md: str, config: dict[str, Any], dry_run: bool = False) -> None:
    if dry_run or not alerts:
        return
    notif = config.get("notifications", {})
    if notif.get("macos_notification", True):
        top = alerts[0]
        _send_macos_notification(
            "Ghent Deal Alerts",
            f"{len(alerts)} new deal(s): {top['neighbourhood']} €{top['asking_price']:,} (+{top['delta_pct']:.1f}%)",
        )

    if notif.get("telegram_enabled", True):
        token = os.environ.get("GHENT_TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.environ.get("GHENT_TELEGRAM_CHAT_ID", "").strip()
        if token and chat_id:
            _post_json(
                f"https://api.telegram.org/bot{token}/sendMessage",
                {"chat_id": chat_id, "text": digest_md[:3900], "disable_web_page_preview": True},
            )

    if notif.get("webhook_enabled", True):
        webhook = os.environ.get("GHENT_ALERT_WEBHOOK_URL", "").strip()
        if webhook:
            _post_json(webhook, {"text": digest_md[:3900], "count": len(alerts), "alerts": alerts[:20]})


def run_deal_alerts(
    config_path: Path = DEFAULT_CONFIG_PATH,
    predictions_csv: Path = DEFAULT_PREDICTIONS_CSV,
    sent_state_path: Path = DEFAULT_SENT_STATE_PATH,
    digest_out: Path = DEFAULT_DIGEST_OUT,
    dry_run: bool = False,
    today: dt.date | None = None,
) -> dict[str, Any]:
    today = today or dt.date.today()
    today_iso = today.isoformat()

    if not config_path.exists():
        print(f"[deal_alerts] config not found at {config_path}; skipping.")
        return {"matched": 0, "skipped": "no_config"}
    if not predictions_csv.exists():
        print(f"[deal_alerts] predictions CSV not found at {predictions_csv}; skipping.")
        return {"matched": 0, "skipped": "no_predictions"}

    config = json.loads(config_path.read_text(encoding="utf-8"))
    df = pd.read_csv(predictions_csv)
    sent_state = prune_sent_state(load_sent_state(sent_state_path), today)

    alerts = evaluate_alerts(df, config, sent_state)
    max_items = int(config.get("notifications", {}).get("max_items_per_digest", 12))
    digest_md = format_digest_markdown(alerts, today_iso, max_items=max_items)

    if not dry_run:
        digest_out.parent.mkdir(parents=True, exist_ok=True)
        digest_out.write_text(digest_md, encoding="utf-8")
        if alerts:
            for a in alerts:
                sent_state[a["dedupe_key"]] = today_iso
            _atomic_write_json(sent_state_path, {"updated_at": today_iso, "sent": sent_state})
            deliver_alerts(alerts, digest_md, config, dry_run=False)

    print(f"[deal_alerts] {len(alerts)} new alert(s) matched ({'dry-run' if dry_run else 'saved'}).")
    return {"matched": len(alerts), "alerts": alerts, "digest_path": str(digest_out)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Ghent Deal Hunter saved-search alerts.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_CSV)
    parser.add_argument("--state", type=Path, default=DEFAULT_SENT_STATE_PATH)
    parser.add_argument("--digest-out", type=Path, default=DEFAULT_DIGEST_OUT)
    parser.add_argument("--dry-run", action="store_true", help="Evaluate and print without mutating sent_alerts.json or notifying.")
    args = parser.parse_args()

    res = run_deal_alerts(
        config_path=args.config,
        predictions_csv=args.predictions,
        sent_state_path=args.state,
        digest_out=args.digest_out,
        dry_run=args.dry_run,
    )
    if args.dry_run and res.get("alerts"):
        print(format_digest_markdown(res["alerts"], dt.date.today().isoformat()))


if __name__ == "__main__":
    main()
