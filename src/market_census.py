"""Lightweight daily market census of active Ghent Immoweb listings.

Walks only the Immoweb search-results pages (~18 pages for ~1,050 active Ghent
listings, 60 cards per page = ~4 min total) and records compact per-listing
lifecycle facts without opening individual property pages:
  - ``property_id``
  - ``price`` (integer EUR from ``.card--result__price .sr-only``)
  - ``is_under_option`` (``Under option`` flag badge)
  - ``is_new_price`` (``New price`` flag badge)
  - ``is_new`` (``new`` flag badge)
  - ``url``

Every census run appends one JSON line per observed listing to
``outputs/market_census.jsonl.gz`` (only a few KB/day) and derives a fast
per-property lifecycle summary (``first_seen``, ``last_seen``,
``days_on_market``, ``had_price_cut``, ``price_cut_eur``, ``price_cut_pct``,
``is_under_option``, ``days_since_last_seen``, ``availability_status``).

Crucially, diffing today's search cards against the previous census tells the
scraper *exactly* which individual property pages are worth opening today:
  1. Brand-new listings never scraped before
  2. Listings whose asking price changed (e.g. price cut) or carry ``New price``
  3. Listings whose ``Under option`` status changed
Everything unchanged is skipped for full-HTML scraping while still getting exact
daily ``last_seen``, ``days_on_market``, ``price_cut``, and ``under_option``
tracking.

Zero heavy dependencies (stdlib + BeautifulSoup when parsing HTML) so it can be
imported cleanly from both the py3.9 scraping venv and the py3.13 API venv.
"""
from __future__ import annotations

import gzip
import json
import os
import re
from datetime import date, datetime
from typing import Any

try:
    from bs4 import BeautifulSoup
except Exception:  # pragma: no cover - API venv without bs4 only reads census logs
    BeautifulSoup = None

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CENSUS_PATH = os.path.join(BASE_DIR, "outputs", "market_census.jsonl.gz")
DEFAULT_RENT_CENSUS_PATH = os.path.join(BASE_DIR, "outputs", "rent_census.jsonl.gz")

_PRICE_RE = re.compile(r"(\d[\d,.\s]{2,})\s*€|€\s*(\d[\d,.\s]{2,})")
_PAGE_NUM_RE = re.compile(r"page=(\d+)")


def parse_search_cards(
    html: str,
    *,
    min_price: int = 10_000,
    max_price: int = 50_000_000,
) -> tuple[list[dict[str, Any]], int | None]:
    """Extract structured listing cards + total page count from an Immoweb search page.

    Returns
    -------
    cards : list[dict]
        One dict per unique ``property_id`` on the page:
        ``{property_id, url, price, is_under_option, is_new_price, is_new, flags}``
    max_page : int | None
        Highest page number seen in pagination links (e.g. 18 for ~1,050 listings).
    """
    if BeautifulSoup is None:
        raise RuntimeError("BeautifulSoup (bs4) is required to parse search HTML")

    soup = BeautifulSoup(html, "html.parser")

    max_page: int | None = None
    for a in soup.select('a[href*="page="]'):
        m = _PAGE_NUM_RE.search(a.get("href", ""))
        if m:
            p = int(m.group(1))
            if max_page is None or p > max_page:
                max_page = p

    cards: list[dict[str, Any]] = []
    seen_pids: set[str] = set()

    for art in soup.select("article.card--result"):
        cid = art.get("id", "")
        pid_m = re.search(r"(\d+)$", cid)
        link_el = art.select_one("a.card__title-link") or art.select_one('a[href*="/classified/"]')
        href = link_el.get("href") if link_el else None

        pid = pid_m.group(1) if pid_m else None
        if not pid and href:
            clean = href.split("?", 1)[0].split("#", 1)[0].rstrip("/")
            cand = clean.rsplit("/", 1)[-1]
            if cand.isdigit():
                pid = cand
        if not pid or not pid.isdigit() or pid in seen_pids:
            continue
        seen_pids.add(pid)

        # Price: prefer the clean screen-reader span ("359000€"), fall back to visible block
        price_val: int | None = None
        sr = art.select_one(".card--result__price .sr-only")
        price_el = sr or art.select_one(".card--result__price")
        if price_el is not None:
            txt = price_el.get_text(" ", strip=True)
            pm = _PRICE_RE.search(txt)
            if pm:
                raw_num = pm.group(1) or pm.group(2)
                digits = re.sub(r"[^\d]", "", raw_num)
                if digits:
                    val = int(digits)
                    if min_price <= val <= max_price:
                        price_val = val

        flags = [
            el.get_text(" ", strip=True)
            for el in art.select(".flag-list__text")
            if el.get_text(" ", strip=True)
        ]
        flags_low = {f.lower() for f in flags}
        is_under_option = any(
            kw in f for f in flags_low for kw in ("under option", "onder optie", "sous option")
        )
        is_new_price = any(
            kw in f for f in flags_low for kw in ("new price", "nieuwe prijs", "nouveau prix")
        )
        is_new = any(f in ("new", "nieuw", "nouveau") for f in flags_low)

        cards.append({
            "property_id": pid,
            "url": href,
            "price": price_val,
            "is_under_option": is_under_option,
            "is_new_price": is_new_price,
            "is_new": is_new,
            "flags": flags,
        })

    return cards, max_page


def append_census_snapshot(
    cards: list[dict[str, Any]],
    *,
    census_date: str | None = None,
    census_path: str = DEFAULT_CENSUS_PATH,
) -> int:
    """Append today's deduplicated search cards to ``market_census.jsonl.gz``.

    Idempotent for the same ``(date, property_id)``: duplicate entries for the
    same date are skipped when reading, keeping the latest observation.
    """
    iso_day = census_date or date.today().isoformat()
    os.makedirs(os.path.dirname(os.path.abspath(census_path)), exist_ok=True)
    written = 0
    with gzip.open(census_path, "at", encoding="utf-8") as gz:
        for c in cards:
            pid = str(c.get("property_id") or "").strip()
            if not pid.isdigit():
                continue
            rec = {
                "date": iso_day,
                "pid": pid,
                "price": c.get("price"),
                "opt": bool(c.get("is_under_option")),
                "new_price": bool(c.get("is_new_price")),
                "is_new": bool(c.get("is_new")),
            }
            gz.write(json.dumps(rec, separators=(",", ":")) + "\n")
            written += 1
    return written


def load_census_history(census_path: str = DEFAULT_CENSUS_PATH) -> dict[str, list[dict[str, Any]]]:
    """Load census history grouped by ``property_id``, deduplicated per date and sorted chronologically."""
    if not os.path.exists(census_path):
        return {}

    # Per (pid, date) keep the latest observation from that day
    by_pid_date: dict[str, dict[str, dict[str, Any]]] = {}
    with gzip.open(census_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = str(rec.get("pid") or "").strip()
            day = str(rec.get("date") or "").strip()
            if not pid or not day:
                continue
            by_pid_date.setdefault(pid, {})[day] = rec

    history: dict[str, list[dict[str, Any]]] = {}
    for pid, day_map in by_pid_date.items():
        history[pid] = [day_map[d] for d in sorted(day_map.keys())]
    return history


def summarize_census_lifecycle(
    census_path: str = DEFAULT_CENSUS_PATH,
    *,
    reference_date: date | None = None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Compute per-property lifecycle metrics from the census log.

    Returns ``(by_pid_summary, latest_census_date_iso)`` where each entry has:
      - ``first_seen``, ``last_seen`` (ISO YYYY-MM-DD)
      - ``listing_duration_days`` (``(last_seen - first_seen).days``)
      - ``days_since_last_seen`` (relative to latest census run)
      - ``n_census_days``
      - ``initial_price``, ``latest_price``
      - ``had_price_cut``, ``price_cut_eur``, ``price_cut_pct``
      - ``is_under_option``, ``ever_under_option``
      - ``availability_status`` (``active_recent`` / ``seen_recently`` / ``under_option`` / ``likely_gone``)
    """
    history = load_census_history(census_path)
    if not history:
        return {}, None

    all_dates = [obs["date"] for series in history.values() for obs in series]
    latest_iso = max(all_dates)
    ref_dt = reference_date or datetime.strptime(latest_iso, "%Y-%m-%d").date()

    out: dict[str, dict[str, Any]] = {}
    for pid, series in history.items():
        first_iso = series[0]["date"]
        last_iso = series[-1]["date"]
        first_dt = datetime.strptime(first_iso, "%Y-%m-%d").date()
        last_dt = datetime.strptime(last_iso, "%Y-%m-%d").date()
        duration_days = max(0, (last_dt - first_dt).days)
        days_since = max(0, (ref_dt - last_dt).days)

        prices = [int(obs["price"]) for obs in series if obs.get("price") is not None]
        initial_price = prices[0] if prices else None
        max_price = max(prices) if prices else None
        latest_price = prices[-1] if prices else None

        had_cut_flag = any(bool(obs.get("new_price")) for obs in series)
        price_cut_eur = None
        price_cut_pct = None
        if max_price is not None and latest_price is not None and latest_price < max_price:
            had_cut = True
            price_cut_eur = max_price - latest_price
            price_cut_pct = round((price_cut_eur / max_price) * 100.0, 2)
        else:
            had_cut = had_cut_flag

        is_opt_latest = bool(series[-1].get("opt"))
        ever_opt = any(bool(obs.get("opt")) for obs in series)

        if is_opt_latest:
            avail = "under_option"
        elif days_since <= 3:
            avail = "active_recent"
        elif days_since <= 14:
            avail = "seen_recently"
        else:
            avail = "likely_gone"

        out[pid] = {
            "first_seen": first_iso,
            "last_seen": last_iso,
            "listing_duration_days": duration_days,
            "days_since_last_seen": days_since,
            "n_census_days": len(series),
            "initial_price": initial_price,
            "latest_price": latest_price,
            "had_price_cut": had_cut,
            "price_cut_eur": price_cut_eur,
            "price_cut_pct": price_cut_pct,
            "is_under_option": is_opt_latest,
            "ever_under_option": ever_opt,
            "availability_status": avail,
            "latest_census_date": latest_iso,
        }

    return out, latest_iso


def diff_cards_against_history(
    cards: list[dict[str, Any]],
    history: dict[str, list[dict[str, Any]]],
    *,
    last_scraped_fn=None,
    refresh_stale_days: int = 0,
    today: date | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Decide which search-page cards actually need a full-HTML property fetch today.

    A card is queued for full-page download if ANY of:
      - ``new``: never scraped before (neither in census history nor on disk)
      - ``price_changed``: asking price differs from last census price, OR carries
        the ``New price`` badge while not scraped in the last 3 days
      - ``status_changed``: ``is_under_option`` flipped compared to last census
      - ``stale``: optional fallback when ``refresh_stale_days > 0`` and last full
        HTML scrape is older than ``refresh_stale_days``
    """
    ref_day = today or date.today()
    reasons: dict[str, list[dict[str, Any]]] = {
        "new": [],
        "price_changed": [],
        "status_changed": [],
        "stale": [],
        "unchanged": [],
    }

    for card in cards:
        pid = str(card.get("property_id") or "")
        if not pid.isdigit():
            continue
        prev_series = history.get(pid)
        prev = prev_series[-1] if prev_series else None
        last_html_date = last_scraped_fn(pid) if last_scraped_fn else None

        # 1. Never scraped on disk at all -> must fetch full HTML
        if last_html_date is None and prev is None:
            reasons["new"].append(card)
            continue
        if last_scraped_fn is not None and last_html_date is None:
            reasons["new"].append(card)
            continue

        # 2. Price changed compared to previous census
        cur_price = card.get("price")
        prev_price = prev.get("price") if prev else None
        if cur_price is not None and prev_price is not None and int(cur_price) != int(prev_price):
            reasons["price_changed"].append(card)
            continue
        if card.get("is_new_price") and (last_html_date is None or (ref_day - last_html_date).days > 3):
            reasons["price_changed"].append(card)
            continue

        # 3. Under-option status flipped compared to previous census
        if prev is not None and bool(card.get("is_under_option")) != bool(prev.get("opt")):
            reasons["status_changed"].append(card)
            continue

        # 4. Optional periodic stale refresh
        if refresh_stale_days > 0 and last_html_date is not None:
            if (ref_day - last_html_date).days > refresh_stale_days:
                reasons["stale"].append(card)
                continue

        reasons["unchanged"].append(card)

    return reasons
