from __future__ import annotations

import json
import os
import time
import random
import re
import subprocess
from datetime import datetime

try:
    from bs4 import BeautifulSoup
except Exception:  # pragma: no cover - scraping venv only
    BeautifulSoup = None

from snapshot_store import SnapshotStore
from market_census import (
    DEFAULT_CENSUS_PATH,
    DEFAULT_RENT_CENSUS_PATH,
    append_census_snapshot,
    diff_cards_against_history,
    load_census_history,
    parse_search_cards,
)

try:
    import undetected_chromedriver as uc
except Exception:  # pragma: no cover - optional dependency
    uc = None

# --- Constants ---
# City-wide Ghent searches. Pinning a postcode (previously `gent/9000`) silently
# capped the rental corpus at postcode 9000 only — ~402 listings out of the 786
# that Immoweb actually advertises for rent in Ghent, and just 68 houses against
# 210 available. Searching `gent` with no postcode covers all 10 Ghent postcodes.
BASE_URL = "https://www.immoweb.be/en/search/house-and-apartment/for-sale/gent?countries=BE&isNewlyBuilt=false&page="
BASE_URL_RENT = "https://www.immoweb.be/en/search/house-and-apartment/for-rent/gent?countries=BE&page="
# Optional per-scope override, e.g. GHENT_SEARCH_SCOPE="9000" for a cheap refresh.
SEARCH_SCOPE = os.environ.get("GHENT_SEARCH_SCOPE", "").strip()
ORDER_BY_NEWEST_PARAM = "&orderBy=newest"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DATA_RENT_DIR = os.path.join(BASE_DIR, 'data_rent')
_SNAPSHOT_STORE = SnapshotStore(DATA_DIR)
_DATE_HTML_RE = re.compile(r'^full_source_(\d{8})\.html$', re.IGNORECASE)


def get_chrome_major_version():
    """Detect installed Chrome major version on macOS."""
    chrome_path = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if os.path.exists(chrome_path):
        try:
            res = subprocess.run([chrome_path, "--version"], capture_output=True, text=True, check=True)
            match = re.search(r'(\d+)\.', res.stdout)
            if match:
                return int(match.group(1))
        except Exception as e:
            print(f"Failed to detect Chrome version automatically: {e}")
    return None


def setup_driver():
    """
    Initializes a Chrome browser to bypass DataDome CAPTCHA.
    Runs in non-headless mode since headless is detected by DataDome.

    Prefers undetected-chromedriver, but falls back to plain Selenium when UC
    cannot drive the installed Chrome. UC 3.5.5 (the latest release) is broken
    against Chrome 157: the session starts, then every navigation dies with
    "no such window: target window already closed". Plain Selenium with a real
    user-agent drives Chrome 157 fine and is not challenged by DataDome, so the
    fallback is validated by actually loading a page before it is returned.

    Force one backend with SCRAPER_DRIVER=uc or SCRAPER_DRIVER=selenium.
    """
    chrome_version = get_chrome_major_version()
    preference = os.environ.get("SCRAPER_DRIVER", "auto").strip().lower()

    if preference not in ("selenium",) and uc is not None:
        try:
            driver = _build_uc_driver(chrome_version)
            _verify_driver(driver)
            print(f"Undetected Chrome browser initialized (version_main={chrome_version}).")
            return driver
        except Exception as e:
            print(f"undetected-chromedriver unavailable ({type(e).__name__}: {e}); falling back to Selenium.")
            _safe_quit("driver" in dir() and driver or None)

    if preference == "uc":
        raise RuntimeError("SCRAPER_DRIVER=uc requested but undetected-chromedriver is not usable")

    driver = _build_selenium_driver()
    _verify_driver(driver)
    print(f"Selenium Chrome browser initialized (version_main={chrome_version}).")
    return driver


def _build_uc_driver(chrome_version):
    options = uc.ChromeOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1920,1080")
    if chrome_version:
        return uc.Chrome(options=options, version_main=chrome_version)
    return uc.Chrome(options=options)


def _build_selenium_driver():
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    import tempfile

    options = Options()
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1920,1080")
    # Fresh profile per run so a locked/occupied default profile cannot interfere.
    options.add_argument(f"--user-data-dir={tempfile.mkdtemp(prefix='immoscrape_')}")
    options.add_argument(
        "--user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36"
    )
    # Keep the window visible (non-headless) so DataDome is not triggered.
    return webdriver.Chrome(options=options)


def _verify_driver(driver, timeout=60):
    """Load a cheap page and confirm the browser can actually navigate."""
    deadline = time.time() + timeout
    while True:
        try:
            driver.get("https://www.google.com")
            if driver.page_source:
                return True
        except Exception as e:
            if time.time() > deadline:
                raise RuntimeError(f"browser could not load a page: {e}") from e
            time.sleep(3)


def _safe_quit(driver):
    try:
        if driver is not None:
            driver.quit()
    except Exception:
        pass


def parse_page(html):
    """Parses the search results page to find individual property URLs."""
    soup = BeautifulSoup(html, 'html.parser')
    # Find all links pointing to classified property pages
    links = [a.get('href') for a in soup.find_all('a', href=True)
             if '/classified/' in a.get('href', '')]
    # Deduplicate while preserving order
    seen = set()
    unique = []
    for link in links:
        if link not in seen:
            seen.add(link)
            unique.append(link)
    return unique


def extract_property_id_from_url(house_url):
    """Extract numeric Immoweb property ID from a classified URL (strips query/fragment)."""
    clean = str(house_url or '').split('?', 1)[0].split('#', 1)[0].rstrip('/')
    pid = clean.rsplit('/', 1)[-1]
    return pid if pid.isdigit() else None


def get_last_scraped_date(property_id, data_dir=DATA_DIR):
    """Return the most recent ``datetime.date`` scraped for ``property_id``, or None.

    Checks ``data/<property_id>/full_source_<DDMMYYYY>.html`` first, then falls
    back to the compressed snapshot store so listings whose raw HTML was pruned
    are still recognized as recently scraped.
    """
    pid = str(property_id or '').strip()
    if not pid.isdigit():
        return None

    latest = None
    prop_dir = os.path.join(data_dir, pid)
    if os.path.isdir(prop_dir):
        try:
            for fname in os.listdir(prop_dir):
                m = _DATE_HTML_RE.match(fname)
                if not m:
                    continue
                try:
                    d = datetime.strptime(m.group(1), '%d%m%Y').date()
                except ValueError:
                    continue
                if latest is None or d > latest:
                    latest = d
        except OSError:
            pass

    if latest is None:
        try:
            store = SnapshotStore(data_dir)
            for tag in store.dates_for(pid):
                try:
                    d = datetime.strptime(tag, '%d%m%Y').date()
                except ValueError:
                    continue
                if latest is None or d > latest:
                    latest = d
        except Exception:
            pass

    return latest


def should_skip_recent(property_id, skip_recent_days=0, today=None, data_dir=DATA_DIR):
    """Return (should_skip, age_days) if ``property_id`` was scraped within ``skip_recent_days``."""
    if not skip_recent_days or skip_recent_days <= 0:
        return False, None
    last_date = get_last_scraped_date(property_id, data_dir=data_dir)
    if last_date is None:
        return False, None
    ref_day = today or datetime.today().date()
    age_days = (ref_day - last_date).days
    return (age_days <= skip_recent_days), age_days


def build_search_url(page, order_by=None, transaction="for-sale"):
    """Build an Immoweb Ghent search URL for ``for-sale`` or ``for-rent``.

    Searches the whole city by default. ``GHENT_SEARCH_SCOPE`` can pin a postcode
    (e.g. ``9000``) when a narrower refresh is wanted.
    """
    is_rent = str(transaction).strip().lower() in ("for-rent", "rent", "for_rent")
    if is_rent:
        base = ("https://www.immoweb.be/en/search/house-and-apartment/for-rent/"
                f"gent{f'/{SEARCH_SCOPE}' if SEARCH_SCOPE else ''}?countries=BE&page=")
    else:
        base = ("https://www.immoweb.be/en/search/house-and-apartment/for-sale/"
                f"gent{f'/{SEARCH_SCOPE}' if SEARCH_SCOPE else ''}"
                "?countries=BE&isNewlyBuilt=false&page=")
    url = base + str(page)
    if order_by:
        url += f"&orderBy={order_by}"
    return url


_NETERROR_CODE_RE = re.compile(r'\b(ERR_[A-Z0-9_]+)\b')


def classify_scraped_page(html_content):
    """Classify scraped Immoweb property HTML before writing to disk.

    Standalone (no polars/parser import) so ``src/scraper.py`` stays lightweight
    in both py3.9 scraping venv and py3.13 API venv.

    Returns ``(status, detail)`` where ``status`` is one of:
    - ``'ok'``: valid ``window.classified`` JSON dict present
    - ``'captcha_block'``: DataDome / CAPTCHA interstitial
    - ``'chrome_neterror'``: Chromium network-error page (e.g. ``ERR_NETWORK_CHANGED``)
    - ``'truncated_payload'``: ``window.classified = {`` present but JSON decode failed
    - ``'empty_or_short'``: empty or < 2 KB response with no payload
    - ``'spa_shell_unhydrated'``: Immoweb shell without hydrated ``window.classified``
    """
    if not html_content or not isinstance(html_content, str):
        return 'empty_or_short', 'empty'

    if 'captcha-delivery' in html_content or 'geo.captcha-delivery.com' in html_content:
        return 'captcha_block', 'captcha-delivery'

    decoder = json.JSONDecoder()
    saw_assignment = False
    last_decode_error = None
    search_from = 0
    while True:
        idx = html_content.find('window.classified', search_from)
        if idx == -1:
            break
        eq = html_content.find('=', idx)
        if eq != -1 and eq - idx < 40:
            brace = html_content.find('{', eq)
            if brace != -1 and brace - eq < 40:
                saw_assignment = True
                try:
                    obj, _ = decoder.raw_decode(html_content, brace)
                    if isinstance(obj, dict):
                        return 'ok', None
                except json.JSONDecodeError as exc:
                    last_decode_error = f'{exc.msg} (pos {exc.pos})'
        search_from = idx + len('window.classified')

    if saw_assignment:
        return 'truncated_payload', last_decode_error or 'JSONDecodeError'

    err_match = _NETERROR_CODE_RE.search(html_content)
    if (
        'class="neterror"' in html_content
        or "class='neterror'" in html_content
        or 'chrome-error://' in html_content
        or ('error-code' in html_content and err_match is not None)
    ):
        return 'chrome_neterror', err_match.group(1) if err_match else 'neterror'

    if len(html_content) < 2000:
        return 'empty_or_short', f'len={len(html_content)}'

    return 'spa_shell_unhydrated', 'no_window_classified'


def validate_saved_page(html_content):
    """Return ``(is_valid, status, detail)`` for a scraped property page."""
    status, detail = classify_scraped_page(html_content)
    return (status == 'ok'), status, detail


def save_house_data(driver, house_url, max_attempts=2, data_dir=DATA_DIR):
    """Fetches, validates, and saves the HTML for a single property page.

    Pre-save validation rejects CAPTCHA pages, Chromium network-error pages,
    unhydrated SPA shells, and truncated ``window.classified`` payloads so
    broken HTML is never written to ``data/`` or counted as a saved listing.
    Transient failures (neterror / unhydrated SPA / truncated payload) are
    retried once after a brief backoff (with driver connectivity re-check on
    network errors).
    """
    today = datetime.today().strftime('%d%m%Y')
    property_id = extract_property_id_from_url(house_url)
    # house_url comes from scraped page markup, so treat the id as untrusted:
    # a value containing a path separator would otherwise let a scrape write
    # outside data/.
    if not property_id:
        print(f"  -> WARNING: unexpected property id from {house_url!r}, skipping.")
        return False

    attempts = max(int(max_attempts), 1)
    html_content = None
    last_status = 'unknown'
    last_detail = None

    for attempt in range(1, attempts + 1):
        try:
            if attempt == 1:
                print(f"  -> Navigating to property: {house_url}")
            else:
                print(f"  -> Retrying property ({attempt}/{attempts}): {house_url}")
            driver.get(house_url)
            # Polite wait for dynamic content to load
            time.sleep(random.uniform(4, 7))

            candidate = driver.page_source or ''
            is_valid, status, detail = validate_saved_page(candidate)
            if is_valid:
                html_content = candidate
                break

            last_status, last_detail = status, detail
            print(
                f"  -> WARNING: Invalid page for {property_id} "
                f"(attempt {attempt}/{attempts}: {status}"
                f"{f' [{detail}]' if detail else ''})"
            )

            # Never hammer DataDome on an explicit CAPTCHA block.
            if status == 'captcha_block':
                return False

            if attempt < attempts:
                if status == 'chrome_neterror':
                    try:
                        _verify_driver(driver, timeout=30)
                    except Exception as verify_err:
                        print(f"  -> WARNING: driver connectivity check failed: {verify_err}")
                time.sleep(random.uniform(4, 8))
        except Exception as e:
            last_status, last_detail = 'exception', str(e)
            print(f"  -> Error fetching {house_url} (attempt {attempt}/{attempts}): {e}")
            if attempt < attempts:
                time.sleep(random.uniform(3, 6))

    if html_content is None:
        print(
            f"  -> Skipping {property_id} without saving "
            f"(last failure: {last_status}{f' [{last_detail}]' if last_detail else ''})."
        )
        return False

    try:
        directory = os.path.join(data_dir, property_id)
        os.makedirs(directory, exist_ok=True)

        file_path = os.path.join(directory, f"full_source_{today}.html")
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(html_content)

        try:
            store = _SNAPSHOT_STORE if data_dir == DATA_DIR else SnapshotStore(data_dir)
            status = store.save(property_id, today, html_content)
            if status == 'no_payload':
                print(f"  -> WARNING: no window.classified payload for {property_id}")
        except Exception as store_error:
            # Storage of the compressed copy must never lose the scrape itself.
            print(f"  -> WARNING: snapshot store failed for {property_id}: {store_error}")

        print(f"  -> Saved source for property {property_id}")
        return True

    except Exception as e:
        print(f"  -> Error saving {house_url}: {e}")
        return False


def scrape_houses(
    num_pages,
    start_page=1,
    order_by=None,
    skip_recent_days=0,
    stop_after_skipped_pages=0,
    transaction="for-sale",
    data_dir=None,
):
    """
    Main scraping function with polite delays to avoid triggering bot detection.
    Uses undetected-chromedriver / Selenium in non-headless mode to bypass DataDome.

    Parameters
    ----------
    num_pages : int
        Last search results page to visit.
    start_page : int
        First search results page to visit (default 1).
    order_by : str | None
        Optional Immoweb sort parameter (e.g. ``'newest'`` -> ``&orderBy=newest``)
        to avoid Immoweb's default relevance/promoted ordering.
    skip_recent_days : int
        When > 0, skip opening individual property pages already scraped within
        the last ``skip_recent_days`` days (avoids re-ingesting the same listing
        day after day and focuses budget on brand-new listings).
    stop_after_skipped_pages : int
        When > 0 (useful with ``order_by='newest'``), stop paging early after this
        many consecutive search pages contain zero fresh listings to download.
    """
    is_rent = str(transaction).strip().lower() in ("for-rent", "rent", "for_rent")
    target_data_dir = data_dir or (DATA_RENT_DIR if is_rent else DATA_DIR)
    os.makedirs(target_data_dir, exist_ok=True)
    driver = setup_driver()
    total_saved = 0
    total_skipped_recent = 0
    consecutive_failures = 0
    consecutive_all_skipped_pages = 0

    try:
        page = start_page
        while page <= num_pages:
            url = build_search_url(page, order_by=order_by, transaction=transaction)
            sort_tag = f" [orderBy={order_by}]" if order_by else ""
            print(f"\n--- Scraping {transaction} search results page {page}/{num_pages}{sort_tag} ---")

            try:
                driver.get(url)
                # Polite wait for search results to load
                time.sleep(random.uniform(8, 12))

                html_content = driver.page_source

                # Check if blocked by CAPTCHA
                if 'captcha-delivery' in html_content or len(html_content) < 2000:
                    print(f"BLOCKED by DataDome CAPTCHA on page {page}.")
                    with open(os.path.join(BASE_DIR, "debug_blocked_page.html"), "w", encoding="utf-8") as f:
                        f.write(html_content)
                    consecutive_failures += 1
                    if consecutive_failures >= 3:
                        print("3 consecutive blocks. Stopping to avoid IP ban.")
                        break
                    # Back off and retry
                    print(f"  Backing off for 60-90 seconds before retry...")
                    time.sleep(random.uniform(60, 90))
                    continue

                house_urls = parse_page(html_content)
                if not house_urls:
                    print("No property links found on this page. Ending scrape.")
                    with open(os.path.join(BASE_DIR, "debug_no_links_found.html"), "w", encoding="utf-8") as f:
                        f.write(html_content)
                    break

                consecutive_failures = 0
                to_fetch = []
                skipped_on_page = 0
                for house_url in house_urls:
                    pid = extract_property_id_from_url(house_url)
                    if pid and skip_recent_days > 0:
                        skip, age_days = should_skip_recent(
                            pid, skip_recent_days=skip_recent_days, data_dir=target_data_dir
                        )
                        if skip:
                            skipped_on_page += 1
                            total_skipped_recent += 1
                            continue
                    to_fetch.append(house_url)

                print(
                    f"Found {len(house_urls)} properties "
                    f"({len(to_fetch)} to fetch, {skipped_on_page} skipped scraped <={skip_recent_days}d ago)."
                )

                if not to_fetch:
                    consecutive_all_skipped_pages += 1
                    if stop_after_skipped_pages > 0 and consecutive_all_skipped_pages >= stop_after_skipped_pages:
                        print(
                            f"  {consecutive_all_skipped_pages} consecutive pages had only recently-scraped "
                            f"listings — stopping early."
                        )
                        break
                else:
                    consecutive_all_skipped_pages = 0

                for i, house_url in enumerate(to_fetch):
                    success = save_house_data(driver, house_url, data_dir=target_data_dir)
                    if success:
                        total_saved += 1

                    # Polite delay between property pages (5-10 seconds)
                    delay = random.uniform(5, 10)
                    if (i + 1) % 10 == 0:
                        # Extra pause every 10 properties
                        delay = random.uniform(15, 25)
                        print(f"  -- Polite pause after {i+1} properties --")
                    time.sleep(delay)

                # Polite delay between search pages (10-20 seconds)
                between_pages_delay = random.uniform(10, 20)
                print(f"  Waiting {between_pages_delay:.0f}s before next page...")
                time.sleep(between_pages_delay)

                page += 1

            except Exception as e:
                print(f"Error on search page {page}: {e}")
                try:
                    driver.save_screenshot(os.path.join(BASE_DIR, 'debug_error_screenshot.png'))
                except Exception:
                    pass
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    print("3 consecutive errors. Stopping.")
                    break
                time.sleep(random.uniform(30, 60))

    finally:
        print(
            f"\nScraping complete. Total properties saved: {total_saved} "
            f"(skipped recent: {total_skipped_recent})"
        )
        print("Closing browser.")
        driver.quit()


def run_market_census(
    max_pages=25,
    order_by="newest",
    fetch_changed=True,
    max_fetches=60,
    refresh_stale_days=0,
    census_path=None,
    transaction="for-sale",
    data_dir=None,
):
    """Walk all Ghent search-result pages to capture full market lifecycle in ~4 min,
    then optionally open ONLY new / price-changed / status-changed property pages.

    Supports ``transaction="for-sale"`` (default, ``outputs/market_census.jsonl.gz`` + ``data/``)
    and ``transaction="for-rent"`` (``outputs/rent_census.jsonl.gz`` + ``data_rent/``).
    """
    is_rent = str(transaction).strip().lower() in ("for-rent", "rent", "for_rent")
    target_census_path = census_path or (DEFAULT_RENT_CENSUS_PATH if is_rent else DEFAULT_CENSUS_PATH)
    target_data_dir = data_dir or (DATA_RENT_DIR if is_rent else DATA_DIR)
    os.makedirs(target_data_dir, exist_ok=True)
    min_card_price = 250 if is_rent else 10_000
    max_card_price = 15_000 if is_rent else 50_000_000

    prev_history = load_census_history(target_census_path)
    driver = setup_driver()
    all_cards = []
    seen_pids = set()
    detected_max_page = None
    consecutive_failures = 0
    total_saved = 0

    try:
        page = 1
        target_pages = max_pages
        while page <= target_pages:
            url = build_search_url(page, order_by=order_by, transaction=transaction)
            print(f"\n[Census:{transaction}] Search page {page}/{target_pages} ({url})", flush=True)
            try:
                driver.get(url)
                time.sleep(random.uniform(7, 11))
                html_content = driver.page_source

                if "captcha-delivery" in html_content or len(html_content) < 2000:
                    print(f"[Census:{transaction}] BLOCKED by DataDome CAPTCHA on page {page}.", flush=True)
                    consecutive_failures += 1
                    if consecutive_failures >= 3:
                        print("[Census] 3 consecutive blocks — stopping census.", flush=True)
                        break
                    time.sleep(random.uniform(60, 90))
                    continue

                cards, page_max = parse_search_cards(
                    html_content, min_price=min_card_price, max_price=max_card_price
                )
                if not cards:
                    print(f"[Census:{transaction}] No cards on page {page} — reached end of Ghent results.", flush=True)
                    break

                consecutive_failures = 0
                if page_max and detected_max_page is None:
                    detected_max_page = page_max
                    target_pages = min(max_pages, detected_max_page)
                    print(
                        f"[Census:{transaction}] Detected {detected_max_page} total Ghent pages "
                        f"(scanning up to {target_pages}).",
                        flush=True,
                    )

                added = 0
                for c in cards:
                    pid = c["property_id"]
                    if pid not in seen_pids:
                        seen_pids.add(pid)
                        all_cards.append(c)
                        added += 1

                n_opt = sum(1 for c in cards if c["is_under_option"])
                n_np = sum(1 for c in cards if c["is_new_price"])
                print(
                    f"  Parsed {len(cards)} cards (+{added} unique, total={len(all_cards)} | "
                    f"under_option={n_opt}, new_price={n_np})",
                    flush=True,
                )

                page += 1
                if page <= target_pages:
                    delay = random.uniform(8, 14)
                    print(f"  Waiting {delay:.0f}s before next census page...", flush=True)
                    time.sleep(delay)

            except Exception as e:
                print(f"[Census:{transaction}] Error on page {page}: {e}", flush=True)
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    print("[Census] 3 consecutive errors — stopping.", flush=True)
                    break
                time.sleep(random.uniform(25, 45))

        if all_cards:
            written = append_census_snapshot(all_cards, census_path=target_census_path)
            print(f"\n[Census:{transaction}] Recorded {written} active Ghent listings to {target_census_path}", flush=True)
        else:
            print(f"\n[Census:{transaction}] No cards captured; skipping write.", flush=True)
            return {"cards": 0, "saved": 0, "diff": {}}

        diff = diff_cards_against_history(
            all_cards,
            prev_history,
            last_scraped_fn=lambda pid: get_last_scraped_date(pid, data_dir=target_data_dir),
            refresh_stale_days=refresh_stale_days,
        )
        print(
            f"[Census:{transaction}] Diff summary: "
            f"new={len(diff['new'])}, "
            f"price_changed={len(diff['price_changed'])}, "
            f"status_changed={len(diff['status_changed'])}, "
            f"stale={len(diff['stale'])}, "
            f"unchanged={len(diff['unchanged'])}",
            flush=True,
        )

        # Prioritise brand-new listings and price cuts first!
        fetch_queue = diff["new"] + diff["price_changed"] + diff["status_changed"] + diff["stale"]
        if fetch_changed and fetch_queue:
            if max_fetches and len(fetch_queue) > max_fetches:
                print(
                    f"[Census:{transaction}] Capping full-page downloads at "
                    f"{max_fetches}/{len(fetch_queue)} for politeness.",
                    flush=True,
                )
                fetch_queue = fetch_queue[:max_fetches]
            print(f"[Census:{transaction}] Downloading full HTML for {len(fetch_queue)} new/changed listings...", flush=True)
            for i, card in enumerate(fetch_queue):
                hurl = card.get("url")
                if not hurl:
                    continue
                if save_house_data(driver, hurl, data_dir=target_data_dir):
                    total_saved += 1
                delay = random.uniform(4, 7)
                if (i + 1) % 15 == 0:
                    delay = random.uniform(12, 20)
                    print(f"  -- Polite pause after {i+1}/{len(fetch_queue)} properties (saved={total_saved}) --", flush=True)
                time.sleep(delay)

        return {
            "cards": len(all_cards),
            "saved": total_saved,
            "diff": {k: len(v) for k, v in diff.items()},
        }
    finally:
        print(f"\n[Census:{transaction}] Complete. Active listings seen: {len(all_cards)}, full HTML saved: {total_saved}", flush=True)
        _safe_quit(driver)
