"""Regression tests for Issue #34: Immoweb HTML parse/scrape guards.

Covers:
1. ``parser.diagnose_payload`` labels Chromium neterror pages, unhydrated SPA
   shells, truncated ``window.classified`` payloads, CAPTCHA pages, and valid
   pages accurately.
2. ``scraper.validate_saved_page`` rejects all malformed page classes and
   ``scraper.save_house_data`` never writes broken HTML to disk, while retrying
   transient failures (and invoking ``_verify_driver`` on network errors).
3. ``parser.extract_info`` still returns a row for valid pages (contract intact).
4. ``parser._merge_failures_csv`` merges rather than truncating prior failures
   and removes entries that later succeed.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import polars as pl
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import parser as immo_parser  # noqa: E402
import scraper as immo_scraper  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic HTML fixtures (tiny, deterministic — no 185 KB blobs)
# ---------------------------------------------------------------------------

def _pad(body: str, min_len: int = 2500) -> str:
    if len(body) >= min_len:
        return body
    filler = "<!-- " + ("x" * (min_len - len(body) + 32)) + " -->"
    return body + filler


NETERROR_HTML = _pad(
    """<!DOCTYPE html>
<html>
<head><title>www.immoweb.be</title></head>
<body class="neterror" style="font-family: system-ui, sans-serif;">
  <div id="main-frame-error">
    <div class="error-code">ERR_NETWORK_CHANGED</div>
  </div>
</body>
</html>"""
)

SPA_SHELL_HTML = _pad(
    """<!DOCTYPE html>
<html>
<head>
  <title>Immoweb: Belgium's leading property website</title>
  <meta property="og:url" content="https://www.immoweb.be/en/classified/house/for-sale/gent/9000/21545079"/>
</head>
<body><div id="app"></div></body>
</html>"""
)

TRUNCATED_PAYLOAD_HTML = _pad(
    """<!DOCTYPE html>
<html>
<head><title>Villa for sale in OOSTAKKER - €475,000 - Immoweb</title></head>
<body>
<script>
window.classified = {"id":21267227,"property":{"type":"HOUSE","netHabitableSurface":118,"description":"Nice house in Gent
</script>
</body></html>"""
)

CAPTCHA_HTML = _pad(
    """<!DOCTYPE html>
<html><head><title>immoweb.be</title></head>
<body><script src="https://geo.captcha-delivery.com/c.js"></script></body></html>"""
)

VALID_CLASSIFIED_OBJ = {
    "id": 99999999,
    "property": {
        "type": "HOUSE",
        "subtype": "HOUSE",
        "title": "Test house in Gent",
        "description": "Spacious renovated family house near Sint-Pieters station in Gent with garden.",
        "netHabitableSurface": 145,
        "bedroomCount": 3,
        "location": {
            "postalCode": "9000",
            "locality": "Gent",
            "street": "Kortrijksesteenweg",
            "number": "12",
            "latitude": 51.038,
            "longitude": 3.715,
        },
        "building": {"condition": "GOOD", "constructionYear": 1954},
    },
    "price": {"mainValue": 395000, "type": "residential_sale"},
    "transaction": {
        "type": "FOR_SALE",
        "certificates": {"epcScore": "B", "primaryEnergyConsumptionPerSqm": 165},
    },
    "customers": [{"id": 1, "type": "AGENCY", "name": "Test Immo"}],
    "flags": {"isUnderOption": False, "isPublicSale": False},
}

VALID_HTML = _pad(
    f"""<!DOCTYPE html>
<html>
<head><title>House for sale in Gent - €395,000 - Immoweb</title></head>
<body>
<script>
window.classified = {json.dumps(VALID_CLASSIFIED_OBJ)};
</script>
</body></html>"""
)


# ---------------------------------------------------------------------------
# 1. Payload diagnostics (parser + scraper parity)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "html,expected_status,detail_substr",
    [
        (NETERROR_HTML, "chrome_neterror", "ERR_NETWORK_CHANGED"),
        (SPA_SHELL_HTML, "spa_shell_unhydrated", "Immoweb"),
        (TRUNCATED_PAYLOAD_HTML, "truncated_payload", None),
        (CAPTCHA_HTML, "captcha_block", "captcha-delivery"),
        ("<html></html>", "empty_or_short", "len="),
        (VALID_HTML, "ok", None),
    ],
)
def test_diagnose_payload_classifies_all_defect_classes(html, expected_status, detail_substr):
    status, detail = immo_parser.diagnose_payload(html)
    assert status == expected_status
    if detail_substr is not None:
        assert detail is not None and detail_substr in detail


@pytest.mark.parametrize(
    "html,expected_valid,expected_status",
    [
        (NETERROR_HTML, False, "chrome_neterror"),
        (SPA_SHELL_HTML, False, "spa_shell_unhydrated"),
        (TRUNCATED_PAYLOAD_HTML, False, "truncated_payload"),
        (CAPTCHA_HTML, False, "captcha_block"),
        ("<html></html>", False, "empty_or_short"),
        (VALID_HTML, True, "ok"),
    ],
)
def test_validate_saved_page_gates_broken_html(html, expected_valid, expected_status):
    is_valid, status, _ = immo_scraper.validate_saved_page(html)
    assert is_valid is expected_valid
    assert status == expected_status


def test_extract_info_still_parses_valid_page(tmp_path):
    prop_dir = tmp_path / "99999999"
    prop_dir.mkdir()
    html_file = prop_dir / "full_source_29112026.html"
    html_file.write_text(VALID_HTML, encoding="utf-8")

    row = immo_parser.extract_info(str(html_file))
    assert row is not None
    assert row["property_id"] == "99999999"
    assert row["price"] == 395000
    assert row["livable_area"] == 145
    assert row["postal_code"] == "9000"


# ---------------------------------------------------------------------------
# 2. Pre-save validation & retry in scraper.save_house_data
# ---------------------------------------------------------------------------

class _FakeDriver:
    def __init__(self, pages):
        self._pages = list(pages)
        self.visited = []
        self.page_source = ""

    def get(self, url):
        self.visited.append(url)
        if self._pages:
            self.page_source = self._pages.pop(0)


def test_save_house_data_rejects_broken_pages_without_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(immo_scraper.time, "sleep", lambda _s: None)
    verify_calls = []
    monkeypatch.setattr(
        immo_scraper, "_verify_driver", lambda drv, timeout=30: verify_calls.append(timeout) or True
    )

    driver = _FakeDriver([NETERROR_HTML, SPA_SHELL_HTML])
    url = "https://www.immoweb.be/en/classified/house/for-sale/gent/9000/21545079"
    ok = immo_scraper.save_house_data(driver, url, max_attempts=2, data_dir=str(tmp_path))

    assert ok is False
    assert len(driver.visited) == 2
    assert len(verify_calls) == 1  # triggered after chrome_neterror
    assert not (tmp_path / "21545079").exists()


def test_save_house_data_retries_once_and_saves_valid_page(tmp_path, monkeypatch):
    monkeypatch.setattr(immo_scraper.time, "sleep", lambda _s: None)
    monkeypatch.setattr(immo_scraper, "_verify_driver", lambda drv, timeout=30: True)

    driver = _FakeDriver([TRUNCATED_PAYLOAD_HTML, VALID_HTML])
    url = "https://www.immoweb.be/en/classified/house/for-sale/gent/9000/99999999"
    ok = immo_scraper.save_house_data(driver, url, max_attempts=2, data_dir=str(tmp_path))

    assert ok is True
    assert len(driver.visited) == 2
    saved_files = list((tmp_path / "99999999").glob("full_source_*.html"))
    assert len(saved_files) == 1
    assert immo_parser.extract_info(str(saved_files[0])) is not None


def test_save_house_data_does_not_retry_captcha_block(tmp_path, monkeypatch):
    monkeypatch.setattr(immo_scraper.time, "sleep", lambda _s: None)

    driver = _FakeDriver([CAPTCHA_HTML, VALID_HTML])
    url = "https://www.immoweb.be/en/classified/house/for-sale/gent/9000/21545079"
    ok = immo_scraper.save_house_data(driver, url, max_attempts=2, data_dir=str(tmp_path))

    assert ok is False
    assert len(driver.visited) == 1
    assert not (tmp_path / "21545079").exists()


# ---------------------------------------------------------------------------
# 3. Failure manifest merging (never silently truncates history)
# ---------------------------------------------------------------------------

def test_merge_failures_csv_preserves_prior_and_removes_recovered(tmp_path):
    csv_path = str(tmp_path / "parse_failures.csv")

    n1 = immo_parser._merge_failures_csv(
        csv_path,
        [
            {"file": "/data/1/a.html", "reason": "chrome_neterror:ERR_NETWORK_CHANGED"},
            {"file": "/data/2/b.html", "reason": "spa_shell_unhydrated:Immoweb"},
        ],
    )
    assert n1 == 2

    # Second run: /data/1/a.html succeeded, /data/3/c.html newly failed,
    # /data/2/b.html wasn't re-parsed this run and MUST still be kept.
    n2 = immo_parser._merge_failures_csv(
        csv_path,
        [{"file": "/data/3/c.html", "reason": "truncated_payload:Expecting ','"}],
        succeeded_files=["/data/1/a.html"],
    )
    assert n2 == 2

    df = pl.read_csv(csv_path)
    by_file = dict(zip(df["file"].to_list(), df["reason"].to_list()))
    assert "/data/1/a.html" not in by_file
    assert by_file["/data/2/b.html"] == "spa_shell_unhydrated:Immoweb"
    assert by_file["/data/3/c.html"] == "truncated_payload:Expecting ','"
