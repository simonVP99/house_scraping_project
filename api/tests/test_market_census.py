"""Unit tests for lightweight Ghent market census & lifecycle tracking."""
from __future__ import annotations

import sys
from datetime import date

sys.path.insert(0, "src")
from market_census import (
    append_census_snapshot,
    diff_cards_against_history,
    load_census_history,
    summarize_census_lifecycle,
)


def test_census_lifecycle_tracks_price_cuts_under_option_and_gone(tmp_path):
    census_path = str(tmp_path / "market_census.jsonl.gz")

    # Day 1 (Nov 20): 3 listings active
    append_census_snapshot(
        [
            {"property_id": "1001", "price": 420_000, "is_under_option": False, "is_new_price": False, "is_new": True},
            {"property_id": "1002", "price": 300_000, "is_under_option": False, "is_new_price": False, "is_new": False},
            {"property_id": "1003", "price": 250_000, "is_under_option": False, "is_new_price": False, "is_new": False},
        ],
        census_date="2026-11-20",
        census_path=census_path,
    )

    # Day 2 (Nov 27): 1001 cuts price by 25k, 1002 goes Under Option, 1003 disappears
    append_census_snapshot(
        [
            {"property_id": "1001", "price": 395_000, "is_under_option": False, "is_new_price": True, "is_new": False},
            {"property_id": "1002", "price": 300_000, "is_under_option": True, "is_new_price": False, "is_new": False},
        ],
        census_date="2026-11-27",
        census_path=census_path,
    )

    summary, latest_iso = summarize_census_lifecycle(census_path)
    assert latest_iso == "2026-11-27"

    # 1001: active, 7 days on market, exact 25k price cut
    s1 = summary["1001"]
    assert s1["listing_duration_days"] == 7
    assert s1["had_price_cut"] is True
    assert s1["price_cut_eur"] == 25_000
    assert s1["price_cut_pct"] == 5.95
    assert s1["availability_status"] == "active_recent"

    # 1002: flipped to under_option
    s2 = summary["1002"]
    assert s2["is_under_option"] is True
    assert s2["availability_status"] == "under_option"

    # 1003: vanished for 7 days -> seen_recently (and >14d would be likely_gone)
    s3 = summary["1003"]
    assert s3["days_since_last_seen"] == 7
    assert s3["availability_status"] == "seen_recently"


def test_census_diff_only_queues_new_price_changed_or_status_changed(tmp_path):
    census_path = str(tmp_path / "market_census.jsonl.gz")
    append_census_snapshot(
        [
            {"property_id": "1001", "price": 400_000, "is_under_option": False, "is_new_price": False, "is_new": False},
            {"property_id": "1002", "price": 300_000, "is_under_option": False, "is_new_price": False, "is_new": False},
            {"property_id": "1003", "price": 250_000, "is_under_option": False, "is_new_price": False, "is_new": False},
        ],
        census_date="2026-11-25",
        census_path=census_path,
    )
    history = load_census_history(census_path)

    scraped_dates = {
        "1001": date(2026, 11, 20),
        "1002": date(2026, 11, 20),
        "1003": date(2026, 11, 20),
    }

    today_cards = [
        {"property_id": "1001", "price": 400_000, "is_under_option": False, "is_new_price": False, "url": "u1"},  # unchanged
        {"property_id": "1002", "price": 285_000, "is_under_option": False, "is_new_price": True, "url": "u2"},   # price cut
        {"property_id": "1003", "price": 250_000, "is_under_option": True, "is_new_price": False, "url": "u3"},   # under option
        {"property_id": "9999", "price": 350_000, "is_under_option": False, "is_new_price": False, "url": "u4"},  # brand new
    ]

    diff = diff_cards_against_history(
        today_cards,
        history,
        last_scraped_fn=lambda pid: scraped_dates.get(pid),
        today=date(2026, 11, 27),
    )

    assert [c["property_id"] for c in diff["new"]] == ["9999"]
    assert [c["property_id"] for c in diff["price_changed"]] == ["1002"]
    assert [c["property_id"] for c in diff["status_changed"]] == ["1003"]
    assert [c["property_id"] for c in diff["unchanged"]] == ["1001"]
