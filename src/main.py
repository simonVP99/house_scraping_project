import argparse
import time
import os
import polars as pl
from parser import parse_data_folder_parallel, parse_snapshot_store

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FOLDER = os.path.join(BASE_DIR, 'data')
DATA_RENT_FOLDER = os.path.join(BASE_DIR, 'data_rent')
OUTPUT_FILE = os.path.join(BASE_DIR, 'outputs/property_data_raw.csv')
RENT_PARQUET_FILE = os.path.join(BASE_DIR, 'outputs/rent_data_full.parquet')
RENT_CSV_FILE = os.path.join(BASE_DIR, 'outputs/rent_data_raw.csv')
RENT_FAILURES_FILE = os.path.join(BASE_DIR, 'outputs/rent_parse_failures.csv')
RENT_MANIFEST_FILE = os.path.join(BASE_DIR, 'outputs/rent_parse_manifest.json')
FULL_PARQUET_FILE = os.path.join(BASE_DIR, 'outputs/property_data_full.parquet')
FULL_CSV_FILE = os.path.join(BASE_DIR, 'outputs/property_data_full.csv')
FAILURES_FILE = os.path.join(BASE_DIR, 'outputs/parse_failures.csv')
MANIFEST_FILE = os.path.join(BASE_DIR, 'outputs/parse_manifest.json')


def merge_with_previous(new_df, output_file):
    """Union freshly parsed rows onto the existing raw CSV.

    Parsing incrementally only yields the *new* files, so the previously parsed
    rows have to be carried forward.  Keyed on (property_id, date_obtained) so
    re-parsing an already-known file replaces rather than duplicates it.
    """
    if new_df is None or new_df.height == 0:
        print("No new rows parsed; existing dataset left unchanged.")
        return None
    if not os.path.exists(output_file):
        return new_df

    # Read everything as String: this CSV mixes types across parse generations
    # (an int-like postal code in one run, a string in another), and Polars is
    # strict about that where pandas silently coerced.
    previous = pl.read_csv(output_file, infer_schema_length=0)
    if 'property_id' not in previous.columns or 'date_obtained' not in previous.columns:
        print("Existing output lacks identity columns; writing new rows only.")
        return new_df

    new = new_df.with_columns(
        pl.col('property_id').cast(pl.Utf8),
        pl.col('date_obtained').cast(pl.Utf8),
    )
    # UNION of the two column sets, not the intersection: the old CSV predates
    # newly extracted fields, and aligning to it would silently discard them on
    # every incremental run.
    all_columns = list(previous.columns) + [c for c in new.columns
                                            if c not in previous.columns]
    missing_in_new = [c for c in previous.columns if c not in new.columns]
    if missing_in_new:
        new = new.with_columns(
            [pl.lit(None, dtype=pl.Utf8).alias(c) for c in missing_in_new])
    missing_in_old = [c for c in new.columns if c not in previous.columns]
    if missing_in_old:
        previous = previous.with_columns(
            [pl.lit(None, dtype=pl.Utf8).alias(c) for c in missing_in_old])
    previous = previous.select(all_columns)
    new = new.select(all_columns)

    combined = pl.concat([previous, new], how='vertical_relaxed')
    before = combined.height
    combined = (combined
                .unique(subset=['property_id', 'date_obtained'], keep='last')
                .sort(['date_obtained', 'property_id']))
    print(f"Merged: {previous.height} previous + {new.height} new "
          f"-> {combined.height} rows ({before - combined.height} duplicates replaced)")
    return combined


def main():
    parser = argparse.ArgumentParser(description='Scrape houses and extract data.')
    parser.add_argument('num_pages', type=int, help='Number of pages to scrape')
    parser.add_argument('--incremental', action='store_true',
                        help='Only parse HTML files not already in the manifest '
                             '(much faster; reuses the existing raw CSV).')
    parser.add_argument('--skip-scrape', action='store_true',
                        help='Skip scraping and only run the parse stage.')
    parser.add_argument('--full-reparse', action='store_true',
                        help='Ignore the manifest and re-parse every HTML file.')
    parser.add_argument('--from-snapshots', action='store_true',
                        help='Parse the full corpus from data/.snapshots instead '
                             'of HTML files and write property_data_full.{parquet,csv}.')
    parser.add_argument('--order-by', default=None,
                        help='Optional Immoweb sort parameter (e.g. newest, cheapest, most_expensive). '
                             'Default uses Immoweb default ordering.')
    parser.add_argument('--newest', action='store_true',
                        help='Shorthand for --order-by newest (bypasses promoted/relevance ranking).')
    parser.add_argument('--skip-recent-days', type=int, default=0,
                        help='Skip re-scraping listings already scraped within N days '
                             '(0 disables skipping).')
    parser.add_argument('--stop-after-skipped-pages', type=int, default=0,
                        help='Stop paging early after K consecutive pages contain zero '
                             'listings to download (useful with --newest).')
    parser.add_argument('--census', action='store_true',
                        help='Run fast full-Ghent search-card census (~18 pages, ~4 min) to track '
                             'days-on-market, price cuts, under-option & disappearances, then open '
                             'ONLY brand-new / price-changed / status-changed listings.')
    parser.add_argument('--census-only', action='store_true',
                        help='With --census, record search cards only without opening any listing pages.')
    parser.add_argument('--max-fetches', type=int, default=60,
                        help='With --census, cap individual listing page downloads per run (default 60).')
    parser.add_argument('--transaction', choices=['for-sale', 'for-rent'], default='for-sale',
                        help='Immoweb transaction type (default: for-sale; for-rent writes to data_rent/ & outputs/rent_census.jsonl.gz).')
    args = parser.parse_args()

    order_by = 'newest' if args.newest else args.order_by
    is_rent = args.transaction == 'for-rent'
    target_data_dir = DATA_RENT_FOLDER if is_rent else DATA_FOLDER
    target_output = RENT_CSV_FILE if is_rent else OUTPUT_FILE
    target_failures = RENT_FAILURES_FILE if is_rent else FAILURES_FILE
    target_manifest = RENT_MANIFEST_FILE if is_rent else MANIFEST_FILE

    if not args.skip_scrape:
        if args.census:
            from scraper import run_market_census
            run_market_census(
                max_pages=max(args.num_pages, 25) if args.num_pages == 10 else args.num_pages,
                order_by=order_by or 'newest',
                fetch_changed=not args.census_only,
                max_fetches=args.max_fetches,
                transaction=args.transaction,
                data_dir=target_data_dir,
            )
        else:
            from scraper import scrape_houses
            scrape_houses(
                args.num_pages,
                order_by=order_by,
                skip_recent_days=args.skip_recent_days,
                stop_after_skipped_pages=args.stop_after_skipped_pages,
                transaction=args.transaction,
                data_dir=target_data_dir,
            )
    else:
        print('Skipping scrape stage.')

    print(f'Start Parsing {args.transaction} Data')
    start_time = time.time()

    if args.from_snapshots:
        df, errors = parse_snapshot_store(target_data_dir)
        duration = time.time() - start_time
        print(f"Time taken to parse snapshot store: {duration:.2f} seconds")
        out_pq = RENT_PARQUET_FILE if is_rent else FULL_PARQUET_FILE
        out_csv = RENT_CSV_FILE if is_rent else FULL_CSV_FILE
        os.makedirs(os.path.dirname(out_pq), exist_ok=True)
        df.write_parquet(out_pq)
        df.write_csv(out_csv)
        print(f"Snapshot extraction completed: {df.height} rows x {df.width} cols -> {out_pq}")
        return

    # Default to incremental when a manifest already exists: re-reading 50GB of
    # HTML to pick up a few hundred new files is the single largest avoidable
    # cost in this pipeline.
    incremental = args.incremental or (
        os.path.exists(target_manifest) and not args.full_reparse)

    df = parse_data_folder_parallel(
        target_data_dir,
        target_output,
        failures_file=target_failures,
        manifest_file=target_manifest,
        incremental=incremental,
    )
    duration = time.time() - start_time
    print(f"Time taken to parse data folder: {duration:.2f} seconds")

    if incremental:
        merged = merge_with_previous(df, target_output)
        if merged is None:
            return
        df = merged

    os.makedirs(os.path.dirname(target_output), exist_ok=True)
    df.write_csv(target_output)
    if is_rent:
        df.write_parquet(RENT_PARQUET_FILE)
    print(f"Data extraction and saving completed: {df.height} rows -> {target_output}")


if __name__ == "__main__":
    main()
