#!/usr/bin/env bash
# Idempotent daily Ghent Deal Hunter refresh pipeline (Mac -> learnharness VPS).
#
# Runs on your Mac (residential IP + real Chrome + Apple Silicon MPS):
#   1. Smart incremental Immoweb scrape:
#        - Uses --newest (orderBy=newest) to bypass Immoweb's relevance/promoted order
#        - Skips listings already scraped within the last N days (--skip-recent-days, default 5)
#        - Stops paging early once consecutive pages have only recently-scraped listings
#   2. Incremental HTML parse (.venv)
#   3. Leak-free Phase-7 batch scoring & cache refresh (.venv-api -> outputs/today_predictions.csv)
#        - Unseen listings scored live via Phase-7 bundle
#        - Listings already in training corpus routed to leak-free 5-fold OOF holdout valuations
#   4. Notify local running API (if listening) + optional sync to VPS (--sync-vps)
#
# Usage:
#   ./scripts/daily_refresh.sh                         # default: 8 pages, --newest, skip <=5d, sync VPS
#   ./scripts/daily_refresh.sh --pages 12 --skip-days 7
#   ./scripts/daily_refresh.sh --score-only            # skip Chrome scrape; rescore latest HTML
#   ./scripts/daily_refresh.sh --no-sync-vps           # don't push today_predictions.csv to VPS
#   ./scripts/daily_refresh.sh --force                 # ignore once-per-day guard

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

PAGES=25
MAX_FETCHES=50
ORDER_BY="newest"
CENSUS_ONLY=0
SCORE_ONLY=0
SYNC_VPS=1
FORCE=0
API_URL="${GHENT_API_URL:-http://127.0.0.1:5001}"
LOCK_DIR="/tmp/ghent-daily-refresh.lock"
STATE_STAMP="$PROJECT_DIR/logs/.last_daily_refresh_date"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pages)
      PAGES="$2"
      shift 2
      ;;
    --max-fetches)
      MAX_FETCHES="$2"
      shift 2
      ;;
    --order-by)
      ORDER_BY="$2"
      shift 2
      ;;
    --census-only)
      CENSUS_ONLY=1
      shift
      ;;
    --score-only)
      SCORE_ONLY=1
      shift
      ;;
    --sync-vps)
      SYNC_VPS=1
      shift
      ;;
    --no-sync-vps)
      SYNC_VPS=0
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    *)
      echo "Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p logs

# Prevent overlapping runs (e.g. Mac wake triggering launchd while a manual run is active)
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "Another daily_refresh.sh run is already active ($LOCK_DIR). Exiting."
  exit 0
fi
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT

TODAY="$(date +%Y-%m-%d)"
if [[ "$FORCE" -eq 0 && "$SCORE_ONLY" -eq 0 && -f "$STATE_STAMP" && "$(cat "$STATE_STAMP")" == "$TODAY" ]]; then
  echo "Daily refresh already completed for $TODAY (pass --force to re-run)."
  exit 0
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$PROJECT_DIR/logs/daily_refresh_${STAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== Ghent Daily Refresh started at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "Config: census=1 max_pages=$PAGES order_by=$ORDER_BY max_fetches=$MAX_FETCHES census_only=$CENSUS_ONLY score_only=$SCORE_ONLY sync_vps=$SYNC_VPS"

if [[ "$SCORE_ONLY" -eq 0 ]]; then
  # Pre-flight: skip cleanly if laptop just woke without internet yet
  if ! curl -sfI --max-time 8 https://www.immoweb.be >/dev/null 2>&1; then
    echo "Network/Immoweb unreachable right now; aborting cleanly so launchd/user can retry later."
    exit 0
  fi

  echo "[1/4] Full-Ghent census + diff-triggered scrape (max_pages=$PAGES, max_fetches=$MAX_FETCHES) via .venv..."
  SCRAPE_ARGS=("$PAGES" "--census" "--order-by" "$ORDER_BY" "--max-fetches" "$MAX_FETCHES" "--incremental")
  if [[ "$CENSUS_ONLY" -eq 1 ]]; then
    SCRAPE_ARGS+=("--census-only")
  fi
  SCRAPER_DRIVER="${SCRAPER_DRIVER:-auto}" "$PROJECT_DIR/.venv/bin/python" -u src/main.py "${SCRAPE_ARGS[@]}"
else
  echo "[1/4] --score-only set: skipping Immoweb browser scrape."
fi

echo "[2/4] Refreshing leak-free Phase-7 live-listings cache (outputs/today_predictions.csv)..."
PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/src" "$PROJECT_DIR/.venv-api/bin/python" -u -c "
from api.config import PRODUCTION_BUNDLE_DIR
from api.data_loader import DataLoader
from api.prediction import PredictionService
from api.live_listings import LiveListingsService
from production_pipeline import ProductionBundle

loader = DataLoader()
bundle = ProductionBundle.load(PRODUCTION_BUNDLE_DIR)
pred_svc = PredictionService(bundle=bundle, data_loader=loader)
live_svc = LiveListingsService(pred_svc, loader, auto_load=False)
res = live_svc.refresh()
print('Refreshed live listings cache:', res)
"

echo "[2b/4] Rebuilding cross-listing parcel relist timelines (outputs/dataset/parcel_timelines.parquet)..."
PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/src" "$PROJECT_DIR/.venv-api/bin/python" -u src/build_relist_timelines.py || echo "  WARNING: parcel timeline rebuild failed; keeping previous parquet."

echo "[2c/4] Evaluating saved-search deal alerts (config/saved_searches.json)..."
PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/src" "$PROJECT_DIR/.venv-api/bin/python" -u scripts/deal_alerts.py || echo "  WARNING: deal_alerts evaluation failed; continuing refresh."

echo "[2d/4] Checking Issue #5 tail specialists (rebuild only when OOF corpus changed)..."
TAIL_BUNDLE="$PROJECT_DIR/outputs/models/production/tail_experts.joblib"
TAIL_SRC="$PROJECT_DIR/outputs/models/production/oof_analytics.parquet"
if [[ ! -f "$TAIL_BUNDLE" ]] || [[ "$TAIL_SRC" -nt "$TAIL_BUNDLE" ]]; then
  PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/src" "$PROJECT_DIR/.venv-api/bin/python" -u src/build_tail_experts.py \
    || echo "  WARNING: tail expert rebuild failed; keeping previous bundle."
else
  echo "  tail_experts.joblib is current (OOF corpus unchanged)."
fi

# Rebuild the rental AVM when the for-rent corpus has grown. It is a small artifact
# (~200 KB) and is skipped entirely until a rental scrape exists.
RENT_BUNDLE="$PROJECT_DIR/outputs/models/production/rent_bundle.joblib"
RENT_SRC="$PROJECT_DIR/outputs/rent_data_full.parquet"
if [[ -f "$RENT_SRC" ]]; then
  if [[ ! -f "$RENT_BUNDLE" ]] || [[ "$RENT_SRC" -nt "$RENT_BUNDLE" ]]; then
    PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/src" "$PROJECT_DIR/.venv-api/bin/python" -u src/build_rent_model.py \
      || echo "  WARNING: rental AVM rebuild failed; keeping previous bundle."
  else
    echo "  rent_bundle.joblib is current (rental corpus unchanged)."
  fi
fi

echo "[3/4] Notifying local API (if up at $API_URL)..."
if curl -sf "${API_URL}/api/health" >/dev/null 2>&1; then
  curl -sf -X POST "${API_URL}/api/listings/refresh" && echo ""
else
  echo "  Local API not listening at $API_URL (cache on disk is ready)."
fi

if [[ "$SYNC_VPS" -eq 1 ]]; then
  echo "[4/4] Syncing fresh predictions CSV to learnharness VPS..."
  if "$PROJECT_DIR/scripts/deploy_vps.sh" --deals; then
    echo "  VPS sync complete."
  else
    echo "  WARNING: VPS sync failed (offline or SSH unreachable); local cache is still updated."
  fi
else
  echo "[4/4] --no-sync-vps set: skipping VPS sync."
fi

if [[ "$SCORE_ONLY" -eq 0 ]]; then
  echo "$TODAY" > "$STATE_STAMP"
fi

# Best-effort macOS desktop notification
if command -v osascript >/dev/null 2>&1; then
  osascript -e 'display notification "Fresh Ghent listings scored & synced to VPS." with title "Ghent Deal Hunter"' 2>/dev/null || true
fi

echo "=== Ghent Daily Refresh finished at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
