#!/usr/bin/env bash
# Deploy / sync Ghent RE Intelligence (Lite VPS) to `learnharness` over SSH.
#
# Usage:
#   ./scripts/deploy_vps.sh             # full sync (code + frontend dist + data) + rebuild
#   ./scripts/deploy_vps.sh --deals     # fast sync of fresh daily deals CSVs + reload running VPS
#   ./scripts/deploy_vps.sh --url       # print the live Cloudflare Tunnel URL

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

VPS_HOST="${GHENT_VPS_HOST:-learnharness}"
VPS_DIR="/srv/ghent-avm"

case "${1:-}" in
  --url)
    ssh "$VPS_HOST" 'docker logs ghent-avm-tunnel 2>&1 | grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" | tail -1'
    exit 0
    ;;
  --deals)
    echo "[1/2] Syncing fresh deals/predictions + census to $VPS_HOST..."
    DEALS_FILES=(outputs/today_predictions.csv)
    [[ -f outputs/today_deals.csv ]] && DEALS_FILES+=(outputs/today_deals.csv)
    [[ -f outputs/market_census.jsonl.gz ]] && DEALS_FILES+=(outputs/market_census.jsonl.gz)
    rsync -az "${DEALS_FILES[@]}" "$VPS_HOST:$VPS_DIR/data/outputs/"
    echo "[2/2] Reloading live listings cache on $VPS_HOST..."
    ssh "$VPS_HOST" 'docker exec ghent-avm python -c "import urllib.request; req = urllib.request.Request(\"http://127.0.0.1:5001/api/listings/refresh\", method=\"POST\"); print(urllib.request.urlopen(req, timeout=20).read().decode())"'
    exit 0
    ;;
esac

echo "[1/4] Ensuring frontend is built..."
if [[ ! -f frontend/dist/index.html ]]; then
  (cd frontend && npm ci && npm run build)
fi

echo "[2/4] Syncing app code & built SPA to $VPS_HOST..."
ssh "$VPS_HOST" "mkdir -p $VPS_DIR/app/{api,src,frontend/dist,deploy} $VPS_DIR/data/outputs/{models/production,dataset,eda} $VPS_DIR/data/external_data/{flanders,statbel}"
rsync -az --delete --exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store' \
  api/ "$VPS_HOST:$VPS_DIR/app/api/"
rsync -az --delete --delete-excluded --include='*/' --include='*.py' --exclude='*' \
  src/ "$VPS_HOST:$VPS_DIR/app/src/"
rsync -az --delete frontend/dist/ "$VPS_HOST:$VPS_DIR/app/frontend/dist/"
rsync -az deploy/Dockerfile.lite "$VPS_HOST:$VPS_DIR/app/deploy/"
rsync -az deploy/docker-compose.vps.yml "$VPS_HOST:$VPS_DIR/compose.yml"

echo "[3/4] Syncing Lite model bundle & datasets (~125 MB)..."
rsync -az --exclude 'track_multimodal.joblib' \
  outputs/models/production/ "$VPS_HOST:$VPS_DIR/data/outputs/models/production/"
rsync -az outputs/dataset/ecb_macro_monthly.csv "$VPS_HOST:$VPS_DIR/data/outputs/dataset/"
rsync -az outputs/property_data_full.parquet outputs/today_predictions.csv outputs/today_deals.csv \
  "$VPS_HOST:$VPS_DIR/data/outputs/"
[[ -f outputs/market_census.jsonl.gz ]] && rsync -az outputs/market_census.jsonl.gz "$VPS_HOST:$VPS_DIR/data/outputs/"
rsync -az outputs/eda/eda_report.json "$VPS_HOST:$VPS_DIR/data/outputs/eda/"
rsync -az external_data/stadswijken-gent.csv external_data/ghent_region_network.graphml \
  "$VPS_HOST:$VPS_DIR/data/external_data/"
rsync -az external_data/flanders/ghent_coord_enrichment.parquet external_data/flanders/gent_wijk_crime.parquet \
  "$VPS_HOST:$VPS_DIR/data/external_data/flanders/"
rsync -az external_data/statbel/ghent_sectors_enriched.geojson \
  "$VPS_HOST:$VPS_DIR/data/external_data/statbel/"

echo "[4/4] Rebuilding & restarting container on $VPS_HOST..."
ssh "$VPS_HOST" "cd $VPS_DIR && docker compose up -d --build"
echo ""
echo "Live Cloudflare Tunnel URL:"
ssh "$VPS_HOST" 'docker logs ghent-avm-tunnel 2>&1 | grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" | tail -1'
