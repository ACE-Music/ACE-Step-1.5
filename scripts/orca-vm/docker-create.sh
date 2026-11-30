#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_FILE="$SCRIPT_DIR/docker-state.json"

json_value() { jq -r ".$1 // empty" "$STATE_FILE"; }
env_value() {
    local val="${!1:-}"
    [ -n "$val" ] && echo "$val" && return
    json_value "$2"
}

SNAPSHOT_ID="$(env_value ACE_STEP_SNAPSHOT_ID snapshotId)"
if [ -z "$SNAPSHOT_ID" ]; then
    echo "ERROR: No snapshotId in state. Run the snapshot and auth phases first." >&2
    exit 1
fi

PORT="$(env_value ACE_STEP_PORT port)"
: "${PORT:=7331}"
PROJECT_ROOT="$(env_value ACE_STEP_PROJECT_ROOT projectRoot)"
: "${PROJECT_ROOT:=/workspace/ACE-Step-1.5}"
REPO_REF="$(env_value ACE_STEP_REPO_REF repoRef)"
: "${REPO_REF:=main}"
RECIPE_ID="${ORCA_RECIPE_ID:-docker-local}"
INSTANCE_ID="${ORCA_VM_INSTANCE_ID:-$(date +%s)}"

SAFE_NAME="$(echo "orca-${RECIPE_ID}-${INSTANCE_ID}" | tr -cd 'a-zA-Z0-9_-' | head -c 63)"
RECIPE_JSON_PATH="/tmp/orca-recipe.json"
SERVE_LOG_PATH="/tmp/orca-serve.log"

cleanup() {
    echo "Create failed; removing container $SAFE_NAME..." >&2
    docker rm -f "$SAFE_NAME" 2>/dev/null || true
}

echo "Starting workspace container from $SNAPSHOT_ID..." >&2
trap cleanup EXIT
docker run -d \
    --name "$SAFE_NAME" \
    -p "127.0.0.1::${PORT}" \
    "$SNAPSHOT_ID" \
    sleep infinity >&2

PUBLISHED_PORT="$(docker port "$SAFE_NAME" "$PORT" 2>/dev/null | sed 's/.*://')"
if [ -z "$PUBLISHED_PORT" ]; then
    echo "ERROR: Could not determine published port" >&2
    exit 1
fi
PAIRING_ADDRESS="ws://127.0.0.1:${PUBLISHED_PORT}"

echo "Syncing repo to $REPO_REF..." >&2
docker exec "$SAFE_NAME" bash -lc '
    set -euo pipefail
    cd "'"$PROJECT_ROOT"'"
    git fetch origin "'"$REPO_REF"'" 2>&1
    CURRENT="$(git rev-parse HEAD)"
    TARGET="$(git rev-parse "origin/'"$REPO_REF"'")"
    if [ "$CURRENT" != "$TARGET" ]; then
        git checkout "'"$REPO_REF"'" 2>&1
        git reset --hard "origin/'"$REPO_REF"'" 2>&1
        uv sync 2>&1
    fi
' >&2

echo "Starting orca serve on port $PORT (pairing: $PAIRING_ADDRESS)..." >&2
docker exec -d "$SAFE_NAME" bash -c '
    orca serve \
        --port "'"$PORT"'" \
        --project-root "'"$PROJECT_ROOT"'" \
        --pairing-address "'"$PAIRING_ADDRESS"'" \
        --recipe-json \
        > "'"$RECIPE_JSON_PATH"'" \
        2>"'"$SERVE_LOG_PATH"'"
'

echo "Waiting for orca serve recipe JSON..." >&2
DEADLINE=$((SECONDS + 60))
RECIPE_DATA=""
while [ "$SECONDS" -lt "$DEADLINE" ]; do
    RECIPE_DATA="$(docker exec "$SAFE_NAME" cat "$RECIPE_JSON_PATH" 2>/dev/null || true)"
    if [ -n "$RECIPE_DATA" ] && echo "$RECIPE_DATA" | jq -e . >/dev/null 2>&1; then
        break
    fi
    RECIPE_DATA=""
    sleep 2
done

if [ -z "$RECIPE_DATA" ]; then
    echo "ERROR: orca serve did not produce recipe JSON within 60s" >&2
    echo "--- serve log ---" >&2
    docker exec "$SAFE_NAME" cat "$SERVE_LOG_PATH" 2>/dev/null >&2 || true
    exit 1
fi

trap - EXIT

echo "$RECIPE_DATA" | jq --arg rid "$SAFE_NAME" '{
    schemaVersion: 1,
    pairingCode: .pairingCode,
    projectRoot: .projectRoot,
    userData: { provider: "docker", resourceId: $rid }
}'
