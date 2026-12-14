#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_FILE="$SCRIPT_DIR/docker-state.json"
json_value() { jq -r ".$1 // empty" "$STATE_FILE"; }

payload="$(cat)"
resource_id="$(echo "$payload" | jq -r '.recipeResult?.userData?.resourceId // empty')"

if [ -z "$resource_id" ]; then
    resource_id="$(echo "$payload" | jq -r '.instanceId // empty')"
    if [ -n "$resource_id" ]; then
        resource_id="orca-docker-local-${resource_id}"
    fi
fi

if [ -z "$resource_id" ]; then
    echo "No resource id in lifecycle payload" >&2
    exit 1
fi

PORT="$(json_value port)"
: "${PORT:=7331}"
PROJECT_ROOT="$(json_value projectRoot)"
: "${PROJECT_ROOT:=/workspace/ACE-Step-1.5}"
RECIPE_JSON_PATH="/tmp/orca-recipe.json"
SERVE_LOG_PATH="/tmp/orca-serve.log"

echo "Unpausing container $resource_id..." >&2
docker unpause "$resource_id" >&2

PUBLISHED_PORT="$(docker port "$resource_id" "$PORT" 2>/dev/null | sed 's/.*://')"
if [ -z "$PUBLISHED_PORT" ]; then
    echo "ERROR: Could not determine published port after resume" >&2
    exit 1
fi
PAIRING_ADDRESS="ws://127.0.0.1:${PUBLISHED_PORT}"

echo "Restarting orca serve..." >&2
docker exec "$resource_id" bash -c 'pkill -f "orca serve" 2>/dev/null || true'
docker exec "$resource_id" bash -c 'rm -f "'"$RECIPE_JSON_PATH"'"'
docker exec -d "$resource_id" bash -c '
    orca serve \
        --port "'"$PORT"'" \
        --project-root "'"$PROJECT_ROOT"'" \
        --pairing-address "'"$PAIRING_ADDRESS"'" \
        --recipe-json \
        > "'"$RECIPE_JSON_PATH"'" \
        2>"'"$SERVE_LOG_PATH"'"
'

echo "Waiting for fresh recipe JSON..." >&2
DEADLINE=$((SECONDS + 60))
RECIPE_DATA=""
while [ "$SECONDS" -lt "$DEADLINE" ]; do
    RECIPE_DATA="$(docker exec "$resource_id" cat "$RECIPE_JSON_PATH" 2>/dev/null || true)"
    if [ -n "$RECIPE_DATA" ] && echo "$RECIPE_DATA" | jq -e . >/dev/null 2>&1; then
        break
    fi
    RECIPE_DATA=""
    sleep 2
done

if [ -z "$RECIPE_DATA" ]; then
    echo "ERROR: orca serve did not produce recipe JSON on resume" >&2
    docker exec "$resource_id" cat "$SERVE_LOG_PATH" 2>/dev/null >&2 || true
    exit 1
fi

echo "$RECIPE_DATA" | jq --arg rid "$resource_id" '{
    schemaVersion: 1,
    pairingCode: .pairingCode,
    projectRoot: .projectRoot,
    userData: { provider: "docker", resourceId: $rid }
}'
