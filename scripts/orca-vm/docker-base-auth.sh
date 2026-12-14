#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_FILE="$SCRIPT_DIR/docker-state.json"

json_value() { jq -r ".$1 // empty" "$STATE_FILE"; }

SOURCE_SNAPSHOT="$(json_value snapshotId)"
if [ -z "$SOURCE_SNAPSHOT" ]; then
    echo "ERROR: No base snapshotId in state. Run docker-base-snapshot.sh first." >&2
    exit 1
fi

BASE_NAME="$(json_value baseName)"
: "${BASE_NAME:=ace-step-orca}"
AUTH_NAME="${BASE_NAME}-auth"
AUTH_CONTAINER="${BASE_NAME}-auth-build"

cleanup() {
    echo "Cleaning up auth container..." >&2
    docker rm -f "$AUTH_CONTAINER" 2>/dev/null || true
}

echo "Booting auth container from $SOURCE_SNAPSHOT..." >&2
trap cleanup EXIT
docker run -d --name "$AUTH_CONTAINER" "$SOURCE_SNAPSHOT" sleep infinity >&2

echo "" >&2
echo "============================================================" >&2
echo "  INTERACTIVE LOGIN REQUIRED" >&2
echo "============================================================" >&2
echo "" >&2
echo "  Log into each agent CLI inside the container." >&2
echo "  Open a separate terminal and run:" >&2
echo "" >&2
echo "  Claude:" >&2
echo "    docker exec -it $AUTH_CONTAINER claude login" >&2
echo "" >&2
echo "  Codex:" >&2
echo "    docker exec -it $AUTH_CONTAINER codex login --device-auth" >&2
echo "" >&2
echo "  When done, press Enter here to continue..." >&2
echo "============================================================" >&2
read -r

echo "Verifying Claude login..." >&2
if docker exec "$AUTH_CONTAINER" claude auth status 2>&1 | grep -q "Logged in"; then
    echo "  Claude: authenticated" >&2
else
    echo "  WARNING: Claude may not be authenticated. Check manually." >&2
fi

echo "Verifying Codex login..." >&2
if docker exec "$AUTH_CONTAINER" bash -c 'codex auth status 2>&1' | grep -q "Logged in"; then
    echo "  Codex: authenticated" >&2
else
    echo "  WARNING: Codex may not be authenticated. Check manually." >&2
fi

orca_user_data="/home/orca/.config/orca"
echo "Removing any Orca runtime state before snapshot..." >&2
docker exec "$AUTH_CONTAINER" bash -c '
    orca_path="${ORCA_USER_DATA_PATH:-${XDG_CONFIG_HOME:-$HOME/.config}/orca}"
    resolved="$(readlink -f "$orca_path" 2>/dev/null || echo "$orca_path")"
    if [ -d "$resolved" ] && [ "$resolved" != "/" ] && [ "$resolved" != "$HOME" ]; then
        rm -rf "$resolved"
        echo "Removed Orca user-data at $resolved" >&2
    fi
' >&2

echo "Stopping auth container..." >&2
docker stop "$AUTH_CONTAINER" >&2

echo "Committing authenticated image..." >&2
docker commit \
    --change "USER orca" \
    --change "WORKDIR /workspace" \
    --change 'CMD ["sleep", "infinity"]' \
    "$AUTH_CONTAINER" "$AUTH_NAME" >&2

trap - EXIT
docker rm -f "$AUTH_CONTAINER" >&2

TMPFILE="$(mktemp)"
jq --arg snap "$AUTH_NAME" \
   --arg authSrc "$SOURCE_SNAPSHOT" \
   '. + { snapshotId: $snap, authSourceSnapshotId: $authSrc }' "$STATE_FILE" > "$TMPFILE"
mv "$TMPFILE" "$STATE_FILE"

echo "Auth snapshot complete: $AUTH_NAME" >&2
cat "$STATE_FILE"
