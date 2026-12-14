#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_FILE="$SCRIPT_DIR/docker-state.json"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

json_value() { jq -r ".$1 // empty" "$STATE_FILE"; }
env_value() {
    local val="${!1:-}"
    [ -n "$val" ] && echo "$val" && return
    json_value "$2"
}

BASE_NAME="$(env_value ACE_STEP_BASE_NAME baseName)"
: "${BASE_NAME:=ace-step-orca}"
REPO_URL="$(env_value ACE_STEP_REPO_URL repoUrl)"
: "${REPO_URL:=https://github.com/ACE-Step/ACE-Step-1.5.git}"
REPO_REF="$(env_value ACE_STEP_REPO_REF repoRef)"
: "${REPO_REF:=main}"
PROJECT_ROOT="$(env_value ACE_STEP_PROJECT_ROOT projectRoot)"
: "${PROJECT_ROOT:=/workspace/ACE-Step-1.5}"
PORT="$(env_value ACE_STEP_PORT port)"
: "${PORT:=7331}"

OS_IMAGE="${BASE_NAME}-os"
BASE_IMAGE="${BASE_NAME}-base"
CONTAINER="${BASE_NAME}-build"

GH_TOKEN="${GH_TOKEN:-${GITHUB_TOKEN:-}}"
if [ -z "$GH_TOKEN" ] && command -v gh >/dev/null 2>&1; then
    GH_TOKEN="$(gh auth token 2>/dev/null)" || true
fi

cleanup() {
    echo "Cleaning up build container..." >&2
    docker rm -f "$CONTAINER" 2>/dev/null || true
}

echo "Building base OS image..." >&2
docker build -t "$OS_IMAGE" "$SCRIPT_DIR" >&2

echo "Starting build container..." >&2
trap cleanup EXIT
docker run -d --name "$CONTAINER" "$OS_IMAGE" sleep infinity >&2

ORCA_APP_DIR=""
for d in /home/camo/.cache/orca/appimage/*/; do
    for sub in "$d"*/; do
        if [ -f "$sub/resources/bin/orca-ide" ]; then
            ORCA_APP_DIR="$sub"
            break 2
        fi
    done
done
if [ -z "$ORCA_APP_DIR" ]; then
    echo "ERROR: Cannot find Orca app directory" >&2
    exit 1
fi

echo "Copying Orca CLI into container..." >&2
docker exec "$CONTAINER" sudo mkdir -p /opt/orca >&2
docker cp "$ORCA_APP_DIR/." "$CONTAINER:/opt/orca/" >&2
docker exec "$CONTAINER" bash -c '
    sudo chmod +x /opt/orca/orca-ide /opt/orca/resources/bin/orca-ide 2>/dev/null || true
    sudo ln -sf /opt/orca/resources/bin/orca-ide /usr/local/bin/orca
' >&2

echo "Installing agent CLIs..." >&2
docker exec "$CONTAINER" bash -lc '
    sudo npm install -g @anthropic-ai/claude-code@latest 2>&1
    sudo npm install -g @openai/codex@latest 2>&1
' >&2

echo "Cloning repository..." >&2
docker exec -e GH_TOKEN="$GH_TOKEN" "$CONTAINER" bash -lc '
    set -euo pipefail
    export GIT_TERMINAL_PROMPT=0
    if [ -n "${GH_TOKEN:-}" ]; then
        helper=$(mktemp)
        cat > "$helper" <<'\''HELPER'\''
#!/bin/sh
echo "x-access-token"
[ "$1" = "Password" ] || [ "$1" = "Password for '"'"'https://x-access-token@github.com'"'"':" ] && echo "$GH_TOKEN"
HELPER
        chmod +x "$helper"
        export GIT_ASKPASS="$helper"
    fi
    git clone --branch "'"$REPO_REF"'" --single-branch "'"$REPO_URL"'" "'"$PROJECT_ROOT"'"
    rm -f "${helper:-/dev/null}"
' >&2

echo "Installing Python dependencies with uv..." >&2
docker exec "$CONTAINER" bash -lc '
    cd "'"$PROJECT_ROOT"'"
    uv sync 2>&1
' >&2

echo "Stopping container for snapshot..." >&2
docker stop "$CONTAINER" >&2

echo "Committing base image..." >&2
docker commit \
    --change "USER orca" \
    --change "WORKDIR /workspace" \
    --change 'CMD ["sleep", "infinity"]' \
    "$CONTAINER" "$BASE_IMAGE" >&2

trap - EXIT
docker rm -f "$CONTAINER" >&2

TMPFILE="$(mktemp)"
jq --arg snap "$BASE_IMAGE" \
   --arg base "$BASE_NAME" \
   --arg url "$REPO_URL" \
   --arg ref "$REPO_REF" \
   --arg root "$PROJECT_ROOT" \
   --argjson port "$PORT" \
   '. + {
       baseName: $base,
       snapshotId: $snap,
       repoUrl: $url,
       repoRef: $ref,
       projectRoot: $root,
       port: $port
   }' "$STATE_FILE" > "$TMPFILE"
mv "$TMPFILE" "$STATE_FILE"

echo "Base snapshot complete: $BASE_IMAGE" >&2
cat "$STATE_FILE"
