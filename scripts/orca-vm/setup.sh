#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

echo "Running uv sync..." >&2
uv sync

echo "Setup complete." >&2
