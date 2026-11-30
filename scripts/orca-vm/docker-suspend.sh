#!/usr/bin/env bash
set -euo pipefail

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

echo "Pausing container $resource_id..." >&2
docker pause "$resource_id" >&2
echo '{"status":"suspended"}' >&2
