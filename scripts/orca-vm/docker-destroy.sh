#!/usr/bin/env bash
set -euo pipefail

payload="$(cat)"
resource_id="$(echo "$payload" | jq -r '.recipeResult?.userData?.resourceId // empty')"

if [ -z "$resource_id" ]; then
    instance_id="$(echo "$payload" | jq -r '.instanceId // empty')"
    if [ -n "$instance_id" ]; then
        match="$(docker ps -a --filter "name=orca-docker-local-${instance_id}" --format '{{.Names}}' | head -1)"
        if [ -n "$match" ]; then
            resource_id="$match"
        fi
    fi
fi

if [ -z "$resource_id" ]; then
    echo "No resource id in lifecycle payload and no matching container found" >&2
    exit 1
fi

echo "Removing container $resource_id..." >&2
docker rm -f "$resource_id" >&2
echo "Destroyed $resource_id" >&2
