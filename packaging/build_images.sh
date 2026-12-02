#!/usr/bin/env bash
# Build one container image that holds the stage environments, then write its package inventory.
#
# Usage: packaging/build_images.sh <output directory> [image name] [environment ...]
#
# The default image is pipeline.sif with every environment. A smaller image for a host that only
# serves released weights is built with, for example:
#   packaging/build_images.sh images serve heretic signing vllm
#
# The build needs a network (base image, operating system packages, Python packages) and runs
# without root (apptainer build --fakeroot). BASE names the base image and can carry a digest.
# The output directory receives <name>.sif, <name>.sif.cdx.json (bill of materials) and images.json.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -ge 1 ] || { sed -n '2,12p' "$0"; exit 2; }
mkdir -p "$1"
OUT="$(cd "$1" && pwd)"
NAME="${2:-pipeline}"
if [ $# -gt 2 ]; then shift 2; ENVS="$*"; else ENVS="heretic unsloth signing scan vllm"; fi
BASE="${BASE:-ubuntu:24.04}"
RUNTIME="${CONTAINER_RUNTIME:-apptainer}"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir "$STAGE/locks"
for env in $ENVS; do
  [ -f "$ROOT/envs/$env.lock.txt" ] || { echo "no lock file for environment $env" >&2; exit 2; }
  cp "$ROOT/envs/$env.lock.txt" "$STAGE/locks/"
done
cp "$(command -v uv)" "$STAGE/uv"
cp "$ROOT/packaging/pipeline.def" "$STAGE/"

(cd "$STAGE" && "$RUNTIME" build --force --fakeroot --build-arg "ENVS=$ENVS" --build-arg "BASE=$BASE" \
  "$OUT/$NAME.sif" pipeline.def)
BASE="$BASE" python3 "$ROOT/scripts/image_bom.py" "$OUT" "$NAME.sif" $ENVS
