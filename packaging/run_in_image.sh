#!/usr/bin/env bash
# Run one command of one stage environment from a container image.
#
# Usage: packaging/run_in_image.sh <image> <environment> <command> [argument ...]
#
# setup_envs.sh with IMAGES=<directory> writes a small script at envs/<environment>/bin/<command>
# for every command in the images, and each of those scripts calls this one. The runner and the
# stage scripts then start their interpreters by the same paths as with locally built environments.
#
# The pipeline directory is bound into the container at its own path. The home directory inside the
# container is .home under the pipeline directory, so package caches of the host account are not
# read. A stage script that starts a command of another environment is already inside the
# container, and that command is then run directly from the image.
#
#   PIPELINE_BIND       further host paths to bind, separated by commas
#   PIPELINE_NO_GPU=1   leave out --nv
#   CONTAINER_RUNTIME   container runtime command (apptainer)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ $# -ge 3 ] || { sed -n '2,5p' "$0" >&2; exit 2; }
IMAGE="$1"; ENV_NAME="$2"; CMD="$3"; shift 3
INNER="/opt/pipeline/envs/$ENV_NAME/bin/$CMD"

if [ -n "${APPTAINER_CONTAINER:-}" ]; then
  [ -x "$INNER" ] || { echo "run_in_image: $ENV_NAME/$CMD is not in the running image" >&2; exit 127; }
  exec "$INNER" "$@"
fi

[ -f "$IMAGE" ] || { echo "run_in_image: image $IMAGE not found; run setup_envs.sh with IMAGES=<directory>" >&2; exit 127; }
mkdir -p "$ROOT/.home"
ARGS=(exec --home "$ROOT/.home" --bind "$ROOT")
if [ "${PIPELINE_NO_GPU:-0}" != "1" ] && command -v nvidia-smi > /dev/null; then ARGS+=(--nv); fi
if [ -n "${PIPELINE_BIND:-}" ]; then
  IFS=, read -ra EXTRA <<< "$PIPELINE_BIND"
  for b in "${EXTRA[@]}"; do [ -n "$b" ] && ARGS+=(--bind "$b"); done
fi
unset PYTHONPATH PYTHONHOME
exec "${CONTAINER_RUNTIME:-apptainer}" "${ARGS[@]}" "$IMAGE" "$INNER" "$@"
