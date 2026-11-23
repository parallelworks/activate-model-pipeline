#!/usr/bin/env bash
# Build the stage environments from the recorded lock files.
#
# Heretic 2.1.0 needs transformers 5.18 or later and Unsloth 2026.11.4 needs transformers 5.17.0
# or earlier, so the two tools cannot share one environment. Each stage runs in its own.
# A third small environment holds the model-signing verifier that the intake stage calls, and a
# fourth holds the two file scanners (modelscan and picklescan) that intake runs as command-line tools.
#
# SERVING=1 also builds envs/vllm, the inference engine used to serve released safetensors weights.
#
# INKLING2_LOOP=1 also builds envs/inkling and envs/gguf, which the stages in scripts/inkling2_loop
# use (see the README there).
#
# For a boundary without internet access, build a wheelhouse on a connected host with
#   uv pip download -r envs/heretic.lock.txt -d wheelhouse/heretic   (and the same for the others)
# carry it across, and pass WHEELHOUSE=/path/to/wheelhouse to this script.
#
# IMAGES=<directory> installs nothing. The environments are then read from the container images
# in that directory (built by packaging/build_images.sh), and this script writes a small script at
# envs/<environment>/bin/<command> for every command in the images. Each one runs its command from
# the image through packaging/run_in_image.sh. This is the mode a handoff kit uses.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON_VERSION:-3.12}"

if [ -n "${IMAGES:-}" ]; then
  RUNTIME="${CONTAINER_RUNTIME:-apptainer}"
  IMAGE_DIR="$(cd "$IMAGES" && pwd)"
  found=0
  for image in "$IMAGE_DIR"/*.sif; do
    [ -f "$image" ] || continue
    for env in $("$RUNTIME" exec --no-home "$image" ls /opt/pipeline/envs); do
      if [ -e "$ROOT/envs/$env" ] && [ ! -f "$ROOT/envs/$env/image" ]; then
        echo "envs/$env is a locally built environment; remove it to use the image" >&2
        exit 1
      fi
      rm -rf "$ROOT/envs/$env"
      mkdir -p "$ROOT/envs/$env/bin"
      echo "$image" > "$ROOT/envs/$env/image"
      for cmd in $("$RUNTIME" exec --no-home "$image" ls "/opt/pipeline/envs/$env/bin"); do
        case "$cmd" in activate*|deactivate*|*.bat|*.ps1) continue ;; esac
        printf '#!/usr/bin/env bash\nexec "%s/packaging/run_in_image.sh" "%s" "%s" "%s" "$@"\n' \
          "$ROOT" "$image" "$env" "$cmd" > "$ROOT/envs/$env/bin/$cmd"
        chmod +x "$ROOT/envs/$env/bin/$cmd"
      done
      echo "envs/$env runs from $(basename "$image")"
      found=1
    done
  done
  [ "$found" = "1" ] || { echo "no image with environments in $IMAGE_DIR" >&2; exit 1; }
  exit 0
fi

ENVS="heretic unsloth signing scan"
if [ "${SERVING:-0}" = "1" ]; then ENVS="$ENVS vllm"; fi
if [ "${INKLING2_LOOP:-0}" = "1" ]; then ENVS="$ENVS inkling gguf"; fi

for env in $ENVS; do
  if [ -x "$ROOT/envs/$env/bin/python" ]; then
    echo "envs/$env exists, skipping"
    continue
  fi
  uv venv --python "$PY" "$ROOT/envs/$env"
  if [ -n "${WHEELHOUSE:-}" ]; then
    uv pip install --python "$ROOT/envs/$env/bin/python" --no-index --find-links "$WHEELHOUSE/$env" \
      -r "$ROOT/envs/$env.lock.txt"
  else
    uv pip install --python "$ROOT/envs/$env/bin/python" -r "$ROOT/envs/$env.lock.txt"
  fi
done
