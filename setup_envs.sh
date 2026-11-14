#!/usr/bin/env bash
# Build the stage environments from the recorded lock files.
#
# Heretic 2.1.0 needs transformers 5.18 or later and Unsloth 2026.11.4 needs transformers 5.17.0
# or earlier, so the two tools cannot share one environment. Each stage runs in its own.
# A third small environment holds the model-signing verifier that the intake stage calls, and a
# fourth holds the two file scanners (modelscan and picklescan) that intake runs as command-line tools.
#
# For a boundary without internet access, build a wheelhouse on a connected host with
#   uv pip download -r envs/heretic.lock.txt -d wheelhouse/heretic   (and the same for the others)
# carry it across, and pass WHEELHOUSE=/path/to/wheelhouse to this script.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON_VERSION:-3.12}"

for env in heretic unsloth signing scan; do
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
