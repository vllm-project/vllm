#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Run the pinned amd-kernels test suite inside the ROCm CI test image against the
# installed amd_kernels package (offline when /opt/amd-kernels-src is baked in, or
# cloned from AMD_KERNELS_REPO@AMD_KERNELS_REF during draft CI debugging).
set -euo pipefail

WORK="$(mktemp -d "${TMPDIR:-/tmp}/akr-ci-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

SRC="${AMD_KERNELS_SRC:-/opt/amd-kernels-src}"
if [[ ! -f "$SRC/tools/ci/ci.py" ]]; then
  REPO="${AMD_KERNELS_REPO:-https://github.com/benenzhu/amd-kernels.git}"
  REF="${AMD_KERNELS_REF:-main}"
  SRC="$WORK/src"
  echo "Cloning $REPO @ $REF into $SRC"
  git clone --depth 1 --branch "$REF" "$REPO" "$SRC"
  echo "Checked out $(git -C "$SRC" rev-parse --short HEAD)"
  pip install --no-cache-dir --no-deps --force-reinstall --no-build-isolation "$SRC" \
    || pip install --no-cache-dir --no-deps --force-reinstall "$SRC"
  rm -rf "$SRC/.git"
fi

# amd-kernels targets are orchestrated by tools/ci/ci.py with per-target timeouts
# and JUnit XML output; clear vLLM's PYTEST_ADDOPTS (e.g. amd_ci_fast_exit, durations)
# so pytest runs with amd-kernels' own flags.
unset PYTEST_ADDOPTS

python3 -P - <<'PY'
import importlib.metadata as m
import amd_kernels
import torch

print("amd_kernels:", amd_kernels.__file__)
for pkg in ("amd-kernels", "amd-aiter", "flydsl", "torch"):
    try:
        print(f"  {pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        print(f"  {pkg}: <not installed>")
print("visible GPUs:", torch.cuda.device_count())
PY

SHARD_ID="${BUILDKITE_PARALLEL_JOB:-0}"
NUM_SHARDS="${BUILDKITE_PARALLEL_JOB_COUNT:-1}"

python3 "$SRC/tools/ci/ci.py" plan \
  --mode all \
  --shard-id "$SHARD_ID" \
  --num-shards "$NUM_SHARDS" > "$WORK/targets.tsv"
echo "Shard $SHARD_ID/$NUM_SHARDS: planned $(wc -l < "$WORK/targets.tsv") amd-kernels CI targets"

SECONDS=0
rc=0
AKR_STRICT_ENV=1 AKR_FLYDSL_CACHE_DIR="$WORK/flydsl-cache" python3 "$SRC/tools/ci/ci.py" run \
  --runner direct \
  --use-installed \
  --targets "$WORK/targets.tsv" \
  --tree "$SRC" \
  --trees "$WORK/trees" \
  --out "$WORK/out" || rc=$?
elapsed=$SECONDS

echo "=== amd-kernels CI report (rc=$rc, elapsed=${elapsed}s) ==="
python3 "$SRC/tools/ci/ci.py" report --out "$WORK/out" || true

# Copy logs and summary into Buildkite's diagnostics directory on failure.
if [[ $rc != 0 && -d "$WORK/out" ]]; then
  job="${BUILDKITE_JOB_ID:-local}"
  job="${job//[^A-Za-z0-9_.-]/_}"
  diag="artifacts/amd-gpu-diagnostics/$job/amd-kernels"
  mkdir -p "$diag"
  cp -a "$WORK/out/." "$diag/" || true
fi

# Draft debug mode: force non-zero exit so `/ci retry` keeps re-running only this step.
echo "[debug] amd-kernels suite finished with rc=$rc in ${elapsed}s; forcing exit 1 for /ci retry"
exit 1
