#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Run the pinned amd-kernels test suite inside the ROCm CI test image against the
# installed amd_kernels package (offline, without touching PyPI or Docker Hub).
set -euo pipefail

SRC="${AMD_KERNELS_SRC:-/opt/amd-kernels-src}"
if [[ ! -f "$SRC/tools/ci/ci.py" ]]; then
  echo "amd-kernels test source not found at $SRC" >&2
  exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/akr-ci-XXXXXX")"
cleanup() {
  rm -rf "$WORK"
}
trap cleanup EXIT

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

python3 "$SRC/tools/ci/ci.py" plan --mode all > "$WORK/targets.tsv"
echo "Planned $(wc -l < "$WORK/targets.tsv") amd-kernels CI targets"

rc=0
AKR_STRICT_ENV=1 python3 "$SRC/tools/ci/ci.py" run \
  --runner direct \
  --use-installed \
  --targets "$WORK/targets.tsv" \
  --tree "$SRC" \
  --trees "$WORK/trees" \
  --out "$WORK/out" || rc=$?

echo "=== amd-kernels CI report ==="
python3 "$SRC/tools/ci/ci.py" report --out "$WORK/out" || true

# Copy logs and summary into Buildkite's diagnostics directory on failure.
if [[ $rc != 0 && -d "$WORK/out" ]]; then
  job="${BUILDKITE_JOB_ID:-local}"
  job="${job//[^A-Za-z0-9_.-]/_}"
  diag="artifacts/amd-gpu-diagnostics/$job/amd-kernels"
  mkdir -p "$diag"
  cp -a "$WORK/out/." "$diag/" || true
fi

exit "$rc"
