#!/usr/bin/env bash
# ci-selector's ROCm kernel recorder (ci-infra, recorders/kernrec) is compiled in
# every recording AMD job and rejects ROCProfiler SDK versions it has not been
# validated on. Recording is off on PRs, so build it here: a ROCm bump that ships
# a new SDK then fails this step instead of silently emptying the ROCm kernel table.
set -euo pipefail

if grep -qE '^ROCM_SDK_VERSION: .*a[0-9]{8}$' /app/versions.txt 2>/dev/null; then
  echo "ROCm nightly SDK (tip-of-tree build, recording off); skipping the recorder build check."
  exit 0
fi

BASE="https://raw.githubusercontent.com/vllm-project/ci-infra/${VLLM_CI_BRANCH:-main}/buildkite/ci_selector/recorders/kernrec"
DIR=$(mktemp -d)
trap 'rm -rf "$DIR"' EXIT

for file in build-rocm.sh kernrec_rocm.cpp; do
  if ! curl -sSfL --retry 3 --max-time 60 -o "$DIR/$file" "$BASE/$file"; then
    echo "Could not download $file from ci-infra; skipping the recorder build check."
    exit 0
  fi
done

if ! bash "$DIR/build-rocm.sh" "$DIR/libkernrec_rocm.so"; then
  echo "The ROCm kernel recorder does not build in this image (see the error above)."
  echo "If it rejects the ROCProfiler SDK version, validate it in ci-infra first: $BASE/ROCM.md"
  exit 1
fi
