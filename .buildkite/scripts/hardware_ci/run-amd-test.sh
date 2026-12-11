#!/bin/bash
# Run one AMD CI job in its Kubernetes pod.
#
# The container image ($ROCM_CI_REPO:build-<build-id>) already contains vLLM,
# all test dependencies, and /vllm-workspace. This script:
#   1. Sets up per-job local caches and validates the HF mount.
#   2. Fetches this build's wheel artifact for python_only_compile.sh.
#   3. Acquires the DPX GPU partition lock when running on a DPX agent.
#   4. Runs a preflight check (imports + GPU count).
#   5. Executes $VLLM_TEST_COMMANDS under a wall-clock timeout.
#   6. Writes a diagnostics bundle on failure.
set -o pipefail

# ---------------------------------------------------------------------------
# Inputs — set by the pipeline / ci-infra template
# ---------------------------------------------------------------------------
commands=${VLLM_TEST_COMMANDS:?VLLM_TEST_COMMANDS must be set by the pipeline}
gpus=${VLLM_CI_EXPECTED_GPU_COUNT:-1}
[[ $gpus =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Invalid VLLM_CI_EXPECTED_GPU_COUNT=$gpus" >&2; exit 1; }
job=${BUILDKITE_JOB_ID:-local}
job=${job//[^A-Za-z0-9_.-]/_}
# Short: Ray puts AF_UNIX sockets under $TMPDIR, whose paths may not exceed 107 bytes.
root=/tmp/vllm-${job##*-}
root=${root:0:22}

# ---------------------------------------------------------------------------
# Cache directories — all under $root so they are job-local and isolated.
# HF hub is the one exception: it lives on the node's persistent NFS mount.
# ---------------------------------------------------------------------------
export HF_HOME=${HF_HOME:-/home/buildkite-agent/huggingface}
export TIKTOKEN_RS_CACHE_DIR=$HF_HOME/tiktoken-rs-cache
export PYTHONPATH=/vllm-workspace
export PYTORCH_ROCM_ARCH=""                        # let vLLM detect arches at runtime
export TMPDIR=$root/tmp
export VLLM_RPC_BASE_PATH=/tmp
export TORCHINDUCTOR_CACHE_DIR=$root/inductor
export TRITON_CACHE_DIR=$root/triton
export VLLM_CACHE_ROOT=$root/vllm
export XDG_CACHE_HOME=$root/xdg
export HF_DATASETS_CACHE=$root/datasets
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-300}
export HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT:-60}

mkdir -p \
  "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
  "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME" "$HF_DATASETS_CACHE" \
  "$TIKTOKEN_RS_CACHE_DIR" || exit 1

# HF_HOME must be a persistent mount, not rootfs (catches misconfigured nodes).
[[ $(findmnt -n -T "$HF_HOME" -o TARGET) != / ]] \
  || { echo "HF_HOME is on rootfs — it must be a persistent node mount" >&2; exit 1; }

# hf-xet state corrupts on NFS; redirect it to a local tmpdir when needed.
if [[ $(findmnt -n -T "$HF_HOME" -o FSTYPE) == nfs* ]]; then
  export HF_XET_CACHE=$root/hf-xet
  export HF_XET_HIGH_PERFORMANCE=0
  export HF_XET_RECONSTRUCTION_USE_VECTORED_WRITE=0
fi

# ---------------------------------------------------------------------------
# Terminal and pytest settings
# ---------------------------------------------------------------------------
# Keep CI log output colorized.
: "${TERM:=xterm-256color}" "${FORCE_COLOR:=1}" "${CLICOLOR_FORCE:=1}" "${PY_COLORS:=1}"
export TERM FORCE_COLOR CLICOLOR_FORCE PY_COLORS

# Fault-handler dumps stacks after 25 min; pytest-timeout kills a single test
# after 40 min (PYTEST_TIMEOUT=2400 s). Both are overridable by the pipeline.
export PYTHONFAULTHANDLER=1
export PYTEST_TIMEOUT=${PYTEST_TIMEOUT:-2400}
export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:-} \
  --color=yes \
  --durations=25 \
  --durations-min=1.0 \
  -o faulthandler_timeout=1500 \
  --timeout-method=thread"

# After its summary, a pytest process leaves without native library teardown, where it
# has crashed with SIGSEGV after every test passed (amd_ci_fast_exit.py, which the test image
# installs into site-packages so that commands setting their own PYTHONPATH still find it).
export PYTEST_ADDOPTS="$PYTEST_ADDOPTS -p amd_ci_fast_exit"

[[ $gpus == 0 ]] && export VLLM_TARGET_DEVICE=cpu

# ---------------------------------------------------------------------------
# Wheel reinstall — python_only_compile.sh path
# ---------------------------------------------------------------------------
# python_only_compile.sh reinstalls vLLM around this build's wheel, which build.sh uploads as an
# artifact of the image build step (kept out of the image: only this test needs it).
if [[ $commands == *python_only_compile.sh* ]]; then
  wheel_dir=$(mktemp -d)
  for try in 1 2 3; do
    buildkite-agent artifact download ".rocm-wheel/vllm-*.whl" "$wheel_dir" --step image-build-amd \
      && break
    ((try == 3)) && exit 1
    sleep $((try * 5))
  done
  wheels=("$wheel_dir"/.rocm-wheel/vllm-*.whl)
  [[ ${#wheels[@]} == 1 && -f ${wheels[0]} ]] \
    || { echo "Expected exactly one wheel artifact, found: ${wheels[*]}" >&2; exit 1; }
  VLLM_PRECOMPILED_WHEEL_LOCATION=${wheels[0]}
  VLLM_VERSION_OVERRIDE=$(python3 -P -c \
    'import importlib.metadata as m; print(m.version("vllm"))') || exit 1
  export VLLM_TARGET_DEVICE=rocm VLLM_VERSION_OVERRIDE VLLM_PRECOMPILED_WHEEL_LOCATION
fi

# ---------------------------------------------------------------------------
# DPX GPU partition lock
# ---------------------------------------------------------------------------
# A DPX pod exposes one render node per claimed GPU partition. Lock every
# node so a second job cannot land on any of them. One-GPU jobs still take
# the single node; 2- and 4-GPU jobs take each of theirs.
_acquire_dpx_lock() {
  local dev=(/dev/dri/renderD*)
  local device device_id
  # An unmatched glob is one literal path, and it is not a character device.
  [[ ${#dev[@]} == "$gpus" && -c ${dev[0]} ]] || {
    echo "DPX: expected exactly $gpus render device(s), found ${#dev[@]} (${dev[*]})" >&2
    return 1
  }
  for device in "${dev[@]}"; do
    [[ -c $device ]] || {
      echo "DPX: $device is not a character device" >&2
      return 1
    }
  done
  mkdir -p "$HF_HOME/.vllm-dpx-locks" || return 1
  # Global so bash does not close the locks when this function returns.
  dpx_gpu_lock_fds=()
  for device in "${dev[@]}"; do
    device_id=$(stat -Lc %t-%T "$device") || return 1
    exec {dpx_gpu_lock_fd}>>"$HF_HOME/.vllm-dpx-locks/${device_id}.lock" || return 1
    dpx_gpu_lock_fds+=("$dpx_gpu_lock_fd")
    flock -w 600 "$dpx_gpu_lock_fd" || {
      echo "DPX GPU collision on $device ($device_id)" >&2
      return 134
    }
  done
}

if [[ ${BUILDKITE_AGENT_META_DATA_QUEUE:-} == *dpx* && $gpus != 0 ]]; then
  _acquire_dpx_lock || exit
fi

# ---------------------------------------------------------------------------
# Lifecycle logging
# ---------------------------------------------------------------------------
# Structured events for infra dashboards keyed on [amd-ci-teardown].
# Usage: _teardown_log <event> [key=val ...]
_teardown_log() {
  local event=$1; shift
  printf '[amd-ci-teardown] event=%s' "$event" >&2
  (($#)) && printf ' %s' "$@" >&2
  printf '\n' >&2
}

# ---------------------------------------------------------------------------
# Diagnostics bundle (always collected on failure)
# ---------------------------------------------------------------------------
# Writes to artifacts/amd-gpu-diagnostics/<job>/diagnostics.log, which the
# pipeline's artifact_paths uploads even when the step fails.
diagnostics() {
  local d=artifacts/amd-gpu-diagnostics/$job
  mkdir -p "$d"
  {
    date
    echo "node=${VLLM_CI_K8S_NODE_NAME:-?}  pod=${VLLM_CI_K8S_POD_NAME:-?}"
    echo "--- amd-smi ---"
    timeout 10 amd-smi list
    echo "--- amd-smi process ---"
    timeout 10 amd-smi process
    echo "--- top processes by RSS ---"
    ps -eo pid,etime,rss,args --sort=-rss | head -30
    echo "--- disk / memory ---"
    df -h /tmp /dev/shm "$HF_HOME"
    free -g
    echo "--- devices ---"
    ls -l /dev/kfd /dev/dri /sys/class/kfd
    grep '^Sig' /proc/self/status
  } >"$d/diagnostics.log" 2>&1
}

# ---------------------------------------------------------------------------
# Preflight: verify imports and GPU visibility
# ---------------------------------------------------------------------------
# Pods on nodes without KFD sysfs, or with fault signals ignored or blocked, break
# tests that expect a crash; log both with the node so a bad node stands out.
echo "pod: node=${VLLM_CI_K8S_NODE_NAME:-?}" \
  "kfd_topology_nodes=$(find /sys/class/kfd/kfd/topology/nodes -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)" \
  "$(grep -E '^Sig(Blk|Ign)' /proc/self/status | tr '\t\n' '  ')"
# -P: the checkout (cwd) has a vllm/ source tree that would shadow the installed package.
python3 -P -c "import vllm, torch, transformers, ray" || exit 1

if [[ $gpus != 0 ]]; then
  echo "--- ROCm info"
  rocminfo || { diagnostics; exit 1; }
  python3 - <<EOF || { diagnostics; exit 1; }
import torch
n = torch.cuda.device_count()
assert torch.version.hip and torch.cuda.is_available() and n == $gpus, \
    f"preflight: expected $gpus ROCm GPU(s), found {n}"
EOF
fi

# Each model info cache miss costs a subprocess that imports vLLM. Fill on the job's GPU, not
# in the image: some models pick their implementation by platform.
if [[ $gpus != 0 && $commands != *python_only_compile.sh* ]]; then
  python3 -P -c "from vllm.model_executor.models.registry import ModelRegistry
ModelRegistry.fill_model_info_cache()" >/dev/null 2>&1 &
fi

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
# Scrub orchestration vars before handing control to test commands.
# (VLLM_CI_* that are test knobs are intentionally left — see tests/ci_envs.py)
unset VLLM_TEST_COMMANDS VLLM_CI_EXPECTED_GPU_COUNT VLLM_CI_DIAGNOSTICS_DIR
# AITER defaults on for CDNA3+; CI keeps it off unless a test opts in.
export VLLM_ROCM_USE_AITER="${VLLM_ROCM_USE_AITER:-0}"

echo "Test commands: $commands"
echo "--- Test log"
_teardown_log workload_started "timeout_s=${CONTAINER_TIMEOUT_S:-0}"

rc=0
if [[ ${CONTAINER_TIMEOUT_S:-0} -gt 0 ]]; then
  # timeout fires TERM, then KILL after 10 s — mirrors the old docker run path.
  # Not --foreground: the whole process group (pytest, engine workers) must stop, not just bash.
  # That group is in the background of the job's PTY, where reading the terminal stops it
  # (SIGTTIN: apt, transformers' trust_remote_code prompt), so stdin is /dev/null.
  timeout --verbose --signal=TERM --kill-after=10s \
    "${CONTAINER_TIMEOUT_S}s" bash -o pipefail -c "$commands" </dev/null || rc=$?
else
  bash -o pipefail -c "$commands" </dev/null || rc=$?
fi

[[ $rc == 5   ]] && rc=0   # pytest exit 5 = no tests collected, not a failure
[[ $rc == 124 ]] && _teardown_log deadline_exhausted \
  "configured_s=${CONTAINER_TIMEOUT_S:-0}" "status=$rc"
_teardown_log workload_finished "status=$rc"

[[ $rc != 0 ]] && diagnostics
exit $rc
