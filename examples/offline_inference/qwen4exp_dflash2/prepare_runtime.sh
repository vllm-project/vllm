#!/usr/bin/env bash
# Install the checked-out vLLM distribution and the prebuilt SM120 assets into a new environment.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
envdir=${1:?supply a new environment path on scratch}
uv=${UV:-uv}
test ! -e "$envdir/pyvenv.cfg" || { echo "Environment already exists at $envdir" >&2; exit 2; }
envdir=$(realpath -m "$envdir")
export VLLM_PRECOMPILED_WHEEL_COMMIT=$(cat "$here/reference/commit.txt")
wheel_url=$(sed -n 's/^vllm @ //p' "$here/reference/runtime.txt")
export VLLM_PRECOMPILED_WHEEL_LOCATION=${VLLM_PRECOMPILED_WHEEL_LOCATION:-$wheel_url}
export VLLM_USE_PRECOMPILED=1 VLLM_TARGET_DEVICE=cuda
fi_version=$(sed -n 's/^flashinfer-python==//p' "$here/reference/runtime.txt")
"$uv" venv --python "${Q38_PYTHON:-3.12}" "$envdir"
py="$envdir/bin/python"
runtime_index=()
if grep -qE "^torch==[0-9.]+\+cu130" "$here/reference/runtime.txt"; then
    runtime_index+=(--extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match)
fi
"$uv" pip install --python "$py" --no-deps "${runtime_index[@]}" -r "$here/reference/runtime.txt"
"$uv" pip install --python "$py" --no-deps --index-url https://flashinfer.ai/whl "flashinfer-cubin==$fi_version"
"$uv" pip install --python "$py" --no-deps --index-url https://flashinfer.ai/whl/cu130 -r "$here/reference/cuda-cache.txt"
# Install the build-system requirements into this disposable environment so the PEP 517
# build reuses the same libtorch and can consume a local base wheel offline.
"$uv" pip install --python "$py" 'setuptools>=77.0.3,<81' 'cmake>=3.26.1' 'setuptools-scm>=8' 'setuptools-rust>=1.9' wheel
cuda="$envdir/lib/python3.12/site-packages/nvidia/cu13"
test -x "$cuda/bin/nvcc" || { echo "Missing CUDA 13 nvcc at $cuda/bin/nvcc" >&2; exit 2; }
mkdir -p "$envdir/cuda_home/lib64"
for name in bin include nvvm; do ln -s "$cuda/$name" "$envdir/cuda_home/$name"; done
for lib in "$cuda"/lib/*; do ln -s "$lib" "$envdir/cuda_home/lib64/"; done
ln -sfn libcudart.so.13 "$envdir/cuda_home/lib64/libcudart.so"
export CUDA_HOME="$envdir/cuda_home" PATH="$envdir/bin:$cuda/bin:$PATH"
# The guard shared libraries and two Triton repair images used different CUDA compiler
# releases in the measured build. Keep their build packages outside the inference runtime.
if [[ -z "${Q38_NATIVE_NVCC:-}" ]]; then
    "$uv" venv --python "$py" "$envdir/native-toolchain"
    native_py="$envdir/native-toolchain/bin/python"
    "$uv" pip install --no-deps --python "$native_py" -r "$here/reference/native-toolchain.txt"
    Q38_NATIVE_NVCC="$envdir/native-toolchain/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc"
fi
test -x "$Q38_NATIVE_NVCC" || { echo "Missing native nvcc at $Q38_NATIVE_NVCC" >&2; exit 2; }
if [[ -z "${TRITON_PTXAS_BLACKWELL_PATH:-}" ]]; then
    if grep -qx 'nvidia-cuda-nvcc==13.5.37' "$here/reference/runtime.txt"; then
        TRITON_PTXAS_BLACKWELL_PATH="$cuda/bin/ptxas"
    else
        "$uv" venv --python "$py" "$envdir/repair-toolchain"
        "$uv" pip install --no-deps --python "$envdir/repair-toolchain/bin/python" nvidia-cuda-nvcc==13.5.37
        TRITON_PTXAS_BLACKWELL_PATH="$envdir/repair-toolchain/lib/python3.12/site-packages/nvidia/cu13/bin/ptxas"
    fi
fi
export TRITON_PTXAS_BLACKWELL_PATH
"$py" "$repo/csrc/qwen4exp/sm120/build.py" --out "$repo/vllm" --nvcc "${Q38_TARGET_NVCC:-$Q38_NATIVE_NVCC}" --jobs "${MAX_JOBS:-2}"
"$py" "$repo/tools/q38_ddtree/build.py" "$repo" "$envdir/tree-build" --nvcc "$Q38_NATIVE_NVCC"
cp -a "$envdir/tree-build/package/vllm/." "$repo/vllm/"
# Compute build metadata for the source checkout even on a CPU-only cross-build host.
"$uv" pip install --python "$py" --no-build-isolation --no-deps --reinstall "$repo"
(
cd "$envdir"
"$py" - "$repo" <<'PY'
import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path
import vllm

root = Path(sys.argv[1])
installed = Path(vllm.__file__).resolve().parent
assert "site-packages" in installed.parts, installed
for name in ("q38_fp4gemv.py", "sampling_params.py", "v1/worker/gpu/spec_decode/tree_dyn.py", "models/qwen4_exp/nvidia/mtp.py"):
    assert (installed/name).read_bytes() == (root/"vllm"/name).read_bytes(), name
leaf = installed/"v1/worker/gpu/spec_decode/dflash2"
manifest = json.loads((leaf/"native_ddtree_build.json").read_text())
for name, digest in manifest.items():
    path, = leaf.rglob(name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
targets = sorted(installed.glob("q38_*.cubin"))
expected = {p.with_suffix(".cubin").name for p in (root / "csrc/qwen4exp/sm120").glob("*.cu")}
assert len(expected) == 16 and "q38_ple_kv_v8.cubin" in expected
assert {p.name for p in targets} == expected and len(manifest) == 7
assert "q38_async_v8.cubin" in manifest
print("Installed vLLM checkout",metadata.version("vllm"),"package",installed)
print("Packaged",len(targets),"target kernels and",len(manifest),"verified tree images")
print("CUDA_HOME="+str(Path(sys.executable).parent.parent/"cuda_home"))
PY
)
