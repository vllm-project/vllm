# Expert parallel kernels

Large-scale cluster-level expert parallel, as described in the [DeepSeek-V3 Technical Report](http://arxiv.org/abs/2412.19437), is an efficient way to deploy sparse MoE models with many experts. However, such deployment requires many components beyond a normal Python package, including system package support and system driver support. It is impossible to bundle all these components into a Python package.

Here we break down the requirements in 2 steps:

1. Build and install the Python libraries ([DeepEP](https://github.com/deepseek-ai/DeepEP)). The default revision is DeepEP 2.1. The opt-in 2.6 build initializes the bundled [DeepJIT](https://github.com/deepseek-ai/DeepJIT) submodule.
2. Configure NVIDIA driver to enable IBGDA. This step requires root access, and must be done on the host machine.

Step 2 is necessary for multi-node deployment.

`install_python_libraries.sh` stages its build under `$(pwd)/ep_kernels_workspace` by default. It accepts these options:

* `--workspace <dir>`: workspace directory for the DeepEP checkout and wheels.
* `--mode <mode>`: `install` (default) or `wheel`.
* `--deepep-ref <commit>`: DeepEP commit to build. The default is a full commit hash.
* `--nvshmem-ver <ver>`: NVSHMEM version, only used by DeepEP 2.1.

## DeepEP versions

The installer selects build dependencies based on whether the checked-out
source provides `ElasticBuffer` or `EPBuffer`. Both revisions install the
same `deep_ep` package. Use separate environments or reinstall the package
when switching revisions. vLLM detects either buffer API at runtime.

### DeepEP 2.1 (default)

The default DeepEP commit is
`a56d6156febcd9976e55adc85b5155bfac9f28f8` and builds the legacy V1 kernels
with NVSHMEM. It requires:

* Linux with Python 3.8 or newer (vLLM itself requires Python 3.11 or newer)
* NVIDIA Hopper or newer GPUs
* CUDA Toolkit 12.3 or newer
* PyTorch 2.10 or newer with CUDA support
* NCCL 2.30.4 or newer
* NVSHMEM 3.3.24 or newer

### DeepEP 2.6

The opt-in DeepEP 2.6 pin is `7131f4b54a0cd354e41a879fae57830678583099`.
Its build initializes DeepJIT and skips NVSHMEM setup. It requires:

* Linux with Python 3.10 or newer
* NVIDIA Hopper or newer GPUs
* CUDA Toolkit 13.1 or newer, with support for the target GPU
* A C++20 compiler and standard library with `std::format` support
* elfutils development headers (`elfutils-devel` on RHEL or `libdw-dev` on Ubuntu)
* PyTorch 2.10 or newer with CUDA support
* NCCL 2.32.3 or newer
* NVLink for intranode communication
* RDMA networking with NCCL GIN GDAKI support for internode communication

For EFA GDA deployments, use DeepEP 2.1 with NCCL 2.31 or newer.
For a deployment within one NVLink domain, set `EP_DISABLE_GIN=1` to use the
NVLink transport.

For elfutils headers in a user-managed directory, add its `include` directory
to `CPLUS_INCLUDE_PATH` before building. If you use a separate GCC installation,
include its `libstdc++.so.6` directory in `LD_LIBRARY_PATH` when running vLLM.

The installer builds DeepEP's host extension against CUDA and NCCL. DeepJIT
compiles the GPU communication kernels for the current device at runtime, so
installation does not require a visible GPU or `TORCH_CUDA_ARCH_LIST`. Keep the
CUDA toolkit and host compiler available at runtime for DeepJIT compilation.

## NCCL version requirement for DeepEPv2

DeepEPv2 (`--all2all-backend deepep_v2`) uses the NCCL GIN (GPU-Initiated
Networking) backend. DeepEP 2.1 requires NCCL >= 2.30.4 and DeepEP 2.6
requires NCCL >= 2.32.3, both when DeepEP is built and at runtime. PyTorch
can pin an older NCCL version. The default vLLM Docker image overrides NCCL
for DeepEP 2.1.

Upgrade NCCL before running `install_python_libraries.sh`. Use
`nvidia-nccl-cu12` on CUDA 12. For a custom NCCL installation, set
`EP_NCCL_ROOT_DIR` to a directory containing `include/` and `lib/`.

**With uv** (recommended):

```bash
# Use 2.32.3 for DeepEP 2.6.
NCCL_MIN_VERSION=2.30.4
echo "nvidia-nccl-cu13>=${NCCL_MIN_VERSION}" > /tmp/nccl-override.txt
export UV_OVERRIDE=/tmp/nccl-override.txt

# All subsequent uv pip install commands will respect the override
uv pip install vllm
```

Keep `UV_OVERRIDE` set for later installs into the same environment. Without
it, any `uv pip install` that resolves PyTorch again restores the pinned NCCL.

To fix an existing environment:

```bash
# Use 2.32.3 for DeepEP 2.6.
NCCL_MIN_VERSION=2.30.4
uv pip install "nvidia-nccl-cu13>=${NCCL_MIN_VERSION}" --no-deps
```

`install_python_libraries.sh` warns when the installed NCCL is too old. If
DeepEP was built against an older NCCL, upgrade NCCL and run the script again.
When NCCL is too old at runtime, vLLM logs the reason at startup and
`deepep_v2` fails with the same message. You can check with:

```bash
python -c "from vllm.utils.import_utils import deep_ep_v2_unavailable_reason; print(deep_ep_v2_unavailable_reason() or 'deepep_v2 is available')"
```

## Usage

### Hopper

```bash
TORCH_CUDA_ARCH_LIST="9.0" bash tools/ep_kernels/install_python_libraries.sh
```

### Blackwell

```bash
TORCH_CUDA_ARCH_LIST="10.0" bash tools/ep_kernels/install_python_libraries.sh
```

To build DeepEP 2.6, append
`--deepep-ref 7131f4b54a0cd354e41a879fae57830678583099` to either command.
The installer uses the buffer API to select NVSHMEM and the NCCL requirement.
It applies the corresponding GIN barrier patch for either pinned revision.
The CUDA 13.5 symbol-parser patch applies to the default DeepEP 2.1 pin.

The Docker image builds the default DeepEP 2.1 commit. To use DeepEP 2.6,
pass `--build-arg DEEPEP_COMMIT_HASH=7131f4b54a0cd354e41a879fae57830678583099`
and `--build-arg NCCL_VERSION=2.32.3` with a CUDA 13.1 or newer toolkit.

Additional step for multi-node deployment:

```bash
sudo bash tools/ep_kernels/configure_system_drivers.sh # update-initramfs can take several minutes
sudo reboot # Reboot is required to load the new driver
```
