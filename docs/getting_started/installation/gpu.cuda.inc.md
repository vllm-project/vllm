<!-- markdownlint-disable MD041 MD051 -->
--8<-- [start:installation]

vLLM contains pre-compiled C++ and CUDA (13.0) binaries.

--8<-- [end:installation]
--8<-- [start:requirements]

- GPU: compute capability 7.5 or higher (e.g., T4, RTX20xx, A100, L4, H100, B200, etc.)
- C/C++ compiler (e.g., `gcc` and `g++`), used to compile some kernels at runtime

--8<-- [end:requirements]
--8<-- [start:set-up-using-python]

!!! note
    PyTorch installed via `conda` will statically link `NCCL` library, which can cause issues when vLLM tries to use `NCCL`. See <https://github.com/vllm-project/vllm/issues/8420> for more details.

In order to be performant, vLLM has to compile many cuda kernels. The compilation unfortunately introduces binary incompatibility with other CUDA versions and PyTorch versions, even for the same PyTorch version with different building configurations.

Therefore, it is recommended to install vLLM with a **fresh new** environment. If either you have a different CUDA version or you want to use an existing PyTorch installation, you need to build vLLM from source. See [below](#build-wheel-from-source) for more details.

--8<-- [end:set-up-using-python]
--8<-- [start:pre-built-wheels]

```bash
uv pip install vllm --torch-backend=auto
vllm download-kernels
```

??? console "pip"
    ```bash
    # Install vLLM with CUDA 13.0.
    pip install vllm --extra-index-url https://download.pytorch.org/whl/cu130
    vllm download-kernels
    ```

`vllm download-kernels` installs [FlashInfer](https://docs.flashinfer.ai/)'s
precompiled kernels for the installed FlashInfer and CUDA versions. Without them,
vLLM downloads and compiles kernels at startup, which can add several minutes on
Ampere and newer GPUs, **especially Blackwell**, and logs a warning. Run it in the
same Python environment after every vLLM install or upgrade, and in custom
container images. It does not need a GPU. The kernels are tied to the FlashInfer
version, and FlashInfer ignores kernels that do not match, so an upgrade needs
them refreshed.
With a PyTorch built for CUDA older than 12.9, only `flashinfer-cubin` is
installed, because FlashInfer does not publish `flashinfer-jit-cache` for it.
For CUDA overrides and nightly kernels, use the
[FlashInfer CLI](https://docs.flashinfer.ai/cli.html#download-kernels) directly.

We recommend leveraging `uv` to [automatically select the appropriate PyTorch index at runtime](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection) by inspecting the installed CUDA driver version via `--torch-backend=auto` (or `UV_TORCH_BACKEND=auto`). To select a specific backend (e.g., `cu132`), set `--torch-backend=cu132` (or `UV_TORCH_BACKEND=cu132`). If this doesn't work, try running `uv self update` to update `uv` first.

!!! note
    NVIDIA Blackwell GPUs (B200, GB200) require a minimum of CUDA 12.8, so make sure you are installing PyTorch wheels with at least that version. PyTorch itself offers a [dedicated interface](https://pytorch.org/get-started/locally/) to determine the appropriate pip command to run for a given target configuration.

vLLM release binaries are compiled with CUDA 13.0 and public PyTorch release versions by default. A release can also publish binaries for other CUDA versions. Each release lists its CUDA variants at `https://wheels.vllm.ai/<version>/`. For CUDA, vLLM 0.33.0 publishes only CUDA 13.0 (`cu130`) binaries.

```bash
# Install vLLM with a specific CUDA version (e.g., 13.0).
export VLLM_VERSION=$(curl -s https://pypi.org/pypi/vllm/json | jq -r .info.version)
export CUDA_VARIANT=cu130 # see https://wheels.vllm.ai/${VLLM_VERSION}/ for the variants of a release
uv pip install "vllm==${VLLM_VERSION}" \
    --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${CUDA_VARIANT}" \
    --torch-backend=${CUDA_VARIANT}
```

!!! note "CUDA 12"
    vLLM 0.32.0 is the last release with CUDA 12.9 binaries. Later releases are built for CUDA 13 and need an NVIDIA driver that supports CUDA 13. To stay on CUDA 12.9, install vLLM 0.32.0 with `VLLM_VERSION=0.32.0` and `CUDA_VARIANT=cu129` in the command above.

#### Install the latest code

LLM inference is a fast-evolving field, and the latest code may contain bug fixes, performance improvements, and new features that are not released yet. To allow users to try the latest code without waiting for the next release, vLLM provides wheels for every commit since `v0.5.3` on <https://wheels.vllm.ai/nightly>. There are multiple indices that could be used:

- `https://wheels.vllm.ai/nightly`: the default variant (CUDA with version specified in `VLLM_MAIN_CUDA_VERSION`) built with the last commit on the `main` branch. Currently it is CUDA 13.2.
- `https://wheels.vllm.ai/nightly/<variant>`: all other variants. Now this includes `cpu` and `xpu`. The default variant (`cu132`) also has a subdirectory to keep consistency. The `cu129` and `cu130` subdirectories no longer get new builds.

To install from nightly index, run:

```bash
uv pip install -U vllm \
    --torch-backend=auto \
    --extra-index-url https://wheels.vllm.ai/nightly # add variant subdirectory here if needed
```

!!! warning "`pip` caveat"

    Using `pip` to install from nightly indices is _not supported_, because `pip` combines packages from `--extra-index-url` and the default index, choosing only the latest version, which makes it difficult to install a development version prior to the released version. In contrast, `uv` gives the extra index [higher priority than the default index](https://docs.astral.sh/uv/pip/compatibility/#packages-that-exist-on-multiple-indexes).

    If you insist on using `pip`, you have to specify the full URL of the wheel file (which can be obtained from the web page).

    ```bash
    pip install -U https://wheels.vllm.ai/2f3f441f84bd5b35ec8aa9fcfffb540f107da8a7/vllm-0.23.1rc1.dev901%2Bg2f3f441f8-cp38-abi3-manylinux_2_28_x86_64.whl # current nightly build (the filename will change!)
    pip install -U https://wheels.vllm.ai/${VLLM_COMMIT}/vllm-0.23.1rc1.dev901%2Bg2f3f441f8-cp38-abi3-manylinux_2_28_x86_64.whl # from specific commit
    ```

##### Install specific revisions

If you want to access the wheels for previous commits (e.g. to bisect the behavior change, performance regression), you can specify the commit hash in the URL:

```bash
export VLLM_COMMIT=72d9c316d3f6ede485146fe5aabd4e61dbc59069 # use full commit hash from the main branch
uv pip install vllm \
    --torch-backend=auto \
    --extra-index-url https://wheels.vllm.ai/${VLLM_COMMIT} # add variant subdirectory here if needed
```

--8<-- [end:pre-built-wheels]
--8<-- [start:build-wheel-from-source]

#### Set up using Python-only build (without compilation) {#python-only-build}

If you only need to change Python code, you can build and install vLLM without compilation. Using `uv pip`'s [`--editable` flag](https://docs.astral.sh/uv/pip/packages/#editable-packages), changes you make to the code will be reflected when you run vLLM:

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
VLLM_USE_PRECOMPILED=1 uv pip install --editable . --torch-backend=auto
vllm download-kernels
```

The install command will do the following:

1. Look for the current branch in your vLLM clone.
1. Identify the corresponding base commit in the main branch.
1. Download the pre-built wheel of the base commit.
1. Use its compiled libraries and `vllm-rs` binary in the installation.

!!! note
    1. If you change C++ or kernel code, you cannot use Python-only build; otherwise you will see an import error about library not found or undefined symbol.
    2. If you rebase your dev branch, it is recommended to uninstall vllm and re-run the above command to make sure your libraries are up to date.

!!! tip "Rebuilding the Rust frontend"
If you need to recompile the `vllm-rs` Rust frontend binary, you can rebuild and install it without re-running the full pip install:

    ```bash
    ./tools/build_rust.sh          # release build
    ./tools/build_rust.sh --debug  # faster build for development
    ```

    This will install the required Rust toolchain if needed, build the binary, and place it in `vllm/vllm-rs`.

    With `VLLM_USE_RUST_FRONTEND=1`, `vllm serve` warns at startup when `rust/` in your checkout differs from the commit the packaged `vllm/vllm-rs` was built from, for example after changing `rust/` on a branch installed with `VLLM_USE_PRECOMPILED=1`. Rebuild the binary as above.

Wheels are published an hour or two after a commit lands on `main`. If the wheel for
your merge-base with upstream `main` is not available yet, the installer uses the
nearest older commit that has one, searching up to 20 commits back. It stops with an
error if compiled sources or build configuration (`csrc/`, `cmake/`, `CMakeLists.txt`,
`pyproject.toml`, `vllm/_custom_ops.py`) changed between that commit and your
merge-base, and warns if `rust/` or `setup.py` did. This is a source-level check, not
a guarantee of binary compatibility.

Setting `VLLM_PRECOMPILED_WHEEL_LOCATION` or a full SHA in
`VLLM_PRECOMPILED_WHEEL_COMMIT` skips this search and check.

There are more environment variables to control the behavior of Python-only build:

- `VLLM_PRECOMPILED_WHEEL_LOCATION`: specify the exact wheel URL or local file path of a pre-compiled wheel to use. All other logic to find the wheel will be skipped.
- `VLLM_PRECOMPILED_WHEEL_COMMIT`: override the commit to download the pre-compiled wheel from. Must be a full 40-character SHA.
- `VLLM_PRECOMPILED_WHEEL_VARIANT`: specify the variant subdirectory to use on the nightly index, e.g., `cu132`, `cpu`. If not specified, the variant is auto-detected based on your system's CUDA version (from PyTorch or nvidia-smi). You can also set `VLLM_MAIN_CUDA_VERSION` to override auto-detection.

You can find more information about vLLM's wheels in [Install the latest code](#install-the-latest-code).

!!! note
    There is a possibility that your source code may have a different commit ID compared to the latest vLLM wheel, which could potentially lead to unknown errors.
    It is recommended to use the same commit ID for the source code as the vLLM wheel you have installed. Please refer to [Install the latest code](#install-the-latest-code) for instructions on how to install a specified wheel.

#### Full build (with compilation) {#full-build}

!!! warning "CUDA Toolkit requirement"
    Building vLLM CUDA extensions from source requires CUDA Toolkit 12.8 or newer.
    Support for CUDA 12.8 is deprecated and will be removed in a future release.
    DeepGEMM, FlashMLA and DeepSelect require CUDA 12.9 or newer.

!!! note "Compiler requirement"
    Building from source requires GCC/G++ ≥ 13 ([#58158](https://github.com/vllm-project/vllm/issues/58158)).
    Ubuntu 24.04, the base of the default vLLM image, ships GCC 13 by default.

If you want to modify C++ or CUDA code, you'll need to build vLLM from source. This can take several minutes:

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
uv pip install -e . --torch-backend=auto
```

!!! note "CUDA Architecture & PTX Flags"
    vLLM normalizes CUDA architectures on a per-source basis to optimize build times and wheel sizes. Global `+PTX` requests in `TORCH_CUDA_ARCH_LIST` (e.g., `TORCH_CUDA_ARCH_LIST="8.0+PTX"`) are ignored for general extension targets; vLLM generates PTX only for specific internal kernels that require it.

    For plain or family requests, vLLM prefers a matching target declared by the kernel and can reuse a compatible family image already selected for another device in the build. For example, a kernel that declares `10.0f` can use that image for both `10.0` and `10.7`. An explicit architecture-specific request such as `10.7a` compiles compatible family code for that architecture. A plain request also retains an available plain kernel variant at the same compute capability, preserving its forward compatibility alongside specialized code.

!!! tip
    Building from source requires a lot of compilation. If you are building from source repeatedly, it's more efficient to cache the compilation results.

    For example, you can install [ccache](https://github.com/ccache/ccache) using `conda install ccache` or `apt install ccache` .
    As long as `which ccache` command can find the `ccache` binary, it will be used automatically by the build system. After the first build, subsequent builds will be much faster.

    When using `ccache` with `pip install -e .`, you should run `CCACHE_NOHASHDIR="true" pip install --no-build-isolation -e .`. This is because `pip` creates a new folder with a random name for each build, preventing `ccache` from recognizing that the same files are being built.

    [sccache](https://github.com/mozilla/sccache) works similarly to `ccache`, but has the capability to utilize caching in remote storage environments.
    The following environment variables can be set to configure the vLLM `sccache` remote: `SCCACHE_BUCKET=vllm-build-sccache SCCACHE_REGION=us-west-2 SCCACHE_S3_NO_CREDENTIALS=1`. We also recommend setting `SCCACHE_IDLE_TIMEOUT=0`.

!!! note "Faster Kernel Development"
    For frequent C++/CUDA kernel changes, after the initial `uv pip install -e .` setup, consider using the [Incremental Compilation Workflow](../../contributing/incremental_build.md) for significantly faster rebuilds of only the modified kernel code.

##### Use an existing PyTorch installation

There are scenarios where the PyTorch dependency cannot be easily installed with `uv`, for example, when building vLLM with non-default PyTorch builds (like nightly or a custom build).

To build vLLM using an existing PyTorch installation:

```bash
# install PyTorch first, either from PyPI or from source
git clone https://github.com/vllm-project/vllm.git
cd vllm
python tools/use_existing_torch.py
uv pip install -r requirements/build/cuda.txt
uv pip install --no-build-isolation -e .
```

Alternatively: if you are exclusively using `uv` to create and manage virtual environments, it has [a unique mechanism](https://docs.astral.sh/uv/concepts/projects/config/#disabling-build-isolation)
for disabling build isolation for specific packages. vLLM can leverage this mechanism to specify `torch` as the package to disable build isolation for:

```bash
# install PyTorch first, either from PyPI or from source
git clone https://github.com/vllm-project/vllm.git
cd vllm
# pip install -e . does not work directly, only uv can do this
uv pip install -e .
```

##### Use the local cutlass for compilation

Currently, before starting the build process, vLLM fetches cutlass code from GitHub. However, there may be scenarios where you want to use a local version of cutlass instead.
To achieve this, you can set the environment variable VLLM_CUTLASS_SRC_DIR to point to your local cutlass directory.

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
VLLM_CUTLASS_SRC_DIR=/path/to/cutlass uv pip install -e . --torch-backend=auto
```

##### Troubleshooting

To avoid your system being overloaded, you can limit the number of compilation jobs
to be run simultaneously, via the environment variable `MAX_JOBS`. For example:

```bash
export MAX_JOBS=6
uv pip install -e .
```

This is especially useful when you are building on less powerful machines. For example, when you use WSL it only [assigns 50% of the total memory by default](https://learn.microsoft.com/en-us/windows/wsl/wsl-config#main-wsl-settings), so using `export MAX_JOBS=1` can avoid compiling multiple files simultaneously and running out of memory.
A side effect is a much slower build process.

Additionally, if you have trouble building vLLM, we recommend using the NVIDIA PyTorch Docker image.

```bash
# Use `--ipc=host` to make sure the shared memory is large enough.
docker run \
    --gpus all \
    -it \
    --rm \
    --ipc=host nvcr.io/nvidia/pytorch:23.10-py3
```

If you don't want to use docker, it is recommended to have a full installation of CUDA Toolkit. You can download and install it from [the official website](https://developer.nvidia.com/cuda-toolkit-archive). After installation, set the environment variable `CUDA_HOME` to the installation path of CUDA Toolkit, and make sure that the `nvcc` compiler is in your `PATH`, e.g.:

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="${CUDA_HOME}/bin:$PATH"
```

Here is a sanity check to verify that the CUDA Toolkit is correctly installed:

```bash
nvcc --version # verify that nvcc is in your PATH
${CUDA_HOME}/bin/nvcc --version # verify that nvcc is in your CUDA_HOME
```

If you can't install the CUDA Toolkit system-wide, you can build with the CUDA wheels from PyPI instead. The CUDA wheels of PyTorch 2.14 depend on the `cuda-toolkit` package; add the compiler and the CCCL headers at the same version and point `CUDA_HOME` at the wheels' install directory. The wheels install libraries into `lib/` with only versioned names, while `nvcc` links from `lib64/` and CMake looks for `libcudart.so` and `libnvrtc.so`, so add those links too. For example, with PyTorch for CUDA 13.0 already installed:

```bash
CUDA_TOOLKIT_VERSION=$(python -c "import importlib.metadata as m; print(m.version('cuda-toolkit'))")
pip install "cuda-toolkit[nvcc,cccl]==${CUDA_TOOLKIT_VERSION}"
export CUDA_HOME=$(python -c "import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], 'cu13'))")
export PATH="${CUDA_HOME}/bin:$PATH"
ln -s lib "${CUDA_HOME}/lib64"
ln -s libcudart.so.13 "${CUDA_HOME}/lib/libcudart.so"
ln -s libnvrtc.so.13 "${CUDA_HOME}/lib/libnvrtc.so"
pip install -r requirements/build/cuda.txt
pip install --no-build-isolation -e .
```

The build links against `libcuda.so` from the NVIDIA driver, so run it on a machine or container where the driver is available. DeepGEMM, which is built for Hopper and newer GPUs, also needs the elfutils headers (`libdw-dev` on Debian and Ubuntu).

#### Unsupported OS build

vLLM can fully run only on Linux but for development purposes, you can still build it on other systems (for example, macOS), allowing for imports and a more convenient development environment. The binaries will not be compiled and won't work on non-Linux systems.

Simply disable the `VLLM_TARGET_DEVICE` environment variable before installing:

```bash
export VLLM_TARGET_DEVICE=empty
uv pip install -e .
```

--8<-- [end:build-wheel-from-source]
--8<-- [start:pre-built-images]

vLLM offers an official Docker image for deployment.
The image can be used to run OpenAI compatible server and is available on Docker Hub as [vllm/vllm-openai](https://hub.docker.com/r/vllm/vllm-openai/tags).

The default CUDA release images use Ubuntu 24.04. Separate `-ubuntu2404`
release tags are no longer published. Use `latest` or `v<version>` instead of
`latest-ubuntu2404` or `v<version>-ubuntu2404`; for architecture-specific tags,
use `latest-x86_64` / `latest-aarch64` or `v<version>-x86_64` /
`v<version>-aarch64`.

```bash
docker run --runtime nvidia --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    --env "HF_TOKEN=$HF_TOKEN" \
    -p 8000:8000 \
    --ipc=host \
    vllm/vllm-openai:latest \
    --model Qwen/Qwen3-0.6B
```

This image can also be used with other container engines such as [Podman](https://podman.io/).

```bash
podman run --device nvidia.com/gpu=all \
-v ~/.cache/huggingface:/root/.cache/huggingface \
--env "HF_TOKEN=$HF_TOKEN" \
-p 8000:8000 \
--ipc=host \
docker.io/vllm/vllm-openai:latest \
--model Qwen/Qwen3-0.6B
```

You can add any other [engine-args](https://docs.vllm.ai/en/latest/configuration/engine_args/) you need after the image tag (`vllm/vllm-openai:latest`).

!!! note
    You can either use the `ipc=host` flag or `--shm-size` flag to allow the
    container to access the host's shared memory. vLLM uses PyTorch, which uses shared
    memory to share data between processes under the hood, particularly for tensor parallel inference.

!!! note
    Optional dependencies are not included in order to avoid licensing issues (e.g. <https://github.com/vllm-project/vllm/issues/8030>).

    If you need to use those dependencies (having accepted the license terms),
    create a custom Dockerfile on top of the base image with an extra layer that installs them:

    ```Dockerfile
    FROM vllm/vllm-openai:v0.11.0

    # e.g. install the `audio` optional dependencies
    # NOTE: Make sure the version of vLLM matches the base image!
    RUN uv pip install --system vllm[audio]==0.11.0
    ```

!!! tip
    Some new models may only be available on the main branch of [HF Transformers](https://github.com/huggingface/transformers).

    To use the development version of `transformers`, create a custom Dockerfile on top of the base image
    with an extra layer that installs their code from source:

    ```Dockerfile
    FROM vllm/vllm-openai:latest

    RUN uv pip install --system git+https://github.com/huggingface/transformers.git
    ```

#### Running on Systems with Older CUDA Drivers

vLLM's Docker image comes with [CUDA compatibility libraries](https://docs.nvidia.com/deploy/cuda-compatibility/index.html) pre-installed. This allows you to run vLLM on systems with NVIDIA drivers that are older than the CUDA Toolkit version used in the image, but only supports select professional and datacenter NVIDIA GPUs.

For CUDA 13 images, the minimum host kernel is Linux 4.15 when running normally because CUDA 13 requires an R580 or newer driver. Compatibility mode supports R535 and R570 host drivers; R535 lowers the minimum host kernel to Linux 3.10, while R570 still requires Linux 4.15. Upgrading the container userland to Ubuntu 24.04 does not raise these driver-defined kernel requirements. See NVIDIA's [forward compatibility matrix](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html#use-the-right-cuda-forward-compatibility-package), [R535 requirements](https://download.nvidia.com/XFree86/Linux-x86_64/535.104.05/README/minimumrequirements.html), and [R580 requirements](https://download.nvidia.com/XFree86/Linux-x86_64/580.76.05/README/minimumrequirements.html).

To enable this feature, set the `VLLM_ENABLE_CUDA_COMPATIBILITY` environment variable to `1` or `true` when running the container:

```bash
docker run --runtime nvidia --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -p 8000:8000 \
    --env "HF_TOKEN=<secret>" \
    --env "VLLM_ENABLE_CUDA_COMPATIBILITY=1" \
    vllm/vllm-openai <args...>
```

This will automatically configure `LD_LIBRARY_PATH` to point to the compatibility libraries before loading PyTorch and other dependencies.

--8<-- [end:pre-built-images]
--8<-- [start:build-image-from-source]

You can build and run vLLM from source via the provided [docker/Dockerfile](https://github.com/vllm-project/vllm/blob/main/docker/Dockerfile). To build vLLM:

```bash
# optionally specifies: --build-arg max_jobs=8 --build-arg nvcc_threads=2
DOCKER_BUILDKIT=1 docker build . \
    --target vllm-openai \
    --tag vllm/vllm-openai \
    --file docker/Dockerfile
```

!!! note
    By default vLLM will build for all GPU types for widest distribution. If you are just building for the
    current GPU type, you can add `--build-arg torch_cuda_arch_list=""` to delegate architecture selection
    to PyTorch. This requires the GPU to be visible to the container build; standard Docker BuildKit builds
    do not expose it and PyTorch instead falls back to its common architecture list.

    If you are using Podman instead of Docker, you might need to disable SELinux labeling by
    adding `--security-opt label=disable` when running `podman build` command to avoid certain [existing issues](https://github.com/containers/buildah/discussions/4184).

!!! note
    If you have not changed any C++ or CUDA kernel code, you can use precompiled wheels to significantly reduce Docker build time.

    *   **Enable the feature** by adding the build argument: `--build-arg VLLM_USE_PRECOMPILED="1"`.
    *   **How it works**: By default, vLLM automatically finds the correct wheels from our [Nightly Builds](https://docs.vllm.ai/en/latest/contributing/ci/nightly_builds/) by using the merge-base commit with the upstream `main` branch.
    *   **Override commit**: To use wheels from a specific commit, provide the `--build-arg VLLM_PRECOMPILED_WHEEL_COMMIT=<commit_hash>` argument.

    For a detailed explanation, refer to the documentation on 'Set up using Python-only build (without compilation)' part in [Build wheel from source](https://docs.vllm.ai/en/latest/contributing/ci/nightly_builds/#precompiled-wheels-usage), these args are similar.

#### Building vLLM's Docker Image from Source for Arm64/aarch64

A docker container can be built for aarch64 systems such as the Nvidia Grace-Hopper and Grace-Blackwell. Using the flag `--platform "linux/arm64"` will build for arm64.

!!! note
    Multiple modules must be compiled, so this process can take a while. Recommend using `--build-arg max_jobs=` & `--build-arg nvcc_threads=`
    flags to speed up build process. However, ensure your `max_jobs` is substantially larger than `nvcc_threads` to get the most benefits.
    Keep an eye on memory usage with parallel jobs as it can be substantial (see example below).

??? console "Command"

    ```bash
    # Example of building on Nvidia GH200 server. (Memory usage: ~15GB, Build time: ~1475s / ~25 min, Image size: 6.93GB)
    DOCKER_BUILDKIT=1 docker build . \
    --file docker/Dockerfile \
    --target vllm-openai \
    --platform "linux/arm64" \
    -t vllm/vllm-gh200-openai:latest \
    --build-arg max_jobs=66 \
    --build-arg nvcc_threads=2 \
    --build-arg BUILD_BASE_IMAGE=pytorch/manylinuxaarch64-builder:cuda13.2-9f3983c9d680f3cc243dfa0524efcb881be7869e \
    --build-arg torch_cuda_arch_list="9.0 10.0+PTX"
    ```

For (G)B300, we recommend using CUDA 13, as shown in the following command.

??? console "Command"

    ```bash
    DOCKER_BUILDKIT=1 docker build \
    --build-arg CUDA_VERSION=13.2.1 \
    --build-arg BUILD_BASE_IMAGE=pytorch/manylinuxaarch64-builder:cuda13.2-9f3983c9d680f3cc243dfa0524efcb881be7869e \
    --build-arg max_jobs=256 \
    --build-arg nvcc_threads=2 \
    --build-arg torch_cuda_arch_list='9.0 10.0+PTX' \
    --platform "linux/arm64" \
    --tag vllm/vllm-gb300-openai:latest \
    --target vllm-openai \
    -f docker/Dockerfile \
    .
    ```

!!! note
    If you are building the `linux/arm64` image on a non-ARM host (e.g., an x86_64 machine), you need to ensure your system is set up for cross-compilation using QEMU. This allows your host machine to emulate ARM64 execution.

    Run the following command on your host machine to register QEMU user static handlers:

    ```bash
    docker run --rm --privileged multiarch/qemu-user-static --reset -p yes
    ```

    After setting up QEMU, you can use the `--platform "linux/arm64"` flag in your `docker build` command.

#### [Preview] Building vLLM's Docker Image from Source for NVIDIA Rubin GPU Architecture

Set `INSTALL_RUBIN_PRERELEASE=true` to enable the Rubin build path.

Triton is the version that the pinned PyTorch nightly requires
(`triton==3.9.0+gitb7ddcf86`, the Triton 3.9.0 release), installed from
PyTorch's nightly index. It lowers SM107 through LLVM's SM100 target, which
enables vLLM's default compiled mode on VR200 and R100. See the warning on
ptxas 13.5.37 below.

For `FINAL_BASE_IMAGE`, use the public, multi-arch
`nvidia/cuda:13.5.0-base-ubuntu24.04` image. Set `NCCL_VERSION` to 2.32.3 or
newer, the first NCCL release with Rubin (SM107) support.
For `BUILD_BASE_IMAGE`, use:

- `pytorch/manylinux2_28-builder:cuda13.5` for x86_64 CPUs.
- `pytorch/manylinuxaarch64-builder:cuda13.5` for ARM64/AArch64 CPUs.

`requirements/rubin-prerelease.txt` pins PyTorch's cu135 nightly. PyTorch does
not publish cu135 torchvision or torchaudio yet, so they use the cu134
nightlies of the same date. Set `CUDA_VERSION` to the final image's CUDA
version (13.5): the runtime stage installs the matching CUDA packages.

The commands below use `torch_cuda_arch_list=10.7` to build for Rubin alone.
vLLM reuses compatible SM100-family kernels and builds Rubin-specific kernels
for SM107. To build for additional GPUs, include their compute capabilities in
the same build argument.

??? console "ARM64/AArch64 build command"

    ```bash
    docker buildx build --progress=plain --load \
      --file docker/Dockerfile \
      --target vllm-openai \
      --platform "linux/arm64" \
      --tag "vllm/vllm-rubin-openai:prerelease-cu135-public-arm64" \
      --build-arg max_jobs="$(nproc)" \
      --build-arg nvcc_threads=2 \
      --build-arg RUN_WHEEL_CHECK=false \
      --build-arg INSTALL_RUBIN_PRERELEASE=true \
      --build-arg CUDA_VERSION=13.5 \
      --build-arg torch_cuda_arch_list=10.7 \
      --build-arg BUILD_BASE_IMAGE="pytorch/manylinuxaarch64-builder:cuda13.5" \
      --build-arg FINAL_BASE_IMAGE="nvidia/cuda:13.5.0-base-ubuntu24.04" \
      --build-arg NCCL_VERSION=2.32.3 \
      .
    ```

??? console "x86_64 build command"

    ```bash
    docker buildx build --progress=plain --load \
      --file docker/Dockerfile \
      --target vllm-openai \
      --platform "linux/amd64" \
      --tag "vllm/vllm-rubin-openai:prerelease-cu135-public-amd64" \
      --build-arg max_jobs="$(nproc)" \
      --build-arg nvcc_threads=2 \
      --build-arg RUN_WHEEL_CHECK=false \
      --build-arg INSTALL_RUBIN_PRERELEASE=true \
      --build-arg CUDA_VERSION=13.5 \
      --build-arg torch_cuda_arch_list=10.7 \
      --build-arg BUILD_BASE_IMAGE="pytorch/manylinux2_28-builder:cuda13.5" \
      --build-arg FINAL_BASE_IMAGE="nvidia/cuda:13.5.0-base-ubuntu24.04" \
      --build-arg NCCL_VERSION=2.32.3 \
      .
    ```

!!! note
    `RUN_WHEEL_CHECK=false` disables only the PyPI publication-size guard for
    this private staging image.

!!! warning
    Run the image on hosts with an R620 or newer driver. On older drivers the
    NVIDIA Container Toolkit loads the image's CUDA 13.5 forward-compatibility
    driver instead. On R610 hosts that driver reports no CUDA peer access
    between GPUs, so torch symmetric memory and the FlashInfer all-reduce
    fusion fall back to NCCL, and serving performance differs from a native
    R620 driver. The image's `NVIDIA_REQUIRE_CUDA` does not list R570 or R590
    drivers, so the toolkit refuses to start it on those.

!!! warning
    CUDA 13.5.0's ptxas (13.5.37) silently miscompiles some `sm_107a` code,
    which can corrupt model output on VR200 and R100. Importing FlashInfer
    points Triton at the `ptxas` on `PATH`, which in these images is that
    version. Until a fixed ptxas ships, run the image with this option, which
    keeps Triton on the `ptxas-blackwell` 13.4 that its wheel bundles:

    ```bash
    --env "TRITON_PTXAS_BLACKWELL_PATH=/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/bin/ptxas-blackwell"
    ```

    The path is for the default `PYTHON_VERSION` (3.14). Triton uses this
    ptxas for every SM90-and-newer GPU.

#### Use the custom-built vLLM Docker image**

To run vLLM with the custom-built Docker image:

```bash
docker run --runtime nvidia --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -p 8000:8000 \
    --env "HF_TOKEN=<secret>" \
    vllm/vllm-openai <args...>
```

The argument `vllm/vllm-openai` specifies the image to run, and should be replaced with the name of the custom-built image (the `-t` tag from the build command).

!!! note
    **For version 0.4.1 and 0.4.2 only** - the vLLM docker images under these versions are supposed to be run under the root user since a library under the root user's home directory, i.e. `/root/.config/vllm/nccl/cu12/libnccl.so.2.18.1` is required to be loaded during runtime. If you are running the container under a different user, you may need to first change the permissions of the library (and all the parent directories) to allow the user to access it, then run vLLM with environment variable `VLLM_NCCL_SO_PATH=/root/.config/vllm/nccl/cu12/libnccl.so.2.18.1` .

--8<-- [end:build-image-from-source]
--8<-- [start:supported-features]

See [Feature x Hardware](../../features/README.md#feature-x-hardware) compatibility matrix for feature support information.

--8<-- [end:supported-features]
