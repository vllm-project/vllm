# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility wrapper for FlashInfer API changes.

Users of vLLM should always import **only** these wrappers.
"""

import contextlib
import functools
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

import regex as re
import requests
import torch
from packaging.version import Version

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY

logger = init_logger(__name__)


def is_flashinfer_autotuning() -> bool:
    """Whether a FlashInfer autotune(True) context is active."""
    from flashinfer.autotuner import AutoTuner

    return AutoTuner.get().is_tuning_mode


_BF16_TUNING_DIR = (
    Path(__file__).resolve().parents[1]
    / "model_executor"
    / "layers"
    / "gemmbf16_configs"
)
_bf16_tuning_files_loaded = False
# The file that was loaded, to load it again if FlashInfer's tuner cache is cleared.
_bf16_tuning_file: Path | None = None
# (M bucket, N, K) of every GEMM the loaded tuning file has a tactic for.
_bf16_tuning_points: frozenset[tuple[int, int, int]] = frozenset()

# <model>-tp<tensor parallel size>-<architecture>.json
_BF16_TUNING_FILE_NAME = re.compile(
    r"^(?P<model>.+)-tp(?P<tp>\d+)-(?P<arch>[a-z0-9]+)\.json$"
)
# The shape of a GEMM in a tuning file key: ((M, K), (K, N), ...)
_BF16_TUNING_KEY_SHAPE = re.compile(r"\(\((\d+), (\d+)\), \((\d+), (\d+)\)")

_DATACENTER_BLACKWELL_CAPABILITIES = ((10, 0), (10, 3))
_DATACENTER_BLACKWELL_GPU_NAME = re.compile(r"NVIDIA (GB200|B200|GB300|B300)\b")

# Some FlashInfer runners put the compute capability of the GPU they were tuned on
# into the cache key: TGV as ((major, minor),), the CuTe-DSL runners as
# major * 10 + minor at the end of the key. A key made on a GB200 (10.0) is never
# found on a GB300 (10.3), and FlashInfer then runs its default tactic.
_TGV_KEY_CAPABILITY = re.compile(r"\(\((\d+), (\d+)\),\)\)$")
_CUTE_DSL_KEY_CAPABILITY = re.compile(r"(, True, )(\d+)\)\)$")


def is_flashinfer_bf16_tuning_loaded() -> bool:
    return _bf16_tuning_files_loaded


def _retarget_capability(configs: dict, capability: tuple[int, int]) -> int:
    """Rewrite the compute capability in the keys of a tuning file.

    Only the capabilities of datacenter Blackwell GPUs are replaced, in the keys of
    the runners that record it (see _TGV_KEY_CAPABILITY). Returns the number of
    keys changed.
    """
    known = {major * 10 + minor for major, minor in _DATACENTER_BLACKWELL_CAPABILITIES}

    def tgv(match: re.Match) -> str:
        if int(match[1]) * 10 + int(match[2]) not in known:
            return match[0]
        return f"(({capability[0]}, {capability[1]}),))"

    def cute_dsl(match: re.Match) -> str:
        if int(match[2]) not in known:
            return match[0]
        return f"{match[1]}{capability[0] * 10 + capability[1]}))"

    changed = 0
    for key in list(configs):
        if key.startswith("_"):
            continue
        if "'TGVRunner'" in key:
            new_key = _TGV_KEY_CAPABILITY.sub(tgv, key)
        elif "'CuteDSL" in key:
            new_key = _CUTE_DSL_KEY_CAPABILITY.sub(cute_dsl, key)
        else:
            continue
        if new_key != key:
            configs[new_key] = configs.pop(key)
            changed += 1
    return changed


def _bf16_tuning_path_for_this_gpu(file: Path, workdir: Path) -> Path:
    """Return the file FlashInfer should load for the current GPU.

    Only the GPU name of a tuning file is checked. Every other metadata field
    (library versions) is replaced with the wildcard "*" in a copy of the file,
    which FlashInfer never reports as a mismatch.

    FlashInfer ignores a tuning file whose recorded GPU name differs from the
    current device. A file tuned on any datacenter Blackwell GPU (GB200, B200,
    GB300, B300) is meant for all of them, so on such a GPU the copy records the
    current name, and the compute capability that some runners record in their
    keys (10.0 on GB200 and B200, 10.3 on GB300 and B300) is changed to the current
    one, as FlashInfer would not find those entries otherwise. Consumer Blackwell
    and other architectures keep the recorded name and are rejected by FlashInfer
    as before.
    """
    with open(file) as f:
        configs = json.load(f)
    metadata = configs.get("_metadata")
    if not isinstance(metadata, dict):
        return file
    saved = metadata.get("gpu")
    for key in metadata:
        if key != "gpu":
            metadata[key] = "*"
    if (
        isinstance(saved, str)
        and _DATACENTER_BLACKWELL_GPU_NAME.match(saved)
        and tuple(torch.cuda.get_device_capability())
        in _DATACENTER_BLACKWELL_CAPABILITIES
    ):
        metadata["gpu"] = torch.cuda.get_device_name()
        retargeted = _retarget_capability(
            configs, tuple(torch.cuda.get_device_capability())
        )
        if retargeted:
            logger.info(
                "Changed the compute capability in %d keys of %s to %s",
                retargeted,
                file.name,
                tuple(torch.cuda.get_device_capability()),
            )
    path = workdir / file.name
    with open(path, "w") as f:
        json.dump(configs, f)
    logger.info(
        "Using FlashInfer tuning file %s (%s) on %s",
        file.name,
        saved,
        metadata.get("gpu"),
    )
    return path


def _bf16_tuning_arch_matches(arch: str) -> bool:
    """Whether a tuning file of this architecture suits the current GPU."""
    if arch == "blackwell":
        return (
            current_platform.is_cuda()
            and tuple(torch.cuda.get_device_capability())
            in _DATACENTER_BLACKWELL_CAPABILITIES
        )
    return False


def _bf16_tuning_model_matches(file_model: str, name: str) -> bool:
    """Whether a model name is the one a tuning file was made for.

    A tuning file is named after the last component of the hub id. Checkpoints
    derived from that model (-FP8, -NVFP4, -Instruct, ...) share its BF16 GEMM
    shapes, so a name that continues the file's model after "-", "_" or "." also
    matches. The name may be a hub id, a local path or a served model name.

    With HF_HUB_OFFLINE=1 the model is a Hugging Face cache snapshot,
    .../models--<org>--<model>/snapshots/<revision>, whose last component is
    the revision: the model is then taken from the repository directory.
    """
    parts = name.rstrip("/").split("/")
    if (
        len(parts) >= 3
        and parts[-2] == "snapshots"
        and parts[-3].startswith("models--")
    ):
        name = parts[-3].split("--", 2)[-1].lower()
    else:
        name = parts[-1].lower()
    model = file_model.lower()
    return name == model or (name.startswith(model) and name[len(model)] in "-_.")


def find_flashinfer_bf16_tuning_file(
    model_names: tuple[str, ...], tp_size: int
) -> Path | None:
    """Return the tuning file for a model, TP size and the current GPU, if any.

    Files are named <model>-tp<tp size>-<architecture>.json. When several files
    match, the one for the longest model name wins.
    """
    best: Path | None = None
    best_length = -1
    for file in sorted(_BF16_TUNING_DIR.glob("*.json")):
        parsed = _BF16_TUNING_FILE_NAME.match(file.name)
        if (
            parsed is None
            or int(parsed["tp"]) != tp_size
            or not _bf16_tuning_arch_matches(parsed["arch"])
        ):
            continue
        model = parsed["model"]
        if len(model) > best_length and any(
            _bf16_tuning_model_matches(model, name) for name in model_names
        ):
            best, best_length = file, len(model)
    return best


# The tuning file found for the model that could not be used (unreadable, or
# rejected by FlashInfer), or None: a missing file is expected for many models,
# an unusable one is a problem the user should hear about.
_bf16_unusable_tuning_file: Path | None = None


def flashinfer_bf16_unusable_tuning_file() -> Path | None:
    return _bf16_unusable_tuning_file


@functools.cache
def load_flashinfer_bf16_tuning(model_names: tuple[str, ...], tp_size: int) -> bool:
    """Load the FlashInfer tuning file for a model, TP size and the current GPU.

    Returns whether a file was loaded. Without one, FlashInfer has no tactics for
    this model and the BF16 GEMMs should stay on torch.
    """
    global _bf16_unusable_tuning_file
    _bf16_unusable_tuning_file = None
    file = find_flashinfer_bf16_tuning_file(model_names, tp_size)
    if file is None:
        logger.info(
            "No FlashInfer BF16 tuning file for model %s with TP%d on this GPU in %s",
            model_names[0] if model_names else "?",
            tp_size,
            _BF16_TUNING_DIR,
        )
        return False
    if not _flashinfer_keys_tuning_buckets():
        logger.warning(
            "FlashInfer's autotune(tuning_buckets=...) does not make every listed "
            "size a cache key of its own (flashinfer-ai/flashinfer#10475), which "
            "the tuning file %s needs: its M buckets would not be looked up.",
            file,
        )
        _bf16_unusable_tuning_file = file
        return False
    from flashinfer.autotuner import AutoTuner

    try:
        with open(file) as f:
            points = frozenset(
                (int(m.group(1)), int(m.group(4)), int(m.group(2)))
                for key in json.load(f)
                if (m := _BF16_TUNING_KEY_SHAPE.search(key))
                and m.group(2) == m.group(3)
            )
        with tempfile.TemporaryDirectory() as workdir:
            path = _bf16_tuning_path_for_this_gpu(file, Path(workdir))
            loaded = bool(AutoTuner.get().load_configs(str(path)))
    except Exception as e:
        logger.warning("Cannot load FlashInfer tuning file %s: %s", file, e)
        _bf16_unusable_tuning_file = file
        return False
    if not loaded:
        logger.warning("FlashInfer rejected the tuning file %s", file)
        _bf16_unusable_tuning_file = file
        return False
    global _bf16_tuning_files_loaded, _bf16_tuning_file, _bf16_tuning_points
    _bf16_tuning_files_loaded = True
    _bf16_tuning_file = file
    _bf16_tuning_points = points
    logger.info(
        "Loaded FlashInfer BF16 tuning file %s with %d GEMM shapes (%d M buckets)",
        file.name,
        len({(n, k) for _, n, k in points}),
        len(points),
    )
    return True


def reload_flashinfer_bf16_tuning() -> None:
    """Load the BF16 tuning file again after FlashInfer's tuner cache was cleared.

    AutoTuner.clear_cache() drops the loaded tactics together with everything
    else. If they cannot be restored, no BF16 GEMM may use FlashInfer: it would
    run a default tactic, and the autotune warmup skips bf16 GEMMs as long as a
    tuning file counts as loaded.
    """
    global _bf16_tuning_files_loaded, _bf16_tuning_points
    file = _bf16_tuning_file
    if file is None or not _bf16_tuning_files_loaded:
        return
    from flashinfer.autotuner import AutoTuner

    try:
        with tempfile.TemporaryDirectory() as workdir:
            path = _bf16_tuning_path_for_this_gpu(file, Path(workdir))
            loaded = bool(AutoTuner.get().load_configs(str(path)))
    except Exception as e:
        logger.warning("Cannot load FlashInfer tuning file %s again: %s", file, e)
        loaded = False
    if loaded:
        logger.info("Loaded FlashInfer BF16 tuning file %s again", file.name)
        return
    _bf16_tuning_files_loaded = False
    _bf16_tuning_points = frozenset()


def load_flashinfer_bf16_tuning_for_current_model() -> bool:
    """load_flashinfer_bf16_tuning() for the model and TP size of the vLLM config."""
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or vllm_config.model_config is None:
        return False
    model_config = vllm_config.model_config
    names = [model_config.model]
    served = getattr(model_config, "served_model_name", None)
    if isinstance(served, str):
        names.append(served)
    elif served:
        names.extend(served)
    name_or_path = getattr(model_config.hf_config, "_name_or_path", None)
    if name_or_path:
        names.append(str(name_or_path))
    return load_flashinfer_bf16_tuning(
        tuple(dict.fromkeys(name for name in names if name)),
        vllm_config.parallel_config.tensor_parallel_size,
    )


# M values (CUDA graph capture sizes) at which FlashInfer's bf16 GEMM autotuner
# profiles and looks up tactics. None means FlashInfer's default buckets.
_bf16_gemm_tuning_buckets: tuple[int, ...] | None = None
# Largest CUDA graph capture size; None without CUDA graphs.
_bf16_max_cuda_graph_m: int | None = None


def init_flashinfer_bf16_tuning_buckets() -> None:
    """Remember capture sizes and max_num_batched_tokens as bf16 GEMM buckets.

    Called while the vLLM config is set (dispatch at model init), because the
    config is not guaranteed to be available when the GEMM runs.
    """
    global _bf16_gemm_tuning_buckets, _bf16_max_cuda_graph_m
    from vllm.config import get_current_vllm_config_or_none

    _bf16_gemm_tuning_buckets = None
    _bf16_max_cuda_graph_m = None
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return
    sizes = vllm_config.compilation_config.cudagraph_capture_sizes
    if not sizes:
        return
    buckets = set(sizes)
    buckets.add(vllm_config.scheduler_config.max_num_batched_tokens)
    _bf16_gemm_tuning_buckets = tuple(sorted(buckets))
    _bf16_max_cuda_graph_m = max(sizes)


def is_flashinfer_bf16_gemm_outside_cuda_graphs(m: int) -> bool:
    """Whether a bf16 GEMM with m rows runs outside the CUDA graphs.

    A step with more tokens than the largest capture size runs eagerly, and an
    eager FlashInfer GEMM costs several times more CPU time than torch's (its
    tactic lookup and dispatch run on every call). On Qwen3.8-Flash-Next TP2
    that made the GPUs wait for the CPU in such steps (-18% throughput at
    concurrency 128 on GB300), while at these M the tuned FlashInfer kernels are
    within 2% of cuBLAS. Such GEMMs stay on torch.
    """
    return _bf16_max_cuda_graph_m is not None and m > _bf16_max_cuda_graph_m


@functools.cache
def _flashinfer_keys_tuning_buckets() -> bool:
    """Whether FlashInfer's autotune(tuning_buckets=...) makes every listed size a
    cache key of its own, as the tuning files need (flashinfer-ai/flashinfer#10475).

    With flashinfer-ai/flashinfer#8545 an op keeps its own bucket mapper inside
    the context, so a listed size off its grid shares a key with a neighbour:
    here 20 maps to 32 instead of 24. Checked once on a TuningConfig, without
    running a kernel.
    """
    try:
        from flashinfer.autotuner import AutoTuner, DynamicTensorSpec, TuningConfig

        config = TuningConfig(
            dynamic_tensor_specs=(
                DynamicTensorSpec(
                    input_idx=(0,),
                    dim_idx=(0,),
                    gen_tuning_buckets=(16, 32),
                    map_to_tuning_buckets=lambda m: 16 if m <= 16 else 32,
                ),
            )
        )
        with autotune(tune_mode=False, tuning_buckets=(16, 24, 32), round_up=True):
            mapper = AutoTuner.get().get_effective_map_to_tuning_buckets(config)
            return mapper(20) == 24 and mapper(24) == 24
    except Exception as e:
        logger.debug("FlashInfer tuning bucket check failed: %s", e)
        return False


def _bf16_autotune_context():
    """The FlashInfer autotune() context of a bf16 GEMM lookup.

    The tuning buckets of init_flashinfer_bf16_tuning_buckets() are the cache keys,
    as in the tuning files written by tools/tune_flashinfer_bf16_gemm.py;
    round_up=True maps an M that is not a bucket to the next one. tune_mode=False
    does not end an enclosing autotune(True): tuning mode is reference-counted.

    A FlashInfer that keeps the op's own bucket mapping in this context (see
    _flashinfer_keys_tuning_buckets()) runs the flashinfer_cutedsl and
    flashinfer_cudnn backends with that mapping, and no tuning file is loaded
    then (load_flashinfer_bf16_tuning()).
    """
    return autotune(
        tune_mode=False,
        tuning_buckets=_bf16_gemm_tuning_buckets,
        round_up=True,
    )


def _bf16_lookup_bucket(m: int) -> int | None:
    """The M bucket FlashInfer looks up a bf16 GEMM with m rows in.

    With the buckets of init_flashinfer_bf16_tuning_buckets(), which
    _bf16_autotune_context() makes the cache keys, FlashInfer rounds m up to the
    smallest bucket that is not below it (the largest one if m is above all of
    them). Without them it uses its own default mapping.
    """
    buckets = _bf16_gemm_tuning_buckets
    if buckets is not None:
        return next((b for b in buckets if b >= m), buckets[-1])
    try:
        from flashinfer.fused_moe.utils import map_to_hybrid_bucket_uncapped
    except ImportError:
        return None
    return map_to_hybrid_bucket_uncapped(m)


def is_flashinfer_bf16_gemm_tuned(m: int, n: int, k: int) -> bool:
    """Whether the loaded tuning file has a tactic for an m x k by k x n GEMM.

    FlashInfer looks a GEMM up by its M bucket, N and K. For one that is missing
    (a CUDA graph capture size the file was not tuned for, say) it would run a
    default tactic, and nothing tunes it because the autotune warmup skips bf16
    GEMMs once a tuning file is loaded. Such a GEMM should stay on torch.
    """
    bucket = _bf16_lookup_bucket(m)
    return bucket is not None and (bucket, n, k) in _bf16_tuning_points


def _flashinfer_bf16_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
    pdl: bool,
    backend: str,
) -> torch.Tensor:
    from flashinfer import mm_bf16

    def _mm() -> torch.Tensor:
        return mm_bf16(
            a,
            b,
            bias=bias,
            pdl=pdl,
            out_dtype=torch.bfloat16,
            backend=backend,
        )

    if _bf16_gemm_tuning_buckets is None:
        return _mm()
    # autotune()'s bucket override is global to its context, so scope it to
    # this call to keep other FlashInfer ops (MoE, fp4, ...) on their own
    # buckets and mapping.
    with _bf16_autotune_context():
        return _mm()


_warned_bf16_points: set[tuple[int, int, int]] = set()
_warned_bf16_misses: set[tuple[int, int]] = set()


def warn_flashinfer_bf16_untuned(m: int, n: int, k: int) -> None:
    """Warn that a GEMM is not in the tuning file and runs on torch linear.

    A shape (N, K) that the file does not have at all is reported once, however
    many M buckets it is called with (CUDA graph capture alone visits dozens).
    A shape the file has, but not for this M bucket, is reported once per
    (M bucket, N, K).
    """
    bucket = _bf16_lookup_bucket(m) or m
    point = (bucket, n, k)
    shape_point = (0, n, k)
    if point in _warned_bf16_points or shape_point in _warned_bf16_points:
        return
    if any(p[1:] == (n, k) for p in _bf16_tuning_points):
        _warned_bf16_points.add(point)
        logger.warning(
            "FlashInfer BF16 tuning file has no entry for M bucket %d, N=%d, K=%d "
            "(M=%d): this GEMM runs on torch linear. The same shape is not "
            "reported again.",
            *point,
            m,
        )
    else:
        _warned_bf16_points.add(shape_point)
        logger.warning(
            "FlashInfer BF16 tuning file has no entry for N=%d, K=%d at any M "
            "(first seen at M=%d): GEMMs of this shape run on torch linear. The "
            "same shape is not reported again.",
            n,
            k,
            m,
        )


def _flashinfer_autotuner_stats():
    try:
        from flashinfer.autotuner import AutoTuner

        return AutoTuner.get().stats
    except Exception:
        return None


def flashinfer_bf16_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
    pdl: bool,
    backend: str,
) -> torch.Tensor:
    """_flashinfer_bf16_mm, warning when FlashInfer finds no tuned tactic.

    The tuning file covers the shape (the caller checked), yet FlashInfer may not
    find the entry, for example when the file was made by a different FlashInfer
    version and its op names or keys differ. FlashInfer then silently runs its
    default tactic. A miss shows up in FlashInfer's AutoTuner statistics (they
    are only filled by FlashInfer versions that count inference-time misses).
    """
    stats = _flashinfer_autotuner_stats() if _bf16_tuning_files_loaded else None
    misses = getattr(stats, "cache_misses", None)
    out = _flashinfer_bf16_mm(a, b, bias, pdl, backend)
    if stats is not None and misses is not None and stats.cache_misses > misses:
        k = a.shape[-1]
        m = a.numel() // k
        bucket = _bf16_lookup_bucket(m) or m
        shape = (b.shape[-1], k)
        if shape not in _warned_bf16_misses:
            _warned_bf16_misses.add(shape)
            logger.warning(
                "FlashInfer found no tuned tactic for a BF16 GEMM with N=%d, "
                "K=%d (first seen at M bucket %d) although a tuning file is "
                "loaded: it ran its default tactic. The file may have been made "
                "with a different FlashInfer version. Other M buckets of this "
                "shape are not reported (VLLM_LOGGING_LEVEL=DEBUG shows them).",
                *shape,
                bucket,
            )
        else:
            logger.debug(
                "FlashInfer ran its default tactic for a BF16 GEMM with M bucket "
                "%d, N=%d, K=%d.",
                bucket,
                *shape,
            )
    return out


# (FlashInfer backend, pdl) of the BF16 GEMMs that dispatch_unquantized_gemm sent to
# FlashInfer, for warmup_flashinfer_bf16_gemms().
_bf16_warmup_call: tuple[str, bool] | None = None


def register_flashinfer_bf16_warmup(backend: str, pdl: bool) -> None:
    """Remember how the model calls FlashInfer's BF16 GEMM, for the warmup."""
    global _bf16_warmup_call
    _bf16_warmup_call = (backend, pdl)


@torch.inference_mode()
def warmup_flashinfer_bf16_gemms(device: torch.device | str) -> int:
    """Run every GEMM of the loaded BF16 tuning file once.

    A process pays for the first call of every (M bucket, N, K) it sees: about
    25 ms each, up to 1-2 s for some cuDNN and CuTe-DSL tactics. Nothing of it is
    cached on disk (the tuning file only picks the tactic), so a server would pay
    it in the first requests that reach a bucket the CUDA graph capture did not
    run. Running the GEMMs of the file here moves that to startup.

    The inputs are zeros, one weight per (N, K) at a time. A point that does not
    fit in memory is skipped, and so is one above the CUDA graph capture sizes,
    which runs on torch. Returns the number of GEMMs run.
    """
    if _bf16_warmup_call is None or not _bf16_tuning_files_loaded:
        return 0
    backend, pdl = _bf16_warmup_call
    m_by_shape: dict[tuple[int, int], list[int]] = {}
    for m, n, k in sorted(_bf16_tuning_points):
        if not is_flashinfer_bf16_gemm_outside_cuda_graphs(m):
            m_by_shape.setdefault((n, k), []).append(m)

    done = skipped = 0
    for (n, k), ms in sorted(m_by_shape.items()):
        try:
            weight = torch.zeros(n, k, dtype=torch.bfloat16, device=device)
            x = torch.zeros(max(ms), k, dtype=torch.bfloat16, device=device)
        except torch.OutOfMemoryError:
            skipped += len(ms)
            continue
        for m in ms:
            try:
                _flashinfer_bf16_mm(x[:m], weight.t(), None, pdl, backend)
            except torch.OutOfMemoryError:
                skipped += 1
            else:
                done += 1
        del weight, x
    torch.accelerator.synchronize()
    if skipped:
        logger.warning(
            "FlashInfer BF16 GEMM warmup skipped %d of %d GEMMs: out of memory.",
            skipped,
            done + skipped,
        )
    return done


# This is the storage path for the cubins, it can be replaced
# with a local path for testing.
# Referenced from https://github.com/flashinfer-ai/flashinfer/blob/0c9a92c3d9a7e043ab6f3f7b2273269caf6ab044/flashinfer/jit/cubin_loader.py#L35
FLASHINFER_CUBINS_REPOSITORY = os.environ.get(
    "FLASHINFER_CUBINS_REPOSITORY",
    "https://edge.urm.nvidia.com/artifactory/sw-kernelinferencelibrary-public-generic-local/",  # noqa: E501
)

_DEFAULT_CUDA_HOME = "/usr/local/cuda"


def _flashinfer_nvcc_path() -> str | None:
    """Return the nvcc FlashInfer's JIT would run, or None if it is missing.

    Mirrors `flashinfer.jit.cpp_ext.get_cuda_path()` without importing
    FlashInfer, whose import initializes CUDA.
    """
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not cuda_home:
        nvcc = shutil.which("nvcc")
        cuda_home = (
            os.path.dirname(os.path.dirname(nvcc)) if nvcc else _DEFAULT_CUDA_HOME
        )
    return shutil.which(os.path.join(cuda_home, "bin", "nvcc"))


@functools.cache
def has_flashinfer_cubin() -> bool:
    """Return `True` if flashinfer-cubin package is available."""
    if envs.VLLM_HAS_FLASHINFER_CUBIN:
        return True
    if importlib.util.find_spec("flashinfer_cubin") is not None:
        return True
    logger.debug_once("flashinfer-cubin package was not found")
    return False


@functools.cache
def has_flashinfer() -> bool:
    """Return `True` if flashinfer-python package is available."""
    # Use find_spec to check if the module exists without importing it
    # This avoids potential CUDA initialization side effects
    if importlib.util.find_spec("flashinfer") is None:
        logger.debug_once("FlashInfer unavailable since package was not found")
        return False
    # FlashInfer's JIT runs nvcc and `ninja` (from PATH).
    if not has_flashinfer_cubin() and (
        _flashinfer_nvcc_path() is None or shutil.which("ninja") is None
    ):
        logger.warning_once(
            "FlashInfer kernels are disabled: flashinfer-cubin is not installed "
            "and nvcc (CUDA_HOME, CUDA_PATH, PATH or /usr/local/cuda) or ninja "
            "(PATH) is missing. Set CUDA_HOME to a CUDA toolkit and put ninja on "
            "PATH, or run `vllm download-kernels`."
        )
        return False
    return True


def _installed_version(distribution: str) -> str | None:
    try:
        return Version(importlib.metadata.version(distribution)).public
    except importlib.metadata.PackageNotFoundError:
        return None


def has_flashinfer_jit_cache_wheels() -> bool:
    """Return whether FlashInfer publishes flashinfer-jit-cache for the installed
    PyTorch's CUDA version, which it does from CUDA 12.9."""
    cuda_version = torch.version.cuda
    return cuda_version is not None and Version(cuda_version) >= Version("12.9")


def warn_if_flashinfer_kernels_missing() -> None:
    """Warn on Ampere and newer GPUs when FlashInfer's precompiled kernels are
    missing or were installed for another FlashInfer version."""
    if not (
        current_platform.is_cuda()
        and current_platform.has_device_capability(80)
        and has_flashinfer()
    ):
        return
    flashinfer_version = _installed_version("flashinfer-python")
    packages = []
    cubin_supports_gpu = current_platform.has_device_capability(90)
    if cubin_supports_gpu and not envs.VLLM_HAS_FLASHINFER_CUBIN:
        packages.append("flashinfer-cubin")
    if has_flashinfer_jit_cache_wheels():
        packages.append("flashinfer-jit-cache")
    installed = {name: _installed_version(name) for name in packages}
    if flashinfer_version is None or all(
        version == flashinfer_version for version in installed.values()
    ):
        return
    logger.warning_once(
        "FlashInfer's precompiled kernels are missing or do not match "
        "flashinfer-python %s (%s). FlashInfer then downloads and compiles "
        "kernels at startup, which can take several minutes, or fails to import "
        "mismatched ones. Run `vllm download-kernels` in this Python environment "
        "to install them.",
        flashinfer_version,
        ", ".join(
            f"{name} {version or 'not installed'}"
            for name, version in installed.items()
        ),
    )


@functools.cache
def has_flashinfer_bf16_gemm() -> bool:
    """Return whether FlashInfer exposes the BF16 dense GEMM API."""
    if not has_flashinfer():
        return False
    mod = _get_submodule("flashinfer")
    return mod is not None and callable(getattr(mod, "mm_bf16", None))


@functools.cache
def has_flashinfer_concat_mla_kv_quant_fp8() -> bool:
    """Return whether FlashInfer exposes the MLA K/V pack + fp8 cast API."""
    if not has_flashinfer():
        return False
    mod = _get_submodule("flashinfer")
    return mod is not None and callable(getattr(mod, "concat_mla_kv_quant_fp8", None))


@functools.cache
def is_flashinfer_bf16_gemm_supported(
    backend: str,
    compute_capability: int | None = None,
) -> bool:
    """Return whether an exact FlashInfer BF16 backend is available."""
    if not current_platform.is_cuda() or not has_flashinfer_bf16_gemm():
        return False

    mod = _get_submodule("flashinfer")
    mm_bf16 = getattr(mod, "mm_bf16", None) if mod is not None else None
    backend_supported = getattr(mm_bf16, "is_backend_supported", None)
    if not callable(backend_supported):
        return False

    if compute_capability is None:
        device_capability = current_platform.get_device_capability()
        if device_capability is None:
            return False
        compute_capability = device_capability.to_int()

    try:
        return bool(backend_supported(backend, compute_capability))
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
        return False


@functools.cache
def is_flashinfer_cutedsl_bf16_gemm_supported() -> bool:
    """Return whether the CuTeDSL BF16 dense GEMM backend is available."""
    if not is_flashinfer_bf16_gemm_supported("cute-dsl"):
        return False
    try:
        from flashinfer.cute_dsl.utils import is_cute_dsl_available
        from flashinfer.utils import is_sm100a_supported
    except (ImportError, ModuleNotFoundError):
        return False
    try:
        return is_cute_dsl_available() and is_sm100a_supported(torch.device("cuda"))
    except (RuntimeError, TypeError, ValueError):
        return False


@functools.cache
def is_flashinfer_auto_bf16_gemm_supported() -> bool:
    """Return whether FlashInfer mm_bf16(backend="auto") is available.

    mm_bf16.is_backend_supported() only knows concrete backends, so require one
    of them to support the device. "auto" runs FlashInfer's SM100 dispatcher.
    """
    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and has_flashinfer_bf16_gemm()
    ):
        return False
    capability = current_platform.get_device_capability()
    if capability is None:
        return False
    from flashinfer import mm_bf16

    try:
        return bool(mm_bf16.is_compute_capability_supported(capability.to_int()))
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def _missing(*_: Any, **__: Any) -> NoReturn:
    """Placeholder for unavailable FlashInfer backend."""
    raise RuntimeError(
        "FlashInfer backend is not available. Please install the package "
        "to enable FlashInfer kernels: "
        "https://github.com/flashinfer-ai/flashinfer"
    )


def _missing_sparse_mla(*_: Any, **__: Any) -> NoReturn:
    raise RuntimeError(
        "FlashInfer sparse MLA decode APIs are not available. "
        "Install a FlashInfer build that includes sparse MLA decode support."
    )


def _get_submodule(module_name: str) -> Any | None:
    """Safely import a submodule and return it, or None if not available."""
    try:
        return importlib.import_module(module_name)
    except (ImportError, ModuleNotFoundError):
        return None


# General lazy import wrapper
def _lazy_import_wrapper(
    module_name: str, attr_name: str, fallback_fn: Callable[..., Any] = _missing
):
    """Create a lazy import wrapper for a specific function."""

    @functools.cache
    def _get_impl():
        if not has_flashinfer():
            return None
        mod = _get_submodule(module_name)
        return getattr(mod, attr_name, None) if mod else None

    def wrapper(*args, **kwargs):
        impl = _get_impl()
        if impl is None:
            return fallback_fn(*args, **kwargs)
        return impl(*args, **kwargs)

    return wrapper


def pin_host_range_buf(length: int) -> None:
    """Pin flashinfer's cached host-side arange buffer covering `length`.

    flashinfer's decode plan() builds its host qo_indptr from the cached
    `_get_range_buf` entry and copies it to the GPU with non_blocking=True on
    every call; the cache entry is unpinned, so the copy silently blocks the
    host. Replace the entry with a pinned copy so the copies stay async.
    """
    if not PIN_MEMORY:
        return
    mod = _get_submodule("flashinfer.utils")
    if mod is None:
        return
    get_range_buf = getattr(mod, "_get_range_buf", None)
    cache_buf = getattr(mod, "_cache_buf", None)
    ceil_pow2 = getattr(mod, "_ceil_pow2", None)
    if get_range_buf is None or cache_buf is None or ceil_pow2 is None:
        return
    get_range_buf(length, "cpu")  # Ensure the cache entry exists.
    key = (f"range_{ceil_pow2(length)}", "cpu")
    buf = cache_buf[key]
    if not buf.is_pinned():
        cache_buf[key] = buf.pin_memory()


# Create lazy wrappers for each function
flashinfer_trtllm_bf16_moe = _lazy_import_wrapper(
    "flashinfer.fused_moe", "trtllm_bf16_moe"
)
flashinfer_trtllm_fp8_block_scale_moe = _lazy_import_wrapper(
    "flashinfer.fused_moe", "trtllm_fp8_block_scale_moe"
)
flashinfer_trtllm_fp8_per_tensor_scale_moe = _lazy_import_wrapper(
    "flashinfer.fused_moe", "trtllm_fp8_per_tensor_scale_moe"
)
flashinfer_cutlass_fused_moe = _lazy_import_wrapper(
    "flashinfer.fused_moe", "cutlass_fused_moe"
)
flashinfer_cutedsl_grouped_gemm_nt_masked = _lazy_import_wrapper(
    "flashinfer.cute_dsl.blockscaled_gemm", "grouped_gemm_nt_masked"
)
flashinfer_prepare_bf16_fp4_weights = _lazy_import_wrapper(
    "flashinfer.gemm", "prepare_bf16_fp4_weights"
)
flashinfer_fp4_quantize = _lazy_import_wrapper("flashinfer", "fp4_quantize")
flashinfer_mxfp4_quantize = _lazy_import_wrapper("flashinfer", "mxfp4_quantize")
nvfp4_batched_quantize = _lazy_import_wrapper("flashinfer", "nvfp4_batched_quantize")
silu_and_mul_scaled_nvfp4_experts_quantize = _lazy_import_wrapper(
    "flashinfer", "silu_and_mul_scaled_nvfp4_experts_quantize"
)
scaled_fp4_grouped_quantize = _lazy_import_wrapper(
    "flashinfer", "scaled_fp4_grouped_quantize"
)
mxfp8_grouped_quantize = _lazy_import_wrapper("flashinfer", "mxfp8_grouped_quantize")
silu_and_mul_mxfp8_experts_quantize = _lazy_import_wrapper(
    "flashinfer", "silu_and_mul_mxfp8_experts_quantize"
)
nvfp4_block_scale_interleave = _lazy_import_wrapper(
    "flashinfer.fp4_quantization", "block_scale_interleave"
)
flashinfer_cute_dsl_fused_moe_nvfp4 = _lazy_import_wrapper(
    "flashinfer", "cute_dsl_fused_moe_nvfp4"
)
flashinfer_cute_dsl_fused_moe_bf16 = _lazy_import_wrapper(
    "flashinfer", "cute_dsl_fused_moe_bf16"
)
flashinfer_convert_sf_to_mma_layout = _lazy_import_wrapper(
    "flashinfer.cute_dsl.utils", "convert_sf_to_mma_layout"
)
flashinfer_b12x_fused_moe = _lazy_import_wrapper(
    "flashinfer.fused_moe", "b12x_fused_moe"
)
flashinfer_get_hybrid_num_tokens_buckets = _lazy_import_wrapper(
    "flashinfer.fused_moe.utils", "get_hybrid_num_tokens_buckets"
)
trtllm_fp4_block_scale_moe = _lazy_import_wrapper(
    "flashinfer", "trtllm_fp4_block_scale_moe"
)
flashinfer_trtllm_batch_decode_with_kv_cache_mla = _lazy_import_wrapper(
    "flashinfer.decode",
    "trtllm_batch_decode_with_kv_cache_mla",
    fallback_fn=_missing_sparse_mla,
)
flashinfer_trtllm_batch_decode_sparse_mla_dsv4 = _lazy_import_wrapper(
    "flashinfer.decode",
    "trtllm_batch_decode_sparse_mla_dsv4",
    fallback_fn=_missing_sparse_mla,
)
flashinfer_xqa_batch_decode_with_kv_cache = _lazy_import_wrapper(
    "flashinfer.decode",
    "xqa_batch_decode_with_kv_cache",
)
flashinfer_packed_fused_kda_decode = _lazy_import_wrapper(
    "flashinfer", "packed_fused_kda_decode"
)
flashinfer_recurrent_kda = _lazy_import_wrapper(
    "flashinfer.kda",
    "recurrent_kda",
)
flashinfer_fused_kda_decode = _lazy_import_wrapper(
    "flashinfer.kda_decode",
    "fused_kda_decode",
)


# Special case for autotune since it returns a context manager
autotune = _lazy_import_wrapper(
    "flashinfer.autotuner",
    "autotune",
    fallback_fn=lambda *args, **kwargs: contextlib.nullcontext(),
)


@functools.cache
def has_flashinfer_autotune_v2() -> bool:
    """Return `True` if FlashInfer ships the managed-cache autotuner
    (`flashinfer.autotune_v2`, flashinfer-ai/flashinfer#3861)."""
    if not has_flashinfer():
        return False
    mod = _get_submodule("flashinfer")
    return mod is not None and all(
        callable(getattr(mod, name, None))
        for name in ("autotune_v2", "autotune_v2_reload")
    )


@functools.cache
def has_flashinfer_comm() -> bool:
    """Return `True` if FlashInfer comm module is available."""
    return has_flashinfer() and importlib.util.find_spec("flashinfer.comm") is not None


@functools.cache
def has_flashinfer_dcp_a2a_lse_reduce() -> bool:
    """Return whether FlashInfer has the fused DCP A2A + LSE reduce with the
    token mask and the `layout` argument (FlashInfer >= 0.7.6).

    FlashInfer 0.7.1-0.7.5 export `decode_cp_a2a_lse_reduce` with a head-major
    layout and no mask. Probe the signature rather than the version so dev
    builds carry the gate.
    """
    if not has_flashinfer_comm():
        return False
    mod = _get_submodule("flashinfer.comm.dcp_lse_reduce")
    reduce = getattr(mod, "decode_cp_a2a_lse_reduce", None)
    return (
        callable(reduce)
        and callable(getattr(mod, "decode_cp_a2a_lse_reduce_create_workspace", None))
        and {"mask", "layout"} <= inspect.signature(reduce).parameters.keys()
    )


@functools.cache
def has_flashinfer_packed_fused_kda_decode() -> bool:
    """Return whether FlashInfer's packed fused KDA decode API is available."""
    if not has_flashinfer():
        return False
    module = _get_submodule("flashinfer")
    return bool(module and callable(getattr(module, "packed_fused_kda_decode", None)))


@functools.cache
def has_flashinfer_nvlink_two_sided() -> bool:
    """Return whether FlashInfer exposes the NVLink two-sided MoE EP wrapper."""
    if not has_flashinfer_comm():
        return False
    mod = _get_submodule("flashinfer.moe_ep")
    return mod is not None and all(
        hasattr(mod, name)
        for name in (
            "BootstrapConfig",
            "MoEEpCommParams",
            "NVLinkTwoSidedAlltoAll",
            "NVLinkTwoSidedConfig",
            "create_communication",
        )
    )


@functools.cache
def has_flashinfer_nvlink_one_sided() -> bool:
    """Return whether FlashInfer exposes the NVLink MoE EP wrapper."""
    if not has_flashinfer_comm():
        return False
    mod = _get_submodule("flashinfer.moe_ep")
    return (
        mod is not None
        and all(
            hasattr(mod, name)
            for name in (
                "BootstrapConfig",
                "MoEEpCommParams",
                "NVLinkOneSidedAlltoAll",
                "NVLinkOneSidedConfig",
                "create_communication",
            )
        )
        and hasattr(mod.MoEEpCommParams, "dispatch_format")
    )


@functools.cache
def has_flashinfer_moe() -> bool:
    """Return `True` if FlashInfer MoE module is available."""
    return (
        has_flashinfer()
        and importlib.util.find_spec("flashinfer.fused_moe") is not None
    )


@functools.cache
def has_flashinfer_sm90_nope_mla() -> bool:
    """FlashInfer SM90 NoPE MLA (FP8 KV with in-kernel dequant, kpe=0).

    Feature-detected via the `ckv_scale_arr` run() kwarg introduced with
    the SM90 NoPE support (FlashInfer >= 0.6.18), so dev builds carry the
    gate without a version parse.
    """
    if not has_flashinfer():
        return False
    try:
        import inspect

        from flashinfer.mla import BatchMLAPagedAttentionWrapper
    except ImportError:
        return False
    try:
        params = inspect.signature(BatchMLAPagedAttentionWrapper.run).parameters
    except (TypeError, ValueError):
        return False
    return (
        "ckv_scale_arr" in params
        and params["ckv_scale_arr"].kind is inspect.Parameter.KEYWORD_ONLY
    )


@functools.cache
def has_flashinfer_sparse_mla_sm120() -> bool:
    """Return `True` if FlashInfer sparse MLA decode support is available."""
    if not has_flashinfer():
        return False
    try:
        from flashinfer.autotuner import autotune
        from flashinfer.decode import (
            trtllm_batch_decode_sparse_mla_dsv4,
            trtllm_batch_decode_with_kv_cache_mla,
        )
    except ImportError:
        return False
    return (
        callable(trtllm_batch_decode_sparse_mla_dsv4)
        and callable(trtllm_batch_decode_with_kv_cache_mla)
        and callable(autotune)
    )


@functools.cache
def has_flashinfer_prims_ts_sparse_mla() -> bool:
    """Return `True` if FlashInfer ships the task-scheduled (prims_ts) sparse
    MLA decode wrapper with the plan API vLLM calls. Its quantized formats are
    probed separately by `prims_ts_sparse_mla_format_error` once a device is
    available."""
    if not has_flashinfer():
        return False
    try:
        from flashinfer.attention.prims_ts import (
            BatchSparseMLADecodePagedTSWrapper,
            get_prims_ts_sparse_mla_decode_workspace_size,
        )
    except ImportError:
        return False
    if not callable(get_prims_ts_sparse_mla_decode_workspace_size):
        return False
    # vLLM passes the plan arguments of FlashInfer after 0.7.3 (max_q_len,
    # q_dtype); 0.7.3's prims_ts still names them max_seq_len_q, q_data_type.
    plan_args = inspect.signature(BatchSparseMLADecodePagedTSWrapper.plan).parameters
    return "max_q_len" in plan_args


@functools.cache
def prims_ts_sparse_mla_format_error(kv_cache_format: str) -> str | None:
    """Why the installed FlashInfer cannot plan prims_ts sparse MLA (D576, 128
    E4M3 query heads, LSE) over `kv_cache_format` on this GPU, else None.

    Asks the public workspace-size query, which resolves the plan without
    allocating or compiling (FlashInfer >= the nightly with PR 7410 for
    "nvfp4.fp8rope")."""
    if not has_flashinfer_prims_ts_sparse_mla():
        return "FlashInfer has no prims_ts sparse MLA decode"
    from flashinfer.attention.prims_ts import (
        get_prims_ts_sparse_mla_decode_workspace_size,
    )

    try:
        get_prims_ts_sparse_mla_decode_workspace_size(
            torch.device("cuda", torch.accelerator.current_device_index()),
            1,
            128,
            max_topk=2048,
            q_dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=64,
            kv_cache_format=kv_cache_format,
            return_lse=True,
        )
    except (ValueError, NotImplementedError, KeyError, TypeError) as e:
        return f"FlashInfer prims_ts sparse MLA rejects {kv_cache_format!r}: {e}"
    return None


@functools.cache
def has_flashinfer_sparse_mla_sm120_config(num_q_heads: int, top_k: int) -> bool:
    """Return whether FlashInfer ships an SM120 DSV4 decode specialization.

    The public sparse MLA API predates some DSV4 shapes, so checking only that
    the callable exists can select a package that later aborts or rejects a
    valid vLLM configuration. Inspect FlashInfer's dispatch table until it
    exposes a public capability query.
    """
    if not has_flashinfer_sparse_mla_sm120():
        return False
    mod = _get_submodule("flashinfer.mla._sparse_mla_sm120")
    dispatch = getattr(mod, "_DECODE_DSV4_DISPATCH", None) if mod else None
    return dispatch is not None and (int(num_q_heads), int(top_k)) in dispatch


@functools.cache
def has_flashinfer_topk_varlen_gvr2() -> bool:
    """Return `True` if FlashInfer ships the `gvr_2` varlen top-k backend
    (self-sampling GVR V2, `flashinfer.top_k_varlen(backend="gvr_2")`).

    Feature-detected on the production entry `run_varlen` (FlashInfer >=
    0.7.2: per-row `kv_lens`, a capture-stable `max_seq_len` and the
    hint-free `top_k`) and the band-aware `warmup_varlen` (`row_stride`)
    that the dispatcher calls.
    """
    if not has_flashinfer():
        return False
    try:
        import inspect

        from flashinfer.topk_varlen.kernels import gvr2_topk_host

        run_params = inspect.signature(gvr2_topk_host.run_varlen).parameters
        warmup_params = inspect.signature(gvr2_topk_host.warmup_varlen).parameters
    except Exception:
        # The module imports the CuTe DSL; anything it raises means unusable.
        return False
    return {"kv_lens", "max_seq_len", "top_k"} <= set(run_params) and {
        "num_rows_list",
        "row_stride",
    } <= set(warmup_params)


@functools.cache
def has_flashinfer_msa() -> bool:
    """Return `True` if FlashInfer MiniMax Sparse Attention (MSA) ops are
    available. Which architectures they serve depends on the build."""
    if not has_flashinfer():
        return False
    try:
        from flashinfer.msa_ops import (
            msa_proxy_score,
            msa_sparse_attention,
            msa_sparse_decode_attention,
            msa_topk_select,
        )
    except ImportError:
        return False
    return all(
        callable(fn)
        for fn in (
            msa_proxy_score,
            msa_topk_select,
            msa_sparse_attention,
            msa_sparse_decode_attention,
        )
    )


@functools.cache
def has_flashinfer_msa_packed_kv() -> bool:
    """Return `True` if the FlashInfer MSA attention kernels accept K/V
    views split from vLLM's packed-content KV cache, advertised by the
    `SUPPORTS_PACKED_KV` flag on `flashinfer.msa_ops`."""
    if not has_flashinfer_msa():
        return False
    import flashinfer.msa_ops as msa_ops

    return bool(getattr(msa_ops, "SUPPORTS_PACKED_KV", False))


@functools.cache
def has_flashinfer_msa_sm90() -> bool:
    """Return `True` if the FlashInfer MSA attention kernels serve SM90
    (Hopper). Detected from the `out` parameter both attention ops gained
    with their SM90 backend, since flashinfer exposes no capability flag for
    it."""
    if not has_flashinfer_msa():
        return False
    import inspect

    from flashinfer.msa_ops import msa_sparse_attention, msa_sparse_decode_attention

    return all(
        "out" in inspect.signature(fn).parameters
        for fn in (msa_sparse_attention, msa_sparse_decode_attention)
    )


@functools.cache
def has_flashinfer_msa_per_token_topk() -> bool:
    """Return `True` if `flashinfer.msa_ops.msa_topk_select` accepts a
    per-token `num_valid_pages` tensor. Detected from the parameter's type
    annotation, since flashinfer exposes no capability flag for it."""
    if not has_flashinfer_msa():
        return False
    import inspect

    from flashinfer.msa_ops import msa_topk_select

    ann = inspect.signature(msa_topk_select).parameters["num_valid_pages"].annotation
    return "Tensor" in str(ann)


@functools.cache
def has_flashinfer_cutedsl() -> bool:
    """Return `True` if FlashInfer cutedsl module is available."""
    return (
        has_flashinfer() and importlib.util.find_spec("flashinfer.cute_dsl") is not None
    )


@functools.cache
def has_flashinfer_bf16_fp4() -> bool:
    """Return `True` if FlashInfer's CuTe-DSL W4A16 GEMM is available."""
    if not has_flashinfer_cutedsl():
        return False
    mod = _get_submodule("flashinfer.gemm")
    return mod is not None and all(
        hasattr(mod, name) for name in ("mm_bf16_fp4", "prepare_bf16_fp4_weights")
    )


@functools.cache
def has_flashinfer_recurrent_kda() -> bool:
    """Return whether FlashInfer recurrent KDA prefill is available."""
    if not has_flashinfer():
        return False
    mod = _get_submodule("flashinfer.kda")
    return mod is not None and callable(getattr(mod, "recurrent_kda", None))


@functools.cache
def has_flashinfer_fused_kda_decode() -> bool:
    """Return whether FlashInfer fused KDA decode is available."""
    if not has_flashinfer():
        return False
    mod = _get_submodule("flashinfer.kda_decode")
    return (
        mod is not None
        and bool(getattr(mod, "_FUSED_KDA_DECODE_AVAILABLE", False))
        and callable(getattr(mod, "fused_kda_decode", None))
    )


@functools.cache
def has_flashinfer_trtllm_fused_moe() -> bool:
    """Return `True` if FlashInfer TRTLLM fused MoE is available."""
    if not has_flashinfer_moe():
        return False
    required_functions = [
        ("flashinfer.fused_moe", "trtllm_fp8_block_scale_moe"),
        ("flashinfer.fused_moe", "trtllm_fp8_per_tensor_scale_moe"),
        ("flashinfer.fused_moe", "trtllm_fp4_block_scale_moe"),
        ("flashinfer.fused_moe", "trtllm_mxint4_block_scale_moe"),
        ("flashinfer.fused_moe", "trtllm_bf16_moe"),
    ]
    for module_name, attr_name in required_functions:
        mod = _get_submodule(module_name)
        if not mod or not hasattr(mod, attr_name):
            return False
    return True


@functools.cache
def has_flashinfer_cutlass_fused_moe() -> bool:
    """Return `True` if FlashInfer CUTLASS fused MoE is available."""
    if not has_flashinfer_moe():
        return False

    # Check if all required functions are available
    required_functions = [
        ("flashinfer.fused_moe", "cutlass_fused_moe"),
        ("flashinfer", "fp4_quantize"),
        ("flashinfer", "nvfp4_block_scale_interleave"),
        ("flashinfer.fused_moe", "trtllm_fp4_block_scale_moe"),
    ]

    for module_name, attr_name in required_functions:
        mod = _get_submodule(module_name)
        if not mod or not hasattr(mod, attr_name):
            return False
    return True


@functools.cache
def has_flashinfer_cutedsl_grouped_gemm_nt_masked() -> bool:
    """Return `True` if FlashInfer CUTLASS fused MoE is available."""
    if not has_flashinfer_cutedsl():
        return False

    # Check if all required functions are available
    required_functions = [
        ("flashinfer.cute_dsl.blockscaled_gemm", "grouped_gemm_nt_masked"),
        ("flashinfer", "scaled_fp4_grouped_quantize"),
        ("flashinfer", "silu_and_mul_scaled_nvfp4_experts_quantize"),
    ]

    for module_name, attr_name in required_functions:
        mod = _get_submodule(module_name)
        if not mod or not hasattr(mod, attr_name):
            return False
    return True


@functools.cache
def has_flashinfer_cutedsl_moe_nvfp4() -> bool:
    """Return `True` if FlashInfer cute_dsl_fused_moe_nvfp4 is available."""
    if not has_flashinfer_cutedsl():
        return False
    mod = _get_submodule("flashinfer")
    return mod is not None and hasattr(mod, "cute_dsl_fused_moe_nvfp4")


@functools.cache
def has_flashinfer_localized_moe() -> bool:
    """Return `True` if cute_dsl_fused_moe_nvfp4 accepts the `localized_*` args.

    Locality-domain execution landed in flashinfer-ai/flashinfer#5276 and was
    adapted to `torch.cuda.execute_on_streams` in #6488. Neither is in a
    FlashInfer 0.7.x release, so probe the signature rather than the version.
    """
    if not has_flashinfer_cutedsl_moe_nvfp4():
        return False
    mod = _get_submodule("flashinfer")
    if mod is None:
        return False
    try:
        params = inspect.signature(mod.cute_dsl_fused_moe_nvfp4).parameters
    except (TypeError, ValueError):
        return False
    required = {
        "localized_weights",
        "localized_streams",
        "localized_sm_count",
        "localized_memset_stream",
        "localized_allow_nonlocalized",
    }
    return required <= params.keys()


@functools.cache
def has_flashinfer_cutedsl_moe_bf16() -> bool:
    """Return `True` if FlashInfer's SM90 CuTe-DSL unquantized fused MoE
    (`cute_dsl_fused_moe_bf16`) is available."""
    if not has_flashinfer_cutedsl():
        return False
    mod = _get_submodule("flashinfer")
    return mod is not None and hasattr(mod, "cute_dsl_fused_moe_bf16")


@functools.cache
def has_flashinfer_b12x_gemm() -> bool:
    """Return True if FlashInfer b12x FP4 GEMM backend is available (SM120+)."""
    if not has_flashinfer_cutedsl():
        return False
    mod = _get_submodule("flashinfer.gemm")
    if mod is None:
        return False
    # FlashInfer 0.6.11 renamed Sm120BlockScaledDenseGemmKernel ->
    # Sm120B12xBlockScaledDenseGemmKernel (commit 223f2a49). Accept either.
    return hasattr(mod, "Sm120B12xBlockScaledDenseGemmKernel") or hasattr(
        mod, "Sm120BlockScaledDenseGemmKernel"
    )


@functools.cache
def has_flashinfer_b12x_moe() -> bool:
    """Return `True` if FlashInfer CuteDSL SM12x fused MoE is available."""
    if not has_flashinfer_moe():
        return False

    required_functions = [
        ("flashinfer.fused_moe", "b12x_fused_moe"),
        ("flashinfer.cute_dsl.utils", "convert_sf_to_mma_layout"),
    ]

    for module_name, attr_name in required_functions:
        mod = _get_submodule(module_name)
        if not mod or not hasattr(mod, attr_name):
            return False
    return True


@functools.cache
def has_nvidia_artifactory() -> bool:
    """Return `True` if NVIDIA's artifactory is accessible.

    This checks connectivity to the kernel inference library artifactory
    which is required for downloading certain cubin kernels like TRTLLM FHMA.
    """
    # If we have pre-downloaded cubins, we can assume the cubins are available.
    if has_flashinfer_cubin():
        return True

    try:
        # Use a short timeout to avoid blocking for too long
        response = requests.get(FLASHINFER_CUBINS_REPOSITORY, timeout=5)
        accessible = response.status_code == 200
        if accessible:
            logger.debug_once("NVIDIA artifactory is accessible")
        else:
            logger.warning_once(
                "NVIDIA artifactory returned failed status code: %d",
                response.status_code,
            )
        return accessible
    except Exception as e:
        logger.warning_once("Failed to connect to NVIDIA artifactory: %s", e)
        return False


@functools.cache
def supports_trtllm_attention(is_prefill: bool = False) -> bool:
    """Return whether TRTLLM attention is available on the current platform
    for the given attention phase.

    SM90 (Hopper) and SM12x support the XQA decode kernel but not TRTLLM
    prefill. SM100+ supports TRTLLM for both phases. All others are unsupported.
    """
    # Batch-invariant mode disables TRTLLM attention
    if envs.VLLM_BATCH_INVARIANT:
        return False

    # Requires NVIDIA artifactory to be accessible to download cubins
    if not has_nvidia_artifactory():
        return False

    # SM90 and SM12x have XQA decode only.
    if current_platform.is_device_capability(
        90
    ) or current_platform.is_device_capability_family(120):
        return not is_prefill

    # SM100/SM103 has both prefill and decode TRTLLM kernels.
    return current_platform.is_device_capability_family(100)


def force_use_trtllm_attention() -> bool | None:
    """This function should only be called during initialization stage when vllm config
    is set.
    Return `None` if --attention-config.use_trtllm_attention is not set,
    return `True` if TRTLLM attention is forced to be used,
    return `False` if TRTLLM attention is forced to be not used.
    """
    from vllm.config import get_current_vllm_config

    vllm_config = get_current_vllm_config()
    return vllm_config.attention_config.use_trtllm_attention


def can_use_trtllm_attention(
    num_qo_heads: int, num_kv_heads: int, is_prefill: bool = False
) -> bool:
    """Check if the current configuration supports TRTLLM attention."""
    if force_use_trtllm_attention() is False:
        return False
    return supports_trtllm_attention(is_prefill=is_prefill) and (
        num_qo_heads % num_kv_heads == 0
    )


def use_trtllm_attention(
    num_qo_heads: int,
    num_kv_heads: int,
    num_tokens: int,
    max_seq_len: int,
    dcp_world_size: int,
    kv_cache_dtype: str,
    q_dtype: torch.dtype,
    is_prefill: bool,
    # None means auto-detection, True means force on, False means force off
    force_use_trtllm: bool | None = None,
    has_sinks: bool = False,
    has_spec: bool = False,
) -> bool:
    """Return `True` if TRTLLM attention is used."""
    # CLI argument is set to 0 - respect it
    if force_use_trtllm is not None and not force_use_trtllm:
        return False

    # TRTLLM prefill attends only the DCP-local KV shard and has no
    # cross-rank LSE combine, so it cannot be used with DCP; fall back to
    # FlashInfer's DCP prefill path. TRTLLM decode under DCP is selected
    # separately (all-gathered query heads + LSE combine in forward).
    if dcp_world_size > 1:
        logger.warning_once(
            "TRTLLM prefill does not support DCP, reverting to FlashInfer"
        )
        return False

    # The platform is not supported
    if not supports_trtllm_attention(is_prefill=is_prefill):
        if force_use_trtllm:
            logger.warning_once(
                "TRTLLM attention is not supported on this platform for %s, "
                "but --attention-config.use_trtllm_attention is set to 1",
                "prefill" if is_prefill else "decode",
            )
        return False

    # The combination of query and key heads is not supported
    if num_qo_heads % num_kv_heads != 0:
        if force_use_trtllm:
            logger.warning_once(
                "TRTLLM attention is not supported for this combination of "
                "query and key heads, but --attention-config.use_trtllm_attention is "
                "set to 1"
            )
        return False

    if has_spec and not is_prefill:
        # Speculative decoding requires TRTLLM attention for decodes
        logger.info_once("Using TRTLLM attention (enabled for speculative decoding).")
        return True

    # Must use TRTLLM attention if query is FP8 quantized
    if q_dtype == current_platform.fp8_dtype():
        logger.info_once("Using TRTLLM attention (query is quantized).")
        return True

    # If sinks are being used, we must use TRTLLM attention as it's
    # the only backend that supports them
    if has_sinks:
        logger.info_once("Using TRTLLM attention (required for attention sinks).")
        return True

    if force_use_trtllm is None:
        # CLI argument not set - use auto-detection
        if is_prefill:
            # Prefill auto-detection
            use_trtllm = kv_cache_dtype == "auto"
        elif (
            current_platform.is_device_capability(90)
            or current_platform.is_device_capability_family(120)
        ) and kv_cache_dtype.startswith("fp8"):
            # SM90/SM12x + FP8 KV cache: prefer the XQA decode kernel.
            use_trtllm = True
        else:
            # Decode auto-detection
            use_trtllm = num_tokens <= 256 and kv_cache_dtype == "auto"
        if use_trtllm:
            logger.warning_once(
                "Using TRTLLM %s attention (auto-detected).",
                "prefill" if is_prefill else "decode",
            )
        return use_trtllm

    # CLI argument is set to 1 - respect it
    logger.info_once(
        "Using TRTLLM attention (--attention-config.use_trtllm_attention is set to 1)"
    )
    return True


if has_flashinfer():
    from vllm.utils.torch_utils import (
        direct_register_custom_op,
        eager_bypass_custom_op,
    )

    def _flashinfer_concat_mla_k(
        k: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
    ) -> None:
        """Custom op wrapper for flashinfer's concat_mla_k.

        This is an in-place operation that concatenates k_nope and k_pe into k.

        The kernel is optimized for DeepSeek V3 dimensions:
        - num_heads=128
        - nope_dim=128
        - rope_dim=64

        Key optimizations:
        - Warp-based processing with software pipelining
        - Vectorized memory access (int2 for nope, int for rope)
        - L2 prefetching for next row while processing current
        - Register reuse for rope values across all heads

        Args:
            k: Output tensor, shape [num_tokens, num_heads, nope_dim + rope_dim].
                Modified in-place.
            k_nope: The nope part of k, shape [num_tokens, num_heads, nope_dim].
            k_pe: The rope part of k (shared), shape [num_tokens, 1, rope_dim].
                  This is broadcast to all heads.

        """
        from flashinfer.concat_ops import concat_mla_k

        concat_mla_k(k, k_nope, k_pe)

    # Register flashinfer concat_mla_k custom op
    direct_register_custom_op(
        op_name="flashinfer_concat_mla_k",
        op_func=_flashinfer_concat_mla_k,
        mutates_args=["k"],  # k tensor is modified in-place
    )

    def _flashinfer_mm_fp4(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        g_scale: torch.Tensor,
        dtype: torch.dtype,
        use_8x4_sf_layout: bool,
        backend: str,
        block_size: int = 16,
        use_nvfp4: bool = True,
    ) -> torch.Tensor:
        from flashinfer import mm_fp4 as flashinfer_mm_fp4_

        return flashinfer_mm_fp4_(
            A,
            B,
            A_scale,
            B_scale,
            g_scale,
            dtype,
            block_size=block_size,
            use_8x4_sf_layout=use_8x4_sf_layout,
            use_nvfp4=use_nvfp4,
            backend=backend,
        )

    def flashinfer_mm_fp4_fake(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        g_scale: torch.Tensor,
        dtype: torch.dtype,
        use_8x4_sf_layout: bool,
        backend: str,
        block_size: int = 16,
        use_nvfp4: bool = True,
    ) -> torch.Tensor:
        return torch.empty(A.shape[0], B.shape[1], dtype=dtype, device=A.device)

    direct_register_custom_op(
        op_name="flashinfer_mm_fp4",
        op_func=_flashinfer_mm_fp4,
        fake_impl=flashinfer_mm_fp4_fake,
    )

    flashinfer_mm_fp4 = eager_bypass_custom_op("flashinfer_mm_fp4", _flashinfer_mm_fp4)

    def _flashinfer_mm_bf16_fp4(
        A: torch.Tensor,
        B: torch.Tensor,
        B_scale: torch.Tensor,
        global_scale: torch.Tensor,
    ) -> torch.Tensor:
        from flashinfer.gemm import mm_bf16_fp4

        return mm_bf16_fp4(
            A,
            B,
            B_scale,
            global_scale,
            backend="cute-dsl",
        )

    def flashinfer_mm_bf16_fp4_fake(
        A: torch.Tensor,
        B: torch.Tensor,
        B_scale: torch.Tensor,
        global_scale: torch.Tensor,
    ) -> torch.Tensor:
        output_size = B.shape[0] if B.dtype == torch.uint8 else B.shape[1] // 2
        return torch.empty(A.shape[0], output_size, dtype=A.dtype, device=A.device)

    direct_register_custom_op(
        op_name="flashinfer_mm_bf16_fp4",
        op_func=_flashinfer_mm_bf16_fp4,
        fake_impl=flashinfer_mm_bf16_fp4_fake,
    )
    flashinfer_mm_bf16_fp4 = eager_bypass_custom_op(
        "flashinfer_mm_bf16_fp4", _flashinfer_mm_bf16_fp4
    )

    def _flashinfer_mxfp4_quantize(
        a: torch.Tensor,
        backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from flashinfer import mxfp4_quantize as _mxfp4_quantize

        return _mxfp4_quantize(a, backend=backend)

    def flashinfer_mxfp4_quantize_fake(
        a: torch.Tensor,
        backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = a.shape
        sf_vec_size = 32
        padded_m = cdiv(m, 128) * 128
        sf_cols = cdiv(k // sf_vec_size, 4) * 4
        return (
            torch.empty(m, k // 2, dtype=torch.uint8, device=a.device),
            torch.empty(padded_m, sf_cols, dtype=torch.uint8, device=a.device),
        )

    direct_register_custom_op(
        op_name="flashinfer_mxfp4_quantize",
        op_func=_flashinfer_mxfp4_quantize,
        fake_impl=flashinfer_mxfp4_quantize_fake,
    )
    flashinfer_mxfp4_quantize = eager_bypass_custom_op(
        "flashinfer_mxfp4_quantize", _flashinfer_mxfp4_quantize
    )

    def _bmm_fp8(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        dtype: torch.dtype,
        backend: str,
    ) -> torch.Tensor:
        from flashinfer import bmm_fp8 as bmm_fp8_

        return bmm_fp8_(A, B, A_scale, B_scale, dtype, None, backend)

    def bmm_fp8_fake(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        dtype: torch.dtype,
        backend: str,
    ) -> torch.Tensor:
        return torch.empty(
            A.shape[0], A.shape[1], B.shape[2], dtype=dtype, device=A.device
        )

    direct_register_custom_op(
        op_name="bmm_fp8",
        op_func=_bmm_fp8,
        fake_impl=bmm_fp8_fake,
    )
    bmm_fp8 = eager_bypass_custom_op("bmm_fp8", _bmm_fp8)

    def _flashinfer_nvfp4_quantize(
        a: torch.Tensor, a_global_sf: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from flashinfer import SfLayout
        from flashinfer import nvfp4_quantize as nvfp4_quantize_

        return nvfp4_quantize_(
            a, a_global_sf, sfLayout=SfLayout.layout_8x4, do_shuffle=False
        )

    def flashinfer_nvfp4_quantize_fake(
        a: torch.Tensor, a_global_sf: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, n = a.shape

        round_up = lambda x, y: (x + y - 1) // y * y

        rounded_m = round_up(m, 8)
        scale_n = n // 16
        rounded_n = round_up(scale_n, 4)

        return torch.empty(m, n // 2, dtype=torch.uint8, device=a.device), torch.empty(
            rounded_m, rounded_n, dtype=torch.uint8, device=a.device
        )

    direct_register_custom_op(
        op_name="flashinfer_nvfp4_quantize",
        op_func=_flashinfer_nvfp4_quantize,
        fake_impl=flashinfer_nvfp4_quantize_fake,
    )
    flashinfer_nvfp4_quantize = eager_bypass_custom_op(
        "flashinfer_nvfp4_quantize", _flashinfer_nvfp4_quantize
    )

    def _flashinfer_mxfp8_quantize_8x4(
        a: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from flashinfer import SfLayout
        from flashinfer import mxfp8_quantize as mxfp8_quantize_

        return mxfp8_quantize_(
            a,
            backend="cuda",
            sf_swizzle_layout=SfLayout.layout_8x4,
        )

    def flashinfer_mxfp8_quantize_8x4_fake(
        a: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = a.shape
        scale_size = cdiv(m, 8) * 8 * cdiv(k // 32, 4) * 4
        return (
            torch.empty(m, k, dtype=torch.float8_e4m3fn, device=a.device),
            torch.empty(scale_size, dtype=torch.uint8, device=a.device),
        )

    direct_register_custom_op(
        op_name="flashinfer_mxfp8_quantize_8x4",
        op_func=_flashinfer_mxfp8_quantize_8x4,
        fake_impl=flashinfer_mxfp8_quantize_8x4_fake,
    )
    flashinfer_mxfp8_quantize_8x4 = eager_bypass_custom_op(
        "flashinfer_mxfp8_quantize_8x4", _flashinfer_mxfp8_quantize_8x4
    )

    def _mm_mxfp8(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        out_dtype: torch.dtype,
        backend: str = "cutlass",
        use_8x4_sf_layout: bool = False,
    ) -> torch.Tensor:
        from flashinfer import mm_mxfp8 as mm_mxfp8_

        return mm_mxfp8_(
            A,
            B,
            A_scale,
            B_scale,
            out=None,
            out_dtype=out_dtype,
            backend=backend,
            use_8x4_sf_layout=use_8x4_sf_layout,
        )

    def mm_mxfp8_fake(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        out_dtype: torch.dtype,
        backend: str = "cutlass",
        use_8x4_sf_layout: bool = False,
    ) -> torch.Tensor:
        # A is [m, k], B is [k, n] -> output [m, n]
        return torch.empty(A.shape[0], B.shape[1], dtype=out_dtype, device=A.device)

    direct_register_custom_op(
        op_name="mm_mxfp8",
        op_func=_mm_mxfp8,
        fake_impl=mm_mxfp8_fake,
    )

    mm_mxfp8 = eager_bypass_custom_op("mm_mxfp8", _mm_mxfp8)


def flashinfer_scaled_fp4_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    block_scale_a: torch.Tensor,
    block_scale_b: torch.Tensor,
    alpha: torch.Tensor | None,
    out_dtype: torch.dtype,
    backend: str,
    block_size: int = 16,
    use_nvfp4: bool = True,
) -> torch.Tensor:
    assert a.ndim == 2 and b.ndim == 2
    assert block_scale_a.ndim == 2 and block_scale_b.ndim == 2
    assert a.stride(-1) == 1 and b.stride(-1) == 1
    assert a.shape[1] == b.shape[1]

    if alpha is None:
        alpha = torch.ones(1, dtype=torch.float32, device=a.device)

    if backend in ("cutlass", "cudnn", "auto"):
        block_scale_a = block_scale_a.view(torch.uint8)
        block_scale_b = block_scale_b.view(torch.uint8)

    use_8x4_sf_layout = True if backend == "trtllm" and a.shape[0] <= 32 else False  # noqa: SIM210

    return flashinfer_mm_fp4(
        a,
        b.t(),
        block_scale_a,
        block_scale_b.t(),
        alpha,
        out_dtype,
        use_8x4_sf_layout=use_8x4_sf_layout,
        backend=backend,
        block_size=block_size,
        use_nvfp4=use_nvfp4,
    )


def flashinfer_scaled_fp8_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    assert a.ndim == 2 and b.ndim == 2
    assert a.shape[1] == b.shape[0]
    assert scale_a.numel() == 1 and scale_b.numel() == 1
    assert a.dtype == torch.float8_e4m3fn and b.dtype == torch.float8_e4m3fn
    assert a.device.type == "cuda" and b.device.type == "cuda"
    assert scale_a.dtype == torch.float32 and scale_b.dtype == torch.float32
    assert scale_a.device.type == "cuda" and scale_b.device.type == "cuda"

    output = bmm_fp8(
        a.unsqueeze(0),
        b.unsqueeze(0),
        scale_a,
        scale_b,
        out_dtype,
        # Autotuned "auto" can switch backends between M buckets.
        "cutlass" if envs.VLLM_BATCH_INVARIANT else "auto",
    ).view(a.shape[0], b.shape[1])

    if bias is not None:
        output = output + bias
    return output


def flashinfer_quant_nvfp4_8x4_sf_layout(
    a: torch.Tensor, a_global_sf: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return flashinfer_nvfp4_quantize(a, a_global_sf)


flashinfer_fp8_blockscale_gemm = _lazy_import_wrapper(
    "flashinfer.gemm", "fp8_blockscale_gemm_sm90"
)


@functools.cache
def has_flashinfer_fp8_blockscale_gemm() -> bool:
    """Return `True` if FlashInfer block-scale FP8 GEMM is available."""
    return (
        has_flashinfer()
        and current_platform.is_device_capability(90)
        and hasattr(_get_submodule("flashinfer.gemm"), "fp8_blockscale_gemm_sm90")
    )


flashinfer_gemm_fp8_nt_groupwise = _lazy_import_wrapper(
    "flashinfer.gemm", "gemm_fp8_nt_groupwise"
)


@functools.cache
def is_flashinfer_fp8_blockscale_gemm_supported() -> bool:
    """Return `True` if FlashInfer block-scale FP8 GEMM is supported."""
    return (
        envs.VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER
        and has_flashinfer_fp8_blockscale_gemm()
    )


def should_use_flashinfer_for_blockscale_fp8_gemm(
    is_flashinfer_supported: bool,
    output_dtype: torch.dtype,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    weight_shape: tuple[int, int],
):
    if not is_flashinfer_supported:
        return False

    # Verify DeepGEMM N/K dims requirements
    # NOTE: Also synchronized with test_w8a8_block_fp8_deep_gemm_matmul
    # test inside kernels/quantization/test_block_fp8.py
    N_MULTIPLE = 64
    K_MULTIPLE = 128

    should_use_flashinfer = (
        output_dtype == torch.bfloat16
        and input_dtype == torch.bfloat16
        and weight_dtype == torch.float8_e4m3fn
        and weight_shape[0] % N_MULTIPLE == 0
        and weight_shape[1] % K_MULTIPLE == 0
    )

    return should_use_flashinfer


_MIN_CUDNN_FP8 = 91701  # cuDNN >= 9.17.1 required for FP8 ViT attention


@functools.cache
def is_flashinfer_cudnn_fp8_prefill_attn_supported() -> bool:
    """Check if FP8 ViT attention is supported on this platform.

    Requires data-center Blackwell (SM 100/103), the FlashInfer cuDNN
    backend, and cuDNN >= 9.17.1.

    cuDNN's FP8 SDPA forward path with bf16/fp16 output (used by
    `MMEncoderAttention._forward_flashinfer`) gates internally on
    `prop.major >= 10`; on Hopper it raises a misleading
    `cudnnGraphNotSupportedError: ... cuDNN version 9.13.0 and newer`
    even when the installed cuDNN is new enough. See PR #38065 for the
    original Blackwell-only design intent.
    """
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    # cuDNN SDPA FP8 with bf16/fp16 output requires Blackwell (SM 100) or newer.
    if not current_platform.has_device_capability(100):
        return False

    # cuDNN has no FP8 SDPA engine for SM 12x (e.g. GB10).
    if current_platform.is_device_capability_family(120):
        return False

    try:
        supported = current_platform.get_supported_vit_attn_backends()
        if AttentionBackendEnum.FLASHINFER not in supported:
            return False
    except (ImportError, AttributeError):
        return False

    try:
        import torch.backends.cudnn as cudnn

        if cudnn.is_available() and cudnn.version() < _MIN_CUDNN_FP8:
            return False
    except (ImportError, AttributeError):
        pass

    return True


__all__ = [
    "has_flashinfer",
    "flashinfer_bf16_mm",
    "is_flashinfer_autotuning",
    "has_flashinfer_bf16_gemm",
    "has_flashinfer_concat_mla_kv_quant_fp8",
    "is_flashinfer_bf16_gemm_supported",
    "is_flashinfer_cutedsl_bf16_gemm_supported",
    "flashinfer_trtllm_fp8_block_scale_moe",
    "flashinfer_cutlass_fused_moe",
    "flashinfer_cutedsl_grouped_gemm_nt_masked",
    "flashinfer_prepare_bf16_fp4_weights",
    "flashinfer_fp4_quantize",
    "silu_and_mul_scaled_nvfp4_experts_quantize",
    "scaled_fp4_grouped_quantize",
    "mxfp8_grouped_quantize",
    "silu_and_mul_mxfp8_experts_quantize",
    "nvfp4_block_scale_interleave",
    "flashinfer_cute_dsl_fused_moe_nvfp4",
    "has_flashinfer_localized_moe",
    "flashinfer_cute_dsl_fused_moe_bf16",
    "flashinfer_b12x_fused_moe",
    "flashinfer_get_hybrid_num_tokens_buckets",
    "flashinfer_convert_sf_to_mma_layout",
    "trtllm_fp4_block_scale_moe",
    "flashinfer_trtllm_batch_decode_with_kv_cache_mla",
    "flashinfer_trtllm_batch_decode_sparse_mla_dsv4",
    "flashinfer_xqa_batch_decode_with_kv_cache",
    "flashinfer_recurrent_kda",
    "flashinfer_fused_kda_decode",
    "autotune",
    "find_flashinfer_bf16_tuning_file",
    "load_flashinfer_bf16_tuning",
    "load_flashinfer_bf16_tuning_for_current_model",
    "reload_flashinfer_bf16_tuning",
    "is_flashinfer_bf16_tuning_loaded",
    "is_flashinfer_bf16_gemm_tuned",
    "init_flashinfer_bf16_tuning_buckets",
    "has_flashinfer_moe",
    "has_flashinfer_autotune_v2",
    "has_flashinfer_comm",
    "has_flashinfer_nvlink_two_sided",
    "has_flashinfer_nvlink_one_sided",
    "has_flashinfer_cutlass_fused_moe",
    "has_flashinfer_cutedsl_grouped_gemm_nt_masked",
    "has_flashinfer_recurrent_kda",
    "has_flashinfer_fused_kda_decode",
    "has_flashinfer_cutedsl_moe_nvfp4",
    "has_flashinfer_cutedsl_moe_bf16",
    "has_flashinfer_bf16_fp4",
    "has_flashinfer_b12x_moe",
    "has_flashinfer_b12x_gemm",
    "has_flashinfer_fp8_blockscale_gemm",
    "has_nvidia_artifactory",
    "supports_trtllm_attention",
    "can_use_trtllm_attention",
    "use_trtllm_attention",
    "flashinfer_mxfp4_quantize",
    "flashinfer_scaled_fp4_mm",
    "flashinfer_scaled_fp8_mm",
    "flashinfer_quant_nvfp4_8x4_sf_layout",
    "flashinfer_fp8_blockscale_gemm",
    "flashinfer_gemm_fp8_nt_groupwise",
    "should_use_flashinfer_for_blockscale_fp8_gemm",
    "is_flashinfer_fp8_blockscale_gemm_supported",
    "is_flashinfer_cudnn_fp8_prefill_attn_supported",
    "has_flashinfer_jit_cache_wheels",
    "warn_if_flashinfer_kernels_missing",
]
