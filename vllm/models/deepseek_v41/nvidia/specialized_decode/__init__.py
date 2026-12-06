# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 specialized decode on NVIDIA GPUs, enabled by
`additional_config={"decode_backend": "latency_specialized"}` (`--monokernel`).
Without it the model runs as it does without this package.

On GB300 it is a decode executor over the stock backbone, and one over the
DSpark draft model's. The executors run FULL-graph decode steps; every other
step runs the stock forward. They issue cross-rank collectives, so the
deployment check below is collective over the TP group and every per-step
decision reads host state that all TP ranks share.

On A100 (SM80) and H100 (SM90) it is the kernels and layers of `ampere/` and
`hopper/`, which take the place of stock layers when the model is built, with
no executor. `specialized_decode_config` checks the deployment before any
layer is built, and `is_ampere` and `is_hopper` hold only once it has passed.

One option covers both. A GPU can have more than one deployment
(`deployments`), each at its own tensor parallel size, which picks. The
kernels' layers are built only for their own deployment, so an executor at
another size runs over the stock layers.
"""

import importlib.metadata
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from packaging.version import Version

import vllm.envs as envs
from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from ..ops.mhc import (
    ampere_mhc_max_tokens,
    nvlink_multicast,
    supports_ampere_all_reduce,
    supports_mhc_all_reduce,
    supports_mhc_overlap,
)

if TYPE_CHECKING:
    from ..dspark import DSparkDeepseekV4ForCausalLM

logger = init_logger(__name__)

# Rows of the executor's fused all-reduce + mHC mailbox: the largest FULL
# decode graph at 64 requests x 6 DSpark tokens.
FUSED_MHC_MAX_ROWS = 384
# Rows of the low-batch GEMMs: one DSpark verification step of up to 8 rows
# (6 at one request).
LOW_BATCH_MAX_ROWS = 8
# Rows up to which the attention projections above LOW_BATCH_MAX_ROWS keep the
# low-latency MXFP8 GEMM, with a 16-, 32- or 48-row activation tile.
WIDE_LOW_LATENCY_MAX_ROWS = 48
# The oldest FlashInfer whose internals the publishing wo_b GEMM and the MXFP8
# layer input were checked against. Newer releases run them too: test_numerics.py
# compares both with FlashInfer's own GEMM and quantize bitwise on the release
# requirements/cuda.txt pins.
MIN_FLASHINFER_VERSION = "0.7.2"
# Tensor parallel size of the deployment the decode executor serves.
EXECUTOR_TP_SIZE = 4
# Tensor parallel size of the deployments the SM80 and SM90 kernels were
# validated on: one node of eight A100s or eight H100s.
PLATFORM_DECODE_TP_SIZE = 8
# The SM80 sparse MLA launches one grid row per token, prefill tokens included
# (`ampere/sparse_mla.py`), and the second dimension of a CUDA grid holds 65535.
AMPERE_MAX_BATCHED_TOKENS = 65535

# Whether the SM80 or SM90 kernels serve this process's model:
# `specialized_decode_config` sets it once the deployment check has passed,
# before any layer is built, and `is_ampere` and `is_hopper` read it.
_platform_decode = False


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    # Tune the executor's FlashInfer GEMMs at build
    # (kernel_config.enable_flashinfer_autotune is not False).
    autotune: bool
    # Compile the mHC pre-norm kernels of the executor's row counts.
    jit_warmup: bool


@dataclass(frozen=True, slots=True)
class Deployment:
    """A deployment the option serves on a GPU."""

    # Picks the deployment where a GPU has more than one.
    tp_size: int
    # The SM80 or SM90 kernels, whose layers take the place of stock ones
    # (True), or the decode executor over the stock layers (False).
    kernels: bool
    # Its requirements by name, and whether the configuration meets each.
    requirements: Callable[[VllmConfig], dict[str, bool]]


@cache
def uses_checked_flashinfer(feature: str) -> bool:
    """Whether the installed FlashInfer is at least the version whose internals
    `feature` was checked against; logs once per feature when it is not."""
    try:
        version = importlib.metadata.version("flashinfer-python")
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version is not None and Version(version) >= Version(MIN_FLASHINFER_VERSION):
        return True
    logger.warning(
        "DeepSeek-V4.1 specialized decode: %s needs flashinfer-python >= %s "
        "(found %s); using the stock path instead.",
        feature,
        MIN_FLASHINFER_VERSION,
        version,
    )
    return False


def platform_decode_enabled() -> bool:
    """Whether the SM80 or SM90 kernels serve this process's model:
    `specialized_decode_config` accepted the deployment on such a GPU."""
    return _platform_decode


def set_platform_decode(enabled: bool) -> None:
    """Turn the SM80 or SM90 kernels on or off for this process.
    `specialized_decode_config` calls it; so do tests that run those kernels'
    model-level paths without building a model."""
    global _platform_decode
    if enabled != _platform_decode:
        _platform_decode = enabled
        # Memoized per process from is_ampere and is_hopper.
        ampere_mhc_max_tokens.cache_clear()


def _platform_capability() -> int | None:
    """The compute capability of a GPU the SM80 or SM90 kernels target (80
    or 90), or None on any other device."""
    from .ampere import AMPERE_CAPABILITY, on_sm80
    from .hopper import HOPPER_CAPABILITY, on_sm90

    if on_sm80():
        return AMPERE_CAPABILITY
    if on_sm90():
        return HOPPER_CAPABILITY
    return None


def _tp_only(vllm_config: VllmConfig, tp_size: int) -> bool:
    """Tensor parallelism of `tp_size` and no other parallelism."""
    parallel = vllm_config.parallel_config
    return (
        parallel.tensor_parallel_size == tp_size
        and parallel.pipeline_parallel_size == 1
        and parallel.data_parallel_size == 1
        and not parallel.enable_expert_parallel
        and parallel.decode_context_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and not parallel.use_ubatching
    )


def _dspark(vllm_config: VllmConfig) -> bool:
    spec = vllm_config.speculative_config
    return (
        spec is not None
        and spec.method == "dspark"
        and not spec.enable_adaptive_verification
    )


def _full_decode_graphs(vllm_config: VllmConfig) -> bool:
    cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
    return (
        cudagraph_mode is not None
        and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        and cudagraph_mode.mixed_mode() != CUDAGraphMode.FULL
    )


def _no_lora_kv_transfer_or_batch_invariance(vllm_config: VllmConfig) -> bool:
    return (
        vllm_config.lora_config is None
        and vllm_config.kv_transfer_config is None
        and not envs.VLLM_BATCH_INVARIANT
    )


def _executor_requirements(vllm_config: VllmConfig) -> dict[str, bool]:
    """The deployment the GB300 decode executor serves."""
    attention = vllm_config.attention_config
    compilation = vllm_config.compilation_config
    return {
        "a GB300 (SM103), H100 (SM90) or A100 (SM80) GPU": (
            current_platform.is_device_capability(103)
        ),
        f"tensor parallel size {EXECUTOR_TP_SIZE} without pipeline, data, expert "
        "or context parallelism or micro-batching": _tp_only(
            vllm_config, EXECUTOR_TP_SIZE
        ),
        "DSpark speculative decoding without adaptive verification": _dspark(
            vllm_config
        ),
        "the FLASHINFER_MLA_SPARSE_DSV41 attention backend, an fp8 KV cache "
        "and the MXFP4 indexer with sparse logits": (
            attention.backend == AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41
            and vllm_config.cache_config.cache_dtype in ("fp8", "fp8_e4m3")
            and attention.indexer_kv_dtype == "mxfp4"
            and bool(attention.indexer_sparse_logits)
        ),
        "FULL CUDA graphs for decode batches only (FULL_AND_PIECEWISE or "
        "FULL_DECODE_ONLY)": _full_decode_graphs(vllm_config),
        # The decode loop runs in forward; a compiled forward would trace it.
        "no torch.compile of the model": (
            compilation.mode != CompilationMode.STOCK_TORCH_COMPILE
        ),
        # The routed-expert GEMMs and the publishing wo_b bind weight addresses.
        "no sleep mode": not vllm_config.model_config.enable_sleep_mode,
        # The replicated embedding table is copied from the shards once, at load.
        "no runtime weight updates": vllm_config.weight_transfer_config is None,
        "no LoRA, KV transfer or batch invariance": (
            _no_lora_kv_transfer_or_batch_invariance(vllm_config)
        ),
        "DeepGEMM and NVLink multicast for the fused all-reduce + mHC": (
            supports_mhc_overlap(vllm_config) and supports_mhc_all_reduce(vllm_config)
        ),
    }


def _platform_requirements(vllm_config: VllmConfig) -> dict[str, bool]:
    """The deployment the SM80 and SM90 kernels serve: the one they were
    validated on, one node of eight GPUs at TP8 with DSpark. All TP ranks
    share the configuration; the collectives' requirement is rank-local, and
    `specialized_decode_config` has the ranks agree on it."""
    from .ampere import on_sm80

    attention = vllm_config.attention_config
    one_tp_group = (
        _tp_only(vllm_config, PLATFORM_DECODE_TP_SIZE)
        and vllm_config.parallel_config.nnodes == 1
    )
    requirements = {
        f"tensor parallel size {PLATFORM_DECODE_TP_SIZE} on one node, without "
        "pipeline, data, expert or context parallelism or micro-batching": (
            one_tp_group
        ),
        "DSpark speculative decoding without adaptive verification": _dspark(
            vllm_config
        ),
        # The layers bring their own attention kernels and index K cache
        # (MXFP4 on SM80, FP8 on SM90) and score FP32 indexer logits, which
        # the model's config has resolved the default to by now.
        "the default attention backend, indexer KV dtype and indexer logits "
        "dtype (float32)": (
            attention.backend is None
            and attention.indexer_kv_dtype == "auto"
            and attention.resolve_indexer_logits_dtype("float32") == "float32"
        ),
        "FULL CUDA graphs for decode batches only (FULL_AND_PIECEWISE or "
        "FULL_DECODE_ONLY)": _full_decode_graphs(vllm_config),
        # The SM80 output projection multiplies by `wo_a`'s base weight, which
        # leaves a LoRA adapter out.
        "no LoRA, KV transfer or batch invariance": (
            _no_lora_kv_transfer_or_batch_invariance(vllm_config)
        ),
    }
    if on_sm80():
        requirements[f"at most {AMPERE_MAX_BATCHED_TOKENS} batched tokens"] = (
            vllm_config.scheduler_config.max_num_batched_tokens
            <= AMPERE_MAX_BATCHED_TOKENS
        )
    # The mHC boundaries take the TP all-reduce with the kernels' own
    # collectives, over what vLLM's custom all-reduce set up on this rank.
    # Asked of the TP group above only: any other is refused already.
    if one_tp_group and on_sm80():
        requirements["vLLM's custom all-reduce between fully connected GPUs"] = (
            supports_ampere_all_reduce(vllm_config)
        )
    elif one_tp_group:
        requirements["vLLM's custom all-reduce with NVLink multicast"] = (
            nvlink_multicast()
        )
    return requirements


def deployments() -> tuple[Deployment, ...]:
    """The deployments the option serves on this GPU: the SM80 or SM90
    kernels' on an A100 or H100, the executor's elsewhere. A GPU with more
    than one gives each its own tensor parallel size."""
    if _platform_capability() is None:
        return (Deployment(EXECUTOR_TP_SIZE, False, _executor_requirements),)
    return (Deployment(PLATFORM_DECODE_TP_SIZE, True, _platform_requirements),)


def _deployment(vllm_config: VllmConfig) -> Deployment | None:
    """This GPU's deployment at the configured tensor parallel size, or None
    when it has several and none at that size. An only deployment is picked
    at any size, so that a wrong size is reported with whatever else it
    misses."""
    choices = deployments()
    if len(choices) == 1:
        return choices[0]
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    return next((choice for choice in choices if choice.tp_size == tp_size), None)


def unsupported(vllm_config: VllmConfig) -> list[str]:
    """Every requirement this configuration misses, of the deployment its
    tensor parallel size picks on this GPU."""
    deployment = _deployment(vllm_config)
    if deployment is None:
        sizes = sorted(choice.tp_size for choice in deployments())
        return ["tensor parallel size " + " or ".join(map(str, sizes))]
    requirements = deployment.requirements(vllm_config)
    return [need for need, ok in requirements.items() if not ok]


def decode_backend(vllm_config: VllmConfig) -> str:
    """`additional_config["decode_backend"]`: `auto` (the default, the stock
    decode) or `latency_specialized`."""
    extra = vllm_config.additional_config
    backend = extra.get("decode_backend", "auto") if isinstance(extra, dict) else "auto"
    if backend not in ("auto", "latency_specialized"):
        raise ValueError("Supported decode_backend values are auto/latency_specialized")
    return backend


def specialized_decode_config(vllm_config: VllmConfig) -> DecodeConfig | None:
    """The decode executor's settings, or None without an executor: the stock
    decode, or the SM80 and SM90 kernels (`platform_decode_enabled` then
    holds). The target model calls it before it builds any layer.

    Collective over the TP group when requested: every rank raises if any rank
    cannot run the specialized decode.
    """
    capability = _platform_capability()
    set_platform_decode(False)
    if decode_backend(vllm_config) == "auto":
        if capability == 80:
            raise ValueError(
                "DeepSeek-V4.1 has no stock path on SM80 (A100): FlashMLA and "
                "DeepGEMM need SM90 or newer. Its SM80 kernels are opt-in, for "
                f"one node of eight GPUs at TP{PLATFORM_DECODE_TP_SIZE} with DSpark: "
                "pass --monokernel (decode_backend=latency_specialized)."
            )
        return None
    deployment = _deployment(vllm_config)
    missing = unsupported(vllm_config)
    supported = torch.tensor([0 if missing else 1], dtype=torch.int32)
    # The collectives' checks are rank-local (the custom all-reduce catches a
    # failed setup on each rank), and ranks that disagree would hang.
    dist.all_reduce(supported, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group)
    if deployment is None or not supported.item():
        reason = "; ".join(missing) or "another tensor parallel rank to support it"
        raise ValueError(f"decode_backend=latency_specialized needs {reason}.")
    if deployment.kernels:
        set_platform_decode(True)
        logger.info_once(
            "DeepSeek-V4.1 specialized decode on: the SM%d kernels.", capability
        )
        return None
    logger.info_once(
        "DeepSeek-V4.1 specialized decode on, for FULL-graph decode steps of up "
        "to %d rows.",
        FUSED_MHC_MAX_ROWS,
    )
    kernel = vllm_config.kernel_config
    return DecodeConfig(
        autotune=kernel.enable_flashinfer_autotune is not False,
        jit_warmup=bool(kernel.enable_jit_warmup),
    )


def records_decode_metadata(vllm_config: VllmConfig) -> bool:
    """Whether SM80 or SM90 records the attention metadata builds of FULL
    decode steps (`runtime/metadata_graphs.py`): with FULL decode CUDA
    graphs, without micro-batching or context parallelism."""
    from .ampere import is_ampere
    from .hopper import is_hopper

    parallel = vllm_config.parallel_config
    cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
    return (
        (is_ampere() or is_hopper())
        and cudagraph_mode is not None
        and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        and not parallel.use_ubatching
        and parallel.decode_context_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
    )


# The DSpark draft models built with decode_backend=latency_specialized and not yet
# given an executor. The target's model state builds theirs once both models
# are loaded, in registration order, which every TP rank shares.
_drafts: list["weakref.ref[DSparkDeepseekV4ForCausalLM]"] = []


def register_draft(draft: "DSparkDeepseekV4ForCausalLM") -> None:
    """Have the target model's state build `draft` a decode executor."""
    _drafts.append(weakref.ref(draft))


def take_drafts() -> list["DSparkDeepseekV4ForCausalLM"]:
    """The live drafts registered since the last call, in registration
    order."""
    drafts = [draft for ref in _drafts if (draft := ref()) is not None]
    _drafts.clear()
    return drafts
