# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer autotune cache helpers."""

import os
import tempfile
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, cast

import vllm.envs as envs
from vllm.config import (
    EPLBConfig,
    MultiModalConfig,
    ParallelConfig,
    VllmConfig,
    replace,
)
from vllm.config.utils import hash_config, hash_factors, normalize_value
from vllm.logger import init_logger

if TYPE_CHECKING:
    import torch

    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def _normalize_parallel_config_for_hash(
    parallel_config: ParallelConfig,
) -> ParallelConfig:
    """Reset EPLB knobs that do not affect the autotuned kernels.

    Keep `enable_eplb` since it can change the selected MoE experts class.
    """
    eplb_config = parallel_config.eplb_config
    # Elastic EP + use_async=True requires NIXL; use_async=False is always valid.
    norm_eplb_config = EPLBConfig(
        num_redundant_experts=eplb_config.num_redundant_experts,
        draft_num_redundant_experts=(
            eplb_config.draft_num_redundant_experts
            if parallel_config.enable_eplb
            else None
        ),
        use_async=not parallel_config.enable_elastic_ep,
    )
    if eplb_config == norm_eplb_config:
        return parallel_config
    return replace(parallel_config, eplb_config=norm_eplb_config)


def _flashinfer_identity() -> object:
    try:
        from flashinfer.autotuner.autotuner import _collect_metadata
    except ImportError:
        try:
            from flashinfer import __version__ as flashinfer_version
        except ImportError:
            flashinfer_version = ""
        from vllm.platforms import current_platform

        return flashinfer_version, current_platform.get_device_capability()
    return _collect_metadata()


def linear_kernels(
    model: "torch.nn.Module",
) -> Iterator[tuple["torch.nn.Module", object]]:
    """Yield each layer with the linear kernel of its quant method or scheme."""
    for module in model.modules():
        for holder_name in ("quant_method", "scheme"):
            kernel = getattr(getattr(module, holder_name, None), "kernel", None)
            if kernel is not None:
                yield module, kernel


def _flashinfer_autotune_skip_ops(
    vllm_config: VllmConfig,
    model: "torch.nn.Module",
    *,
    extensible_kv_cache: bool | None = None,
) -> set[str] | None:
    if envs.VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS is not None:
        return set(envs.VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS) or None

    from vllm.model_executor.kernels.linear import FlashInferCuteDslNvFp4LinearKernel

    skip_ops: set[str] = set()
    model_config = vllm_config.model_config
    if extensible_kv_cache is None:
        extensible_kv_cache = vllm_config.cache_config.enable_extensible_kv_cache
    if extensible_kv_cache and model_config is not None and model_config.use_mla:
        # The trtllm-gen MLA decode sweep reads arbitrary block ids, which
        # an extensible KV cache has not committed yet.
        skip_ops.add("trtllm_batch_decode_mla")
    for _, kernel in linear_kernels(model):
        # CuTe-DSL mm_fp4 tuning JIT-compiles every tactic and its
        # fallback is already the heuristic; all mm_fp4 backends share
        # the "fp4_gemm" op name, so skip only when cute-dsl is selected.
        if isinstance(kernel, FlashInferCuteDslNvFp4LinearKernel):
            skip_ops.add("fp4_gemm")
    return skip_ops or None


def flashinfer_autotune_skip_ops(runner: "GPUModelRunner") -> set[str] | None:
    return _flashinfer_autotune_skip_ops(runner.vllm_config, runner.get_model())


def _flashinfer_mm_encoder_autotune_hash(
    mm_config: MultiModalConfig, *, enable_chunked_prefill: bool
) -> str:
    return hash_factors(
        {
            "encoder_config": hash_config(mm_config),
            "enable_chunked_prefill": enable_chunked_prefill,
            "video_pruning_rate": mm_config.video_pruning_rate,
            "video_pruning_method": mm_config.video_pruning_method,
            "mm_processor_kwargs": normalize_value(mm_config.mm_processor_kwargs),
            "limit_per_prompt": normalize_value(mm_config.limit_per_prompt),
        }
    )


def get_flashinfer_mm_encoder_autotune_config(
    vllm_config: VllmConfig,
) -> MultiModalConfig | None:
    """Return the multimodal config when encoder autotuning is enabled."""
    model_config = vllm_config.model_config
    if (
        model_config is None
        or not model_config.supports_multimodal_inputs
        or not vllm_config.kernel_config.enable_flashinfer_mm_encoder_autotune
    ):
        return None
    mm_config = model_config.multimodal_config
    if mm_config is None or mm_config.skip_mm_profiling:
        return None
    return mm_config


def _normalize_config_factors_for_hash(
    vllm_config: VllmConfig, factors: dict[str, object]
) -> None:
    cache_factors = cast(dict[str, object], factors["cache"])
    cache_factors["mamba_block_size"] = None
    cache_factors["kv_cache_layout"] = None
    # torch.compile and CUDA graph settings, and the IR op providers they pick, do
    # not change which FlashInfer ops are tuned. --enable-cuda-graph-persistence
    # turns torch.compile off and must find the table of a start without it.
    factors.pop("compilation", None)
    cast(dict[str, object], factors["kernel"]).pop("ir_op_priority", None)
    if vllm_config.model_config is not None:
        model_factors = cast(dict[str, object], factors["model"])
        for name in (
            "enable_sleep_mode",
            "enable_cumem_allocator",
            "language_model_only",
            "mm_limit_per_prompt",
            "mm_enable_mm_embeds",
        ):
            model_factors.pop(name, None)


def flashinfer_autotune_config_hash(
    vllm_config: VllmConfig,
    model: "torch.nn.Module",
    *,
    extensible_kv_cache: bool | None = None,
) -> str:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    parallel_config = _normalize_parallel_config_for_hash(vllm_config.parallel_config)
    if parallel_config is not vllm_config.parallel_config:
        vllm_config = replace(vllm_config, parallel_config=parallel_config)
    factors = vllm_config.compile_factors(include_version=False)
    _normalize_config_factors_for_hash(vllm_config, factors)
    mm_config = get_flashinfer_mm_encoder_autotune_config(vllm_config)
    if mm_config is not None:
        factors["flashinfer_mm_encoder_autotune"] = (
            _flashinfer_mm_encoder_autotune_hash(
                mm_config,
                enable_chunked_prefill=vllm_config.scheduler_config.enable_chunked_prefill,
            )
        )
    if vllm_config.parallel_config.data_parallel_size > 1:
        factors = {**factors, "dp_gathered_moe_buckets": True}
    # DP runs with padding skip tune TRT-LLM MoE's precomputed-routing ops
    # instead of the logits ops; a cache from before lacks them, and a hit
    # skips all tuning.
    if (
        vllm_config.parallel_config.data_parallel_size > 1
        and envs.VLLM_MOE_SKIP_PADDING
        and not envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY
        and any(
            isinstance(m, RoutedExperts) and m.supports_precomputed_routing
            for m in model.modules()
        )
    ):
        factors = {**factors, "moe_routed": True}
    factors = {
        **factors,
        "flashinfer": _flashinfer_identity(),
        "skip_ops": sorted(
            _flashinfer_autotune_skip_ops(
                vllm_config, model, extensible_kv_cache=extensible_kv_cache
            )
            or ()
        ),
    }
    return hash_factors(factors)


def flashinfer_autotune_cache_hash(runner: "GPUModelRunner") -> str:
    return flashinfer_autotune_config_hash(runner.vllm_config, runner.get_model())


def flashinfer_autotune_root() -> Path:
    """Root directory of the FlashInfer autotune cache (no runner needed)."""
    override_dir = envs.VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR
    if override_dir:
        return Path(override_dir).expanduser()
    from flashinfer.jit import env as flashinfer_jit_env

    flashinfer_workspace = flashinfer_jit_env.FLASHINFER_WORKSPACE_DIR
    return (
        Path(envs.VLLM_CACHE_ROOT)
        / "flashinfer_autotune_cache"
        / flashinfer_workspace.parent.name
        / flashinfer_workspace.name
    )


def flashinfer_autotune_filename(dp_rank: int, rank: int) -> str:
    """Per-rank cache filename, shared by the engine reader and D2D exchange."""
    return f"autotune_configs_dp{dp_rank}_rank{rank}.json"


def resolve_flashinfer_autotune_file(runner: "GPUModelRunner") -> Path:
    output_dir = flashinfer_autotune_root() / flashinfer_autotune_cache_hash(runner)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / "autotune_configs.json"


def resolve_rank_flashinfer_autotune_file(runner: "GPUModelRunner") -> Path:
    """The per-rank variant of `resolve_flashinfer_autotune_file`."""
    from vllm.distributed.parallel_state import get_world_group

    path = resolve_flashinfer_autotune_file(runner)
    dp_rank = runner.vllm_config.parallel_config.data_parallel_rank
    return path.with_name(
        flashinfer_autotune_filename(dp_rank, get_world_group().rank_in_group)
    )


def stored_rank_flashinfer_autotune_files(runner: "GPUModelRunner") -> list[Path]:
    """The tables a start that does not tune itself can serve, best first.

    --enable-cuda-graph-persistence turns the extensible KV cache off. A plain
    start has it on, and then leaves MLA decode out of its table and its key.
    """
    path = resolve_rank_flashinfer_autotune_file(runner)
    plain_hash = flashinfer_autotune_config_hash(
        runner.vllm_config, runner.get_model(), extensible_kv_cache=True
    )
    plain_path = flashinfer_autotune_root() / plain_hash / path.name
    return [path] if plain_path == path else [path, plain_path]


def is_flashinfer_autotune_enabled(vllm_config: VllmConfig) -> bool:
    from vllm.platforms import current_platform
    from vllm.utils.flashinfer import has_flashinfer

    return (
        vllm_config.kernel_config.enable_flashinfer_autotune
        and has_flashinfer()
        and current_platform.has_device_capability(90)
    )


def is_flashinfer_autotune_v2_enabled(vllm_config: VllmConfig) -> bool:
    from vllm.distributed.parallel_state import get_node_count, get_world_group
    from vllm.utils.flashinfer import has_flashinfer_autotune_v2

    # Elastic EP transfers tuning state to joining workers with v1
    # save_configs/load_configs, which do not export managed-store winners.
    if vllm_config.parallel_config.enable_elastic_ep:
        return False
    # PP stages profile independently. Keep their group-scoped v1 files until
    # managed-cache reads and publishes can be isolated across tuning groups.
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        return False
    if not has_flashinfer_autotune_v2():
        return False
    # Use the initialized topology: Ray may span nodes with config.nnodes=1.
    # A cache hit skips profiling collectives, so node-local stores with
    # different contents cannot safely participate in synchronized tuning.
    if get_node_count() != 1:
        logger.info_once(
            "Using legacy FlashInfer autotune cache synchronization for "
            "multi-node deployments; managed-cache synchronization is "
            "currently supported only within one node."
        )
        return False
    # Lift this gate after pinning a release with the fix below and validating
    # distributed managed-cache tuning: https://github.com/flashinfer-ai/flashinfer/pull/6185
    if get_world_group().world_size > 1:
        logger.info_once(
            "Using legacy FlashInfer autotune cache synchronization for "
            "multi-rank deployments until FlashInfer coordinates cache hits."
        )
        return False
    return True


def use_flashinfer_autotune_v2(runner: "GPUModelRunner") -> bool:
    return is_flashinfer_autotune_v2_enabled(runner.vllm_config)


def resolve_flashinfer_autotune_v2_root() -> Path | None:
    """Placement root for FlashInfer's managed autotune store.

    Unlike `resolve_flashinfer_autotune_file`, no vLLM-side identity
    (config hash, flashinfer version, arch) is folded into the path: the
    managed store keys entries per op and hashes the software/hardware
    environment itself. `None` selects FlashInfer's default root.
    """
    override_dir = envs.VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR
    return Path(override_dir).expanduser() if override_dir else None


def sync_flashinfer_autotune_cache(
    runner: "GPUModelRunner",
    group: "GroupCoordinator",
) -> None:
    cache: bytes | str | None = None
    if (
        group.rank_in_group == 0
        and runner.vllm_config.kernel_config.enable_flashinfer_autotune
    ):
        try:
            from vllm.platforms import current_platform
            from vllm.utils.flashinfer import has_flashinfer

            if has_flashinfer() and current_platform.has_device_capability(90):
                from flashinfer.autotuner import AutoTuner

                with tempfile.TemporaryDirectory() as temp_dir:
                    path = Path(temp_dir) / "autotune_configs.json"
                    AutoTuner.get().save_configs(str(path))
                    cache = path.read_bytes()
        except Exception as exc:
            cache = f"{type(exc).__name__}: {exc}"

    cache = group.broadcast_object(cache)
    if isinstance(cache, str):
        raise RuntimeError(f"Failed to serialize FlashInfer autotune state: {cache}")
    if cache is None or group.rank_in_group == 0:
        return

    from flashinfer.autotuner import AutoTuner

    with tempfile.NamedTemporaryFile() as f:
        f.write(cache)
        f.flush()
        if not AutoTuner.get().load_configs(f.name):
            raise RuntimeError("FlashInfer autotune cache is incompatible")


def write_flashinfer_autotune_cache(cache_path: Path, contents: bytes) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=cache_path.parent, suffix=".tmp", prefix=f".{cache_path.name}."
    )
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(contents)
        os.replace(tmp_path, cache_path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_path)
        raise
