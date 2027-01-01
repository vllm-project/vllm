# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer autotune cache helpers."""

import functools
import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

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
    vllm_config: VllmConfig, model: "torch.nn.Module"
) -> set[str] | None:
    if envs.VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS is not None:
        return set(envs.VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS) or None

    from vllm.model_executor.kernels.linear import FlashInferCuteDslNvFp4LinearKernel

    skip_ops: set[str] = set()
    model_config = vllm_config.model_config
    if (
        vllm_config.cache_config.enable_extensible_kv_cache
        and model_config is not None
        and model_config.use_mla
    ):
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
    vllm_config: VllmConfig, model: "torch.nn.Module"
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
        "skip_ops": sorted(_flashinfer_autotune_skip_ops(vllm_config, model) or ()),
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


def shard_flashinfer_tuning_buckets(
    tuning_buckets: Iterable[int],
    rank: int,
    world_size: int,
) -> tuple[int, ...]:
    """Stride-partition sorted tuning buckets across ranks (`[rank::world_size]`).

    Striding keeps each bucket on the same rank across multi-pass dummy runs
    (where deferred-finalize passes use a prefix of the full bucket list) and
    balances large-M token load evenly across ranks. Overflow ranks receive
    the smallest bucket so every rank passes a non-empty `tuning_buckets`.
    """
    unique_buckets = tuple(sorted(set(tuning_buckets)))
    if world_size <= 1 or not unique_buckets:
        return unique_buckets
    return unique_buckets[rank::world_size] or (unique_buckets[0],)


def _model_param_shape_digest(model: Any) -> str:
    digest = hashlib.sha256()
    has_tensors = False
    for accessor in ("named_parameters", "named_buffers"):
        fn = getattr(model, accessor, None)
        if not callable(fn):
            continue
        for name, tensor in fn():
            has_tensors = True
            digest.update(
                f"{accessor}:{name}:{tuple(tensor.shape)}:{tensor.dtype}\n".encode()
            )
    return digest.hexdigest() if has_tensors else ""


def can_shard_flashinfer_autotune(
    runner: "GPUModelRunner",
    tune_group: "GroupCoordinator",
) -> bool:
    """True iff ranks in `tune_group` can safely shard legacy autotune buckets.

    Requires FlashInfer >= 0.7.6 with rank-independent cache keys (checked via
    `has_flashinfer_rank_independent_autotune()`) and identical hardware /
    software identity and model tensor shapes across every rank in `tune_group`.
    """
    if tune_group.world_size <= 1:
        return False
    from vllm.utils.flashinfer import has_flashinfer_rank_independent_autotune

    if not has_flashinfer_rank_independent_autotune():
        return False

    import torch

    signature = (
        _flashinfer_identity(),
        _model_param_shape_digest(runner.get_model()),
        _model_param_shape_digest(
            runner.get_draft_model() if hasattr(runner, "get_draft_model") else None
        ),
    )
    gathered: list[Any] = [None] * tune_group.world_size
    torch.distributed.all_gather_object(gathered, signature, group=tune_group.cpu_group)
    return all(sig == gathered[0] for sig in gathered)


def merge_flashinfer_autotune_configs(
    gathered: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically merge per-rank FlashInfer autotune config dicts."""
    metadata: Any = None
    records: dict[str, Any] = {}
    entries: dict[str, Any] = {}
    for cfg in gathered:
        if not isinstance(cfg, dict):
            continue
        if metadata is None and "_metadata" in cfg:
            metadata = cfg["_metadata"]
        cfg_records = cfg.get("_records")
        if isinstance(cfg_records, dict):
            for namespace, ns_records in cfg_records.items():
                if isinstance(ns_records, dict):
                    if not ns_records:
                        continue
                    merged_ns = records.setdefault(namespace, {})
                    if isinstance(merged_ns, dict):
                        for rk, rv in ns_records.items():
                            merged_ns.setdefault(rk, rv)
                else:
                    records.setdefault(namespace, ns_records)
        for key, value in cfg.items():
            # FlashInfer reserves underscore-prefixed top-level keys (e.g.
            # "_metadata", "_records", "_generation") for file-level metadata.
            if key.startswith("_"):
                continue
            entries.setdefault(key, value)

    merged: dict[str, Any] = {}
    if metadata is not None:
        merged["_metadata"] = metadata
    if records:
        merged["_records"] = {
            ns: (
                {k: ns_val[k] for k in sorted(ns_val)}
                if isinstance(ns_val, dict)
                else ns_val
            )
            for ns, ns_val in sorted(records.items())
        }
    for key in sorted(entries):
        merged[key] = entries[key]
    return merged


@functools.cache
def _get_solo_flashinfer_autotune_group(_pid: int) -> Any:
    from datetime import timedelta

    from torch.distributed import HashStore, PrefixStore

    from vllm.distributed.utils import init_gloo_process_group

    return init_gloo_process_group(
        PrefixStore("flashinfer_autotune_solo", HashStore()),
        group_rank=0,
        group_size=1,
        timeout=timedelta(seconds=60),
    )


def get_solo_flashinfer_autotune_group() -> Any:
    """Return a cached rank-local size-1 Gloo ProcessGroup for sharded tuning.

    Using a singleton Gloo group instead of `None` keeps FlashInfer's
    group-mode per-tactic OOM handling (`autotuner.py:3786`, skipping only
    the OOMing tactic rather than early-returning from the op) and
    `cake_group_tuning()` parity without cross-rank sync or world-wide
    `new_group()` collectives (safe under asymmetric PP stages). Keyed by
    PID so forked child processes never reuse a parent's Gloo group.
    """
    return _get_solo_flashinfer_autotune_group(os.getpid())


def merge_sharded_flashinfer_autotune_configs(
    tuner: Any,
    tune_group: "GroupCoordinator",
) -> bool | None:
    """Gather each rank's sharded autotune results and load the merged table.

    Returns:
        `True` if merged entries were loaded unanimously across `tune_group`,
        `None` if no rank produced any entries (nothing to merge or retry), or
        `False` if loading the merged table failed on at least one rank.

    """
    import torch

    with tempfile.TemporaryDirectory() as tmp_dir:
        local_path = Path(tmp_dir) / "local.json"
        tuner.save_configs(str(local_path))
        try:
            local_cfg = (
                json.loads(local_path.read_text()) if local_path.is_file() else {}
            )
        except (OSError, ValueError):
            local_cfg = {}

        gathered: list[dict[str, Any]] = [{}] * tune_group.world_size
        torch.distributed.all_gather_object(
            gathered, local_cfg, group=tune_group.cpu_group
        )
        merged = merge_flashinfer_autotune_configs(gathered)
        has_entries = any(not k.startswith("_") for k in merged) or bool(
            merged.get("_records")
        )
        if not has_entries:
            return None

        merged_path = Path(tmp_dir) / "merged.json"
        merged_path.write_text(json.dumps(merged, indent=2))
        tuner.clear_cache()
        loaded = bool(tuner.load_configs(str(merged_path)))
        loaded_by_rank: list[bool | None] = [None] * tune_group.world_size
        torch.distributed.all_gather_object(
            loaded_by_rank, loaded, group=tune_group.cpu_group
        )
        if not all(loaded_by_rank):
            logger.warning(
                "Failed to load merged FlashInfer autotune configs across ranks."
            )
            tuner.clear_cache()
            # FlashInfer's clear_cache() resets _dirty = False, but clear it
            # explicitly so a failed merge never persists an empty file that
            # would match _all_ranks_have_matching_cache on the next startup.
            tuner._dirty = False
            return False
        return True
