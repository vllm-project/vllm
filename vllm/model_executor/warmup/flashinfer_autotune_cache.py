# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer autotune cache helpers."""

import json
import os
import sys
import tempfile
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch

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
    for module in model.modules():
        for holder_name in ("quant_method", "scheme"):
            kernel = getattr(getattr(module, holder_name, None), "kernel", None)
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


def _autotune_cache_fingerprint(path: Path) -> tuple[str, int] | None:
    """Identify a saved autotune file by its FlashInfer metadata and size."""
    try:
        configs = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(configs, dict):
        return None
    metadata = configs.pop("_metadata", None)
    return json.dumps(metadata, sort_keys=True), len(configs)


def _all_ranks_have_matching_cache(path: Path, group) -> bool:
    """True iff every rank in `group` has its own, mutually consistent file."""
    fingerprint = _autotune_cache_fingerprint(path)
    if group.world_size == 1:
        return fingerprint is not None
    gathered: list[tuple[str, int] | None] = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, fingerprint, group=group.cpu_group)
    return fingerprint is not None and all(f == fingerprint for f in gathered)


def _cutedsl_replay_buckets(file_configs: dict) -> tuple[int, ...] | None:
    """Extract winning M values, or request all candidates for unknown profiles."""
    import ast

    buckets: set[int] = set()
    for key, (runner_name, _) in file_configs.items():
        if "cutedsl" not in runner_name.lower():
            continue
        try:
            # Decode only nearest_profile. Extras can contain unquoted dtypes.
            cache_key = ast.parse(key, mode="eval").body
            if not isinstance(cache_key, ast.Tuple):
                return None
            num_tokens = ast.literal_eval(cache_key.elts[2])[0][0]
        except (SyntaxError, ValueError, LookupError, TypeError, RecursionError):
            return None
        if type(num_tokens) is not int or num_tokens <= 0:
            return None
        buckets.add(num_tokens)
    return tuple(sorted(buckets))


def load_flashinfer_autotune_cache(
    runner: "GPUModelRunner", cache_path: Path, tuner, tune_group: "GroupCoordinator"
) -> tuple[bool, tuple[int, ...] | None]:
    """Agree on the legacy cache hit before the tuning sweep.

    An empty tuple skips replay. If any winning profile is unreadable, all
    ranks get None and replay every candidate in the same order.
    """
    config = runner.vllm_config
    cache_group = tune_group
    # MoE dummy runs also synchronize DP peers within the same pipeline stage.
    if (
        config.parallel_config.pipeline_parallel_size > 1
        and config.model_config is not None
        and config.model_config.is_moe
    ):
        from vllm.distributed.parallel_state import get_ep_group

        cache_group = get_ep_group()

    if not _all_ranks_have_matching_cache(cache_path, cache_group):
        return False, ()

    loaded = tuner.load_configs(str(cache_path))
    local_buckets: tuple[int, ...] | None = ()
    if loaded and config.kernel_config.enable_jit_warmup:
        local_buckets = _cutedsl_replay_buckets(tuner._file_configs)

    local = (loaded, local_buckets)
    gathered = [local] * cache_group.world_size
    if cache_group.world_size > 1:
        torch.distributed.all_gather_object(
            gathered, local, group=cache_group.cpu_group
        )
    if not all(ok for ok, _ in gathered):
        tuner.clear_cache()
        return False, ()
    buckets: set[int] = set()
    for _, rank_buckets in gathered:
        if rank_buckets is None:
            return True, None
        buckets.update(rank_buckets)
    return True, tuple(sorted(buckets))


def flashinfer_autotune_buckets(
    runner: "GPUModelRunner", num_tokens: int
) -> tuple[int, tuple[int, ...]]:
    """Use the same candidate buckets for tuning and replay."""
    import vllm.utils.flashinfer as fi_utils

    # The drafter may use more tokens than this pass in the same dummy run.
    # Include its max M when building the autotune buckets.
    max_tuning_tokens = num_tokens
    speculator = runner.speculator
    if speculator is not None:
        num_query_per_req = speculator.num_query_per_req
        num_draft_reqs = min(
            num_tokens,
            runner.max_num_reqs,
            runner.max_num_tokens // num_query_per_req,
        )
        max_tuning_tokens = max(max_tuning_tokens, num_draft_reqs * num_query_per_req)

    tuning_buckets = fi_utils.flashinfer_get_hybrid_num_tokens_buckets(
        max_tuning_tokens
    )
    return max_tuning_tokens, tuning_buckets


def _map_to_hybrid_bucket_uncapped(bucket: int) -> int:
    try:
        from flashinfer.fused_moe.utils import map_to_hybrid_bucket_uncapped
    except ImportError:
        return bucket
    return map_to_hybrid_bucket_uncapped(bucket)


def warmup_cached_cutedsl_winners(
    runner: "GPUModelRunner",
    cached_buckets: tuple[int, ...] | None,
    token_counts: tuple[int, ...],
    run_mm_encoder: Callable[["GPUModelRunner"], None],
    *,
    skip_attn: bool,
    **autotune_kwargs,
) -> None:
    """Compile the selected executors without profiling tactics again."""
    from vllm.utils.flashinfer import autotune

    candidates = {
        bucket
        for num_tokens in token_counts
        for bucket in flashinfer_autotune_buckets(runner, num_tokens)[1]
        if bucket <= runner.max_num_tokens
    }
    if cached_buckets is not None:
        # Off-grid maxima can be stored as either the capped or the rounded M.
        cached = set(cached_buckets)
        candidates = {
            b
            for b in candidates
            if b in cached or _map_to_hybrid_bucket_uncapped(b) in cached
        }
    with torch.inference_mode(), autotune(tune_mode=False, **autotune_kwargs):
        if candidates:
            buckets = sorted(candidates)
            logger.info("Warming up cached FlashInfer CuTeDSL buckets %s.", buckets)
            # Only a model with an already loaded indexer needs this extra pass.
            attention = sys.modules.get("vllm.models.deepseek_v41.attention")
            for bucket in buckets:
                runner._dummy_run(
                    num_tokens=bucket,
                    skip_eplb=True,
                    is_profile=True,
                    randomize_inputs=True,
                    skip_attn=skip_attn,
                )
                if attention is not None:
                    attention.autotune_indexer_wq_b(runner.get_model(), bucket)
        run_mm_encoder(runner)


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
