# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.ops.ssm_state_quantization import (
    dequantize_ssm_state,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    flashinfer_replayssm_autotune_supported,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def _replayssm_autotune_kwargs(
    runner: "GPUModelRunner",
    max_token_prefill_kwargs: dict[str, Any],
) -> tuple[int, dict[str, Any]] | None:
    config = runner.vllm_config
    if not config.use_flashinfer_replayssm:
        return None
    if not flashinfer_replayssm_autotune_supported():
        logger.info_once(
            "Skipping FlashInfer ReplaySSM autotuning because "
            "flashinfer.mamba.checkpointing_ssu.CheckpointingSSURunner "
            "is unavailable."
        )
        return None
    from vllm.v1.worker.extensible_kv_cache import num_committable_kv_blocks

    query_len = runner.decode_query_len
    # Block 0 is the null block; the dummy slots must be committed memory.
    max_num_reqs = min(
        runner.scheduler_config.max_num_seqs,
        runner.max_num_tokens // query_len,
        num_committable_kv_blocks(runner) - 1,
    )
    if max_num_reqs <= 0:
        logger.warning_once(
            "Skipping FlashInfer ReplaySSM autotuning because no non-padding "
            "state slot is available."
        )
        return None

    decode_kwargs = {
        **max_token_prefill_kwargs,
        "num_tokens": max_num_reqs * query_len,
        "uniform_decode": True,
        "valid_dummy_state_slots": True,
    }
    return max_num_reqs, decode_kwargs


@contextmanager
def _temporary_replayssm_autotune_state(
    runner: "GPUModelRunner",
    max_num_reqs: int,
    *,
    prepare_dummy_block_tables: bool = True,
) -> Generator[None]:
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2

    reset_tensors: list[torch.Tensor] = []
    scale_tensors: list[torch.Tensor] = []
    quantized_modules: list[MambaMixer2] = []
    for module in runner.get_model().modules():
        if not isinstance(module, MambaBase) or not module.use_replayssm:
            continue
        assert module.replayssm_buffer_len is not None
        pages = module.kv_cache
        if module.use_request_local_replay_ring:
            # Dummy requests use zero-based indices, unlike physical pages.
            reset_tensors.append(module.request_replay_tracker[:max_num_reqs])
            pages = (*pages, *module.replayssm_buffers[:3])
        for tensor in pages:
            if tensor.numel():
                # Overlaid groups may start at the same address with different
                # widths. Preserve each bounded view; clearing twice is harmless.
                reset_tensors.append(tensor[1 : max_num_reqs + 1])
        # Only Mamba2 keeps 8-bit SSM state, with an FP32 scale page.
        if (
            isinstance(module, MambaMixer2)
            and module.ssm_state_quantized
            and module.ssm_state_scale.numel()
        ):
            scale_tensors.append(module.ssm_state_scale)
            quantized_modules.append(module)
    # Warm kernels from zero state; 8-bit zero checkpoints decode with scale 1.
    for tensor in reset_tensors:
        tensor.zero_()
    for tensor in scale_tensors:
        tensor[1 : max_num_reqs + 1].fill_(1.0)
    # Compile the 8-bit load, store and detached-store variants here, on one
    # zeroed slot, so that no prefill compiles one while serving.
    for module in quantized_modules:
        slot = torch.ones(1, dtype=torch.int32, device=module.ssm_state_scale.device)
        states = dequantize_ssm_state(
            module.kv_cache[1],
            module.ssm_state_scale,
            slot,
            torch.ones_like(slot, dtype=torch.bool),
        )
        module.store_quantized_ssm_state(states, slot)
        module.store_quantized_ssm_state(
            states, slot, source_indices=torch.zeros_like(slot, dtype=torch.int64)
        )

    try:
        yield
    finally:
        if prepare_dummy_block_tables:
            runner.block_tables.get_dummy_block_tables(max_num_reqs)
        for tensor in reset_tensors:
            tensor.zero_()


def replayssm_lifecycle_warmup(runner: "GPUModelRunner") -> None:
    """Warm request lifecycle kernels with bounded, non-padding cache slots."""
    config = runner.vllm_config
    if not config.use_replayssm_trackers:
        return
    from vllm.v1.worker.extensible_kv_cache import (
        ensure_kv_cache_blocks,
        num_committable_kv_blocks,
    )

    # Use a separate scratch block for the rings during materialization.
    ring_slots = int(config.use_request_local_replay_ring)
    num_slots = min(num_committable_kv_blocks(runner) - 1 - ring_slots, 2)
    if num_slots <= 0:
        return

    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.v1.core.kv_cache_utils import (
        is_mamba_group,
        is_mamba_prefix_caching_group,
    )
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.replayssm_utils import ReplaySSMModelContext

    grouped = []
    for group_id, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        if not is_mamba_group(group):
            continue
        mixers = [
            layer
            for name in group.layer_names
            if isinstance(
                layer := config.compilation_config.static_forward_context[name],
                MambaBase,
            )
            and layer.use_replayssm_trackers
        ]
        if not mixers:
            continue
        spec = group.kv_cache_specs[group.layer_names[0]]
        assert isinstance(spec, MambaSpec)
        prefix_caching = is_mamba_prefix_caching_group(group)
        table = runner.block_tables.input_block_tables[group_id]
        # Match the runtime stride without changing its block-table contents.
        scratch_table = torch.empty_strided(
            (1, 2), table.stride(), dtype=table.dtype, device=table.device
        )
        scratch_table[0, 0] = 1
        scratch_table[0, 1] = num_slots
        grouped.append((mixers, spec, scratch_table))
        # Homogeneous layer/group counts are runtime values, not JIT keys.
        # One group warms the kernels without overlapping shared scratch pages.
        break
    if not grouped:
        return

    ensure_kv_cache_blocks(runner, 1 + num_slots + ring_slots)
    with _temporary_replayssm_autotune_state(
        runner, num_slots + ring_slots, prepare_dummy_block_tables=False
    ):
        context = ReplaySSMModelContext.create(
            grouped, runner.max_num_reqs, materialize_prefixes=prefix_caching
        )
        device = grouped[0][2].device
        block_size = grouped[0][1].block_size
        query_len = runner.decode_query_len
        idx_mapping = torch.zeros(1, dtype=torch.int64, device=device)
        live_cols = (
            torch.ones(1, dtype=torch.int32, device=device) if prefix_caching else None
        )
        if prefix_caching:
            context.reset_new_slots(
                idx_mapping=idx_mapping,
                src_cols=torch.full((1,), -1, dtype=torch.int32, device=device),
                dst_cols=live_cols,
                num_reqs=1,
            )
        if context.request_slots:
            for layer in context.mixers:
                layer.replay_indices.batch_ring_blocks[:1].fill_(num_slots + 1)
        context.postprocess(
            idx_mapping=idx_mapping,
            query_metadata=torch.tensor(
                [0, query_len],
                dtype=torch.int32,
                device=device,
            ),
            query_metadata_is_cumulative=True,
            num_computed_tokens=torch.full(
                (1,),
                block_size,
                dtype=torch.int32,
                device=device,
            ),
            num_computed_is_post_step=True,
            num_accepted_tokens=torch.ones(1, dtype=torch.int32, device=device),
            is_prefilling=torch.zeros(1, dtype=torch.bool, device=device),
            live_cols=live_cols,
            num_reqs=1,
        )


def replayssm_autotune_warmup(runner: "GPUModelRunner") -> None:
    from vllm.v1.worker.extensible_kv_cache import ensure_kv_cache_blocks

    max_token_prefill_kwargs = {
        "num_tokens": runner.scheduler_config.max_num_batched_tokens,
        "skip_eplb": True,
        "is_profile": True,
        "randomize_inputs": True,
    }
    autotune = _replayssm_autotune_kwargs(runner, max_token_prefill_kwargs)
    if autotune is None:
        return
    max_num_reqs, decode_kwargs = autotune
    ensure_kv_cache_blocks(runner, 1 + max_num_reqs)
    with _temporary_replayssm_autotune_state(runner, max_num_reqs):
        runner._dummy_run(**decode_kwargs)
