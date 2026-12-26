# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extra TP8 mailbox shapes for K3.1 EP32/48/64 k5 and k7 target and draft logits."""


def small_seats(k):
    """Request capacities that `VLLM_K31_HYB_SMALL_SEATS` adds at EP32."""
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none

    if not envs.VLLM_K31_HYB_SMALL_SEATS:
        return ()
    cfg = get_current_vllm_config_or_none()
    if cfg is not None and cfg.parallel_config.data_parallel_size != 4:
        return ()
    return (8, 12, 16) if k == 5 else (8, 12)


def compact_seats(dp, k):
    """Request capacities of the compact decode caches at EP32 and EP64."""
    if dp != 4:
        return () if k == 5 else (16,)
    return small_seats(k) + ((24, 32, 40, 48, 64) if k == 5 else (16, 24, 32))


def _hybrid_config(tp, device, shard):
    if tp != 8 or shard != 20480:
        return None
    import torch

    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    if cfg is None or cfg.speculative_config is None:
        return None
    k = cfg.speculative_config.num_speculative_tokens
    pc = cfg.parallel_config
    if not (
        pc.enable_expert_parallel
        and pc.tensor_parallel_size == pc.decode_context_parallel_size == 8
        and pc.pipeline_parallel_size == 1
        and k in (5, 7)
        and pc.data_parallel_size in (4, 6, 8)
        and torch.cuda.get_device_capability(device) == (10, 3)
    ):
        return None
    return cfg


def is_hybrid(tp, device, shard):
    """An expert-parallel TP8 DCP8 decode engine."""
    return _hybrid_config(tp, device, shard) is not None


def _standalone_config(tp, device, shard):
    """GB300 standalone TP8 DCP8 shapes for K3.1."""
    if tp != 8 or shard != 20480:
        return None
    import torch

    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    if cfg is None or cfg.speculative_config is None:
        return None
    # DSpark can override target TP and always sets its own PP to one.
    pc = getattr(cfg.speculative_config, "target_parallel_config", None)
    if pc is None:
        return None
    k = cfg.speculative_config.num_speculative_tokens
    if (
        pc.enable_expert_parallel
        or pc.tensor_parallel_size != 8
        or pc.decode_context_parallel_size != 8
        or pc.pipeline_parallel_size != 1
        or pc.data_parallel_size != 1
        or k not in (5, 7)
        or torch.cuda.get_device_capability(device) != (10, 3)
    ):
        return None
    return k, cfg.scheduler_config.max_num_seqs


def standalone_logits_rows(tp, device, shard):
    """Target rows above the original 40-row table and its k5 remap."""
    config = _standalone_config(tp, device, shard)
    if config is None:
        return ()
    k, cap = config
    first, last = (8, 12) if k == 5 else (6, 9)
    return tuple(b * (k + 1) for b in range(first, min(last, cap) + 1))


def standalone_arnorm_rows(tp, device, shard):
    """Exact two-shot residual reduction over a single TP8 DSpark group."""
    config = _standalone_config(tp, device, shard)
    if config is None:
        return ()
    k, cap = config
    # Ten residual sites alternate the two mailboxes. B1 was within noise.
    # Above 64 rows the existing reduction uses a different rounding order.
    last = min(64 // k, cap)
    return tuple(k * b for b in range(2, last + 1))


def hybrid_arnorm_rows(tp, device, shard):
    """EP48 DSpark widths where two-shot matches one-shot bit for bit."""
    cfg = _hybrid_config(tp, device, shard)
    if cfg is None or cfg.parallel_config.data_parallel_size != 6:
        return ()
    k = cfg.speculative_config.num_speculative_tokens
    # B1 saves less than 5 us over the ten sites. Above 64 rows the
    # FlashInfer fallback uses a different RMS reduction order.
    last = min(64 // k, cfg.scheduler_config.max_num_seqs)
    return tuple(k * b for b in range(2, last + 1))


def wide_logits_batches(tp, device, shard, *, k=5):
    """Full batches above the target and drafter's 72/64 row limits."""
    cfg = _hybrid_config(tp, device, shard)
    if cfg is None or cfg.speculative_config.num_speculative_tokens != k:
        return ()
    dp, cap = cfg.parallel_config.data_parallel_size, cfg.scheduler_config.max_num_seqs
    first = 13 if k == 5 else 10
    if dp == 4 or (k == 7 and dp == 8):
        return tuple(range(first, cap + 1)) if cap in compact_seats(dp, k) else ()
    return tuple(range(first, min(16, cap) + 1))


def wide_logits_rows(tp, device, shard, *, draft):
    """Build the same exact row set on all ranks before capture."""
    return tuple(
        b * (k if draft else k + 1)
        for k in (5, 7)
        for b in wide_logits_batches(tp, device, shard, k=k)
    )


def hybrid_context_rows(tp, device, shard):
    """Extra context projection rows for the EP32 and EP48 draft on DCP8."""
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    if cfg is None or cfg.parallel_config.data_parallel_size not in (4, 6):
        return ()
    return tuple(
        (k + 1) * b
        for k in (5, 7)
        for b in wide_logits_batches(tp, device, shard, k=k)
        if (k + 1) * b > 80
    )
