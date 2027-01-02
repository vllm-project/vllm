# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.v1.core.utils import create_requests, new_kv_cache_group
from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.model_executor.layers.mamba.abstract import get_mamba_num_speculative_blocks
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.structured_output import StructuredOutputManager

DFLASH_TARGET_DIR = "Qwen/Qwen3-8B"
DFLASH_DRAFT_DIR = "z-lab/Qwen3-8B-DFlash-b16"

BLOCK_SIZE = 16
NUM_BLOCKS = 8
NUM_SPECULATIVE_TOKENS = 3


def _dflash_speculative_config(
    num_speculative_tokens: int, **kwargs
) -> SpeculativeConfig:
    model_config = ModelConfig(
        model=DFLASH_TARGET_DIR, runner="generate", max_model_len=100
    )
    kwargs.setdefault("model", DFLASH_DRAFT_DIR)
    kwargs.setdefault("method", "dflash")
    return SpeculativeConfig(
        target_model_config=model_config,
        target_parallel_config=ParallelConfig(),
        num_speculative_tokens=num_speculative_tokens,
        **kwargs,
    )


def _create_dflash_scheduler(
    num_speculative_tokens: int, enable_prefix_caching: bool = False, **kwargs
) -> Scheduler:
    speculative_config = _dflash_speculative_config(num_speculative_tokens, **kwargs)
    model_config = speculative_config.target_model_config
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=8192,
        max_model_len=model_config.max_model_len,
        is_encoder_decoder=model_config.is_encoder_decoder,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
    )
    kv_transfer_config = None
    if (
        speculative_config.prefill_context_kv_only
        or speculative_config.prefill_skip_draft_verification
    ):
        kv_transfer_config = KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"shared_storage_path": "local_storage"},
        )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
        speculative_config=speculative_config,
        kv_transfer_config=kv_transfer_config,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    cache_config.num_gpu_blocks = NUM_BLOCKS
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def test_dflash_prefill_reserves_lookahead_blocks():
    scheduler = _create_dflash_scheduler(NUM_SPECULATIVE_TOKENS)

    assert scheduler.num_lookahead_tokens == NUM_SPECULATIVE_TOKENS + 1

    (request,) = create_requests(
        num_requests=1,
        num_tokens=BLOCK_SIZE,
        block_size=BLOCK_SIZE,
    )
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[request.request_id] == BLOCK_SIZE
    # prefill block + one lookahead block
    assert len(output.scheduled_new_reqs[0].block_ids[0]) == 2


@pytest.mark.parametrize(
    ("prefill_context_kv_only", "num_spec_tokens", "num_blocks"),
    [(True, 0, 1), (False, NUM_SPECULATIVE_TOKENS, 2)],
)
def test_dflash_prefill_context_kv_only_schedules_no_drafts(
    prefill_context_kv_only, num_spec_tokens, num_blocks
):
    # The drafter only stores its context K/V (MRV2): no drafts, and no
    # lookahead block past the prompt's.
    scheduler = _create_dflash_scheduler(
        NUM_SPECULATIVE_TOKENS, prefill_context_kv_only=prefill_context_kv_only
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=BLOCK_SIZE,
        block_size=BLOCK_SIZE,
    )
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.num_spec_tokens_to_schedule == num_spec_tokens
    assert len(output.scheduled_new_reqs[0].block_ids[0]) == num_blocks


@pytest.mark.parametrize(
    ("context_kv_only", "skip_verification", "scratch", "lookahead"),
    [(True, False, 3, 0), (False, True, 0, 4), (True, True, 0, 0)],
)
def test_prefill_full_prefix_hit_is_not_padded(
    context_kv_only, skip_verification, scratch, lookahead
):
    """DFlash context KV and target Mamba scratch are independent reservations."""
    scheduler = _create_dflash_scheduler(
        NUM_SPECULATIVE_TOKENS,
        enable_prefix_caching=True,
        prefill_context_kv_only=context_kv_only,
        prefill_skip_draft_verification=skip_verification,
    )
    first, second = create_requests(
        num_requests=2,
        num_tokens=2 * BLOCK_SIZE + 1,
        block_size=BLOCK_SIZE,
        same_prompt=True,
    )
    scheduler.add_request(first)
    scheduler.schedule()
    scheduler.add_request(second)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[second.request_id] == 1
    assert not output.scheduled_spec_decode_tokens
    assert get_mamba_num_speculative_blocks(scheduler.vllm_config) == scratch
    assert scheduler.num_lookahead_tokens == lookahead


def test_prefill_context_kv_only_config():
    config = _dflash_speculative_config(
        NUM_SPECULATIVE_TOKENS,
        prefill_context_kv_only=True,
        enable_adaptive_verification=True,
        num_speculative_tokens_per_batch_size=[(1, 16, 1)],
    )
    # Nothing is drafted, so the options for verifying drafts are turned off.
    assert not config.enable_adaptive_verification
    assert config.num_speculative_tokens_per_batch_size is None
    assert config.num_speculative_tokens == NUM_SPECULATIVE_TOKENS

    # Only an instance that sends KV has a decode instance to read it.
    with pytest.raises(ValueError, match="produces KV"):
        VllmConfig(model_config=config.target_model_config, speculative_config=config)

    with pytest.raises(ValueError, match="prefill_context_kv_only is not supported"):
        _dflash_speculative_config(
            NUM_SPECULATIVE_TOKENS,
            model=None,
            method="ngram",
            prefill_context_kv_only=True,
        )


def test_dflash_first_prefill_query_window_fits_allocated_blocks():
    scheduler = _create_dflash_scheduler(NUM_SPECULATIVE_TOKENS)

    (request,) = create_requests(
        num_requests=1,
        num_tokens=BLOCK_SIZE,
        block_size=BLOCK_SIZE,
    )
    scheduler.add_request(request)

    output = scheduler.schedule()
    block_ids = output.scheduled_new_reqs[0].block_ids[0]
    query_positions = range(BLOCK_SIZE, BLOCK_SIZE + scheduler.num_lookahead_tokens)

    assert all(pos // BLOCK_SIZE < len(block_ids) for pos in query_positions)


def test_oow_ctx_skip_prefix_off_chunked_prefill():
    """With retention_interval=0 (prefix caching off), only tokens in the
    trailing `sliding_window + block_size` window are kept."""
    import numpy as np

    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        _compute_needed_ctx_slices,
    )

    win = 2048 + 64  # tail_start for 7000-token prompt is 4888
    # Chunk 1: [0, 1280) -> strictly out of window -> []
    assert (
        _compute_needed_ctx_slices(
            query_start_loc=np.array([0, 1280], dtype=np.int32),
            num_computed_tokens=np.array([0], dtype=np.int32),
            prefill_len=np.array([7000], dtype=np.int32),
            is_prefilling=np.array([True]),
            num_reqs=1,
            eager_start=0,
            eager_end=1280,
            window=win,
            retention_interval=0,
        )
        == []
    )
    # Boundary chunk: [3840, 5120) -> keeps [4888, 5120) -> local [1048, 1280)
    assert _compute_needed_ctx_slices(
        query_start_loc=np.array([0, 1280], dtype=np.int32),
        num_computed_tokens=np.array([3840], dtype=np.int32),
        prefill_len=np.array([7000], dtype=np.int32),
        is_prefilling=np.array([True]),
        num_reqs=1,
        eager_start=0,
        eager_end=1280,
        window=win,
        retention_interval=0,
    ) == [(1048, 1280)]
    # Final chunk: [5120, 7000) -> all inside window -> None (no skip)
    assert (
        _compute_needed_ctx_slices(
            query_start_loc=np.array([0, 1880], dtype=np.int32),
            num_computed_tokens=np.array([5120], dtype=np.int32),
            prefill_len=np.array([7000], dtype=np.int32),
            is_prefilling=np.array([True]),
            num_reqs=1,
            eager_start=0,
            eager_end=1880,
            window=win,
            retention_interval=0,
        )
        is None
    )


def test_oow_ctx_skip_retention_interval_and_window_guards():
    """Sparse retention keeps segment tails `[k*ri + ri - win, (k+1)*ri)`;
    when `window >= retention_interval`, every block is retained (returns None)."""
    import numpy as np

    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        _compute_needed_ctx_slices,
    )

    win = 2048 + 64  # 2112; segment 0 tail for ri=4096 is [1984, 4096)
    # Chunk [0, 1280) is strictly before 1984 -> []
    assert (
        _compute_needed_ctx_slices(
            query_start_loc=np.array([0, 1280], dtype=np.int32),
            num_computed_tokens=np.array([0], dtype=np.int32),
            prefill_len=np.array([7000], dtype=np.int32),
            is_prefilling=np.array([True]),
            num_reqs=1,
            eager_start=0,
            eager_end=1280,
            window=win,
            retention_interval=4096,
        )
        == []
    )
    # Chunk [1280, 2560) intersects [1984, 4096) at [1984, 2560) -> local [704, 1280)
    assert _compute_needed_ctx_slices(
        query_start_loc=np.array([0, 1280], dtype=np.int32),
        num_computed_tokens=np.array([1280], dtype=np.int32),
        prefill_len=np.array([7000], dtype=np.int32),
        is_prefilling=np.array([True]),
        num_reqs=1,
        eager_start=0,
        eager_end=1280,
        window=win,
        retention_interval=4096,
    ) == [(704, 1280)]
    # window >= retention_interval -> every token retained -> None
    assert (
        _compute_needed_ctx_slices(
            query_start_loc=np.array([0, 1280], dtype=np.int32),
            num_computed_tokens=np.array([0], dtype=np.int32),
            prefill_len=np.array([7000], dtype=np.int32),
            is_prefilling=np.array([True]),
            num_reqs=1,
            eager_start=0,
            eager_end=1280,
            window=win,
            retention_interval=2048,
        )
        is None
    )


def test_oow_ctx_skip_mixed_batch_and_graph_overflow_offset():
    """Keep 100% of decode rows and accurately offset mid-request eager slices
    when FULL CUDA graph replay covers `[0, eager_start)`."""
    import numpy as np

    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        _compute_needed_ctx_slices,
    )

    win = 2048 + 64
    # Req 0: decode [0, 8); Req 1: prefill [8, 1288) at pos 0 of 7000;
    # Req 2: decode [1288, 1296).
    assert _compute_needed_ctx_slices(
        query_start_loc=np.array([0, 8, 1288, 1296], dtype=np.int32),
        num_computed_tokens=np.array([500, 0, 900], dtype=np.int32),
        prefill_len=np.array([500, 7000, 900], dtype=np.int32),
        is_prefilling=np.array([False, True, False]),
        num_reqs=3,
        eager_start=0,
        eager_end=1296,
        window=win,
        retention_interval=0,
    ) == [(0, 8), (1288, 1296)]

    # FULL graph handles [0, 24); eager overflow [24, 1296) straddles Req 1.
    assert _compute_needed_ctx_slices(
        query_start_loc=np.array([0, 8, 1288, 1296], dtype=np.int32),
        num_computed_tokens=np.array([500, 0, 900], dtype=np.int32),
        prefill_len=np.array([500, 7000, 900], dtype=np.int32),
        is_prefilling=np.array([False, True, False]),
        num_reqs=3,
        eager_start=24,
        eager_end=1296,
        window=win,
        retention_interval=0,
    ) == [(1288, 1296)]


def test_run_eager_context_slices_gathers_disjoint_slices_identically():
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    spec = object.__new__(DFlashSpeculator)
    spec.device = torch.device("cpu")
    spec.dtype = torch.float32
    spec._layer_group_idx = None

    num_tok, dim = 12, 4
    last_hs = torch.arange(num_tok * dim, dtype=torch.float32).reshape(num_tok, dim)
    aux_a = last_hs * 2.0
    aux_b = last_hs + 1.0
    spec.hidden_states = torch.zeros((num_tok, dim), dtype=torch.float32)
    spec.context_positions = torch.arange(100, 100 + num_tok, dtype=torch.int64)
    spec._context_slot_mappings = torch.arange(
        200, 200 + num_tok, dtype=torch.int64
    ).unsqueeze(0)

    recorded: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    spec.model = SimpleNamespace(
        combine_hidden_states=lambda x: x[:, :dim] + x[:, dim:],
        precompute_and_store_context_kv=lambda hs, pos, slots: recorded.append(
            (hs.clone(), pos.clone(), slots.clone() if slots is not None else None)
        ),
    )

    spec._run_eager_context_slices([(1, 3), (7, 10)], last_hs, [aux_a, aux_b], False)
    assert len(recorded) == 1
    hs, pos, slots = recorded[0]
    expected_idx = torch.tensor([1, 2, 7, 8, 9], dtype=torch.int64)
    torch.testing.assert_close(hs, aux_a[expected_idx] + aux_b[expected_idx])
    torch.testing.assert_close(pos, spec.context_positions[expected_idx])
    torch.testing.assert_close(slots, spec._context_slot_mappings[0][expected_idx])


def test_oow_ctx_skip_window_resolves_from_draft_layers():
    """Skip window must come from the built draft layers' resolved windows:
    honor `dflash_config.swa_window_size` over top-level `sliding_window`, use
    the largest resolved window across layers, and disable skipping if any
    draft layer resolves to full attention."""
    from types import SimpleNamespace

    import numpy as np

    from vllm.model_executor.models.qwen3_dflash import _resolve_layer_attention
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    def _make_spec() -> DFlashSpeculator:
        spec = object.__new__(DFlashSpeculator)
        spec._has_target_pcp = False
        spec.dcp_size = 1
        spec._ctx_skip_block_size = 64
        spec._ctx_skip_retention_interval = 0
        return spec

    batch_8k = SimpleNamespace(
        has_prefill=True,
        query_start_loc_np=np.array([0, 8192], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        prefill_len_np=np.array([8192], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        num_reqs=1,
    )

    # 1) Explicit sliding layer with swa_window_size=4096 overriding
    #    sliding_window=2048: must retain [8192 - (4096 + 64), 8192) = [4032, 8192).
    cfg_swa_override = SimpleNamespace(
        layer_types=["sliding_attention"],
        sliding_window=2048,
        dflash_config={"swa_window_size": 4096},
    )
    resolved_sw, _ = _resolve_layer_attention(cfg_swa_override, 0)
    assert resolved_sw == 4096
    spec = _make_spec()
    spec._ctx_skip_window = spec._resolve_ctx_skip_window(
        {"draft.layers.0.attn": SimpleNamespace(sliding_window=resolved_sw)}
    )
    assert spec._ctx_skip_window == 4096
    assert spec._needed_eager_ctx_slices(batch_8k, 0, 8192) == [(4032, 8192)]

    # 2) layer_types=None without use_swa resolves to full attention even when
    #    top-level sliding_window is positive: skipping must stay disabled.
    cfg_full = SimpleNamespace(
        layer_types=None,
        sliding_window=2048,
        dflash_config={},
    )
    full_sw, _ = _resolve_layer_attention(cfg_full, 0)
    assert full_sw is None
    spec._ctx_skip_window = spec._resolve_ctx_skip_window(
        {"draft.layers.0.attn": SimpleNamespace(sliding_window=full_sw)}
    )
    assert spec._ctx_skip_window == 0
    assert spec._needed_eager_ctx_slices(batch_8k, 0, 8192) is None

    # 3) Mixed sliding + full layers disable skipping.
    assert (
        spec._resolve_ctx_skip_window(
            {
                "draft.layers.0.attn": SimpleNamespace(sliding_window=2048),
                "draft.layers.1.attn": SimpleNamespace(sliding_window=None),
            }
        )
        == 0
    )

    # 4) Multiple sliding layers use the largest resolved window.
    assert (
        spec._resolve_ctx_skip_window(
            {
                "draft.layers.0.attn": SimpleNamespace(sliding_window=2048),
                "draft.layers.1.attn": SimpleNamespace(sliding_window=4096),
            }
        )
        == 4096
    )

    # 5) Empty draft layers, PCP, or DCP > 1 disable skipping.
    assert spec._resolve_ctx_skip_window({}) == 0
    spec._has_target_pcp = True
    assert (
        spec._resolve_ctx_skip_window(
            {"draft.layers.0.attn": SimpleNamespace(sliding_window=4096)}
        )
        == 0
    )
    spec._has_target_pcp = False
    spec.dcp_size = 2
    assert (
        spec._resolve_ctx_skip_window(
            {"draft.layers.0.attn": SimpleNamespace(sliding_window=4096)}
        )
        == 0
    )


def test_oow_ctx_skip_load_model_populates_window_from_draft_layers(monkeypatch):
    """`DFlashSpeculator.load_model` must resolve `_ctx_skip_window` from the
    built draft attention layers even when `dcp_size == 1`."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_mod
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    class _FakeDraftAttn(AttentionLayerBase):
        def __init__(self, sliding_window: int | None):
            self.sliding_window = sliding_window

        def get_attn_backend(self):
            return None

        def get_kv_cache_config(self, vllm_config):
            return None

    layer_map = {
        "draft.layers.0.attn": _FakeDraftAttn(2048),
        "draft.layers.1.attn": _FakeDraftAttn(4096),
        "target.layers.0.attn": _FakeDraftAttn(None),
    }

    def _fake_super_load(self, target_model):
        self.draft_attn_layer_names = {
            "draft.layers.0.attn",
            "draft.layers.1.attn",
        }

    monkeypatch.setattr(DraftModelSpeculator, "load_model", _fake_super_load)

    spec = object.__new__(dflash_mod.DFlashSpeculator)
    spec._has_target_pcp = False
    spec.dcp_size = 1
    spec._ctx_skip_window = 0
    spec.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=layer_map)
    )

    spec.load_model(target_model=SimpleNamespace())
    assert spec._ctx_skip_window == 4096

    # Adding a full-attention draft layer disables skipping.
    layer_map["draft.layers.1.attn"] = _FakeDraftAttn(None)
    spec.load_model(target_model=SimpleNamespace())
    assert spec._ctx_skip_window == 0
