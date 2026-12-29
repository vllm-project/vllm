# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.config_utils import create_test_model_config
from tests.v1.core.utils import create_requests, new_kv_cache_group
from vllm.config import (
    CacheConfig,
    CUDAGraphMode,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.mamba.abstract import get_mamba_num_speculative_blocks
from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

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


def _dspark_config(
    from_anchor: bool, schedule: list[tuple[int, int, int]] | None = None
) -> VllmConfig:
    target = create_test_model_config(max_model_len=128)
    spec = SpeculativeConfig(
        method="dspark",
        num_speculative_tokens=3,
        num_speculative_tokens_per_batch_size=schedule,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )
    draft = spec.draft_model_config.hf_config
    draft.dspark_noise_token_id = 7
    draft.sample_from_anchor = from_anchor
    draft.target_layer_ids = [0]
    return VllmConfig(
        model_config=target,
        speculative_config=spec,
        scheduler_config=SchedulerConfig.default_factory(
            max_num_seqs=8, max_num_batched_tokens=128
        ),
    )


@pytest.mark.parametrize(
    ("path", "from_anchor", "expected"),
    [
        ("dynamic", False, {4: 2, 2: 8}),
        ("dynamic", True, {3: 2, 1: 8}),
        ("model_opt_out", False, {4: 8}),
        ("all_zero", False, {4: 0}),
    ],
)
def test_dspark_draft_graphs_follow_scheduled_width(path, from_anchor, expected):
    schedule = [(1, 8, 0)] if path == "all_zero" else [(1, 2, 3), (3, 4, 0), (5, 8, 1)]
    config = _dspark_config(from_anchor, schedule)
    speculator = DSparkSpeculator(config, torch.device("cpu"))
    speculator.model = torch.nn.Module()
    if path == "model_opt_out":
        speculator.model.supports_scheduled_width = False

    assert speculator._get_decode_query_lens() == expected


class AnchorMarkovModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.compute_draft_logits = torch.nn.Identity()
        self.map_draft_to_target = torch.nn.Identity()
        self.markov_embed = torch.nn.Embedding.from_pretrained(torch.eye(8))
        self.markov_bias = torch.nn.Identity()

    def compute_confidence(
        self, _hidden: torch.Tensor, embed: torch.Tensor
    ) -> torch.Tensor:
        return embed.argmax(dim=-1).float() / 8


@pytest.mark.parametrize("from_anchor", [False, True])
def test_dspark_sampling_uses_anchors_at_the_current_width(from_anchor):
    speculator = DSparkSpeculator(_dspark_config(from_anchor), torch.device("cpu"))
    speculator.model = AnchorMarkovModel()
    speculator.use_confidence_head = True
    speculator.draft_token_confidence_probs.zero_()
    expected = torch.zeros_like(speculator.draft_tokens)
    hidden = torch.zeros(2 * speculator.num_query_per_req, 8)
    input_ids = speculator.input_buffers.input_ids

    for k, anchors in [(3, [1, 2]), (2, [3, 4]), (3, [5, 6])]:
        query_len = k + int(not from_anchor)
        queries = input_ids[: 2 * query_len].view(2, query_len)
        queries.fill_(7)
        tokens = torch.tensor(anchors)
        queries[:, 0] = tokens
        speculator._sample_sequential(2, hidden, k)

        expected[:2, :k] = tokens[:, None]
        assert torch.equal(speculator.draft_tokens, expected)
        assert torch.equal(
            speculator.draft_token_confidence_probs, expected.float() / 8
        )


def test_dflash_graph_context_overflow_writes_each_slot_once():
    config = _dspark_config(from_anchor=False)
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    device = torch.device("cpu")
    speculator = DSparkSpeculator(config, device)
    with set_current_vllm_config(config):
        layer = Attention(
            num_heads=1,
            head_size=64,
            scale=0.125,
            cache_config=config.cache_config,
            attn_backend=CPUAttentionBackend,
            prefix="draft.context",
        )
    writes = []

    class ContextModel(torch.nn.Module):
        def combine_hidden_states(self, hidden_states):
            return hidden_states

        def precompute_and_store_context_kv(self, hidden_states, positions, slots):
            values = hidden_states[:, 0].tolist()
            writes.extend(zip(slots.tolist(), positions.tolist(), values))

    speculator.model = ContextModel()
    speculator.draft_attn_layer_names = {layer.layer_name}
    layer_config = layer.get_kv_cache_config(config)
    assert layer_config is not None
    group = new_kv_cache_group([layer.layer_name], layer_config.spec)
    block_size = layer_config.spec.block_size
    speculator.set_attn(
        DefaultModelState(config, speculator.model, None, device),
        KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[group]),
        BlockTables([block_size], 2, speculator.max_num_tokens, [1], device),
        speculator.input_buffers,
        [],
        [block_size],
    )

    num_reqs, k = 2, 1
    num_tokens = num_reqs * (speculator.num_speculative_steps + 1)
    batch = InputBatch.make_dummy(num_reqs, num_tokens, speculator.input_buffers)
    rows = torch.arange(num_tokens)
    slots, positions = rows.flip(0), rows + 10
    speculator._context_slot_mappings[0, :num_tokens].copy_(slots)
    speculator.context_positions[:num_tokens].copy_(positions)
    aux = rows[:, None].expand(-1, speculator.hidden_size)
    expected = list(zip(slots.tolist(), positions.tolist(), rows.tolist()))
    speculator._prepare_graph_replay(
        batch,
        num_reqs,
        speculator.hidden_states,
        [aux],
        torch.zeros(num_reqs),
        dummy_run=False,
        num_draft_steps=k,
    )
    assert writes == expected[num_reqs * (k + 1) :]

    speculator._prepare_graph_forward(num_reqs, num_draft_steps=k, attn_metadata=None)
    assert sorted(writes) == sorted(expected)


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
