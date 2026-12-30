# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from vllm.config import DeviceConfig, EPLBConfig, ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models import supports_multimodal_embeddings
from vllm.model_executor.models.exaone4_5_mtp import Exaone4_5_MTP
from vllm.model_executor.models.llama4_eagle import EagleLlama4ForCausalLM
from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
from vllm.model_executor.models.mistral_eagle import EagleMistralForCausalLM
from vllm.model_executor.models.mistral_large_3_eagle import (
    EagleMistralLarge3ForCausalLM,
)
from vllm.models.nemotron_h.common.mtp import NemotronHMTP
from vllm.v1.attention.backends import flash_attn as flash_attn_module
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.gpu.spec_decode import speculator as base_spec_module
from vllm.v1.worker.gpu.spec_decode.autoregressive import speculator as ar_module
from vllm.v1.worker.gpu.spec_decode.eagle.config import (
    Eagle3SpeculatorConfig,
    EagleSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
    MultiModuleMTPSpeculator,
    prepare_input_buffers,
    prepare_input_hidden_states_and_embeddings,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as spec_module
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)
from vllm.v1.worker.utils import AttentionGroup


class _TestSpeculator(TargetDependentARSpeculator):
    # Set by each test to the draft model `load_draft_model` should hand back.
    test_draft_model: torch.nn.Module

    def load_draft_model(self, target_model, target_attn_layer_names):
        return self.test_draft_model


class _DraftModel(torch.nn.Module):
    def __init__(self, output: torch.Tensor | tuple[torch.Tensor, torch.Tensor]):
        super().__init__()
        self.output = output

    def forward(self, **kwargs):
        return self.output


class _MultimodalDraftModel(torch.nn.Module):
    supports_multimodal_embeddings = True

    def embed_input_ids(
        self,
        input_ids,
        multimodal_embeddings=None,
        *,
        is_multimodal=None,
    ):
        raise AssertionError("embed_input_ids should not be called during loading")


class _TextOnlyDraftModel(torch.nn.Module):
    def embed_input_ids(
        self,
        input_ids,
        multimodal_embeddings=None,
        *,
        is_multimodal=None,
    ):
        raise AssertionError("embed_input_ids should not be called during loading")


@pytest.mark.parametrize("cg_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_pcp_draft_metadata_keeps_graph_padding_in_decode(cg_mode):
    def build(common_prefix_len, common_attn_metadata):
        return split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=1,
            require_uniform=True,
            treat_short_extends_as_decodes=False,
        )

    speculator = object.__new__(_TestSpeculator)
    speculator.arange_np = torch.arange(5, dtype=torch.int32).numpy()
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=32)
    )
    speculator.draft_max_seq_len = 32
    speculator.draft_is_prefilling = torch.zeros(4, dtype=torch.bool)
    speculator.input_buffers = SimpleNamespace(
        positions=torch.arange(4, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
        seq_lens=torch.tensor([11, 21, 0, 0], dtype=torch.int32),
    )
    speculator.dcp_size = 1
    speculator.block_tables = SimpleNamespace(
        cp_size=1,
        input_block_tables=[torch.zeros(4, 1, dtype=torch.int32)],
        slot_mappings=torch.tensor([[10, 20, -1, -1]]),
    )
    speculator.kv_cache_config = SimpleNamespace(kv_cache_groups=[object()])
    builder = SimpleNamespace(build=build, supports_update_block_table=False)
    speculator.attn_groups = [
        [
            # Stand-in group: build_attn_metadata only reads these members.
            SimpleNamespace(  # type: ignore[list-item]  # stand-in group
                metadata_builders=[builder],
                get_metadata_builder=lambda _: builder,
                build_metadata=lambda cm, ubatch_idx=0, **_: build(0, cm),
                layer_names=["draft"],
            )
        ]
    ]
    num_reqs_padded = 4 if cg_mode == CUDAGraphMode.FULL else 2
    metadata = speculator._build_uniform_attn_metadata(
        batch_desc=BatchExecutionDescriptor(cg_mode, 4, num_reqs_padded),
        num_reqs=2,
        num_query_per_req=1,
        seq_lens_cpu_upper_bound=torch.tensor([10, 20], dtype=torch.int32),
        step=1,
    )
    assert metadata is not None
    assert metadata["draft"] == (num_reqs_padded, 0, num_reqs_padded, 0)


def _mock_base_model_load(monkeypatch):
    monkeypatch.setattr(
        base_spec_module,
        "get_layers_from_vllm_config",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        DraftModelSpeculator,
        "_validate_local_argmax_reduction",
        lambda self: None,
    )


def _make_speculator(
    monkeypatch,
    output: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> _TestSpeculator:
    monkeypatch.setattr(
        spec_module,
        "set_forward_context",
        lambda *args, **kwargs: nullcontext(),
    )

    speculator = object.__new__(_TestSpeculator)
    speculator.supports_mm_inputs = False
    speculator.pcp_manager = None
    speculator.vllm_config = None
    speculator.input_buffers = SimpleNamespace(
        input_ids=torch.arange(4),
        positions=torch.arange(4),
    )
    speculator.hidden_states = torch.zeros(4, 3)
    speculator.model = _DraftModel(output)
    return speculator


@pytest.mark.parametrize(("hc_mult", "expected"), [(None, 64), (4, 256)])
def test_speculator_uses_draft_model_hidden_size(monkeypatch, hc_mult, expected):
    # Qwen4Exp targets expose multi-stream HC residuals to the drafter.
    monkeypatch.setattr(base_spec_module, "_target_feeds_hc_residual", lambda _: True)
    hf_config = SimpleNamespace()
    if hc_mult is not None:
        hf_config.hc_mult = hc_mult
    draft_model_config = SimpleNamespace(
        hf_config=hf_config,
        get_hidden_size=lambda: 64,
        get_vocab_size=lambda: 32,
    )
    speculative_config = SimpleNamespace(
        method="mtp",
        num_speculative_tokens=3,
        draft_model_config=draft_model_config,
        draft_decode_context_parallel_size=1,
        use_local_argmax_reduction=False,
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
        draft_early_exit=False,
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        scheduler_config=SimpleNamespace(
            max_num_seqs=2,
            max_num_batched_tokens=8,
        ),
        model_config=SimpleNamespace(
            max_model_len=32,
            dtype=torch.float32,
            use_fp64_gumbel=False,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_rank=0,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
    )

    speculator = _TestSpeculator(vllm_config, torch.device("cpu"))

    assert speculator.hidden_size == expected


def test_mm_support_configured_after_model_load(monkeypatch):
    checked_configs = []

    class _ModelConfig:
        @property
        def supports_multimodal_inputs(self):
            checked_configs.append(self)
            return True

    target_model_config = _ModelConfig()
    draft_model_config = _ModelConfig()
    vllm_config = SimpleNamespace(
        model_config=target_model_config, parallel_config=ParallelConfig()
    )
    draft_model = _MultimodalDraftModel()

    def init_base(speculator, vllm_config, device):
        speculator.vllm_config = vllm_config
        speculator.device = device
        speculator.max_num_tokens = 4
        speculator.max_num_reqs = 2
        speculator.hidden_size = 3
        speculator.dtype = torch.float32
        speculator.draft_model_config = draft_model_config
        speculator.supports_mm_inputs = False
        speculator.use_acceptance_estimator = False
        speculator.use_draft_logits = False
        speculator.speculative_config = SimpleNamespace(draft_early_exit=False)
        speculator.early_exit = None

    monkeypatch.setattr(DraftModelSpeculator, "__init__", init_base)
    _mock_base_model_load(monkeypatch)

    speculator = _TestSpeculator(vllm_config, torch.device("cpu"))

    assert checked_configs == []
    assert not speculator.supports_mm_inputs
    assert speculator.inputs_embeds is None

    speculator.test_draft_model = draft_model
    speculator.load_model(torch.nn.Module())

    assert checked_configs == [target_model_config]
    assert speculator.supports_mm_inputs
    assert speculator.inputs_embeds is not None
    assert speculator.inputs_embeds.shape == (4, 3)


def test_load_model_keeps_mm_support_for_capable_drafter(monkeypatch):
    speculator = object.__new__(_TestSpeculator)
    speculator.supports_mm_inputs = False
    speculator.inputs_embeds = None
    speculator.use_acceptance_estimator = False
    speculator.use_draft_logits = False
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(supports_multimodal_inputs=True),
        parallel_config=ParallelConfig(),
    )
    speculator.max_num_tokens = 4
    speculator.hidden_size = 3
    speculator.dtype = torch.float32
    speculator.device = torch.device("cpu")
    draft_model = _MultimodalDraftModel()
    speculator.test_draft_model = draft_model
    _mock_base_model_load(monkeypatch)

    speculator.load_model(torch.nn.Module())

    assert speculator.supports_mm_inputs
    assert speculator.inputs_embeds is not None


def test_load_model_disables_mm_support_for_text_only_drafter(monkeypatch):
    speculator = object.__new__(_TestSpeculator)
    speculator.supports_mm_inputs = False
    speculator.inputs_embeds = None
    speculator.use_acceptance_estimator = False
    speculator.use_draft_logits = False
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(supports_multimodal_inputs=True),
        parallel_config=ParallelConfig(),
    )
    draft_model = _TextOnlyDraftModel()
    speculator.test_draft_model = draft_model
    warning_messages = []
    _mock_base_model_load(monkeypatch)
    monkeypatch.setattr(
        base_spec_module.logger,
        "warning_once",
        lambda message, *args: warning_messages.append(message % args),
    )

    speculator.load_model(torch.nn.Module())

    assert not speculator.supports_mm_inputs
    assert warning_messages == [
        (
            "Draft model _TextOnlyDraftModel does not support external multimodal "
            "embeddings. Embeddings from the target model will not be passed to the "
            "drafter; using text-only draft inputs instead."
        )
    ]


def test_multi_module_mm_support_configured_after_model_load(monkeypatch):
    speculator = object.__new__(MultiModuleMTPSpeculator)
    speculator.supports_mm_inputs = False
    speculator.inputs_embeds = None
    speculator.use_acceptance_estimator = False
    speculator.use_draft_logits = False
    speculator.cached_draft_input_embeds = None
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(supports_multimodal_inputs=True),
        parallel_config=ParallelConfig(),
    )
    speculator.max_num_tokens = 4
    speculator.max_num_reqs = 2
    speculator.num_speculative_steps = 3
    speculator.hidden_size = 3
    speculator.dtype = torch.float32
    speculator.device = torch.device("cpu")
    draft_model = _MultimodalDraftModel()
    _mock_base_model_load(monkeypatch)
    monkeypatch.setattr(
        MultiModuleMTPSpeculator,
        "load_draft_model",
        lambda self, target_model, target_attn_layer_names: draft_model,
    )

    speculator.load_model(torch.nn.Module())

    assert speculator.supports_mm_inputs
    assert speculator.inputs_embeds is not None
    assert speculator.inputs_embeds.shape == (4, 3)
    assert speculator.cached_draft_input_embeds is not None
    assert speculator.cached_draft_input_embeds.shape == (2, 2, 3)


@pytest.mark.parametrize("use_input_embeds", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
def test_multi_module_mtp_reprefill_uses_only_cached_request_history(
    use_input_embeds,
):
    """Rejecting all drafts must not replay the previous slot occupant's data."""
    device = torch.device("cuda")
    steps, hidden_size, max_reqs, max_tokens, slot = 4, 8, 2, 5, 1
    target_buffers = InputBuffers(max_reqs, max_tokens, device)
    batch = InputBatch.make_dummy(1, max_tokens, target_buffers, is_padding=False)
    batch.idx_mapping.fill_(slot)
    batch.idx_mapping_np.fill(slot)
    batch.input_ids.copy_(torch.tensor([5100, 1, 2, 3, 4], device=device))
    batch.positions.copy_(torch.arange(2, 7, device=device))
    batch.seq_lens.fill_(7)
    buffers = InputBuffers(max_reqs, max_tokens, device)
    buffers.query_start_loc.copy_(target_buffers.query_start_loc)
    hidden_states = torch.zeros(max_tokens, hidden_size, device=device)
    embeds = torch.full_like(hidden_states, 30.0) if use_input_embeds else None
    cached_ids = torch.tensor([[0, 0, 0], [9005, 5001, 5100]], device=device)
    cached_hidden = torch.full((max_reqs, steps - 1, hidden_size), 3.0, device=device)
    cached_hidden[slot, 0].fill_(7.0)
    num_cached_tokens = torch.tensor([0, 2], dtype=torch.int32, device=device)
    rejected = torch.tensor([4], dtype=torch.int32, device=device)
    last_indices = torch.zeros(max_reqs, dtype=torch.int64, device=device)
    prepare_input_buffers(
        1,
        batch,
        cached_ids,
        num_cached_tokens,
        torch.ones(1, dtype=torch.int32, device=device),
        rejected,
        torch.full((max_reqs,), 5200, device=device),
        torch.zeros(steps, max_reqs, dtype=torch.int32, device=device),
        torch.full((max_reqs, steps - 1), -1, device=device),
        buffers,
        last_indices,
        max_reqs,
        steps,
    )
    prepare_input_hidden_states_and_embeddings(
        1,
        max_tokens,
        hidden_states,
        torch.full_like(hidden_states, 3.0),
        cached_hidden,
        num_cached_tokens,
        embeds,
        10 * cached_hidden if use_input_embeds else None,
        batch,
        buffers,
        rejected,
        steps,
    )

    assert buffers.input_ids[:3].tolist() == [5001, 5100, 5200]
    assert buffers.positions[:3].tolist() == [0, 1, 2]
    assert last_indices[0].item() == 2
    torch.testing.assert_close(
        hidden_states[:3],
        torch.full_like(hidden_states[:3], 3.0),
        rtol=0,
        atol=0,
    )
    if embeds is not None:
        torch.testing.assert_close(
            embeds[:3],
            torch.full_like(embeds[:3], 30.0),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize(
    ("model_cls", "expected"),
    [
        (EagleLlama4ForCausalLM, True),
        (EagleMistralForCausalLM, True),
        (EagleMistralLarge3ForCausalLM, True),
        (Exaone4_5_MTP, True),
        (NemotronHMTP, True),
        (Eagle3LlamaForCausalLM, False),
    ],
)
def test_draft_model_multimodal_embedding_capability(model_cls, expected):
    assert supports_multimodal_embeddings(model_cls) is expected


@pytest.mark.parametrize(
    "model_cls", [EagleLlama4ForCausalLM, EagleMistralLarge3ForCausalLM]
)
def test_mm_capable_drafter_merges_multimodal_embeddings(model_cls):
    """Drafters advertising multimodal embeddings must embed text ids and
    scatter the multimodal embeddings themselves; they do not inherit
    SupportsMultiModal's helpers."""
    table = torch.arange(8, dtype=torch.float32).repeat(3, 1).T  # [8, 3]
    drafter = object.__new__(model_cls)
    drafter.model = SimpleNamespace(embed_input_ids=lambda ids: table[ids])
    input_ids = torch.tensor([1, 5, 6, 2])

    text_only = model_cls.embed_input_ids(drafter, input_ids)
    assert torch.equal(text_only, table[input_ids])

    mm_embeds = [torch.full((2, 3), -1.0)]
    is_multimodal = torch.tensor([False, True, True, False])
    merged = model_cls.embed_input_ids(
        drafter, input_ids, mm_embeds, is_multimodal=is_multimodal
    )
    assert torch.equal(merged[[0, 3]], table[[1, 2]])
    assert torch.equal(merged[[1, 2]], mm_embeds[0])


def test_nemotron_h_mtp_merges_multimodal_embeddings():
    """NemotronH MTP is trained on the target input stream, so image and audio
    embeddings must replace placeholder token embeddings."""
    table = torch.arange(8, dtype=torch.float32).repeat(3, 1).T  # [8, 3]

    class _EmbeddingStub(NemotronHMTP):
        def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
            return table[input_ids]

    drafter = object.__new__(_EmbeddingStub)
    input_ids = torch.tensor([1, 5, 6, 2])

    text_only = NemotronHMTP.embed_input_ids(drafter, input_ids)
    assert torch.equal(text_only, table[input_ids])

    mm_embeds = [torch.full((2, 3), -1.0)]
    is_multimodal = torch.tensor([False, True, True, False])
    merged = NemotronHMTP.embed_input_ids(
        drafter, input_ids, mm_embeds, is_multimodal=is_multimodal
    )
    assert torch.equal(merged[[0, 3]], table[[1, 2]])
    assert torch.equal(merged[[1, 2]], mm_embeds[0])

    with pytest.raises(ValueError, match="is_multimodal"):
        NemotronHMTP.embed_input_ids(drafter, input_ids, mm_embeds)


def test_run_model_unpacks_tuple_return_for_mtp(monkeypatch):
    logits_hidden = torch.full((4, 3), 1.0)
    feedback_hidden = torch.full((4, 3), 2.0)
    speculator = _make_speculator(monkeypatch, (logits_hidden, feedback_hidden))

    actual_logits_hidden, actual_feedback_hidden = speculator._run_model(
        4,
        attn_metadata=None,
        slot_mappings=None,
        num_tokens_across_dp=None,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )

    assert actual_logits_hidden is logits_hidden
    assert actual_feedback_hidden is feedback_hidden


def test_run_model_reuses_tensor_return_for_mtp(monkeypatch):
    hidden = torch.full((4, 3), 1.0)
    speculator = _make_speculator(monkeypatch, hidden)

    actual_logits_hidden, actual_feedback_hidden = speculator._run_model(
        4,
        attn_metadata=None,
        slot_mappings=None,
        num_tokens_across_dp=None,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )

    assert actual_logits_hidden is hidden
    assert actual_feedback_hidden is hidden


@pytest.mark.parametrize("partitioned", [False, True])
def test_run_model_uses_complete_pcp_padding(monkeypatch, partitioned):
    hidden = torch.full((4, 3), 1.0)
    speculator = _make_speculator(monkeypatch, hidden)
    gathered_is_padding = torch.tensor(
        [False, False, False, True, False, False, True, True]
    )
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        max_num_tokens=4,
        moe_gathers_tokens=True,
    )
    if partitioned:
        manager.draft_prefill_batch = SimpleNamespace(
            input_ids=torch.arange(4),
            positions=torch.arange(4),
            is_padding=gathered_is_padding,
        )
    else:
        local_is_padding = torch.tensor([False, False, False, True])
        speculator.input_buffers.is_padding = local_is_padding
        gathered_is_padding = torch.cat([local_is_padding, local_is_padding])
    seen = {}
    monkeypatch.setattr(
        spec_module,
        "set_forward_context",
        lambda *args, **kwargs: (seen.update(kwargs), nullcontext())[1],
    )
    speculator.pcp_manager = manager

    speculator._run_model(
        4,
        attn_metadata=None,
        slot_mappings=None,
        num_tokens_across_dp=None,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )

    torch.testing.assert_close(seen["is_padding"], gathered_is_padding)
    if partitioned:
        assert seen["is_padding"] is gathered_is_padding


@pytest.mark.parametrize(
    (
        "method_name",
        "cg_mode",
        "num_speculative_steps",
        "expected_eager_calls",
        "expected_graph_replays",
    ),
    [
        ("_multi_step_decode", CUDAGraphMode.NONE, 4, 3, 0),
        ("_multi_step_decode", CUDAGraphMode.FULL, 4, 0, 3),
        ("_run_fused_multi_step_decode", CUDAGraphMode.NONE, 4, 3, 0),
        ("_run_fused_multi_step_decode", CUDAGraphMode.FULL, 4, 0, 1),
        ("_multi_step_decode", CUDAGraphMode.FULL, 3, 0, 2),
    ],
)
def test_multi_step_decode_replays_captured_graph_as_expected(
    monkeypatch,
    method_name,
    cg_mode,
    num_speculative_steps,
    expected_eager_calls,
    expected_graph_replays,
):
    speculator = object.__new__(_TestSpeculator)
    speculator.num_speculative_steps = 4
    speculator.current_draft_step = torch.tensor(0)
    speculator.early_exit = None
    speculator.input_buffers = SimpleNamespace(
        positions=torch.arange(2),
        query_start_loc=torch.arange(3),
    )
    speculator.idx_mapping = torch.arange(2)
    speculator.attn_groups = []
    speculator.block_tables = SimpleNamespace(input_block_tables=[])
    decode = Mock()
    # Stub the bound method on a hand-built speculator to count eager draft calls.
    monkeypatch.setattr(speculator, "_decode", decode)
    run_fullgraph = Mock()
    speculator.decode_cudagraph_manager = SimpleNamespace(run_fullgraph=run_fullgraph)
    batch_desc = BatchExecutionDescriptor(
        cg_mode=cg_mode,
        num_tokens=2,
        num_reqs=2,
    )

    getattr(speculator, method_name)(
        num_reqs=2,
        skip_attn=True,
        batch_desc=batch_desc,
        seq_lens_cpu_upper_bound=None,
        num_tokens_across_dp=None,
        num_speculative_steps=num_speculative_steps,
    )

    assert decode.call_count == expected_eager_calls
    assert run_fullgraph.call_count == expected_graph_replays


def test_fused_full_graph_maps_split_group_block_tables():
    """The fused FULL replay skips build(), so split groups' tables are mapped first."""
    spec = MLAAttentionSpec(
        block_size=1024, num_kv_heads=1, head_size=128, dtype=torch.uint8
    )
    kernel_block_table = torch.zeros(1, 4, 32, dtype=torch.int32)
    group = AttentionGroup(
        SimpleNamespace(),
        ["layer.0"],
        spec,
        0,
        kernel_block_size=256,
        kernel_block_table=kernel_block_table,
        kernel_block_offsets=torch.arange(4, dtype=torch.int32),
    )
    speculator = object.__new__(_TestSpeculator)
    speculator.input_buffers = SimpleNamespace(
        positions=torch.arange(2), query_start_loc=torch.arange(3)
    )
    speculator.idx_mapping = torch.arange(2)
    speculator.attn_groups = [[group]]
    speculator.block_tables = SimpleNamespace(
        input_block_tables=[torch.tensor([[1, 2], [0, 3]], dtype=torch.int32)]
    )
    replayed_tables = []
    speculator.decode_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda _: replayed_tables.append(
            kernel_block_table[0, :2, :8].tolist()
        )
    )

    speculator._run_fused_multi_step_decode(
        num_reqs=2,
        skip_attn=False,
        batch_desc=BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=2
        ),
        num_tokens_across_dp=None,
        seq_lens_cpu_upper_bound=None,
        num_speculative_steps=4,
    )

    assert replayed_tables == [
        [[4, 5, 6, 7, 8, 9, 10, 11], [0, 1, 2, 3, 12, 13, 14, 15]]
    ]


def test_update_draft_decode_metadata_updates_fa3_scheduler_metadata(
    monkeypatch,
):
    builder = object.__new__(flash_attn_module.FlashAttentionMetadataBuilder)
    builder.aot_schedule = True
    builder.use_full_cuda_graph = True
    builder.scheduler_metadata = torch.zeros(8, dtype=torch.int32)
    builder.cache_config = SimpleNamespace(cache_dtype="bfloat16")
    builder.kv_cache_dtype = torch.bfloat16
    builder.num_heads_q = 2
    builder.num_heads_kv = 1
    builder.headdim = 128
    builder.block_size = 16
    builder.dcp_world_size = 1
    builder.dcp_rank = 0
    builder.cp_kv_cache_interleave_size = 1
    builder.aot_sliding_window = None

    expected = torch.tensor([7, 8, 9], dtype=torch.int32)

    def fake_get_scheduler_metadata(**kwargs):
        return expected

    monkeypatch.setattr(builder, "_get_scheduler_metadata", fake_get_scheduler_metadata)

    metadata = FlashAttentionMetadata(
        num_actual_tokens=3,
        max_query_len=2,
        query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
        max_seq_len=8,
        seq_lens=torch.tensor([5, 6], dtype=torch.int32),
        block_table=torch.zeros((2, 1), dtype=torch.int32),
        slot_mapping=torch.zeros(3, dtype=torch.int32),
        max_dcp_context_kv_len=None,
        dcp_context_kv_lens=None,
        num_decode_reqs=2,
        num_prefill_reqs=0,
        num_decode_tokens=3,
        num_prefill_tokens=0,
        scheduler_metadata=torch.tensor([-1, -1, -1], dtype=torch.int32),
        max_num_splits=4,
        causal=True,
        mm_prefix_query_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        rswa_window_tensor=None,
    )

    builder.update_draft_decode_metadata(metadata)

    assert torch.equal(metadata.scheduler_metadata, expected)
    assert torch.equal(builder.scheduler_metadata[:3], expected)


def test_update_draft_decode_metadata_skips_without_scheduler_metadata(monkeypatch):
    builder = object.__new__(flash_attn_module.FlashAttentionMetadataBuilder)
    builder.aot_schedule = True
    builder.use_full_cuda_graph = True
    builder.scheduler_metadata = torch.zeros(4, dtype=torch.int32)

    called = False

    def fake_get_scheduler_metadata(**kwargs):
        nonlocal called
        called = True
        return torch.tensor([1], dtype=torch.int32)

    monkeypatch.setattr(builder, "_get_scheduler_metadata", fake_get_scheduler_metadata)

    metadata = FlashAttentionMetadata(
        num_actual_tokens=1,
        max_query_len=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        max_seq_len=1,
        seq_lens=torch.tensor([1], dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        slot_mapping=torch.zeros(1, dtype=torch.int32),
        max_dcp_context_kv_len=None,
        dcp_context_kv_lens=None,
        num_decode_reqs=1,
        num_prefill_reqs=0,
        num_decode_tokens=1,
        num_prefill_tokens=0,
        scheduler_metadata=None,
        max_num_splits=1,
        causal=True,
        mm_prefix_query_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        rswa_window_tensor=None,
    )

    builder.update_draft_decode_metadata(metadata)

    assert not called
    assert metadata.scheduler_metadata is None


@pytest.mark.parametrize(("num_speculative_steps", "expected"), [(1, False), (3, True)])
def test_decode_metadata_update_needs_draft_decode_steps(
    num_speculative_steps, expected
):
    """One speculative step runs no draft decodes, so the in-place metadata
    update (and its fallback log) does not apply even on a capable backend."""
    speculator = object.__new__(_TestSpeculator)
    speculator.num_speculative_steps = num_speculative_steps
    speculator.attn_groups = [
        [
            SimpleNamespace(  # type: ignore[list-item]  # stand-in group
                metadata_builders=[object()],
                supports_draft_decode_metadata_update=True,
                backend=SimpleNamespace(get_name=lambda: "CAPABLE"),
            )
        ]
    ]

    speculator._configure_decode_metadata_update()

    assert speculator.supports_decode_metadata_update is expected


def test_rebuilt_prefill_metadata_uses_target_batch_slots():
    # Under DBO the target builds only per-microbatch metadata, so the drafter
    # rebuilds the full batch's on its own builders from the target's slots.
    speculator = object.__new__(_TestSpeculator)
    target = ({"draft": "target metadata"}, {"draft": torch.zeros(6)})
    assert speculator._build_drafter_attn_metadata(None, *target) == target

    speculator.can_reuse_target_attn_metadata = False
    speculator.attn_groups = [[Mock()]]
    speculator.model_state = Mock()
    speculator.model_state.prepare_attn.return_value = {"draft": "metadata"}
    speculator.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=["target", "draft"])]
    )
    speculator.block_tables = SimpleNamespace(
        input_block_tables=[torch.arange(8, dtype=torch.int32).view(4, 2)],
        slot_mappings=torch.arange(8).view(1, 8),
    )
    input_batch = SimpleNamespace(num_reqs_after_padding=2, num_tokens_after_padding=6)

    attn_metadata, slot_mappings = speculator._build_drafter_attn_metadata(
        input_batch, *target, CUDAGraphMode.FULL
    )

    assert attn_metadata == {"draft": "metadata"}
    args = speculator.model_state.prepare_attn.call_args.args
    batch, cg_mode, (block_table,), target_slots, attn_groups, _ = args
    assert batch is input_batch and cg_mode == CUDAGraphMode.FULL
    assert attn_groups is speculator.attn_groups
    assert block_table.shape == (2, 2)
    assert target_slots.data_ptr() == speculator.block_tables.slot_mappings.data_ptr()
    assert target_slots.shape == (1, 6)
    assert slot_mappings["draft"].tolist() == list(range(6))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
def test_captured_draft_update_reads_reduced_max_model_len():
    """Auto-fit can shrink max_model_len after the draft graphs are captured.
    A replay must clamp draft positions to the new length, as a server started
    with that length would, not to the length seen at capture time."""
    device = torch.device("cuda")
    num_reqs, hidden_size, num_steps = 2, 8, 3
    input_buffers = SimpleNamespace(
        input_ids=torch.zeros(num_reqs, dtype=torch.int32, device=device),
        positions=torch.zeros(num_reqs, dtype=torch.int64, device=device),
        seq_lens=torch.zeros(num_reqs, dtype=torch.int32, device=device),
    )
    max_model_len = torch.tensor(100, dtype=torch.int32, device=device)
    draft_tokens = torch.zeros(num_reqs, dtype=torch.int64, device=device)
    output_draft_tokens = torch.zeros(
        num_reqs, num_steps, dtype=torch.int64, device=device
    )
    hidden_states = torch.zeros(num_reqs, hidden_size, device=device)
    next_hidden_states = torch.zeros_like(hidden_states)
    sample_src_positions = torch.zeros(num_reqs, dtype=torch.int64, device=device)
    current_step = torch.zeros((), dtype=torch.int64, device=device)

    def update():
        spec_module.update_draft_inputs(
            draft_tokens,
            current_step,
            hidden_states,
            output_draft_tokens,
            next_hidden_states,
            input_buffers,
            sample_src_positions,
            num_reqs,
            max_model_len,
            num_steps,
        )

    update()  # compile before capture
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update()

    max_model_len.fill_(8)
    input_buffers.positions.copy_(torch.tensor([5, 7], device=device))
    input_buffers.seq_lens.copy_(torch.tensor([6, 8], device=device))
    graph.replay()
    assert input_buffers.positions.tolist() == [6, 7]
    assert input_buffers.seq_lens.tolist() == [7, 8]


@pytest.mark.parametrize("config_cls", [EagleSpeculatorConfig, Eagle3SpeculatorConfig])
@pytest.mark.parametrize("draft_is_moe", [False, True])
@pytest.mark.parametrize("draft_enable_eplb", [False, True])
def test_eagle_replicated_pcp_collapses_topology_and_resolves_eplb(
    monkeypatch, config_cls, draft_is_moe, draft_enable_eplb
):
    from tests.v1.spec_decode.utils import fake_speculative_config

    monkeypatch.setattr(
        "vllm.config.parallel.current_platform.supports_eplb", lambda: True
    )
    target_parallel = ParallelConfig(
        tensor_parallel_size=1,
        prefill_context_parallel_size=2,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(num_redundant_experts=4),
        distributed_executor_backend="mp",
    )
    spec_config = fake_speculative_config(
        config_cls,
        draft_model_config=SimpleNamespace(is_moe=draft_is_moe),
        draft_enable_eplb=draft_enable_eplb,
        enable_adaptive_verification=False,
    )
    target_config = SimpleNamespace(
        parallel_config=target_parallel,
        speculative_config=spec_config,
    )

    class CapturedConfig(Exception):
        pass

    def capture_init(self, vllm_config, device):
        raise CapturedConfig(vllm_config)

    monkeypatch.setattr(DraftModelSpeculator, "__init__", capture_init)

    if draft_is_moe and draft_enable_eplb:
        with pytest.raises(ValueError, match="EPLB requires"):
            EagleSpeculator(target_config, torch.device("cpu"))
        return

    with pytest.raises(CapturedConfig) as captured:
        EagleSpeculator(target_config, torch.device("cpu"))

    draft_parallel = captured.value.args[0].parallel_config
    assert draft_parallel.prefill_context_parallel_size == 1
    assert draft_parallel.decode_context_parallel_size == 1
    assert not draft_parallel.enable_eplb
    assert draft_parallel.eplb_config.num_redundant_experts == 0
    assert target_parallel.prefill_context_parallel_size == 2
    assert target_parallel.enable_eplb
    assert target_parallel.eplb_config.num_redundant_experts == 4


def test_eagle_replicated_pcp_disables_target_metadata_reuse(monkeypatch):
    from tests.v1.spec_decode.utils import fake_speculative_config

    monkeypatch.setattr(
        "vllm.config.parallel.current_platform.supports_eplb", lambda: True
    )
    target_parallel = ParallelConfig(
        tensor_parallel_size=1,
        prefill_context_parallel_size=2,
        decode_context_parallel_size=1,
        distributed_executor_backend="mp",
    )
    spec_config = fake_speculative_config(
        Eagle3SpeculatorConfig,
        draft_model_config=SimpleNamespace(is_moe=False),
        draft_enable_eplb=False,
        enable_adaptive_verification=False,
    )
    vllm_config = SimpleNamespace(
        parallel_config=target_parallel,
        speculative_config=spec_config,
    )
    monkeypatch.setattr(
        TargetDependentARSpeculator, "__init__", lambda self, c, d: None
    )

    speculator = EagleSpeculator(vllm_config, torch.device("cpu"))

    assert speculator.replicated_pcp_draft is True
    assert speculator.can_reuse_target_attn_metadata is False


def test_replicated_pcp_draft_forces_eager_cudagraphs(monkeypatch):
    from tests.config_utils import create_test_vllm_config

    seen_modes = []

    class FakeCGManager:
        def __init__(self, vllm_config, device, cg_mode, *args, **kwargs):
            seen_modes.append(cg_mode)

    monkeypatch.setattr(spec_module, "SpeculatorCudaGraphManager", FakeCGManager)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator.SpeculatorCudaGraphManager",
        FakeCGManager,
    )

    speculator = object.__new__(_TestSpeculator)
    speculator.replicated_pcp_draft = True
    speculator.vllm_config = create_test_vllm_config(
        device_config=DeviceConfig(device="cpu")
    )
    speculator.early_exit = None
    speculator.device = torch.device("cpu")
    speculator.num_speculative_steps = 3
    speculator.enable_adaptive_verification = False
    speculator.max_num_reqs = 4

    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_AND_PIECEWISE)

    assert seen_modes == [CUDAGraphMode.NONE, CUDAGraphMode.NONE]


@pytest.mark.parametrize(
    ("method", "dummy_run"),
    [("eagle", False), ("eagle3", False), ("eagle3", True)],
)
def test_replicated_pcp_propose_uses_global_inputs_and_block_tables(
    monkeypatch, method, dummy_run
):
    call_order = []
    speculator = object.__new__(_TestSpeculator)
    speculator.replicated_pcp_draft = True
    speculator.method = method
    speculator.num_speculative_steps = 3
    speculator.max_num_reqs = 4
    speculator.dp_size = 1
    speculator.dp_rank = 0
    speculator.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        model_config=SimpleNamespace(max_model_len=32),
    )
    speculator.prefill_cudagraph_manager = object()
    speculator.hidden_states = torch.zeros(6, 4)
    speculator.last_token_indices = torch.zeros(4, dtype=torch.int64)
    speculator.current_draft_step = torch.tensor(0, dtype=torch.int64)
    speculator.input_buffers = SimpleNamespace(
        input_ids=torch.zeros(6, dtype=torch.int32)
    )
    speculator.draft_tokens = torch.zeros(4, 3, dtype=torch.int64)
    speculator.model = SimpleNamespace(
        combine_hidden_states=lambda x: x[:, :4] + x[:, 4:]
    )

    class _FakeBlockTables:
        def gather_block_tables(self, idx_mapping, num_reqs_padded):
            call_order.append(("gather_block_tables", num_reqs_padded))

        def compute_slot_mappings(self, *args, num_tokens_padded):
            call_order.append(("compute_slot_mappings", num_tokens_padded))

        def get_dummy_block_tables(self, num_reqs_padded):
            call_order.append(("get_dummy_block_tables", num_reqs_padded))

        def get_dummy_slot_mappings(self, num_tokens_padded):
            call_order.append(("get_dummy_slot_mappings", num_tokens_padded))

    speculator.block_tables = _FakeBlockTables()
    speculator.pcp_manager = SimpleNamespace(
        prepare_draft_prefill=lambda *args: pytest.fail(
            "replicated PCP draft must not call prepare_draft_prefill"
        )
    )
    monkeypatch.setattr(
        speculator, "_copy_request_inputs", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(spec_module, "prepare_prefill_inputs", lambda *args: None)
    monkeypatch.setattr(
        spec_module,
        "dispatch_cg_and_sync_dp",
        lambda *args, **kwargs: (
            BatchExecutionDescriptor(CUDAGraphMode.NONE, 6, 2),
            None,
        ),
    )
    monkeypatch.setattr(speculator, "_prepare_eplb_forward", lambda _: None)
    monkeypatch.setattr(
        speculator,
        "_build_drafter_attn_metadata",
        lambda *args, **kwargs: (
            call_order.append(("build_attn_metadata", None)) or ({}, {})
        ),
    )
    monkeypatch.setattr(speculator, "on_prefill_begin", lambda _: None)
    monkeypatch.setattr(
        speculator,
        "_prefill",
        lambda *args, **kwargs: call_order.append(("prefill", None)),
    )
    monkeypatch.setattr(speculator, "on_prefill_end", lambda _: None)
    monkeypatch.setattr(
        speculator,
        "_run_multi_step_decode",
        lambda *args, **kwargs: call_order.append(("multi_step_decode", None)),
    )

    input_batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        num_tokens=5,
        num_tokens_after_padding=6,
        num_scheduled_tokens=torch.tensor([3, 2], dtype=torch.int32).numpy(),
        seq_lens_cpu_upper_bound=torch.tensor([3, 2], dtype=torch.int32),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 3, 5], dtype=torch.int32),
        positions=torch.arange(6, dtype=torch.int64),
        decode_graph_eligible=False,
    )
    last_hidden = torch.arange(24, dtype=torch.float32).view(6, 4)
    aux_hidden = (
        [torch.ones(6, 4), torch.full((6, 4), 2.0)] if method == "eagle3" else None
    )

    speculator.propose(
        input_batch=input_batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=last_hidden,
        aux_hidden_states=aux_hidden,
        num_sampled=torch.ones(2, dtype=torch.int32),
        num_rejected=torch.zeros(2, dtype=torch.int32),
        last_sampled=torch.zeros(4, dtype=torch.int64),
        next_prefill_tokens=torch.zeros(4, dtype=torch.int32),
        temperature=torch.zeros(4),
        seeds=torch.zeros(4, dtype=torch.int64),
        dummy_run=dummy_run,
    )

    if method == "eagle3":
        torch.testing.assert_close(speculator.hidden_states, torch.full((6, 4), 3.0))
    else:
        torch.testing.assert_close(speculator.hidden_states, last_hidden)

    if dummy_run:
        assert call_order == [
            ("get_dummy_block_tables", 2),
            ("get_dummy_slot_mappings", 6),
            ("build_attn_metadata", None),
            ("prefill", None),
            ("multi_step_decode", None),
        ]
    else:
        assert call_order == [
            ("gather_block_tables", 2),
            ("compute_slot_mappings", 6),
            ("build_attn_metadata", None),
            ("prefill", None),
            ("multi_step_decode", None),
        ]


def test_replicated_pcp_run_model_skips_pcp_input_buffers(monkeypatch):
    speculator = _make_speculator(monkeypatch, torch.ones(4, 3))
    speculator.replicated_pcp_draft = True
    speculator.pcp_manager = SimpleNamespace(
        get_draft_input_buffers=lambda *args: pytest.fail(
            "replicated PCP draft must not call get_draft_input_buffers"
        ),
        restore_draft_prefill=lambda *args: pytest.fail(
            "replicated PCP draft must not call restore_draft_prefill"
        ),
    )
    seen_is_padding = []
    monkeypatch.setattr(
        spec_module,
        "set_forward_context",
        lambda *args, **kwargs: (
            seen_is_padding.append(kwargs.get("is_padding")) or nullcontext()
        ),
    )
    speculator.last_token_indices = torch.tensor([1, 3], dtype=torch.int64)
    speculator.input_buffers = SimpleNamespace(
        input_ids=torch.arange(4),
        positions=torch.arange(4),
    )
    speculator.idx_mapping = torch.tensor([0, 1])
    speculator.temperature = torch.zeros(2)
    speculator.seeds = torch.zeros(2, dtype=torch.int64)
    speculator.current_draft_step = torch.tensor(0, dtype=torch.int64)
    speculator.draft_logits = None
    speculator.draft_tokens = torch.zeros(2, 2, dtype=torch.int64)
    speculator.sample_src_positions = torch.zeros(2, dtype=torch.int64)
    with patch.object(
        speculator, "sample_draft", return_value=torch.tensor([7, 8], dtype=torch.int64)
    ):
        speculator._prefill(2, 4, None, None, None)

    assert seen_is_padding == [None]
    assert speculator.draft_tokens[:2, 0].tolist() == [7, 8]


def _make_pcp_proposer(monkeypatch, partition=None) -> _TestSpeculator:
    """A speculator whose `propose` runs with stand-ins for its GPU steps."""
    speculator = _make_speculator(monkeypatch, torch.zeros(4, 3))
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64), parallel_config=None
    )
    speculator.hidden_states = torch.zeros(8, 3)
    speculator.draft_tokens = torch.zeros(4, 3)
    speculator.last_token_indices = torch.zeros(4, dtype=torch.int64)
    speculator.current_draft_step = torch.zeros((), dtype=torch.int32)
    speculator.input_buffers = InputBuffers(4, 8, torch.device("cpu"))
    speculator.max_num_reqs = 4
    speculator.prefill_cudagraph_manager = None
    speculator.dp_size, speculator.dp_rank = 1, 0
    speculator.pcp_manager = Mock(draft_prefill_batch=partition)
    speculator.block_tables = Mock()
    for name in (
        "_copy_request_inputs",
        "_prepare_eplb_forward",
        "_build_drafter_attn_metadata",
        "_prefill",
        "_run_multi_step_decode",
    ):
        setattr(speculator, name, Mock(return_value=({}, {})))
    monkeypatch.setattr(spec_module, "prepare_prefill_inputs", Mock())
    return speculator


@pytest.mark.parametrize("dummy_run", [True, False])
def test_pcp_draft_steps_do_not_read_an_older_batch(monkeypatch, dummy_run):
    """The replicated draft steps read the global block tables, which the
    target's rank-local ones do not refresh."""
    batch = InputBatch.make_dummy(2, 8, InputBuffers(4, 8, torch.device("cpu")))
    speculator = _make_pcp_proposer(monkeypatch)
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 8, 2)
    monkeypatch.setattr(
        spec_module, "dispatch_cg_and_sync_dp", lambda *_, **__: (desc, None)
    )

    speculator.propose(
        batch, {}, {}, torch.zeros(8, 3), *([None] * 7), dummy_run=dummy_run
    )

    tables = cast(Mock, speculator.block_tables)
    assert tables.get_dummy_block_tables.called is dummy_run
    assert tables.gather_block_tables.called is not dummy_run


def test_pcp_draft_prefill_reuses_the_dp_sync(monkeypatch):
    """The target's sync has the uniform query length of the whole batch, not
    that of this rank's partition."""
    buffers = InputBuffers(4, 8, torch.device("cpu"))
    batch = replace(InputBatch.make_dummy(2, 8, buffers), decode_graph_eligible=True)
    partition = InputBatch.make_dummy(1, 4, buffers)
    speculator = _make_pcp_proposer(monkeypatch, partition)
    speculator.dp_size = 2
    speculator.prefill_cudagraph_manager = Mock()
    sync = DPSyncState(
        num_tokens_across_dp=torch.tensor([4, 4]),
        uniform_token_count=4,
        max_query_len=4,
        eager=True,
        num_reqs=2,
    )

    speculator.propose(
        batch, {}, {}, torch.zeros(4, 3), *([None] * 7), dp_sync_state=sync
    )

    run_steps = cast(Mock, speculator._run_multi_step_decode)
    assert run_steps.call_args.args[4] is sync


def test_pcp_draft_prefill_graph_replays_the_partition(monkeypatch):
    """A graph replay ignores its arguments and reads the captured addresses, so
    they must be those of the partitioned batch."""
    speculator = _make_speculator(monkeypatch, torch.zeros(4, 3))
    speculator.input_buffers = InputBuffers(2, 4, torch.device("cpu"))
    speculator.prefill_cudagraph_manager = Mock()
    run_graph = speculator.prefill_cudagraph_manager.run_pw_graph
    run_graph.return_value = torch.zeros(4, 3)
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=1,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        max_num_reqs=2,
        max_num_tokens=4,
    )
    speculator.pcp_manager = manager

    # Capture runs without a partitioned batch, replay with one.
    partition = InputBatch.make_dummy(1, 4, manager.input_buffers)
    for batch in (None, partition):
        manager.draft_prefill_batch = batch
        speculator._run_model(4, None, None, None, CUDAGraphMode.PIECEWISE)

    captured, replayed = (call.args[1] for call in run_graph.call_args_list)
    for name in ("input_ids", "positions"):
        assert captured[name].data_ptr() == replayed[name].data_ptr()


@pytest.mark.parametrize("cg_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
@pytest.mark.parametrize("dummy_run", [True, False])
def test_pcp_draft_steps_mask_only_padding(monkeypatch, dummy_run, cg_mode):
    """Capture leaves the draft's padding mask all True. The later draft steps
    must unmask the real rows, in the buffer a captured graph reads."""
    device = torch.device("cpu")
    batch = InputBatch.make_dummy(
        2, 6, InputBuffers(4, 8, device), is_padding=dummy_run
    )
    speculator = _make_speculator(monkeypatch, torch.zeros(4, 3))
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64), parallel_config=None
    )
    speculator.hidden_states = torch.zeros(8, 3)
    speculator.draft_tokens = torch.zeros(4, 3)
    speculator.last_token_indices = torch.tensor([2, 5, 0, 0])
    speculator.sample_src_positions = torch.zeros(4, dtype=torch.int64)
    speculator.current_draft_step = torch.zeros((), dtype=torch.int32)
    speculator.input_buffers = InputBuffers(4, 8, device)
    speculator.input_buffers.is_padding.fill_(True)
    speculator.idx_mapping = torch.arange(4)
    speculator.max_num_reqs = 4
    speculator.supports_decode_metadata_update = False
    speculator.early_exit = None
    speculator.prefill_cudagraph_manager = None
    speculator.dp_size, speculator.dp_rank = 1, 0
    speculator.pcp_manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=device,
        shard_decode_requests=True,
        max_num_reqs=4,
        max_num_tokens=8,
    )
    speculator.block_tables = Mock()
    speculator.kv_cache_config = None
    for name in (
        "_copy_request_inputs",
        "_prepare_eplb_forward",
        "_build_drafter_attn_metadata",
        "_build_uniform_attn_metadata",
    ):
        setattr(speculator, name, Mock(return_value=({}, {})))
    monkeypatch.setattr(spec_module, "prepare_prefill_inputs", Mock())
    monkeypatch.setattr(spec_module, "_prepare_decode_inputs_kernel", MagicMock())
    monkeypatch.setattr(ar_module, "build_slot_mappings_by_layer", Mock())
    # Two requests in a decode graph of four rows.
    prefill = BatchExecutionDescriptor(CUDAGraphMode.NONE, 6, 2)
    decode = BatchExecutionDescriptor(cg_mode, 4, 4)
    for module, desc in ((spec_module, prefill), (ar_module, decode)):
        monkeypatch.setattr(
            module, "dispatch_cg_and_sync_dp", lambda *_, desc=desc, **__: (desc, None)
        )
    # A graph keeps the mask tensor of its capture, taken before the step.
    _, captured = speculator.pcp_manager.get_draft_input_buffers(
        speculator.input_buffers, 4
    )
    seen = []

    def run_decode(*args, **kwargs):
        is_padding = captured
        if cg_mode == CUDAGraphMode.NONE:
            _, is_padding = speculator.pcp_manager.get_draft_input_buffers(
                speculator.input_buffers, 4
            )
        seen.append(is_padding.tolist())

    prefill_mask = []
    speculator._prefill = lambda *_, **__: prefill_mask.extend(
        speculator.input_buffers.is_padding.tolist()
    )
    speculator._decode = run_decode
    speculator.decode_cudagraph_manager = SimpleNamespace(
        run_fullgraph=run_decode, specialize_spec_tokens=lambda desc, _: desc
    )

    speculator.propose(
        batch, {}, {}, torch.zeros(6, 3), *([None] * 7), dummy_run=dummy_run
    )

    assert prefill_mask == [dummy_run] * 6 + [True] * 2
    assert seen == [[dummy_run, dummy_run, True, True]] * 2
