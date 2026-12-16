# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.v1.attention.test_gdn_metadata_builder import (
    DEVICE,
    _common_attn_metadata,
    _create_gdn_builder,
)
from tests.v1.attention.utils import (
    BatchSpec,
    create_vllm_config,
    register_mamba_layers,
)
from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.platforms import current_platform
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.attention.backends.mamba2_attn import (
    Mamba2AttentionBackend,
    Mamba2AttentionMetadataBuilder,
)
from vllm.v1.attention.backends.recoverssm_metadata import (
    RecoverSSMMetadata,
    RecoverSSMPostprocessMetadata,
)
from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states import mamba_hybrid
from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
    MambaHybridModelState,
)
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState
from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext
from vllm.v1.worker.replayssm_utils import ReplaySSMModelContext
from vllm.v1.worker.utils import AttentionGroup


def _recoverssm_attn_groups(layer_name: str) -> list[list[AttentionGroup]]:
    """RecoverSSMState.record_step reads only each group's `layer_names` and
    `metadata_builders`."""
    group = SimpleNamespace(layer_names=[layer_name], metadata_builders=[object()])
    return [[group]]  # type: ignore[list-item]  # stand-in group


GPU_DEVICE = current_platform.device_type
HAS_GPU = current_platform.is_cuda_alike() or current_platform.is_xpu()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("num_speculative_tokens", [0, 2])
@torch.inference_mode()
def test_prepare_attn_binds_mrv2_inputs_per_mamba2_group(
    num_speculative_tokens: int,
) -> None:
    max_num_reqs = 4
    num_active_reqs = 2
    block_size = 16
    layer_names = ["mamba.0", "mamba.1"]
    config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=block_size,
        max_num_seqs=max_num_reqs,
        max_num_batched_tokens=32,
    )
    config.cache_config.enable_prefix_caching = True
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    config.model_config.hf_text_config.mamba_chunk_size = block_size
    if num_speculative_tokens:
        config.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=num_speculative_tokens,
        )
    register_mamba_layers(config, layer_names, None)
    spec = MambaSpec(
        block_size=block_size,
        shapes=((4, 8),),
        dtypes=(torch.float16,),
    )
    builders = [
        Mamba2AttentionMetadataBuilder(spec, [name], config, torch.device("cuda"))
        for name in layer_names
    ]
    groups = [
        AttentionGroup(
            Mamba2AttentionBackend,  # type: ignore[type-abstract]
            [name],
            spec,
            kv_cache_group_id=group_idx,
            metadata_builders=[builders[group_idx]],
        )
        for group_idx, name in enumerate(layer_names)
    ]
    attn_groups = [[group] for group in groups]
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {name: MambaManager.layer_config(group.kv_cache_spec)}
            )
            for name, group in zip(layer_names, groups)
        ],
    )

    block_tables = tuple(
        (
            torch.arange(max_num_reqs * 8, dtype=torch.int32, device="cuda")
            .reshape(max_num_reqs, 8)
            .add_(100 * (group_idx + 1))
        )
        for group_idx in range(len(groups))
    )
    seq_lens = torch.tensor([35, 51, 0, 0], dtype=torch.int32, device="cuda")
    num_state_slots = 1 + num_speculative_tokens
    ctx = object.__new__(MambaSpecDecodeGPUContext)
    ctx.block_size = block_size
    ctx.mamba_group_ids = list(range(len(groups)))
    ctx.num_groups = len(groups)
    ctx.block_table_stride_req = block_tables[0].stride(0)
    ctx.aligned_index_block_table_ptrs = torch.tensor(
        [table.data_ptr() for table in block_tables],
        dtype=torch.int64,
        device="cuda",
    )
    ctx.aligned_state_indices = torch.empty(
        (len(groups), max_num_reqs, num_state_slots),
        dtype=torch.int32,
        device="cuda",
    )
    ctx.is_initialized = True

    state = object.__new__(MambaHybridModelState)
    state.vllm_config = config
    state.num_speculative_tokens = config.num_spec_tokens_for_verification
    state.prefix_caching = True
    state._use_replayssm_trackers = False
    state.recoverssm = None
    state._mamba_ctx = ctx
    state.num_accepted_tokens_gpu = torch.tensor(
        [2, 1, 1, 1], dtype=torch.int32, device="cuda"
    )
    state._mamba_num_accepted_tokens_batch = (
        torch.ones(max_num_reqs, dtype=torch.int32, device="cuda")
        if num_speculative_tokens
        else None
    )

    query_len = 1 + num_speculative_tokens
    num_tokens = num_active_reqs * query_len
    buffers = InputBuffers(max_num_reqs, num_tokens, torch.device("cuda"))
    batch = InputBatch.make_dummy(num_active_reqs, num_tokens, buffers)
    batch.num_reqs_after_padding = max_num_reqs
    batch.num_tokens_after_padding = num_tokens
    batch.num_scheduled_tokens = np.full(num_active_reqs, query_len, dtype=np.int32)
    batch.num_draft_tokens_per_req = (
        np.full(num_active_reqs, num_speculative_tokens, dtype=np.int32)
        if num_speculative_tokens
        else None
    )
    batch.query_start_loc_np = np.array(
        [0, query_len, num_tokens, num_tokens, num_tokens], dtype=np.int32
    )
    buffers.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.query_start_loc = buffers.query_start_loc
    batch.idx_mapping = torch.arange(num_active_reqs, dtype=torch.int32, device="cuda")
    batch.seq_lens_cpu_upper_bound = seq_lens.cpu()
    batch.seq_lens = seq_lens
    batch.is_prefilling_np = np.zeros(num_active_reqs, dtype=bool)
    batch.prefill_runs_as_decode_np = None
    batch.dcp_local_seq_lens = None
    batch.positions = torch.zeros(num_tokens, dtype=torch.int64, device="cuda")
    batch.prompt_lens = None

    metadata = state.prepare_attn(
        input_batch=batch,
        cudagraph_mode=CUDAGraphMode.FULL,
        block_tables=block_tables,
        slot_mappings=torch.zeros(
            len(groups), num_tokens, dtype=torch.int64, device="cuda"
        ),
        attn_groups=attn_groups,
        kv_cache_config=kv_cache_config,
    )

    for group_idx, name in enumerate(layer_names):
        expected = mamba_get_block_table_tensor(
            block_tables[group_idx],
            seq_lens,
            spec,
            True,
            num_speculative_tokens,
        )
        torch.testing.assert_close(ctx.aligned_state_indices[group_idx], expected)
        group_metadata = metadata[name]
        torch.testing.assert_close(group_metadata.state_indices_tensor_d, expected)
        assert (
            group_metadata.state_indices_tensor_d.data_ptr()
            == ctx.aligned_state_indices[group_idx].data_ptr()
        )
        if num_speculative_tokens:
            assert group_metadata.num_accepted_tokens is not None
            accepted_batch = state._mamba_num_accepted_tokens_batch
            assert accepted_batch is not None
            assert (
                group_metadata.num_accepted_tokens.data_ptr()
                == accepted_batch.data_ptr()
            )
            assert group_metadata.num_accepted_tokens.tolist() == [2, 1, 1, 1]

    assert not torch.equal(
        metadata[layer_names[0]].state_indices_tensor_d,
        metadata[layer_names[1]].state_indices_tensor_d,
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@torch.inference_mode()
def test_mrv2_graph_inputs_keep_state_staging_for_replayssm() -> None:
    config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=16,
        max_num_seqs=4,
    )
    config.cache_config.enable_prefix_caching = True
    config.cache_config.use_replayssm = True
    config.speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=2,
    )
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    config.model_config.hf_text_config.mamba_chunk_size = 16
    register_mamba_layers(config, ["mamba"], None)
    builder = Mamba2AttentionMetadataBuilder(
        MambaSpec(
            block_size=16,
            shapes=((4, 8),),
            dtypes=(torch.float16,),
        ),
        ["mamba"],
        config,
        torch.device("cuda"),
    )
    original_state_indices = builder.state_indices_tensor_d
    aligned = torch.arange(
        builder.decode_cudagraph_max_bs, dtype=torch.int32, device="cuda"
    ).unsqueeze(-1)
    accepted = torch.ones(
        builder.decode_cudagraph_max_bs, dtype=torch.int32, device="cuda"
    )

    builder.bind_mrv2_graph_inputs(aligned, accepted)

    assert (
        builder.state_indices_tensor_d.data_ptr() == original_state_indices.data_ptr()
    )
    assert builder.decode_num_accepted_tokens.data_ptr() == accepted.data_ptr()


def test_prepare_attn_forwards_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    state = object.__new__(MambaHybridModelState)
    state.num_speculative_tokens = 0
    state.model_config = SimpleNamespace(max_model_len=8192)
    state.prefix_caching = False
    state._use_replayssm_trackers = False
    state.recoverssm = None

    positions = torch.tensor([1536], dtype=torch.int64)
    input_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=1,
        num_reqs_after_padding=1,
        num_tokens_after_padding=1,
        query_start_loc_np=torch.tensor([0, 1], dtype=torch.int32).numpy(),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        num_scheduled_tokens=torch.tensor([1], dtype=torch.int32),
        max_query_len=None,
        seq_lens_cpu_upper_bound=torch.tensor([1537], dtype=torch.int32),
        seq_lens=torch.tensor([1537], dtype=torch.int32),
        is_prefilling_np=torch.tensor([False]).numpy(),
        prefill_runs_as_decode_np=None,
        dcp_local_seq_lens=None,
        positions=positions,
        prompt_lens=torch.tensor([1024], dtype=torch.int32),
        pcp=None,
        mamba_prefill_checkpoints=None,
    )
    expected_metadata = {"layer": object()}
    build_attn_metadata = Mock(return_value=expected_metadata)
    monkeypatch.setattr(mamba_hybrid, "build_attn_metadata", build_attn_metadata)

    metadata = state.prepare_attn(
        input_batch=input_batch,
        cudagraph_mode=CUDAGraphMode.NONE,
        block_tables=(),
        slot_mappings=torch.empty(0, dtype=torch.int64),
        attn_groups=[],
        kv_cache_config=Mock(),
    )

    assert metadata is expected_metadata
    assert build_attn_metadata.call_args.kwargs["positions"] is positions


def test_add_request_seeds_state_idx_in_mamba_blocks() -> None:
    """A drafter group can lower cache_config.block_size below the mamba
    block size; the seeded column must still be in mamba blocks."""
    state = object.__new__(MambaHybridModelState)
    state.cache_config = SimpleNamespace(block_size=16, mamba_block_size=880)
    state.prefix_caching = True
    state.mm_prefix_ranges = None
    state.rope_state = None
    state.prompt_embeds_state = None
    state.num_accepted_tokens_gpu = torch.ones(2, dtype=torch.int32)
    state._mamba_state_idx_gpu = torch.zeros(2, dtype=torch.int32)

    state.add_request(1, SimpleNamespace(num_computed_tokens=107_360))

    assert state._mamba_state_idx_gpu[1] == 121


def _gdn_request_layers(num_spec, device, prefix_caching=False):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM
    from vllm.v1.worker.replayssm_utils import assign_replayssm_decode_planners

    config = create_vllm_config("Qwen/Qwen3.5-0.8B", max_num_seqs=2)
    config.cache_config.enable_prefix_caching = prefix_caching
    config.cache_config.mamba_block_size = 64
    config.mamba_config.backend = MambaBackendEnum.TRITON
    hf = config.model_config.hf_text_config
    hf.rope_parameters = {}
    if num_spec:
        config.speculative_config = SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=num_spec,
            target_model_config=config.model_config,
            target_parallel_config=config.parallel_config,
        )
    config.cache_config.use_replayssm = True
    with set_current_vllm_config(config):
        layer, other, peer = [
            QwenGatedDeltaNetAttention(hf, config, f"layers.{i}.linear_attn")
            for i in range(3)
        ]
        state = MambaHybridModelState(config, layer, None, device)
    spec = layer.get_kv_cache_spec(config)
    assert spec.shapes == Qwen3_5ForCausalLM.get_mamba_state_shape_from_config(config)
    assert spec.dtypes == Qwen3_5ForCausalLM.get_mamba_state_dtype_from_config(config)
    assert len(spec.shapes) == len(spec.dtypes) == 2
    assert tuple(spec.components) == ("conv", "temporal")
    layer_config = layer.get_kv_cache_config(config)
    assert layer_config.manager_config.params.num_speculative_blocks == 0
    layers = config.compilation_config.static_forward_context
    cache = KVCacheConfig(
        num_blocks=5,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({m.prefix: layer_config for m in group})
            for group in ([peer, layer], [other])
        ],
    )
    assign_replayssm_decode_planners(cache, layers, state._request_replay_trackers)
    return config, cache, state, (layer, other, peer)


@pytest.mark.parametrize("num_spec", [0, 3, 7])
def test_gdn_request_replay_layout_and_slot_reuse(dist_init, num_spec):
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM
    from vllm.v1.core.sched.output import NewRequestData

    config, cache, state, (layer, other, peer) = _gdn_request_layers(num_spec, DEVICE)
    spec = layer.get_kv_cache_spec(config)
    layers = config.compilation_config.static_forward_context
    buffers = layer.request_replay_buffers
    assert buffers is not None
    trackers = buffers[-1]
    other_trackers = other.replayssm_buffers[-1]
    assert peer.replayssm_buffers[-1] is trackers
    assert other_trackers.data_ptr() != trackers.data_ptr()
    for own, peer_ring in zip(buffers[:3], peer.replayssm_buffers[:3], strict=True):
        assert own.data_ptr() != peer_ring.data_ptr()
    hv, v, k = spec.shapes[1]
    length = 16 + num_spec + 1 if num_spec else 16
    assert tuple(t.shape for t in buffers) == (
        (2, hv, length, v),
        (2, layer.num_k_heads, length, k),
        (2, hv, length),
        (2, 2),
    )
    assert tuple(t.dtype for t in buffers) == (
        spec.dtypes[1],
        spec.dtypes[1],
        torch.float32,
        torch.int32,
    )
    for pages in (3, 5):
        for mixer in (layer, other, peer):
            mixer.bind_kv_cache(
                torch.empty(pages, 1, 1, spec.page_size_bytes, dtype=torch.int8)
            )
        assert len(layer.kv_cache) == 2 and layer.replayssm_buffers is buffers

    if num_spec:
        table = torch.tensor([[4], [3]], dtype=torch.int32)
        funcs = {layer.mamba_type: Qwen3_5ForCausalLM.get_mamba_state_copy_func()}
        copy = MambaSpecDecodeGPUContext.create(2, cache, funcs, layers, DEVICE)
        copy.initialize_from_forward_context(
            cache, layers, funcs, [table, table.flip(0)]
        )
        assert copy.num_states == 6
        ctx = copy.replayssm
        assert ctx is not None
        assert ctx.request_slots and ctx.ring_buffer_len == length
        assert ctx.tracker_ptrs.tolist() == [
            trackers.data_ptr(),
            other_trackers.data_ptr(),
        ]
        assert ctx.tracker_slot_strides.tolist() == [trackers.stride(0)] * 2

    idx = 1
    trackers.fill_(7)
    other_trackers.fill_(8)
    for name in ("old", "new", "old"):
        data = NewRequestData(name, [1], [], None, None, ([1],), 0, None, [1])
        state.add_request(idx, data)
        assert trackers.tolist() == [[7, 7], [0, 0]]
        assert other_trackers.tolist() == [[8, 8], [0, 0]]
        assert state.num_accepted_tokens_gpu[idx].item() == 1
        trackers[idx].fill_(9)
        other_trackers[idx].fill_(9)
        state.num_accepted_tokens_gpu[idx].fill_(4)
        state.remove_request(name)

    data.num_computed_tokens = 1
    with pytest.raises(ValueError, match="local prefix"):
        state.add_request(idx, data)
    assert trackers[idx].tolist() == [9, 9]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize(
    "before,accepted,previous,expected,rows",
    [
        (126, 1, [17, 6], [17, 7], -1),
        (126, 2, [17, 6], [17, 8], 8),
        (126, 3, [17, 6], [17, 9], 8),
        (126, 4, [17, 6], [17, 10], 8),
        # Verify flushed the previous window, leaving one new row up to S128.
        (127, 3, [8, 15], [3, 3], 1),
    ],
)
def test_gdn_request_slots_mtp_prefix_snapshot(
    dist_init, before, accepted, previous, expected, rows
):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM

    config, cache, _, (layer, other, peer) = _gdn_request_layers(3, GPU_DEVICE, True)
    spec = layer.get_kv_cache_spec(config)

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device=GPU_DEVICE)

    def conv_rows(mixer):
        conv = mixer.kv_cache[0]
        return conv.transpose(1, 2) if is_conv_state_dim_first() else conv

    # Batch row 0 uses request 1 and a separate page for S128. Row 1
    # publishes in place. Two layers share a tracker in the first group.
    groups = [([peer, layer], 1, 3, 2), ([other], 4, 2, 3)]
    tables = []
    for mixers, dst, live, in_place in groups:
        tables.append(ints([[0, dst, live], [0, in_place, 0]]))
        for mixer in mixers:
            mixer.bind_kv_cache(
                torch.zeros(
                    5, 1, 1, spec.page_size_bytes, dtype=torch.int8, device=GPU_DEVICE
                )
            )
            mixer.kv_cache[1][dst].fill_(before - previous[1])
            d, k, g, trackers = mixer.replayssm_buffers
            trackers.copy_(ints([[3, 2], previous]))
            d[0].fill_(2)
            # Six committed rows and four candidates wrap from slot 17 to 6.
            d[1].fill_(float("nan"))
            d[1, :, 17:].fill_(1)
            d[1, :, :7].fill_(1)
            k.fill_(1)
            g.zero_()

    layers = config.compilation_config.static_forward_context
    funcs = {layer.mamba_type: Qwen3_5ForCausalLM.get_mamba_state_copy_func()}
    ctx = MambaSpecDecodeGPUContext.create(2, cache, funcs, layers, GPU_DEVICE)
    # The context keeps raw pointers to the persistent per-request tables.
    slot_tables = [table.flip(0) for table in tables]
    ctx.initialize_from_forward_context(cache, layers, funcs, slot_tables, tables)
    replay = ctx.replayssm
    assert replay is not None
    mapping, src, cols = ints([1, 0]), ints([1, 1]), ints([1, 2])
    ctx.run_fused_precopy(2, cols, src, ints([0, 0]), mapping)
    replay.reset_new_slots(idx_mapping=mapping, src_cols=src, dst_cols=cols, num_reqs=2)

    # Model the verify output. Each convolution window identifies its position.
    for mixers, _, live, in_place in groups:
        for mixer in mixers:
            if rows == 1:
                mixer.kv_cache[1][live].fill_(before)
            conv = conv_rows(mixer)
            for i in range(4):
                conv[live, i].fill_(before + i + 1)
            conv[in_place, 1].fill_(128)

    computed = ints([128, before + accepted])
    ctx.run_fused_postprocess_align(2, ints([2, accepted]), cols, computed, mapping)
    replay.postprocess(
        idx_mapping=mapping,
        query_metadata=ints([0, 4, 6]),
        query_metadata_is_cumulative=True,
        num_computed_tokens=computed,
        num_computed_is_post_step=True,
        num_accepted_tokens=ctx.num_accepted_tokens_snapshot,
        is_prefilling=torch.zeros(2, dtype=torch.bool, device=GPU_DEVICE),
        live_cols=cols,
        num_reqs=2,
    )
    assert replay.plan_flush_count.tolist() == [rows, 4]
    for mixers, dst, live, in_place in groups:
        for mixer in mixers:
            assert mixer.replayssm_buffers[-1].tolist() == [[0, 0], expected]
            conv, ssm = conv_rows(mixer), mixer.kv_cache[1]
            assert (conv[dst, 0] == (128 if rows > 0 else 0)).all()
            assert (ssm[dst] == (128 if rows > 0 else 120)).all()
            assert (ssm[live] + expected[1] == before + accepted).all()
            assert (conv[in_place, 0] == 128).all()
            assert (ssm[in_place] == 8).all()


def test_padded_prompt_tail_builds_as_spec_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-token prompt tail over prior state, padded with K placeholder
    drafts (e.g. a P/D decode-node arrival), must reach the GDN builder as a
    spec-decode row. Built as a prefill, the placeholder tokens are folded into
    the recurrent state and can't be rolled back.
    """
    k = 3
    state = object.__new__(MambaHybridModelState)
    state.num_speculative_tokens = k
    state.model_config = SimpleNamespace(max_model_len=8192)
    state.prefix_caching = False
    state._use_replayssm_trackers = False
    state.recoverssm = None
    state._mamba_num_accepted_tokens_batch = None
    state.num_accepted_tokens_gpu = torch.ones(4, dtype=torch.int32)

    # A verify decode, a padded prompt tail (128 of 129 prompt tokens already
    # computed), and a fresh prompt chunk of the same length.
    query_lens = [k + 1] * 3
    seq_lens = [50, 128 + k + 1, k + 1]
    is_prefilling = [False, True, True]
    query_start_loc = np.array([0, 4, 8, 12], dtype=np.int32)
    input_batch = SimpleNamespace(
        num_reqs=3,
        num_tokens=12,
        num_reqs_after_padding=3,
        num_tokens_after_padding=12,
        idx_mapping=torch.arange(3),
        query_start_loc_np=query_start_loc,
        query_start_loc=torch.from_numpy(query_start_loc),
        num_scheduled_tokens=np.array(query_lens, dtype=np.int32),
        num_draft_tokens_per_req=np.array([k, k, 0], dtype=np.int32),
        max_query_len=None,
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        is_prefilling_np=np.array(is_prefilling),
        prefill_runs_as_decode_np=np.array([False, True, False]),
        dcp_local_seq_lens=None,
        positions=torch.zeros(12, dtype=torch.int64),
        prompt_lens=None,
        pcp=None,
        mamba_prefill_checkpoints=None,
    )
    build_attn_metadata = Mock(return_value={})
    monkeypatch.setattr(mamba_hybrid, "build_attn_metadata", build_attn_metadata)
    state.prepare_attn(
        input_batch=input_batch,
        cudagraph_mode=CUDAGraphMode.NONE,
        block_tables=(),
        slot_mappings=torch.empty(0, dtype=torch.int64),
        attn_groups=[],
        kv_cache_config=Mock(),
    )
    mamba_metadata = build_attn_metadata.call_args.kwargs[
        "model_specific_attn_metadata"
    ]
    assert mamba_metadata.is_prefilling.tolist() == [False, False, True]
    builder = _create_gdn_builder(num_speculative_tokens=k)
    common = _common_attn_metadata(
        builder, BatchSpec(seq_lens=seq_lens, query_lens=query_lens)
    ).replace(**mamba_metadata.get_extra_common_attn_kwargs(0, 3))
    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=mamba_metadata.num_accepted_tokens,
        num_decode_draft_tokens_cpu=mamba_metadata.num_decode_draft_tokens_cpu,
    )

    # Only the fresh prompt chunk needs the prefill kernels.
    assert meta.num_spec_decodes == 2
    assert meta.num_prefills == 1
    assert meta.num_prefill_tokens == k + 1


def _mamba_hybrid_state(num_speculative_tokens: int) -> MambaHybridModelState:
    state = object.__new__(MambaHybridModelState)
    state.num_speculative_tokens = num_speculative_tokens
    state.model_config = SimpleNamespace(max_model_len=8192)
    state.prefix_caching = False
    state._use_replayssm_trackers = False
    state.recoverssm = None
    state._mamba_num_accepted_tokens_batch = None
    # A request that accepted 3 drafts (plus the bonus token) on the previous
    # step; the others have never had a draft accepted.
    state.num_accepted_tokens_gpu = torch.tensor([4, 1, 1], dtype=torch.int32)
    return state


def _input_batch(
    num_scheduled_tokens: list[int],
    num_draft_tokens_per_req: list[int] | None,
    is_prefilling: list[bool],
    num_reqs_after_padding: int | None = None,
) -> SimpleNamespace:
    """`num_draft_tokens_per_req=None` is a batch where nobody proposed a
    draft this step, e.g. because ngram found no match for anyone."""
    num_reqs = len(num_scheduled_tokens)
    query_start_loc = np.zeros(num_reqs + 1, dtype=np.int32)
    query_start_loc[1:] = np.cumsum(num_scheduled_tokens)
    num_tokens = int(query_start_loc[-1])
    seq_lens = torch.full((num_reqs,), 10, dtype=torch.int32)
    return SimpleNamespace(
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs_after_padding or num_reqs,
        num_tokens=num_tokens,
        num_tokens_after_padding=num_tokens,
        query_start_loc_np=query_start_loc,
        num_scheduled_tokens=np.array(num_scheduled_tokens, dtype=np.int32),
        max_query_len=None,
        seq_lens_cpu_upper_bound=seq_lens,
        is_prefilling_np=np.array(is_prefilling),
        prefill_runs_as_decode_np=None,
        num_draft_tokens_per_req=None
        if num_draft_tokens_per_req is None
        else np.array(num_draft_tokens_per_req, dtype=np.int32),
        idx_mapping=torch.arange(num_reqs),
        query_start_loc=torch.from_numpy(query_start_loc),
        seq_lens=seq_lens,
        dcp_local_seq_lens=None,
        positions=torch.zeros(num_tokens, dtype=torch.int64),
        prompt_lens=None,
        pcp=None,
        mamba_prefill_checkpoints=None,
    )


@pytest.mark.parametrize(
    "query_lens,seq_lens,prefilling,prompt_tail,for_capture,expected",
    [
        ([4, 8], [68, 72], [False, False], None, False, [False, True]),
        (
            [4, 4, 4],
            [68, 68, 4],
            [False, True, True],
            [False, True, False],
            False,
            [False, False, True],
        ),
        ([4, 4], [68, 68], [False, False], None, True, [False, False, False]),
        ([8, 8], [72, 72], [True, True], None, False, None),
    ],
    ids=[
        "resumed-chunk",
        "padded-prompt-tail",
        "full-graph-padding",
        "autotune-no-mamba",
    ],
)
def test_replayssm_uses_built_mamba_decode_split(
    query_lens, seq_lens, prefilling, prompt_tail, for_capture, expected
):
    """ReplaySSM uses Mamba's split, including resumed chunks and graph padding."""
    gdn_builder = _create_gdn_builder(num_speculative_tokens=3, full_cuda_graph=True)
    config = gdn_builder.vllm_config
    config.model_config.hf_text_config.mamba_chunk_size = 256
    mamba_builder = Mamba2AttentionMetadataBuilder(
        gdn_builder.kv_cache_spec, ["mamba"], config, DEVICE
    )
    # Classification uses the provider-independent Mamba builder on CPU.
    state_config = create_vllm_config(max_num_seqs=4, max_num_batched_tokens=16)
    state_config.speculative_config = config.speculative_config
    state_config.cache_config.use_replayssm = True
    state_config.cache_config.enable_prefix_caching = False
    state_config.mamba_config.backend = MambaBackendEnum.FLASHINFER
    state = MambaHybridModelState(state_config, torch.nn.Module(), None, DEVICE)
    # FlashInfer ReplaySSM trackers cover the Mamba2 layer, whose metadata
    # decides which rows prefilled.
    mixer = MambaMixer2.__new__(MambaMixer2)
    torch.nn.Module.__init__(mixer)
    mixer.prefix = "mamba"
    replayssm = object.__new__(ReplaySSMModelContext)
    replayssm.mixers = [mixer]
    state._mamba_ctx = Mock(replayssm=replayssm)
    # The groups use these backend types without instantiating them.
    groups = [
        AttentionGroup(
            GDNAttentionBackend,  # type: ignore[type-abstract]
            ["gdn"],
            gdn_builder.kv_cache_spec,
            kv_cache_group_id=0,
            metadata_builders=[gdn_builder],
        ),
        AttentionGroup(
            Mamba2AttentionBackend,  # type: ignore[type-abstract]
            ["mamba"],
            mamba_builder.kv_cache_spec,
            kv_cache_group_id=1,
            metadata_builders=[mamba_builder],
        ),
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {
                    name: MambaManager.layer_config(group.kv_cache_spec)
                    for name in group.layer_names
                }
            )
            for group in groups
        ],
    )
    num_reqs, num_tokens = len(query_lens), sum(query_lens)
    padded_reqs = len(expected) if expected is not None else num_reqs
    buffers = InputBuffers(padded_reqs, num_tokens, DEVICE)
    batch = InputBatch.make_dummy(num_reqs, num_tokens, buffers)
    batch.num_reqs_after_padding = padded_reqs
    batch.num_scheduled_tokens = np.array(query_lens, dtype=np.int32)
    batch.num_draft_tokens_per_req = np.array(
        [min(length - 1, 3) for length in query_lens], dtype=np.int32
    )
    batch.query_start_loc_np = np.array(
        [0, *np.cumsum(query_lens), *([num_tokens] * (padded_reqs - num_reqs))],
        dtype=np.int32,
    )
    buffers.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.query_start_loc = buffers.query_start_loc
    batch.seq_lens_cpu_upper_bound = torch.tensor(
        seq_lens + [0] * (padded_reqs - num_reqs), dtype=torch.int32
    )
    batch.seq_lens = batch.seq_lens_cpu_upper_bound
    batch.is_prefilling_np = np.array(prefilling)
    batch.prefill_runs_as_decode_np = (
        np.array(prompt_tail) if prompt_tail is not None else None
    )
    attn_groups = [[group] for group in groups]
    if expected is None:
        # Profiling dummy runs omit Mamba groups before building metadata.
        attn_groups = [
            [
                group
                for group in group_list
                if not isinstance(group.kv_cache_spec, MambaSpec)
            ]
            for group_list in attn_groups
        ]
    metadata = state.prepare_attn(
        batch,
        CUDAGraphMode.FULL if for_capture else CUDAGraphMode.NONE,
        block_tables=(torch.ones(padded_reqs, 8, dtype=torch.int32),) * 2,
        slot_mappings=torch.zeros(2, num_tokens, dtype=torch.int64),
        attn_groups=attn_groups,
        kv_cache_config=kv_cache_config,
        for_capture=for_capture,
    )
    if expected is None:
        assert metadata == {}
        assert state._replayssm_query_start_loc is None
        assert not state._is_prefilling_gpu.any()
        return
    assert list(metadata) == ["gdn", "mamba"]
    assert metadata["mamba"].num_decodes == expected.count(False)
    assert state._is_prefilling_gpu[:padded_reqs].tolist() == expected
    assert state._replayssm_query_start_loc is batch.query_start_loc


def _prepare_attn_metadata(
    state: MambaHybridModelState,
    monkeypatch,
    input_batch: SimpleNamespace | None = None,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.NONE,
) -> SimpleNamespace:
    captured = {}

    def fake_build_attn_metadata(**kwargs):
        captured.update(kwargs)
        return Mock()

    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_states.mamba_hybrid.build_attn_metadata",
        fake_build_attn_metadata,
    )

    if input_batch is None:
        input_batch = _input_batch([1, 1], None, [False, False])
    state.prepare_attn(
        input_batch=input_batch,
        cudagraph_mode=cudagraph_mode,
        block_tables=(),
        slot_mappings={},
        attn_groups=[],
        kv_cache_config=Mock(),
    )
    return captured["model_specific_attn_metadata"]


def test_prepare_attn_keeps_the_accepted_offset_when_the_batch_drafted_nothing(
    monkeypatch,
):
    """`num_accepted_tokens` must reach the attention builders whenever the
    speculative config is on, even when *this* batch scheduled no draft
    tokens at all. Before the fix, `use_spec_decode` was gated on this step's
    scheduled drafts (`len(scheduled_spec_decode_tokens) > 0` in the V1
    runner) rather than on the speculative config, so a request that accepted
    drafts on a previous step would silently lose that offset the moment
    ngram found no match for anyone in the batch.
    """
    state = _mamba_hybrid_state(num_speculative_tokens=3)

    metadata = _prepare_attn_metadata(state, monkeypatch)

    assert metadata.num_accepted_tokens is not None
    assert metadata.num_accepted_tokens.tolist() == [4, 1]
    assert metadata.num_decode_draft_tokens_cpu is not None


def test_prepare_attn_omits_the_offset_without_a_speculative_config(monkeypatch):
    """Mirrors the check above: with speculative decoding off entirely, there
    is no accepted-token offset to carry, and the metadata must say so
    explicitly (`None`) rather than a stale or default value."""
    state = _mamba_hybrid_state(num_speculative_tokens=0)

    metadata = _prepare_attn_metadata(state, monkeypatch)

    assert metadata.num_accepted_tokens is None
    assert metadata.num_decode_draft_tokens_cpu is None


def test_zero_draft_decode_row_is_marked_as_a_speculative_row(monkeypatch):
    """A decode row that got no drafts still has to reach the speculative path.

    The recurrent backends only apply a row's accepted-token offset on that
    path, and a row that accepted drafts on the previous step keeps that offset
    even when the current step proposes nothing (the scheduler drops drafts
    whenever the token budget truncates the step). Marking such a row with the
    -1 sentinel sends it to the plain decode path, which reads the state at
    column 0 and ignores the offset.
    """
    state = _mamba_hybrid_state(num_speculative_tokens=3)
    input_batch = _input_batch([3, 1, 1], [2, 0, 0], [False, False, True])

    metadata = _prepare_attn_metadata(state, monkeypatch, input_batch)

    assert metadata.num_decode_draft_tokens_cpu.tolist() == [
        2,  # decode row with drafts
        0,  # decode row with no drafts: speculative path, offset applied
        -1,  # one-token prefill tail: no offset to apply, stays a plain row
    ]


def test_batch_without_any_drafts_still_marks_its_decode_rows(monkeypatch):
    """`num_draft_tokens_per_req` is None whenever no row in the batch drafted
    anything. Those rows are ordinary decode rows carrying an offset from the
    previous step, so the absence of drafts in this step must not be read as
    speculative decoding being off."""
    state = _mamba_hybrid_state(num_speculative_tokens=3)
    input_batch = _input_batch([1, 1], None, [False, True])

    metadata = _prepare_attn_metadata(state, monkeypatch, input_batch)

    assert metadata.num_decode_draft_tokens_cpu.tolist() == [0, -1]


def test_padded_rows_keep_the_sentinel(monkeypatch):
    """Full CUDA-graph capture pads the batch; padded rows describe no request
    and must not be picked up as speculative rows."""
    state = _mamba_hybrid_state(num_speculative_tokens=3)
    input_batch = _input_batch([1, 1], [0, 0], [False, False], num_reqs_after_padding=4)

    metadata = _prepare_attn_metadata(
        state, monkeypatch, input_batch, cudagraph_mode=CUDAGraphMode.FULL
    )

    assert metadata.num_decode_draft_tokens_cpu.tolist() == [0, 0, -1, -1]


def test_rows_wider_than_the_speculative_state_window_keep_the_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _mamba_hybrid_state(num_speculative_tokens=7)
    input_batch = _input_batch([12, 8, 1], None, [False, False, False])

    metadata = _prepare_attn_metadata(state, monkeypatch, input_batch)

    assert metadata.num_decode_draft_tokens_cpu.tolist() == [-1, 0, 0]


def test_chunked_prefill_tail_of_two_or_three_tokens_keeps_the_sentinel(
    monkeypatch,
):
    """A prefill continuation is excluded by `is_prefilling`, not by its token
    count, so tails wider than one token are covered by the same rule."""
    state = _mamba_hybrid_state(num_speculative_tokens=3)
    input_batch = _input_batch([2, 3], [0, 0], [True, True])

    metadata = _prepare_attn_metadata(state, monkeypatch, input_batch)

    assert metadata.num_decode_draft_tokens_cpu.tolist() == [-1, -1]


@pytest.mark.parametrize("runner_kind", ["gpu", "cpu"])
def test_build_attn_metadata_routes_mamba_prefill_checkpoints_per_group(
    runner_kind: str,
) -> None:
    """Explicit prefill checkpoints route through build_attn_metadata to only
    their owning Mamba groups, bypass cached_metadata reuse when present, and
    still share batch-level metadata via update_block_table when absent."""
    from vllm.model_executor.layers.mamba.checkpoint import (
        align_mamba_prefill_checkpoints,
    )
    from vllm.v1.attention.backend import (
        AttentionBackend,
        AttentionMetadataBuilder,
        CommonAttentionMetadata,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.v1.worker.cpu import attn_utils as cpu_attn_utils
    from vllm.v1.worker.gpu import attn_utils as gpu_attn_utils
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata

    class _RecordCommonBuilder(AttentionMetadataBuilder[CommonAttentionMetadata]):
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        def build(
            self,
            common_prefix_len: int,
            common_attn_metadata: CommonAttentionMetadata,
            fast_build: bool = False,
        ) -> CommonAttentionMetadata:
            return common_attn_metadata

    block_size = 256
    device = torch.device("cpu")
    config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=block_size,
    )
    config.cache_config.enable_prefix_caching = True
    config.model_config.hf_text_config.mamba_chunk_size = block_size
    register_mamba_layers(config, ["mamba.1", "mamba.2"], checkpoint_alignment=16)

    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
    )
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    attn_builder = _RecordCommonBuilder(attn_spec, ["attn.0"], config, device)
    mamba_builders = [
        Mamba2AttentionMetadataBuilder(mamba_spec, [name], config, device)
        for name in ("mamba.1", "mamba.2")
    ]
    attn_groups = [
        [
            AttentionGroup(
                AttentionBackend,  # type: ignore[type-abstract]
                ["attn.0"],
                attn_spec,
                kv_cache_group_id=0,
                metadata_builders=[attn_builder],
            )
        ],
        [
            AttentionGroup(
                Mamba2AttentionBackend,  # type: ignore[type-abstract]
                ["mamba.1"],
                mamba_spec,
                kv_cache_group_id=1,
                metadata_builders=[mamba_builders[0]],
            )
        ],
        [
            AttentionGroup(
                Mamba2AttentionBackend,  # type: ignore[type-abstract]
                ["mamba.2"],
                mamba_spec,
                kv_cache_group_id=2,
                metadata_builders=[mamba_builders[1]],
            )
        ],
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {"attn.0": FullAttentionManager.layer_config(attn_spec)}
            ),
            KVCacheGroup.from_layers(
                {
                    "mamba.1": MambaManager.layer_config(
                        mamba_spec,
                        enable_prefix_caching=True,
                        num_prefill_checkpoint_blocks=1,
                        prefill_checkpoint_alignment=16,
                    )
                }
            ),
            KVCacheGroup.from_layers(
                {
                    "mamba.2": MambaManager.layer_config(
                        mamba_spec,
                        enable_prefix_caching=True,
                        num_prefill_checkpoint_blocks=1,
                        prefill_checkpoint_alignment=16,
                    )
                }
            ),
        ],
    )

    qsl = torch.tensor([0, 900, 1000], dtype=torch.int32)
    seq_lens = torch.tensor([900, 100], dtype=torch.int32)
    is_prefilling = torch.tensor([True, True])
    block_tables = [
        torch.arange(16, dtype=torch.int32).reshape(2, 8) + 100 * (gid + 1)
        for gid in range(3)
    ]
    slot_mappings = torch.zeros(3, 1000, dtype=torch.int64)

    def _run(raw_ckpts: dict[int, dict[str, tuple[int, int]]] | None):
        aligned = align_mamba_prefill_checkpoints(raw_ckpts, ["req_0", "req_1"])
        if runner_kind == "gpu":
            return gpu_attn_utils.build_attn_metadata(
                attn_groups=attn_groups,
                num_reqs=2,
                num_tokens=1000,
                query_start_loc_gpu=qsl,
                query_start_loc_cpu=qsl,
                max_query_len=900,
                seq_lens=seq_lens,
                max_seq_len=900,
                block_tables=block_tables,
                slot_mappings=slot_mappings,
                kv_cache_config=kv_cache_config,
                seq_lens_cpu_upper_bound=seq_lens,
                is_prefilling=is_prefilling,
                model_specific_attn_metadata=MambaHybridAttnMetadata(
                    is_prefilling=is_prefilling,
                    mamba_prefill_checkpoints=aligned,
                ),
            )
        return cpu_attn_utils.build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=2,
            num_tokens=1000,
            query_start_loc=qsl,
            max_query_len=900,
            seq_lens=seq_lens,
            max_seq_len=900,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens,
            is_prefilling=is_prefilling,
            mamba_prefill_checkpoints=aligned,
        )

    # 1. Both Mamba groups receive their own detached checkpoint blocks;
    #    full attention receives none; cached_metadata reuse is bypassed.
    meta_both = _run({1: {"req_0": (768, 42)}, 2: {"req_0": (768, 1042)}})
    assert meta_both["attn.0"].mamba_prefill_checkpoints is None
    assert meta_both["mamba.1"].checkpoint_meta is not None
    assert meta_both["mamba.2"].checkpoint_meta is not None
    assert meta_both["mamba.1"].checkpoint_meta.checkpoint_offsets.tolist() == [768, 0]
    assert meta_both["mamba.1"].checkpoint_meta.state_indices.tolist() == [
        42,
        NULL_BLOCK_ID,
    ]
    assert meta_both["mamba.2"].checkpoint_meta.checkpoint_offsets.tolist() == [768, 0]
    assert meta_both["mamba.2"].checkpoint_meta.state_indices.tolist() == [
        1042,
        NULL_BLOCK_ID,
    ]

    # 2. Only group 1 has a checkpoint -> group 2 still gets checkpoint_meta=None.
    meta_one = _run({1: {"req_0": (768, 42)}})
    assert meta_one["mamba.1"].checkpoint_meta is not None
    assert meta_one["mamba.1"].checkpoint_meta.state_indices.tolist() == [
        42,
        NULL_BLOCK_ID,
    ]
    assert meta_one["mamba.2"].checkpoint_meta is None

    # 3. No checkpoints -> group 2 reuses group 1's metadata via update_block_table.
    meta_none = _run(None)
    assert meta_none["mamba.1"].checkpoint_meta is None
    assert meta_none["mamba.2"].checkpoint_meta is None
    assert (
        meta_none["mamba.2"].cu_chunk_seqlen_p is meta_none["mamba.1"].cu_chunk_seqlen_p
    )
    assert not torch.equal(
        meta_none["mamba.1"].state_indices_tensor_p,
        meta_none["mamba.2"].state_indices_tensor_p,
    )


@pytest.mark.skipif(not HAS_GPU, reason="Requires CUDA or XPU")
@pytest.mark.parametrize(("num_sampled", "expected_value"), [(0, 1), (3, 3)])
def test_postprocess_state_scalar_with_int32_mapping(
    num_sampled: int, expected_value: int
) -> None:
    state = object.__new__(MambaHybridModelState)
    state.num_accepted_tokens_gpu = torch.full(
        (4,), 9, dtype=torch.int32, device=GPU_DEVICE
    )
    state.prefix_caching = False
    state._use_replayssm_trackers = False
    state.recoverssm = None
    state._mamba_ctx = None
    idx_mapping = torch.tensor([2, -1, 0], dtype=torch.int32, device=GPU_DEVICE)

    state.postprocess_state(idx_mapping, num_sampled)

    expected = torch.tensor(
        [expected_value, 9, expected_value, 9], dtype=torch.int32, device=GPU_DEVICE
    )
    torch.testing.assert_close(state.num_accepted_tokens_gpu, expected)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_flashinfer_replayssm_prefix_uses_original_accepted_counts() -> None:
    state = object.__new__(MambaHybridModelState)
    state.prefix_caching = True
    state._use_replayssm_trackers = True
    state.recoverssm = None
    state.num_accepted_tokens_gpu = torch.ones(4, dtype=torch.int32, device="cuda")
    state._mamba_state_idx_gpu = torch.zeros(4, dtype=torch.int32, device="cuda")
    state._is_prefilling_gpu = torch.zeros(4, dtype=torch.bool, device="cuda")
    state._replayssm_query_start_loc = torch.tensor(
        [0, 4], dtype=torch.int32, device="cuda"
    )
    replayssm = Mock()
    accepted_snapshot = torch.zeros(4, dtype=torch.int32, device="cuda")
    ctx = Mock(
        is_initialized=True,
        replayssm=replayssm,
        num_accepted_tokens_snapshot=accepted_snapshot,
    )

    def normalize_live(*_args) -> None:
        accepted_snapshot.copy_(state.num_accepted_tokens_gpu)
        state.num_accepted_tokens_gpu[2] = 1

    ctx.run_fused_postprocess_align.side_effect = normalize_live
    state._mamba_ctx = ctx

    state.postprocess_state(
        torch.tensor([2], dtype=torch.int32, device="cuda"),
        torch.tensor([3], dtype=torch.int32, device="cuda"),
        num_computed_tokens=torch.tensor([0, 0, 8, 0], device="cuda"),
    )

    kwargs = replayssm.postprocess.call_args.kwargs
    assert kwargs["num_accepted_tokens"] is accepted_snapshot
    assert accepted_snapshot[2].item() == 3
    assert state.num_accepted_tokens_gpu[2].item() == 1
    assert state._replayssm_query_start_loc is None


def test_recoverssm_commits_accepted_window_after_v2_sampling() -> None:
    state = RecoverSSMState()
    metadata = Mock(spec=RecoverSSMMetadata)
    metadata.commit_recoverssm_state.return_value = None
    num_sampled = torch.tensor([3, 1], dtype=torch.int32)
    idx_mapping = torch.tensor([0, 1], dtype=torch.int32)
    num_accepted_tokens = torch.ones(2, dtype=torch.int32)
    attn_groups = _recoverssm_attn_groups("layer")

    state.record_step({"layer": metadata}, attn_groups, for_capture=False)
    state.commit_step(
        num_sampled,
        idx_mapping,
        state_indices=None,
        num_accepted_tokens=num_accepted_tokens,
    )
    state.commit_step(
        num_sampled,
        idx_mapping,
        state_indices=None,
        num_accepted_tokens=num_accepted_tokens,
    )

    metadata.commit_recoverssm_state.assert_called_once_with(num_sampled)


@pytest.mark.skipif(not HAS_GPU, reason="Requires CUDA or XPU")
@pytest.mark.parametrize(
    ("computed", "sampled", "expected_column"),
    [(4, 3, 0), (4, 4, 0), (4, 5, 1), (8, 8, 1), (8, 9, 2)],
)
def test_recoverssm_align_tracks_mixed_batch_state_and_neutralizes_copy_bias(
    computed: int, sampled: int, expected_column: int
) -> None:
    state = object.__new__(MambaHybridModelState)
    state.prefix_caching = True
    state._use_replayssm_trackers = False
    state._mamba_ctx = None
    state._mamba_state_idx_gpu = torch.full(
        (5,), -1, dtype=torch.int32, device=GPU_DEVICE
    )
    state.recoverssm = RecoverSSMState()
    state.num_accepted_tokens_gpu = torch.full(
        (5,), 9, dtype=torch.int32, device=GPU_DEVICE
    )
    metadata = Mock(spec=RecoverSSMMetadata)
    metadata.commit_recoverssm_state.return_value = RecoverSSMPostprocessMetadata(
        num_spec_decodes=1,
        request_indices=torch.tensor([1], dtype=torch.int32, device=GPU_DEVICE),
        num_computed_tokens=torch.tensor(
            [6, computed], dtype=torch.int32, device=GPU_DEVICE
        ),
        block_size=8,
        block_table=torch.zeros((2, 4), dtype=torch.int32, device=GPU_DEVICE),
    )
    num_sampled = torch.tensor([2, sampled], dtype=torch.int32, device=GPU_DEVICE)
    idx_mapping = torch.tensor([3, 1], dtype=torch.int32, device=GPU_DEVICE)
    attn_groups = _recoverssm_attn_groups("layer")

    state.recoverssm.record_step({"layer": metadata}, attn_groups, for_capture=False)

    state.postprocess_state(idx_mapping, num_sampled)

    expected_state_indices = [-1, expected_column, -1, -1, -1]
    assert state._mamba_state_idx_gpu.tolist() == expected_state_indices
    expected_accepted = [9, 1, 9, 2, 9]
    assert state.num_accepted_tokens_gpu.tolist() == expected_accepted
