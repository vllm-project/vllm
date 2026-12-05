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
    _create_gdn_backend,
)
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
    register_mamba_layers,
)
from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.mamba import MambaBackendEnum
from vllm.platforms import current_platform
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionBackend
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
from vllm.v1.worker.utils import AttentionGroup


def _recoverssm_attn_groups(layer_name: str) -> list[list[AttentionGroup]]:
    """RecoverSSMState.record_step reads only each group's `layer_names` and
    `instances`."""
    group = SimpleNamespace(layer_names=[layer_name], instances=[object()])
    return [[group]]  # type: ignore[list-item]  # stand-in group


GPU_DEVICE = current_platform.device_type
HAS_GPU = current_platform.is_cuda_alike() or current_platform.is_xpu()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("backend_cls", [Mamba2AttentionBackend, GDNAttentionBackend])
@pytest.mark.parametrize("num_speculative_tokens", [0, 2])
@torch.inference_mode()
def test_prepare_attn_binds_mrv2_inputs_per_mamba_group(
    num_speculative_tokens: int, backend_cls: type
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
    device = torch.device("cuda")
    instances = [backend_cls(spec, [name], config, device) for name in layer_names]
    groups = [
        AttentionGroup(
            backend_cls,
            [name],
            spec,
            kv_cache_group_id=group_idx,
            instances=[instances[group_idx]],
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

    attn_backends = state.prepare_attn(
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
        group_backend = attn_backends[name]
        assert group_backend is instances[group_idx]
        if backend_cls is GDNAttentionBackend:
            # The second group re-gathers via prepare_from, which must also
            # read its own group's aligned indices.
            gdn_indices = (
                group_backend.spec_state_indices_tensor
                if num_speculative_tokens
                else group_backend.non_spec_state_indices_tensor[:, None]
            )
            torch.testing.assert_close(
                gdn_indices[:num_active_reqs], expected[:num_active_reqs]
            )
            continue
        torch.testing.assert_close(group_backend.state_indices_tensor_d, expected)
        assert (
            group_backend.state_indices_tensor_d.data_ptr()
            == ctx.aligned_state_indices[group_idx].data_ptr()
        )
        if num_speculative_tokens:
            assert group_backend.num_accepted_tokens is not None
            accepted_batch = state._mamba_num_accepted_tokens_batch
            assert accepted_batch is not None
            assert (
                group_backend.num_accepted_tokens.data_ptr()
                == accepted_batch.data_ptr()
            )
            assert group_backend.num_accepted_tokens.tolist() == [2, 1, 1, 1]

    if backend_cls is Mamba2AttentionBackend:
        first, second = (attn_backends[name] for name in layer_names[:2])
        assert isinstance(first, Mamba2AttentionBackend)
        assert isinstance(second, Mamba2AttentionBackend)
        assert not torch.equal(
            first.state_indices_tensor_d, second.state_indices_tensor_d
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@torch.inference_mode()
def test_mrv2_graph_inputs_keep_state_staging_for_replayssm() -> None:
    """ReplaySSM's aligned indices omit the per-draft state blocks, so the
    decode state indices keep their own graph buffer; accepted counts are still
    read in place from the model state's buffer."""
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
    backend = Mamba2AttentionBackend(
        MambaSpec(
            block_size=16,
            shapes=((4, 8),),
            dtypes=(torch.float16,),
        ),
        ["mamba"],
        config,
        torch.device("cuda"),
    )
    num_reqs = 2
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[35, 51], query_lens=[3, 3]), 16, torch.device("cuda")
    ).replace(is_prefilling=torch.zeros(num_reqs, dtype=torch.bool))
    aligned = torch.arange(4, dtype=torch.int32, device="cuda").unsqueeze(-1)
    accepted = torch.ones(4, dtype=torch.int32, device="cuda")

    backend.prepare(
        common,
        num_accepted_tokens=accepted[:num_reqs],
        num_decode_draft_tokens_cpu=torch.full((num_reqs,), 2, dtype=torch.int32),
        aligned_state_indices=aligned[:num_reqs],
        num_accepted_tokens_buffer=accepted,
    )

    assert backend.state_indices_tensor_d.data_ptr() != aligned.data_ptr()
    assert backend.state_indices_tensor_d[:, 0].tolist() == [0, 1]
    assert backend.num_accepted_tokens is not None
    assert backend.num_accepted_tokens.data_ptr() == accepted.data_ptr()


def test_prepare_attn_forwards_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    state = object.__new__(MambaHybridModelState)
    state.vllm_config = SimpleNamespace(num_speculative_tokens=0)
    state.model_config = SimpleNamespace(max_model_len=8192)
    state.prefix_caching = False
    state._mamba_num_accepted_tokens_batch = None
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
        mamba_prefill_checkpoints=None,
    )
    expected_backends = {"layer": object()}
    prepare_attn_backends = Mock(return_value=expected_backends)
    monkeypatch.setattr(mamba_hybrid, "prepare_attn_backends", prepare_attn_backends)

    attn_backends = state.prepare_attn(
        input_batch=input_batch,
        cudagraph_mode=CUDAGraphMode.NONE,
        block_tables=(),
        slot_mappings=torch.empty(0, dtype=torch.int64),
        attn_groups=[],
        kv_cache_config=Mock(),
    )

    assert attn_backends is expected_backends
    assert prepare_attn_backends.call_args.kwargs["positions"] is positions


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


def test_padded_prompt_tail_builds_as_spec_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-token prompt tail over prior state, padded with K placeholder
    drafts (e.g. a P/D decode-node arrival), must reach the GDN backend as a
    spec-decode row. Built as a prefill, the placeholder tokens are folded into
    the recurrent state and can't be rolled back.
    """
    k = 3
    state = object.__new__(MambaHybridModelState)
    state.vllm_config = SimpleNamespace(num_speculative_tokens=k)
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
        mamba_prefill_checkpoints=None,
    )
    prepare_attn_backends = Mock(return_value={})
    monkeypatch.setattr(mamba_hybrid, "prepare_attn_backends", prepare_attn_backends)
    state.prepare_attn(
        input_batch=input_batch,
        cudagraph_mode=CUDAGraphMode.NONE,
        block_tables=(),
        slot_mappings=torch.empty(0, dtype=torch.int64),
        attn_groups=[],
        kv_cache_config=Mock(),
    )
    mamba_metadata = prepare_attn_backends.call_args.kwargs[
        "model_specific_attn_metadata"
    ]
    assert mamba_metadata.is_prefilling.tolist() == [False, False, True]
    backend = _create_gdn_backend(num_speculative_tokens=k)
    common = _common_attn_metadata(
        backend, BatchSpec(seq_lens=seq_lens, query_lens=query_lens)
    ).replace(**mamba_metadata.get_extra_common_attn_kwargs(0, 3))
    backend.prepare(common, **mamba_metadata.get_extra_attn_kwargs(backend, num_reqs=3))

    # Only the fresh prompt chunk needs the prefill kernels.
    assert backend.num_spec_decodes == 2
    assert backend.num_prefills == 1
    assert backend.num_prefill_tokens == k + 1


def _mamba_hybrid_state(num_speculative_tokens: int) -> MambaHybridModelState:
    state = object.__new__(MambaHybridModelState)
    state.vllm_config = SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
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
    gdn_backend = _create_gdn_backend(num_speculative_tokens=3, full_cuda_graph=True)
    config = gdn_backend.vllm_config
    config.model_config.hf_text_config.mamba_chunk_size = 256
    mamba_backend = Mamba2AttentionBackend(
        gdn_backend.kv_cache_spec, ["mamba"], config, DEVICE
    )
    # Classification uses the provider-independent Mamba backend on CPU.
    state_config = create_vllm_config(max_num_seqs=4, max_num_batched_tokens=16)
    state_config.speculative_config = config.speculative_config
    state_config.cache_config.use_replayssm = True
    state_config.cache_config.enable_prefix_caching = False
    state_config.mamba_config.backend = MambaBackendEnum.FLASHINFER
    state = MambaHybridModelState(state_config, torch.nn.Module(), None, DEVICE)
    groups = [
        AttentionGroup(
            GDNAttentionBackend,
            ["gdn"],
            gdn_backend.kv_cache_spec,
            kv_cache_group_id=0,
            instances=[gdn_backend],
        ),
        AttentionGroup(
            Mamba2AttentionBackend,
            ["mamba"],
            mamba_backend.kv_cache_spec,
            kv_cache_group_id=1,
            instances=[mamba_backend],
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
    attn_backends = state.prepare_attn(
        batch,
        CUDAGraphMode.FULL if for_capture else CUDAGraphMode.NONE,
        block_tables=(torch.ones(padded_reqs, 8, dtype=torch.int32),) * 2,
        slot_mappings=torch.zeros(2, num_tokens, dtype=torch.int64),
        attn_groups=attn_groups,
        kv_cache_config=kv_cache_config,
        for_capture=for_capture,
    )
    if expected is None:
        assert attn_backends == {}
        assert state._replayssm_query_start_loc is None
        assert not state._is_prefilling_gpu.any()
        return
    assert list(attn_backends) == ["gdn", "mamba"]
    assert attn_backends["mamba"] is mamba_backend
    assert mamba_backend.num_decodes == expected.count(False)
    assert state._is_prefilling_gpu[:padded_reqs].tolist() == expected
    assert state._replayssm_query_start_loc is batch.query_start_loc


def _prepare_attn_metadata(
    state: MambaHybridModelState,
    monkeypatch,
    input_batch: SimpleNamespace | None = None,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.NONE,
) -> SimpleNamespace:
    captured = {}

    def fake_prepare_attn_backends(**kwargs):
        captured.update(kwargs)
        return Mock()

    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_states.mamba_hybrid.prepare_attn_backends",
        fake_prepare_attn_backends,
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
    """`num_accepted_tokens` must reach the attention backends whenever the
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
def test_prepare_attn_backends_routes_mamba_prefill_checkpoints_per_group(
    runner_kind: str,
) -> None:
    """Explicit prefill checkpoints route through prepare_attn_backends to only
    their owning Mamba groups, bypass prepare_from reuse when present, and
    still share batch-level state via prepare_from when absent."""
    from vllm.model_executor.layers.mamba.checkpoint import (
        align_mamba_prefill_checkpoints,
    )
    from vllm.v1.attention.backend import AttentionBackend, CommonAttentionMetadata
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.v1.worker.cpu import attn_utils as cpu_attn_utils
    from vllm.v1.worker.gpu import attn_utils as gpu_attn_utils
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata

    class _RecordCommonBackend(AttentionBackend):
        get_name = staticmethod(lambda: "RECORD_COMMON")
        get_impl_cls = staticmethod(lambda: None)

        def prepare(
            self,
            common_attn_metadata: CommonAttentionMetadata,
            for_cudagraph_capture: bool = False,
            **kwargs,
        ) -> None:
            self.mamba_prefill_checkpoints = (
                common_attn_metadata.mamba_prefill_checkpoints
            )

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
    attn_backend = _RecordCommonBackend(attn_spec, ["attn.0"], config, device)
    mamba_backends = [
        Mamba2AttentionBackend(mamba_spec, [name], config, device)
        for name in ("mamba.1", "mamba.2")
    ]
    attn_groups = [
        [
            AttentionGroup(
                _RecordCommonBackend,
                ["attn.0"],
                attn_spec,
                kv_cache_group_id=0,
                instances=[attn_backend],
            )
        ],
        [
            AttentionGroup(
                Mamba2AttentionBackend,
                ["mamba.1"],
                mamba_spec,
                kv_cache_group_id=1,
                instances=[mamba_backends[0]],
            )
        ],
        [
            AttentionGroup(
                Mamba2AttentionBackend,
                ["mamba.2"],
                mamba_spec,
                kv_cache_group_id=2,
                instances=[mamba_backends[1]],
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
            return gpu_attn_utils.prepare_attn_backends(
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
        return cpu_attn_utils.prepare_attn_backends(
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
    #    full attention receives none; prepare_from reuse is bypassed.
    backends_both = _run({1: {"req_0": (768, 42)}, 2: {"req_0": (768, 1042)}})
    assert backends_both["attn.0"].mamba_prefill_checkpoints is None
    assert backends_both["mamba.1"].checkpoint_meta is not None
    assert backends_both["mamba.2"].checkpoint_meta is not None
    assert backends_both["mamba.1"].checkpoint_meta.checkpoint_offsets.tolist() == [
        768,
        0,
    ]
    assert backends_both["mamba.1"].checkpoint_meta.state_indices.tolist() == [
        42,
        NULL_BLOCK_ID,
    ]
    assert backends_both["mamba.2"].checkpoint_meta.checkpoint_offsets.tolist() == [
        768,
        0,
    ]
    assert backends_both["mamba.2"].checkpoint_meta.state_indices.tolist() == [
        1042,
        NULL_BLOCK_ID,
    ]

    # 2. Only group 1 has a checkpoint -> group 2 still gets checkpoint_meta=None.
    backends_one = _run({1: {"req_0": (768, 42)}})
    assert backends_one["mamba.1"].checkpoint_meta is not None
    assert backends_one["mamba.1"].checkpoint_meta.state_indices.tolist() == [
        42,
        NULL_BLOCK_ID,
    ]
    assert backends_one["mamba.2"].checkpoint_meta is None

    # 3. No checkpoints -> group 2 reuses group 1's state via prepare_from.
    backends_none = _run(None)
    assert backends_none["mamba.1"].checkpoint_meta is None
    assert backends_none["mamba.2"].checkpoint_meta is None
    assert (
        backends_none["mamba.2"].cu_chunk_seqlen_p
        is backends_none["mamba.1"].cu_chunk_seqlen_p
    )
    assert not torch.equal(
        backends_none["mamba.1"].state_indices_tensor_p,
        backends_none["mamba.2"].state_indices_tensor_p,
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
