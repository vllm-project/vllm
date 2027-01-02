# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Kimi-K3 KDA RecoverSSM metadata and kernel tests."""

from math import prod
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    register_mamba_layers,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.kimi_k3.amd.kda_metadata import (
    KimiK3ROCmKDAMetadata,
    KimiK3ROCmKDAMetadataBuilder,
)
from vllm.models.kimi_k3.common.kda_recoverssm import (
    KDARecoverSSMCommitContext,
    KDARecoverSSMRecords,
    kda_recoverssm_verify,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.recoverssm_metadata import (
    RecoverSSMPostprocessMetadata,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    mamba_get_block_table_tensor,
)
from vllm.v1.kv_cache_interface import MambaSpec

BLOCK_SIZE = 16
CPU_DEVICE = torch.device("cpu")
HAS_GPU = current_platform.is_cuda_alike() and torch.cuda.is_available()
GPU_DEVICE = torch.device(current_platform.device_type) if HAS_GPU else CPU_DEVICE
requires_gpu = pytest.mark.skipif(not HAS_GPU, reason="requires a GPU device")


def _builder_config(
    *,
    enable_prefix_caching: bool = True,
    num_speculative_tokens: int = 3,
    full_cuda_graph: bool = False,
) -> SimpleNamespace:
    cache = SimpleNamespace(
        enable_prefix_caching=enable_prefix_caching,
        use_replayssm=True,
        use_kda_recoverssm=True,
        prefix_match_unit=None,
        hash_block_size=BLOCK_SIZE,
        cache_hit_alignment_tokens=BLOCK_SIZE,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(linear_key_head_dim=32),
        ),
        cache_config=cache,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens,
            max_num_new_slots_for_drafting=0,
            enable_adaptive_verification=False,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=(
                CUDAGraphMode.FULL_AND_PIECEWISE
                if full_cuda_graph
                else CUDAGraphMode.NONE
            ),
            max_cudagraph_capture_size=None,
            static_forward_context={},
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        additional_config={},
        num_speculative_tokens=num_speculative_tokens,
        num_spec_tokens_for_verification=num_speculative_tokens,
        num_hash_lookahead_tokens=0,
    )


def _make_builder(
    monkeypatch: pytest.MonkeyPatch,
    *,
    enable_prefix_caching: bool = True,
    num_speculative_tokens: int = 3,
    full_cuda_graph: bool = False,
) -> tuple[KimiK3ROCmKDAMetadataBuilder, SimpleNamespace, MambaSpec]:
    for module_name in (
        "vllm.utils.torch_utils",
        "vllm.v1.attention.backends.utils",
        "vllm.models.kimi_k3.amd.kda_metadata",
    ):
        module = __import__(module_name, fromlist=["PIN_MEMORY"])
        monkeypatch.setattr(module, "PIN_MEMORY", False)
    config = _builder_config(
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_tokens=num_speculative_tokens,
        full_cuda_graph=full_cuda_graph,
    )
    register_mamba_layers(config, ["layer.0"], None)
    kv_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((16, 64), (4, 32, 32)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    builder = KimiK3ROCmKDAMetadataBuilder(
        kv_cache_spec=kv_spec,
        layer_names=["layer.0"],
        vllm_config=config,
        device=CPU_DEVICE,
    )
    builder.recoverssm_context = Mock()
    # The builder's FLA chunk metadata path is a Triton launch; CPU metadata
    # tests never consume it.
    builder._build_chunk_metadata = lambda q, qc, dev: (
        torch.zeros(1, 2, dtype=torch.int32, device=dev),
        torch.zeros(1, dtype=torch.int64, device=dev),
    )
    return builder, config, kv_spec


def _common_metadata(
    builder: KimiK3ROCmKDAMetadataBuilder,
    kv_spec: MambaSpec,
    batch: BatchSpec,
    is_prefilling: list[bool],
):
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, CPU_DEVICE, arange_block_indices=True
    ).replace(is_prefilling=torch.tensor(is_prefilling))
    builder.mamba_aligned_state_indices = mamba_get_block_table_tensor(
        common.block_table_tensor,
        common.seq_lens,
        kv_spec,
        True,
        builder.num_speculative_blocks,
    )
    return common


def _spec_slot_indices(common, kv_spec, builder):
    table = mamba_get_block_table_tensor(
        common.block_table_tensor,
        common.seq_lens,
        kv_spec,
        True,
        builder.num_speculative_blocks,
    )
    return table


def test_amd_recoverssm_spec_only_metadata_and_commit(monkeypatch):
    builder, _, kv_spec = _make_builder(monkeypatch)
    common = _common_metadata(
        builder,
        kv_spec,
        BatchSpec(seq_lens=[20, 12], query_lens=[4, 2]),
        [False, False],
    )
    metadata = builder.build(
        0,
        common,
        num_decode_draft_tokens_cpu=torch.tensor([3, 1], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([2, 1], dtype=torch.int32),
    )

    assert isinstance(metadata, KimiK3ROCmKDAMetadata)
    assert metadata.num_spec_decodes == 2
    assert metadata.num_prefills == 0
    assert metadata.num_decodes == 0
    assert metadata.spec_state_indices_tensor.shape == (2, 1)
    torch.testing.assert_close(
        metadata.spec_state_indices_tensor,
        _spec_slot_indices(common, kv_spec, builder)[:2],
    )
    # RecoverSSM verify uses the neutral accepted count; the real sampled count
    # is consumed by the commit after sampling.
    torch.testing.assert_close(
        metadata.num_accepted_tokens, torch.ones(2, dtype=torch.int32)
    )

    commit = metadata.recoverssm_commit
    assert commit is not None
    assert commit.align is not None
    assert commit.align.block_size == BLOCK_SIZE
    assert commit.request_indices is None
    assert metadata.recoverssm_context is builder.recoverssm_context

    post = metadata.commit_recoverssm_state(torch.tensor([2, 1], dtype=torch.int32))
    assert isinstance(post, RecoverSSMPostprocessMetadata)
    assert post.num_spec_decodes == 2
    context = cast(Any, builder.recoverssm_context)
    context.commit.assert_called_once()
    args, kwargs = context.commit.call_args
    assert metadata.spec_state_indices_tensor is not None
    assert metadata.spec_query_start_loc is not None
    torch.testing.assert_close(args[0], torch.tensor([2, 1], dtype=torch.int32))
    torch.testing.assert_close(args[1], metadata.spec_state_indices_tensor[:2, 0])
    torch.testing.assert_close(args[2], metadata.spec_query_start_loc[:3])
    assert kwargs["block_table"] is common.block_table_tensor
    assert kwargs["mamba_block_size"] == BLOCK_SIZE


def test_amd_recoverssm_mixed_batch_request_indices_and_no_prefix(monkeypatch):
    builder, _, kv_spec = _make_builder(monkeypatch, enable_prefix_caching=False)
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[50, 20], query_lens=[50, 3]),
        BLOCK_SIZE,
        CPU_DEVICE,
        arange_block_indices=True,
    ).replace(is_prefilling=torch.tensor([True, False]))
    # Without prefix caching the Mamba group block table has one state slot
    # per request; the builder reads it directly.
    builder.mamba_aligned_state_indices = None
    common = common.replace(
        block_table_tensor=common.block_table_tensor[:, :1].contiguous()
    )
    metadata = builder.build(
        0,
        common,
        num_decode_draft_tokens_cpu=torch.tensor([-1, 2], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([1, 2], dtype=torch.int32),
    )

    assert isinstance(metadata, KimiK3ROCmKDAMetadata)
    assert metadata.num_spec_decodes == 1
    assert metadata.num_prefills == 1
    assert metadata.num_decodes == 0
    assert metadata.spec_state_indices_tensor.shape == (1, 1)
    commit = metadata.recoverssm_commit
    assert commit is not None
    assert commit.align is None
    # The spec row is batch row 1, not spec row 0.
    torch.testing.assert_close(
        commit.request_indices, torch.tensor([1], dtype=torch.int32)
    )
    torch.testing.assert_close(
        commit.query_start_loc, torch.tensor([0, 3], dtype=torch.int32)
    )
    # Without align metadata the commit has no prefix-cache postprocess.
    assert metadata.commit_recoverssm_state(torch.tensor([1, 2])) is None


def test_amd_recoverssm_routes_decode_without_drafts_and_wide_rows(monkeypatch):
    builder, _, kv_spec = _make_builder(monkeypatch)
    # Row 1 is an active decode row with no draft tokens (sentinel -1). It must
    # still verify through RecoverSSM to apply the previous accepted offset.
    common = _common_metadata(
        builder,
        kv_spec,
        BatchSpec(seq_lens=[10, 12], query_lens=[10, 1]),
        [True, False],
    )
    metadata = builder.build(
        0,
        common,
        num_decode_draft_tokens_cpu=torch.tensor([-1, -1], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([1, 1], dtype=torch.int32),
    )
    assert isinstance(metadata, KimiK3ROCmKDAMetadata)
    assert metadata.num_spec_decodes == 1
    assert metadata.num_prefills == 1
    assert metadata.recoverssm_commit is not None
    torch.testing.assert_close(
        metadata.recoverssm_commit.request_indices,
        torch.tensor([1], dtype=torch.int32),
    )

    # A row wider than num_spec + 1 is routed to the non-spec path instead of
    # tripping RecoverSSM's activation capacity.
    wide = _common_metadata(
        builder,
        kv_spec,
        BatchSpec(seq_lens=[12], query_lens=[8]),
        [True],
    )
    wide_metadata = builder.build(
        0,
        wide,
        num_decode_draft_tokens_cpu=torch.tensor([-1], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([1], dtype=torch.int32),
    )
    assert isinstance(wide_metadata, KimiK3ROCmKDAMetadata)
    assert wide_metadata.num_spec_decodes == 0
    assert wide_metadata.num_prefills == 1
    assert wide_metadata.recoverssm_commit is None


def test_amd_kimi_k3_declares_replayssm():
    from vllm.model_executor.models.interfaces import supports_replayssm
    from vllm.models.kimi_k3.amd.linear import KimiLinearForCausalLM
    from vllm.models.kimi_k3.amd.model import KimiK3ForConditionalGeneration

    assert supports_replayssm(KimiLinearForCausalLM)
    assert supports_replayssm(KimiK3ForConditionalGeneration)


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
def test_amd_recoverssm_mixed_spec_window_metadata(monkeypatch, enable_prefix_caching):
    builder, _, kv_spec = _make_builder(
        monkeypatch,
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_tokens=2,
    )
    common = _common_metadata(
        builder,
        kv_spec,
        BatchSpec(seq_lens=[100, 65, 20], query_lens=[1, 1, 3]),
        [True, True, False],
    )
    metadata = builder.build(
        0,
        common,
        num_decode_draft_tokens_cpu=torch.tensor([-1, -1, 2], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([3, 2, 2], dtype=torch.int32),
    )
    assert isinstance(metadata, KimiK3ROCmKDAMetadata)
    assert metadata.num_spec_decodes == 1
    assert metadata.num_prefills == 2
    assert metadata.spec_state_indices_tensor.shape == (1, 1)
    torch.testing.assert_close(
        metadata.num_accepted_tokens, torch.ones(1, dtype=torch.int32)
    )
    commit = metadata.recoverssm_commit
    assert commit is not None
    torch.testing.assert_close(
        commit.request_indices, torch.tensor([2], dtype=torch.int32)
    )
    assert (commit.align is not None) == enable_prefix_caching
    postprocess = metadata.commit_recoverssm_state(
        torch.tensor([3, 2, 1], dtype=torch.int32)
    )
    if enable_prefix_caching:
        assert isinstance(postprocess, RecoverSSMPostprocessMetadata)
        assert commit.align is not None
        assert commit.align.block_table is common.block_table_tensor
        assert postprocess.request_indices is commit.request_indices
        assert postprocess.block_table is common.block_table_tensor
        assert postprocess.block_size == BLOCK_SIZE
    else:
        assert postprocess is None


@pytest.mark.parametrize(
    ("query_lens", "expected_spec_rows"),
    [
        pytest.param([3, 3, 4, 4], [0, 1], id="mixed-capture-dummy"),
        pytest.param([7, 7], [], id="all-wide-capture-dummy"),
    ],
)
def test_amd_recoverssm_routes_wide_capture_dummy_rows(
    monkeypatch, query_lens, expected_spec_rows
):
    builder, _, kv_spec = _make_builder(monkeypatch, num_speculative_tokens=2)
    batch = BatchSpec(seq_lens=list(query_lens), query_lens=list(query_lens))
    common = _common_metadata(builder, kv_spec, batch, [False] * len(query_lens))
    draft_tokens = [
        0 if row in expected_spec_rows else -1 for row in range(len(query_lens))
    ]
    metadata = builder.build(
        0,
        common,
        num_decode_draft_tokens_cpu=torch.tensor(draft_tokens, dtype=torch.int32),
        num_accepted_tokens=torch.ones(len(query_lens), dtype=torch.int32),
    )
    assert isinstance(metadata, KimiK3ROCmKDAMetadata)
    num_spec = len(expected_spec_rows)
    assert metadata.num_spec_decodes == num_spec
    assert metadata.num_decodes == 0
    assert metadata.num_prefills == len(query_lens) - num_spec
    if num_spec == 0:
        assert metadata.recoverssm_commit is None
        assert metadata.spec_query_start_loc is None
        return
    commit = metadata.recoverssm_commit
    assert commit is not None
    torch.testing.assert_close(
        commit.request_indices,
        torch.tensor(expected_spec_rows, dtype=torch.int32),
    )


def test_amd_recoverssm_one_token_prefill_vs_draftless_decode(monkeypatch):
    builder, _, kv_spec = _make_builder(monkeypatch, num_speculative_tokens=2)
    common = _common_metadata(
        builder,
        kv_spec,
        BatchSpec(seq_lens=[40, 30], query_lens=[1, 1]),
        [False, True],
    )
    metadata = builder.build(
        0,
        common,
        num_decode_draft_tokens_cpu=torch.tensor([-1, -1], dtype=torch.int32),
        num_accepted_tokens=torch.ones(2, dtype=torch.int32),
    )
    assert isinstance(metadata, KimiK3ROCmKDAMetadata)
    assert metadata.num_spec_decodes == 1
    assert metadata.num_decodes == 0
    assert metadata.num_prefills == 1
    assert metadata.spec_state_indices_tensor.shape == (1, 1)
    assert metadata.recoverssm_commit is not None
    torch.testing.assert_close(
        metadata.recoverssm_commit.request_indices,
        torch.tensor([0], dtype=torch.int32),
    )


def test_amd_recoverssm_cudagraph_capture_stages_one_state_slot(monkeypatch):
    builder, _, kv_spec = _make_builder(
        monkeypatch,
        num_speculative_tokens=2,
        full_cuda_graph=True,
    )
    assert builder.spec_state_indices_tensor.shape[1] == 1
    assert builder.spec_state_indices_tensor.shape[0] >= builder.decode_cudagraph_max_bs
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[50, 30], query_lens=[3, 3]),
        BLOCK_SIZE,
        CPU_DEVICE,
        arange_block_indices=True,
    ).replace(is_prefilling=torch.tensor([False, False]))
    metadata = builder.build_for_cudagraph_capture(common)
    assert isinstance(metadata, KimiK3ROCmKDAMetadata)
    assert metadata.spec_state_indices_tensor.shape == (2, 1)
    torch.testing.assert_close(
        metadata.num_accepted_tokens, torch.ones(2, dtype=torch.int32)
    )
    assert metadata.recoverssm_commit is not None
    assert metadata.recoverssm_commit.request_indices is None


def test_amd_recoverssm_full_graph_replay_ignores_token_padding(monkeypatch):
    builder, _, kv_spec = _make_builder(
        monkeypatch,
        num_speculative_tokens=2,
        full_cuda_graph=True,
    )
    common = _common_metadata(
        builder,
        kv_spec,
        BatchSpec(seq_lens=[50, 30, 0, 0], query_lens=[3, 3, 0, 0]),
        [False, False, False, False],
    )
    # FULL graph replay pads the token buffer to the captured token batch size.
    common = common.replace(num_actual_tokens=12)
    metadata = builder.build(
        0,
        common,
        num_decode_draft_tokens_cpu=torch.tensor([-1, -1, -1, -1], dtype=torch.int32),
        num_accepted_tokens=torch.ones(4, dtype=torch.int32),
    )
    assert isinstance(metadata, KimiK3ROCmKDAMetadata)
    assert metadata.num_spec_decodes == 2
    assert metadata.num_spec_decode_tokens == 6
    assert metadata.num_actual_tokens == 12
    assert metadata.spec_query_start_loc is not None
    assert metadata.spec_query_start_loc.shape == (5,)
    torch.testing.assert_close(
        metadata.spec_query_start_loc[:3], torch.tensor([0, 3, 6], dtype=torch.int32)
    )
    assert metadata.spec_query_start_loc[3:].tolist() == [6, 6]
    # The verify path slices the packed tensor to num_spec_decode_tokens.
    assert metadata.num_spec_decode_tokens == int(
        metadata.spec_query_start_loc[metadata.num_spec_decodes]
    )
    assert metadata.spec_state_indices_tensor is not None
    assert metadata.spec_state_indices_tensor.shape == (4, 1)
    assert (metadata.spec_state_indices_tensor[2:] == NULL_BLOCK_ID).all()
    commit = metadata.recoverssm_commit
    assert commit is not None
    assert commit.query_start_loc is metadata.spec_query_start_loc
    postprocess = metadata.commit_recoverssm_state(
        torch.tensor([2, 1, 1, 1], dtype=torch.int32)
    )
    assert isinstance(postprocess, RecoverSSMPostprocessMetadata)
    context = cast(Any, builder.recoverssm_context)
    args, kwargs = context.commit.call_args
    assert args[1].shape == (2,)
    assert args[2].shape == (3,)
    assert kwargs["block_table"] is common.block_table_tensor
    assert kwargs["mamba_block_size"] == BLOCK_SIZE


def _padded_pages(
    slots: int,
    heads: int,
    window: int,
    dim_first: bool,
    state_dtype: torch.dtype = torch.float32,
):
    """Mamba page views with a padded slot stride, as vLLM binds them."""
    d = 128
    conv_dim, conv_len = 3 * heads * d, window + 2
    conv_shape = (
        (slots, conv_dim, conv_len) if dim_first else (slots, conv_len, conv_dim)
    )
    specs = [
        (torch.bfloat16, conv_shape),
        (state_dtype, (slots, heads, d, d)),
    ]
    page_bytes = sum(dtype.itemsize * prod(shape[1:]) for dtype, shape in specs)
    padding = 4096
    raw = torch.randn(slots, (page_bytes + padding) // 4, device=GPU_DEVICE)
    raw = raw.view(torch.uint8)
    views = []
    offset = 0
    for dtype, shape in specs:
        inner = torch.empty(shape[1:], device="meta").stride()
        stride0 = (page_bytes + padding) // dtype.itemsize
        views.append(
            raw.view(dtype)
            .view(-1)
            .as_strided(shape, (stride0, *inner), offset // dtype.itemsize)
        )
        offset += dtype.itemsize * prod(shape[1:])
    conv, state = views
    conv.copy_(torch.randn_like(conv))
    state.copy_(torch.randn_like(state) * 0.1)
    return conv, state


@requires_gpu
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_amd_recoverssm_verify_and_commit_match_reference(state_dtype):
    torch.manual_seed(0)
    heads, d, window = 2, 128, 4
    batch, accepted_lens = 3, [2, 1, 3]
    qsl = torch.tensor([0, 4, 6, 10], dtype=torch.int32, device=GPU_DEVICE)
    total_tokens = int(qsl[-1])
    slots = 8
    state_indices = torch.tensor([1, 3, 5], dtype=torch.int32, device=GPU_DEVICE)
    dim_first = is_conv_state_dim_first()
    conv0, state0 = _padded_pages(slots, heads, window, dim_first, state_dtype)
    _, state = _padded_pages(slots, heads, window, dim_first, state_dtype)
    state.copy_(state0)
    load_conv = conv0.clone()

    q = torch.randn(1, total_tokens, heads, d, dtype=torch.bfloat16, device=GPU_DEVICE)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    raw_g = torch.randn_like(q) * 0.1
    raw_beta = torch.randn(
        1, total_tokens, heads, dtype=torch.bfloat16, device=GPU_DEVICE
    )
    A_log = torch.randn(heads, dtype=torch.float32, device=GPU_DEVICE)
    dt_bias = torch.randn(heads, d, dtype=torch.float32, device=GPU_DEVICE) * 0.1
    lower_bound = -5.0

    records = KDARecoverSSMRecords.allocate(
        batch, heads, window, d, torch.bfloat16, GPU_DEVICE
    )
    out = kda_recoverssm_verify(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias.view(-1),
        lower_bound=lower_bound,
        checkpoint_state=state,
        records=records,
        query_start_loc=qsl,
        state_indices=state_indices,
        spec_query_len=window,
    )
    torch.accelerator.synchronize()
    assert torch.equal(state, state0)

    a = torch.exp(A_log.double())
    dtb = dt_bias.double()

    def step(s, kk, vv, gg, bb):
        kn = kk * torch.rsqrt((kk * kk).sum(-1, keepdim=True) + 1e-6)
        gate = lower_bound * torch.sigmoid(a[:, None] * (gg + dtb))
        s = s * torch.exp(gate)[:, None, :]
        corr = (vv - (s * kn[:, None, :]).sum(-1)) * torch.sigmoid(bb)[:, None]
        return s + corr[:, :, None] * kn[:, None, :], corr

    ref_out = torch.zeros_like(q, dtype=torch.float64)
    ref_corr = torch.zeros(
        batch, heads, window, d, dtype=torch.float64, device=GPU_DEVICE
    )
    valid = torch.zeros(batch, window, dtype=torch.bool, device=GPU_DEVICE)
    for b in range(batch):
        bos, eos = int(qsl[b]), int(qsl[b + 1])
        s = state0[state_indices[b].item()].double().clone()
        for j in range(eos - bos):
            t = bos + j
            valid[b, j] = True
            s, corr = step(
                s,
                k[0, t].double(),
                v[0, t].double(),
                raw_g[0, t].double(),
                raw_beta[0, t].double(),
            )
            qq = q[0, t].double()
            qn = qq * torch.rsqrt((qq * qq).sum(-1, keepdim=True) + 1e-6) * (d**-0.5)
            ref_out[0, t] = (s * qn[:, None, :]).sum(-1)
            ref_corr[b, :, j] = corr

    torch.testing.assert_close(out.double(), ref_out, atol=2e-3, rtol=2e-2)
    mask = valid[:, None, :, None]
    err = (records.correction.double() - ref_corr).abs().masked_fill(~mask, 0)
    assert err.max().item() < 1e-5

    accepted = torch.tensor(accepted_lens, dtype=torch.int32, device=GPU_DEVICE)
    layer = SimpleNamespace(
        kv_cache=[conv0, state],
        recoverssm_records=records,
        A_log=A_log,
        dt_bias=dt_bias.view(-1),
        gate_lower_bound=lower_bound,
        local_num_heads=heads,
        head_dim=d,
    )
    ctx = KDARecoverSSMCommitContext.create(
        [layer],
        spec_query_len=window,
        max_num_reqs=batch,
        backend="triton",
    )
    ctx.commit(
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        query_start_loc=qsl,
        request_indices=torch.arange(batch, dtype=torch.int32, device=GPU_DEVICE),
    )
    torch.accelerator.synchronize()

    ref_state = state0.clone()
    for b in range(batch):
        slot = state_indices[b].item()
        s = state0[slot].double().clone()
        bos = int(qsl[b])
        for j in range(accepted_lens[b]):
            t = bos + j
            s, _ = step(
                s,
                k[0, t].double(),
                v[0, t].double(),
                raw_g[0, t].double(),
                raw_beta[0, t].double(),
            )
        ref_state[slot] = s.float()
    atol = 1e-5 if state_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(state, ref_state, atol=atol, rtol=atol)

    def to_dim_first(tensor):
        return tensor if dim_first else tensor.transpose(-1, -2)

    before, after = to_dim_first(load_conv), to_dim_first(conv0)
    history = (window + 2) - window + 1
    for b in range(batch):
        slot = state_indices[b].item()
        n = accepted_lens[b]
        torch.testing.assert_close(
            after[slot, :, :history],
            before[slot, :, n - 1 : n - 1 + history],
        )


@requires_gpu
def test_amd_recoverssm_commit_align_mode_copies_boundary_and_final():
    """Prefix-cache alignment: a verify step crossing a mamba block boundary
    writes the boundary checkpoint into the aligned slot and the accepted
    state into the next slot."""
    torch.manual_seed(1)
    heads, d, window = 1, 128, 4
    batch = 2
    qsl = torch.tensor([0, 4, 8], dtype=torch.int32, device=GPU_DEVICE)
    slots = 8
    dim_first = is_conv_state_dim_first()
    conv0, state0 = _padded_pages(slots, heads, window, dim_first)
    _, state = _padded_pages(slots, heads, window, dim_first)
    state.copy_(state0)
    load_conv = conv0.clone()

    total_tokens = int(qsl[-1])
    q = torch.randn(1, total_tokens, heads, d, dtype=torch.bfloat16, device=GPU_DEVICE)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    raw_g = torch.randn_like(q) * 0.1
    raw_beta = torch.randn(
        1, total_tokens, heads, dtype=torch.bfloat16, device=GPU_DEVICE
    )
    A_log = torch.randn(heads, dtype=torch.float32, device=GPU_DEVICE)
    dt_bias = torch.randn(heads, d, dtype=torch.float32, device=GPU_DEVICE) * 0.1
    lower_bound = -5.0
    records = KDARecoverSSMRecords.allocate(
        batch, heads, window, d, torch.bfloat16, GPU_DEVICE
    )
    block_size = 16
    source_slots = torch.tensor([1, 3], dtype=torch.int32, device=GPU_DEVICE)
    out = kda_recoverssm_verify(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias.view(-1),
        lower_bound=lower_bound,
        checkpoint_state=state,
        records=records,
        query_start_loc=qsl,
        state_indices=source_slots,
        spec_query_len=window,
    )
    assert out.shape == q.shape

    # Row 0 stays inside block 0: 10 + 3 = 13.
    # Row 1 crosses the boundary at 16 and ends in block 1: 14 + 4 = 18.
    block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=GPU_DEVICE)
    num_computed = torch.tensor([10, 14], dtype=torch.int32, device=GPU_DEVICE)
    accepted = torch.tensor([3, 4], dtype=torch.int32, device=GPU_DEVICE)
    layer = SimpleNamespace(
        kv_cache=[conv0, state],
        recoverssm_records=records,
        A_log=A_log,
        dt_bias=dt_bias.view(-1),
        gate_lower_bound=lower_bound,
        local_num_heads=heads,
        head_dim=d,
    )
    ctx = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=window, max_num_reqs=batch, backend="triton"
    )
    ctx.commit(
        num_accepted_tokens=accepted,
        state_indices=source_slots,
        query_start_loc=qsl,
        request_indices=None,
        block_table=block_table,
        num_computed_tokens=num_computed,
        mamba_block_size=block_size,
    )
    torch.accelerator.synchronize()

    a = torch.exp(A_log.double())
    dtb = dt_bias.double()

    def fold(slot: int, n: int, bos: int):
        s = state0[slot].double().clone()
        for j in range(n):
            t = bos + j
            kk = k[0, t].double()
            code = torch.rsqrt((kk * kk).sum() + 1e-6)
            kn = kk * code
            gate = lower_bound * torch.sigmoid(
                a[:, None] * (raw_g[0, t].double() + dtb)
            )
            s = s * torch.exp(gate)[:, None, :]
            corr = (v[0, t].double() - (s * kn[:, None, :]).sum(-1)) * torch.sigmoid(
                raw_beta[0, t].double()
            )[:, None]
            s = s + corr[:, :, None] * kn[:, None, :]
        return s.float()

    expected = state0.clone()
    expected[1] = fold(1, 3, 0)
    expected[3] = fold(3, 2, 4)
    expected[4] = fold(3, 4, 4)
    torch.testing.assert_close(state, expected, atol=2e-5, rtol=2e-5)

    def to_dim_first(tensor):
        return tensor if dim_first else tensor.transpose(-1, -2)

    before, after = to_dim_first(load_conv), to_dim_first(conv0)
    history = window - 1
    torch.testing.assert_close(after[1, :, :history], before[1, :, 2 : 2 + history])
    torch.testing.assert_close(after[3, :, :history], before[3, :, 1 : 1 + history])
    torch.testing.assert_close(after[4, :, :history], before[3, :, 3 : 3 + history])


@pytest.mark.parametrize("use_recoverssm", [False, True])
def test_low_rank_gate_rejects_replayssm(use_recoverssm):
    from tests.config_utils import create_test_vllm_config
    from vllm.models.kimi_k3.amd.linear import KimiLinearForCausalLM

    config = create_test_vllm_config()
    config.model_config.hf_config.linear_attn_config = {"use_full_rank_gate": False}
    config.cache_config.use_replayssm = True
    config.cache_config.use_kda_recoverssm = use_recoverssm
    with pytest.raises(ValueError, match="full-rank gate"):
        KimiLinearForCausalLM(vllm_config=config)  # ty: ignore[abstract-class-instantiation]


@pytest.fixture
def recoverssm_layer(dist_init):
    from tests.config_utils import create_test_vllm_config
    from vllm.config import SpeculativeConfig, set_current_vllm_config
    from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
    from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

    torch.manual_seed(0)
    config = create_test_vllm_config(model_config_kwargs={"dtype": "bfloat16"})
    config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=2
    )
    config.cache_config.enable_prefix_caching = False
    config.cache_config.use_replayssm = config.cache_config.use_kda_recoverssm = True
    config.cache_config.mamba_block_size = BLOCK_SIZE
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    kda_config = KimiLinearConfig(
        hidden_size=256,
        linear_attn_config={
            "kda_layers": [1],
            "full_attn_layers": [],
            "head_dim": 128,
            "num_heads": 2,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
        },
    )
    with set_current_vllm_config(config), torch.no_grad():
        with torch.device(GPU_DEVICE):
            layer = KimiK3DeltaAttention(
                kda_config, config, prefix="model.layers.0.attn"
            )
            for param in layer.parameters():
                param.normal_(std=0.1)
            layer.kv_cache = _padded_pages(8, 2, 3, is_conv_state_dim_first())
        builder = KimiK3ROCmKDAMetadataBuilder(
            layer.get_kv_cache_spec(config), [layer.prefix], config, GPU_DEVICE
        )
        yield config, layer, builder


def _graph_batch(lens):
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[8 + n if n else 0 for n in lens], query_lens=lens),
        BLOCK_SIZE,
        GPU_DEVICE,
    )
    return common.replace(
        is_prefilling=torch.zeros(len(lens), dtype=torch.bool),
        block_table_tensor=torch.arange(
            1, len(lens) + 1, device=GPU_DEVICE, dtype=torch.int32
        )[:, None],
        num_actual_tokens=12,
    )


@requires_gpu
def test_recoverssm_refreshes_gates_on_reload(recoverssm_layer):
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    config, layer, builder = recoverssm_layer
    with torch.inference_mode():
        meta = builder.build_for_cudagraph_capture(_graph_batch([3] * 4))
    ctx = meta.recoverssm_context
    weights = [(name, torch.randn_like(p)) for name, p in layer.named_parameters()]
    reload_weights(
        config, layer, weights, weights_path=None, is_checkpoint_format=False
    )
    torch.testing.assert_close(ctx.A_log[0], layer.A_log, atol=0, rtol=0)
    torch.testing.assert_close(ctx.dt_bias[0].flatten(), layer.dt_bias, atol=0, rtol=0)


@requires_gpu
def test_recoverssm_graph_replay_clears_padding(recoverssm_layer):
    from vllm.forward_context import set_forward_context

    config, layer, builder = recoverssm_layer
    meta = builder.build_for_cudagraph_capture(_graph_batch([3] * 4))
    with torch.device(GPU_DEVICE):
        qkv = torch.randn(12, 768, dtype=torch.bfloat16)
        g = torch.randn(1, 12, 2, 128, dtype=torch.bfloat16)
        beta = torch.randn(1, 12, 2, dtype=torch.bfloat16)
        out = torch.empty_like(g)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with set_forward_context({layer.prefix: meta}, config), torch.cuda.stream(stream):
        layer._forward(qkv, g, g[0], beta, out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            layer._forward(qkv, g, g[0], beta, out)
    torch.cuda.current_stream().wait_stream(stream)
    replay_meta = builder.build(
        0,
        _graph_batch([3, 3, 0, 0]),
        num_accepted_tokens=torch.ones(4, device=GPU_DEVICE, dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([2, 2, -1, -1], dtype=torch.int32),
    )
    conv_state = layer.kv_cache[0]
    before = conv_state.clone()
    out.fill_(float("nan"))
    graph.replay()
    assert out[:, 6:].count_nonzero() == 0

    conv_state.copy_(before)
    eager = torch.empty_like(out)
    with set_forward_context({layer.prefix: replay_meta}, config):
        layer._forward(qkv, g, g[0], beta, eager)
    torch.testing.assert_close(out[:, :6], eager[:, :6])
