# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU kernel and operator parity tests for the Qwen4Exp CPU backend."""

import math
from itertools import accumulate

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tests.models.qwen4_exp.test_ple import (
    _ConvBatchCase,
    _make_conv_case,
    _make_conv_metadata,
    _ngram_hash_params,
    _reference_ngram_ids,
    _short_conv_dilated_dispatch_pytorch,
)
from vllm import _cpu_ops as cpu_ops
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
from vllm.models.qwen4_exp.cpu.hyperconnection import GatedResidual
from vllm.models.qwen4_exp.cpu.ngram_embedding import (
    Qwen4ExpPLEEmbedding,
    Qwen4ExpPLEMxfp8EmbeddingMethod,
)
from vllm.models.qwen4_exp.cpu.ops.ple import ple_gate, ple_ngram_ids
from vllm.models.qwen4_exp.cpu.ops.qsa import (
    qsa_compress_groups_with_ratio,
    qsa_select_paged_blocks,
    qsa_store_cache_rows,
)
from vllm.models.qwen4_exp.cpu.ple_layer import Qwen4ExpPLELayer
from vllm.models.qwen4_exp.cpu.qsa import (
    Qwen4ExpQSAAttention,
    Qwen4ExpQSACPUAttentionBackend,
    Qwen4ExpQSACPUAttentionImpl,
    Qwen4ExpQSACPUMetadata,
    Qwen4ExpQSACPUMetadataBuilder,
    _select_qsa_attn_isa,
)
from vllm.models.qwen4_exp.cpu.qsa_indexer import apply_qsa_rope
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backend import CommonAttentionMetadata, MultipleOf
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

if current_platform.is_cpu() and torch.cpu._is_amx_tile_supported():
    torch.cpu._init_amx()

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu(),
    reason="Qwen4Exp CPU kernel tests require a CPU platform",
)
requires_triton_cpu = pytest.mark.skipif(
    not HAS_TRITON,
    reason="Qwen4Exp Triton-CPU tests require Triton with CPU backend",
)
requires_amx_qsa = pytest.mark.skipif(
    not (
        torch.cpu._is_amx_tile_supported()
        and hasattr(torch.ops._C, "paged_mqa_logits_cpu")
        and hasattr(torch.ops._C, "topk_transform_512_cpu")
        and hasattr(torch.ops._C, "qsa_sparse_attention_cpu")
        and hasattr(torch.ops._C, "qsa_store_cache_rows_cpu")
        and hasattr(torch.ops._C, "qsa_compress_groups_cpu")
    ),
    reason="C++ AVX-512/AMX QSA kernels are not available on this host",
)
requires_amx_fp8_qsa = pytest.mark.skipif(
    not (
        torch.cpu._is_amx_tile_supported()
        and hasattr(torch.ops._C, "qsa_sparse_attention_cpu")
        and cpu_ops.cpu_attn_has_isa("amx_fp8")
    ),
    reason="C++ AMX-FP8 QSA kernel is not available on this host",
)

EPS = 1e-6


def _ref_combine_and_mix(
    gr: GatedResidual,
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hc, hs = gr.hc_count, gr.hidden_size
    r = residual.float().view(-1, hc, hs)
    b = block_out.float().view(-1, 1, hs)
    if injection is None:
        comb = (r + b).view(-1, hc * hs).to(residual.dtype)
    else:
        inj_w = 2.0 * torch.sigmoid(injection.float() / hc).unsqueeze(-1)
        comb = (r + b * inj_w).view(-1, hc * hs).to(residual.dtype)
    x = comb.float().view(-1, hc, hs)
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
    w = (1.0 + gr.hc_norm.weight.float()).view(
        1, hc if gr.config.hc_per_branch_norm else 1, hs
    )
    x_norm = (x * rms * w).view(-1, hc * hs).to(residual.dtype)
    down_inj = gr.input_mix_weight_down_block_inject(x_norm)
    down, new_inj, _ = down_inj.split([gr.hc_lowrank, hc, gr.pad_size], dim=-1)
    act = F.silu(down.float() / hc).to(residual.dtype)
    up = gr.input_mix_weight_up(act)
    gate = torch.sigmoid(up.float()).view(-1, hc, hs)
    block_in = (x_norm.float().view(-1, hc, hs) * gate).mean(dim=1).to(residual.dtype)
    return comb, block_in, new_inj


def _make_gated_residual(
    per_branch_norm: bool,
    use_combine: bool,
    fused: bool,
    hs: int = 256,
    lowrank: int = 32,
) -> GatedResidual:
    """Same weights for every call with the same arguments; fused modules pack
    their projections for the C++ kernel and free the plain weights."""
    hc = 4
    cfg = HyperConnectionConfig(
        hidden_size=hs,
        hc_count=hc,
        hc_lowrank=lowrank,
        hc_per_branch_norm=per_branch_norm,
        rms_norm_eps=EPS,
        params_dtype=torch.bfloat16,
    )
    gr = GatedResidual(cfg, use_combine=use_combine)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in gr.parameters():
            std = 1.0 if p is gr.hc_norm.weight else 0.02
            p.copy_(torch.randn(p.shape, generator=generator) * std)
    for mod in gr.modules():
        qm = getattr(mod, "quant_method", None)
        if qm is not None:
            qm.process_weights_after_loading(mod)
    if fused:
        gr.process_weights_after_loading()
        assert gr._packed_down_weight is not None
    return gr


requires_fused_hc = pytest.mark.skipif(
    not hasattr(torch.ops._C, "hc_gated_residual_mix_cpu")
    or not torch.cpu._is_amx_tile_supported(),
    reason="fused HyperConnection CPU kernel needs an AMX build and host",
)


@pytest.mark.parametrize(
    "fused",
    [False, pytest.param(True, marks=requires_fused_hc)],
    ids=["torch", "fused"],
)
@pytest.mark.parametrize(
    ("num_tokens", "unit_injection", "per_branch_norm"),
    [(1, False, True), (4, False, True), (16, True, False), (40, False, True)],
)
def test_gated_residual_eager_and_compiled_parity(
    dist_init: None,
    fused: bool,
    num_tokens: int,
    unit_injection: bool,
    per_branch_norm: bool,
) -> None:
    """The fused CPU kernel (decode-sized batches on the VNNI GEMV path, larger
    ones on AMX brgemm tiles) and the Inductor-compiled PyTorch path must both
    match the reference HC combine + mix."""
    del dist_init
    torch.manual_seed(3)
    plain = _make_gated_residual(per_branch_norm, use_combine=True, fused=False)
    gr = _make_gated_residual(per_branch_norm, use_combine=True, fused=fused)
    hc, hs = gr.hc_count, gr.hidden_size

    residual = torch.randn(num_tokens, hc * hs, dtype=torch.bfloat16)
    block_out = torch.randn(num_tokens, hs, dtype=torch.bfloat16)
    inj = None if unit_injection else torch.randn(num_tokens, hc, dtype=torch.bfloat16)

    ref_out = _ref_combine_and_mix(plain, residual, block_out, inj)
    eager_out = gr.combine_and_mix(residual, block_out, inj)
    compiled_out = torch.compile(gr.combine_and_mix)(residual, block_out, inj)

    for actual, expected in zip(eager_out, ref_out):
        assert actual is not None
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    for compiled, eager in zip(compiled_out, eager_out):
        assert compiled is not None and eager is not None
        torch.testing.assert_close(compiled, eager, rtol=1e-2, atol=1e-2)


@requires_fused_hc
@pytest.mark.parametrize("use_combine", [True, False], ids=["layer", "final-mixer"])
def test_fused_gated_residual_mix_matches_torch(dist_init: None, use_combine: bool):
    """`mix` without a pending block output (first layer, final mixer) keeps the
    input state and only produces the next block input."""
    del dist_init
    torch.manual_seed(5)
    plain = _make_gated_residual(True, use_combine=use_combine, fused=False)
    fused = _make_gated_residual(True, use_combine=use_combine, fused=True)
    hidden = torch.randn(3, fused.hc_count * fused.hidden_size, dtype=torch.bfloat16)

    out_hidden, block_input, injection = fused.mix(hidden)
    ref_hidden, ref_block_input, ref_injection = plain.mix(hidden)

    assert out_hidden is hidden
    torch.testing.assert_close(block_input, ref_block_input, rtol=1e-2, atol=1e-2)
    if use_combine:
        assert injection is not None and ref_injection is not None
        torch.testing.assert_close(injection, ref_injection, rtol=1e-2, atol=1e-2)
    else:
        assert injection is None and ref_injection is None


@requires_fused_hc
@pytest.mark.parametrize("num_tokens", [1, 4, 64])
def test_fused_gated_residual_model_shape(dist_init: None, num_tokens: int):
    """Qwen4-35B-A3B shapes: the 272 x 8192 down projection splits K across
    threads for both the decode GEMV and the AMX GEMM path."""
    del dist_init
    torch.manual_seed(7)
    kwargs = dict(per_branch_norm=True, use_combine=True, hs=2048, lowrank=256)
    plain = _make_gated_residual(fused=False, **kwargs)
    fused = _make_gated_residual(fused=True, **kwargs)
    residual = torch.randn(num_tokens, 4 * 2048, dtype=torch.bfloat16)
    block_out = torch.randn(num_tokens, 2048, dtype=torch.bfloat16)
    inj = torch.randn(num_tokens, 4, dtype=torch.bfloat16)

    out = fused.combine_and_mix(residual, block_out, inj)
    ref = plain.combine_and_mix(residual, block_out, inj)
    for actual, expected in zip(out, ref):
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_fused_hc
def test_fused_gated_residual_uneven_k_splits(dist_init: None):
    """K = 10304 is 322 tiles of 32: with 16 threads the split size rounds up to
    17 tiles, so 20 splits would leave the last one empty. Repeated calls must
    not pick up partial sums left in the split scratch by an earlier call."""
    del dist_init
    kwargs = dict(per_branch_norm=True, use_combine=True, hs=2576, lowrank=32)
    plain = _make_gated_residual(fused=False, **kwargs)
    fused = _make_gated_residual(fused=True, **kwargs)
    num_threads = torch.get_num_threads()
    torch.set_num_threads(16)
    try:
        for seed in range(2):
            torch.manual_seed(seed)
            residual = torch.randn(4, 4 * 2576, dtype=torch.bfloat16)
            block_out = torch.randn(4, 2576, dtype=torch.bfloat16)
            inj = torch.randn(4, 4, dtype=torch.bfloat16)
            out = fused.combine_and_mix(residual, block_out, inj)
            ref = plain.combine_and_mix(residual, block_out, inj)
            for actual, expected in zip(out, ref):
                torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    finally:
        torch.set_num_threads(num_threads)


@requires_triton_cpu
def test_cpu_ple_ngram_ids_match_reference_and_reuse_output() -> None:
    query_lens = [1, 33, 0, 2]
    query_start_loc = torch.tensor([0, *accumulate(query_lens)], dtype=torch.int32)
    input_ids = torch.arange(
        1_000_000_000,
        1_000_000_000 + sum(query_lens),
        dtype=torch.int32,
    )
    input_ids[[5, 32]] = 251
    ngram_context = torch.tensor(
        [
            [1_000_000_036, 1_000_000_037],
            [1_000_000_038, 1_000_000_039],
            [1_000_000_040, 1_000_000_041],
            [1_000_000_042, 251],
        ],
        dtype=torch.int32,
    )
    params = _ngram_hash_params(torch.device("cpu"), ngram_context.shape[1])

    expected = _reference_ngram_ids(input_ids, query_start_loc, ngram_context, **params)
    output = torch.empty_like(expected)
    actual = ple_ngram_ids(
        input_ids,
        query_start_loc,
        ngram_context,
        output=output,
        **params,
    )

    assert actual.data_ptr() == output.data_ptr()
    assert torch.equal(actual, expected)


def test_cpu_ple_mxfp8_embedding_loads_shards_and_decodes_rows(
    dist_init: None,
) -> None:
    del dist_init
    torch.manual_seed(0)
    num_rows, dim, shard_rows = 37, 64, 20
    weight = torch.randn(num_rows, dim).clamp(-400, 400).to(torch.float8_e4m3fn)
    weight_scale = torch.randint(117, 137, (num_rows, dim // 32), dtype=torch.uint8)
    embedding = Qwen4ExpPLEEmbedding(
        num_rows,
        dim,
        params_dtype=torch.bfloat16,
        padding_size=16,
        prefix="ngram_embedding",
        embedding_method=Qwen4ExpPLEMxfp8EmbeddingMethod(),
    )
    for param, full in (
        (embedding.weight, weight),
        (embedding.weight_scale, weight_scale),
    ):
        for start in range(0, num_rows, shard_rows):
            param.weight_loader(
                param, full[start : start + shard_rows], checkpoint_start=start
            )

    ids = torch.tensor([[0, 19, 20], [36, 5, 19]])
    scales = torch.exp2(weight_scale[ids].float() - 127).repeat_interleave(32, -1)
    expected = (weight[ids].float() * scales).to(torch.bfloat16)
    assert torch.equal(embedding(ids), expected)


@requires_triton_cpu
def test_cpu_ple_gate_matches_torch_reference() -> None:
    torch.manual_seed(7)
    num_tokens, hc_count, hidden_size = 3, 4, 64
    key_value = torch.randn(
        num_tokens, (hc_count + 1) * hidden_size, dtype=torch.bfloat16
    )
    key = key_value[:, : hc_count * hidden_size]
    value = key_value[:, hc_count * hidden_size :]
    hidden = torch.randn(num_tokens, hc_count * hidden_size, dtype=torch.bfloat16)
    norm_key = torch.randn(hc_count * hidden_size, dtype=torch.bfloat16)
    norm_query = torch.randn(hc_count * hidden_size, dtype=torch.bfloat16)
    norm_conv = torch.randn(hc_count * hidden_size, dtype=torch.bfloat16)

    def grouped_norm(inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        grouped = inputs.float().unflatten(-1, (hc_count, hidden_size))
        variance = grouped.square().mean(dim=-1, keepdim=True)
        normalized = grouped * torch.rsqrt(variance + 1e-6)
        return (normalized.flatten(-2) * (1.0 + weight.float())).bfloat16()

    actual_gated, actual_normed = ple_gate(
        key, value, hidden, norm_key, norm_query, norm_conv, 1e-6
    )
    normalized_key = grouped_norm(key, norm_key).unflatten(-1, (hc_count, hidden_size))
    normalized_query = grouped_norm(hidden, norm_query).unflatten(
        -1, (hc_count, hidden_size)
    )
    dot = (
        (normalized_key * normalized_query).sum(-1, keepdim=True)
        / math.sqrt(hidden_size)
    ).bfloat16()
    gate = torch.sigmoid(dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).bfloat16()
    expected_gated = (gate * value.unsqueeze(-2)).flatten(-2)
    expected_normed = grouped_norm(expected_gated, norm_conv)

    torch.testing.assert_close(actual_gated, expected_gated)
    torch.testing.assert_close(actual_normed, expected_normed)


@requires_triton_cpu
@pytest.mark.parametrize("state_layout", ["DS", "SD"])
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_ConvBatchCase(num_decodes=2, channels=64), id="decode"),
        pytest.param(
            _ConvBatchCase(prefill_query_lens=(5, 0, 7), channels=64), id="prefill"
        ),
        pytest.param(
            _ConvBatchCase(num_decodes=2, prefill_query_lens=(2, 5), channels=64),
            id="mixed-short-chunk",
        ),
        pytest.param(
            _ConvBatchCase(
                spec_query_lens=(1, 4, 4, 0),
                num_accepted=(1, 2, 4, 1),
                spec_query_len=4,
                graph_padding=4,
                channels=64,
            ),
            id="spec-padded",
        ),
        pytest.param(
            _ConvBatchCase(
                spec_query_lens=(3, 4),
                num_accepted=(2, 4),
                num_decodes=1,
                prefill_query_lens=(5,),
                spec_query_len=4,
                channels=64,
            ),
            id="spec-mixed",
        ),
        pytest.param(
            _ConvBatchCase(
                spec_query_lens=(1, 2),
                num_accepted=(0, 1),
                num_decodes=2,
                prefill_query_lens=(0, 8, 3),
                channels=640,
                kernel_size=3,
                dilation=2,
                spec_query_len=3,
            ),
            id="spec-mixed-varied",
        ),
    ],
)
def test_cpu_ple_short_conv_matches_shared_reference(
    case: _ConvBatchCase,
    state_layout: str,
) -> None:
    device = torch.device("cpu")
    metadata, num_real_tokens = _make_conv_metadata(case, device)
    module = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    nn.Module.__init__(module)
    module.conv_state_len = (case.kernel_size - 1) * case.dilation
    module.short_conv_dilation = case.dilation
    rng, state_reference, conv_state, weights = _make_conv_case(
        device,
        seed=num_real_tokens + case.channels,
        channels=case.channels,
        kernel_size=case.kernel_size,
        dilation=case.dilation,
        state_layout=state_layout,
        spec_query_len=case.spec_query_len,
    )
    inputs = torch.randn(
        metadata.num_actual_tokens, case.channels, dtype=torch.bfloat16, generator=rng
    )
    residual = torch.randn(inputs.shape, dtype=torch.bfloat16, generator=rng)
    actual = residual.clone()
    expected = residual.clone()
    null_state = conv_state[NULL_BLOCK_ID].clone()

    module._short_conv_dilated_dispatch(
        inputs=inputs,
        residual=actual,
        metadata=metadata,
        conv_state=conv_state,
        conv_weights=weights,
    )
    _short_conv_dilated_dispatch_pytorch(
        inputs=inputs,
        residual=expected,
        metadata=metadata,
        conv_state=state_reference,
        conv_weights=weights,
        conv_state_len=module.conv_state_len,
        dilation=module.short_conv_dilation,
    )

    assert torch.equal(actual[:num_real_tokens], expected[:num_real_tokens])
    assert torch.equal(conv_state, state_reference)
    assert torch.equal(conv_state[NULL_BLOCK_ID], null_state)
    assert torch.equal(actual[num_real_tokens:], residual[num_real_tokens:])


def _qsa_mqa_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    compress_ratio: int,
    max_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    page_size = k_cache.shape[1]
    scale = q.shape[2] ** -0.5
    rows = q.shape[0]
    logits = torch.full((rows, max_blocks), float("-inf"), dtype=torch.float32)
    vis_out = torch.zeros(rows, dtype=torch.int32)
    qf = q.float()
    kf = k_cache[:, :, 0, :].float()
    for r in range(rows):
        req = int(token_to_req[r].item())
        if req < 0 or req >= seq_lens.shape[0]:
            continue
        vis = min(
            max_blocks,
            (int(query_positions[r].item()) + 1) // compress_ratio,
            int(seq_lens[req].item()) // compress_ratio,
        )
        vis = max(vis, 0)
        vis_out[r] = vis
        for c in range(vis):
            phys_page = int(page_table[req, c // page_size].item())
            if phys_page < 0:
                continue
            k_vec = kf[phys_page, c % page_size]
            logits[r, c] = torch.relu(qf[r] @ k_vec).sum() * scale
    return logits, vis_out


def _sparse_attn_reference(
    query_row: torch.Tensor,
    k_rep: torch.Tensor,
    v_rep: torch.Tensor,
    token_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    scores = torch.einsum("hd,khd->hk", query_row.float(), k_rep[token_indices]) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hk,khd->hd", probs, v_rep[token_indices]).bfloat16()


def _expand_sparse_tokens(
    block_indices_row: torch.Tensor, query_pos: int, compress_ratio: int
) -> torch.Tensor:
    toks: list[int] = []
    for blk in block_indices_row.tolist():
        if blk >= 0:
            toks.extend(range(blk * compress_ratio, (blk + 1) * compress_ratio))
    tail_start = ((query_pos + 1) // compress_ratio) * compress_ratio
    toks.extend(range(tail_start, query_pos + 1))
    return torch.tensor(toks, dtype=torch.long)


def _make_qsa_layer(k_scale: float = 1.0, v_scale: float = 1.0) -> nn.Module:
    layer = nn.Module()
    layer._k_scale_float = k_scale
    layer._v_scale_float = v_scale
    return layer


def _quantize_dequantize_fp8_kv(
    x: torch.Tensor,
    kv_cache_dtype: str,
    scale: float,
    *,
    flush_subnormals: bool = True,
) -> torch.Tensor:
    if kv_cache_dtype in ("auto", "bfloat16"):
        return x.float()
    if kv_cache_dtype in ("fp8", "fp8_e4m3"):
        fp8_dtype, max_val, exp_mask = torch.float8_e4m3fn, 448.0, 0x78
    elif kv_cache_dtype == "fp8_e5m2":
        fp8_dtype, max_val, exp_mask = torch.float8_e5m2, 57344.0, 0x7C
    else:
        raise ValueError(f"Unsupported kv_cache_dtype: {kv_cache_dtype}")
    q = (x.float() / scale).clamp(-max_val, max_val).to(fp8_dtype)
    if not flush_subnormals:
        return q.float() * scale
    is_normal = (q.view(torch.uint8) & exp_mask) != 0
    return torch.where(is_normal, q.float(), torch.zeros_like(q.float())) * scale


def _make_dense_amx_meta(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    block_table: torch.Tensor,
    slot: int,
    *,
    enable_kv_split: bool,
    kv_cache_dtype: str = "bfloat16",
    isa: str = "amx",
) -> Qwen4ExpQSACPUMetadata:
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    q_start = torch.tensor([0, 1], dtype=torch.int32)
    sched = cpu_ops.cpu_attn_get_scheduler_metadata(
        num_reqs=1,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_lens=seq_lens,
        dtype=torch.bfloat16,
        query_start_loc=q_start,
        causal=True,
        sliding_window_size=-1,
        isa=isa,
        enable_kv_split=enable_kv_split,
        dynamic_causal=None,
        kv_cache_dtype=kv_cache_dtype,
    )
    return Qwen4ExpQSACPUMetadata(
        num_actual_tokens=1,
        max_query_len=1,
        block_table=block_table,
        slot_mapping=torch.tensor([slot], dtype=torch.int64),
        max_seq_len=seq_len,
        seq_lens=seq_lens,
        query_start_loc=q_start,
        scheduler_metadata=sched,
    )


@requires_triton_cpu
@pytest.mark.parametrize(
    ("compress_ratio", "circular_buffer_size"),
    [(2, 0), (1, 4)],
    ids=["compressed", "circular-ring"],
)
def test_qsa_metadata_cpu_triton_and_torch_parity(
    monkeypatch: pytest.MonkeyPatch,
    compress_ratio: int,
    circular_buffer_size: int,
) -> None:
    assert qsa_indexer.build_qsa_metadata is qsa_indexer.build_qsa_metadata_triton
    builder = qsa_indexer.QSAIndexerMetadataBuilder.__new__(
        qsa_indexer.QSAIndexerMetadataBuilder
    )
    builder.is_circular_buffer = False
    builder.compress_ratio = 4
    assert builder._build_k_work is False
    with monkeypatch.context() as m:
        m.setattr(current_platform, "is_cpu", lambda: False)
        assert builder._build_k_work is True
        builder.is_circular_buffer = True
        assert builder._build_k_work is False

    query_start_loc = torch.tensor([0, 2, 3], dtype=torch.int32)
    seq_lens = torch.tensor([4, 2], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        num_reqs=2,
        num_actual_tokens=4,
        max_query_len=2,
        max_seq_len=4,
        block_table_tensor=torch.tensor([[0], [1]], dtype=torch.int32),
        slot_mapping=torch.tensor([2, 3, 5, -1], dtype=torch.int64),
    )
    actual = qsa_indexer.build_qsa_metadata(
        common,
        torch.full((4,), 9, dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int64),
        torch.zeros((4,), dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int64),
        storage_block_size=4,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
    )
    expected = qsa_indexer._build_qsa_metadata_torch(
        common,
        torch.full((4,), 9, dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int64),
        torch.zeros((4,), dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int64),
        storage_block_size=4,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
    )
    for actual_tensor, expected_tensor in zip(actual, expected):
        assert torch.equal(actual_tensor, expected_tensor)

    token_to_req, logical_positions, visible_blocks, _ = actual
    assert token_to_req.tolist() == [0, 0, 1, 0]
    assert logical_positions.tolist() == [2, 3, 1, -1]
    if compress_ratio == 2:
        assert visible_blocks.tolist() == [1, 2, 1, 0]


@requires_amx_qsa
@pytest.mark.parametrize(
    ("use_rope_cache", "head_dim"),
    [(False, 4), (True, 128)],
    ids=["1d-d4", "mrope-d128-packed"],
)
def test_qsa_cpu_streaming_compression_and_cache_store(
    use_rope_cache: bool,
    head_dim: int,
) -> None:
    torch.manual_seed(3 + head_dim)
    ring_capacity = 8 if use_rope_cache else 4
    raw_keys = torch.randn(6, 1, head_dim, dtype=torch.bfloat16)
    if use_rope_cache:
        # Mirror QSARawKeyCache packed layout (non-contiguous stride(1)).
        packed = torch.zeros(1, ring_capacity, 1, head_dim * 2 + 24, dtype=torch.uint8)
        state_cache = packed[..., : head_dim * 2].view(torch.bfloat16)
        rope_cache = packed[..., head_dim * 2 :].view(torch.int64)
        assert state_cache.stride(1) == head_dim + 12
        assert rope_cache.stride(1) == head_dim // 4 + 3
        rope_cache[0, 0, 0] = torch.tensor([10, 20, 30], dtype=torch.int64)
        rope_cache[0, 1, 0] = torch.tensor([11, 21, 31], dtype=torch.int64)
        raw_positions: torch.Tensor | None = (
            torch.stack(
                [torch.arange(12, 18), torch.arange(22, 28), torch.arange(32, 38)],
                dim=1,
            )
            .to(torch.int64)
            .unsqueeze(1)
            .contiguous()
        )
    else:
        state_cache = torch.zeros(1, ring_capacity, 1, head_dim, dtype=torch.bfloat16)
        rope_cache = None
        raw_positions = None
    state_cache[0, 0, 0] = -2
    state_cache[0, 1, 0] = -1

    block_table = torch.tensor([[0]], dtype=torch.int32)
    token_to_req = torch.zeros(6, dtype=torch.int32)
    query_start_loc = torch.tensor([0, 6], dtype=torch.int32)
    logical_positions = torch.arange(2, 8, dtype=torch.int64)

    # Empty completion case (all -1 compressed slots).
    empty_pooled, empty_pos, empty_slots = qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        state_cache,
        block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        torch.full((6,), -1, dtype=torch.int64),
        compress_ratio=4,
        rope_cache=rope_cache,
    )
    assert empty_pooled.shape == (0, 1, head_dim)
    assert empty_pos.shape == (0, 3)
    assert empty_slots.shape == (0,)

    compressed_slots = torch.full((6,), -1, dtype=torch.int64)
    compressed_slots[[1, 5]] = torch.tensor([0, 1])
    pooled, first_positions, out_slots = qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        state_cache,
        block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        compress_ratio=4,
        rope_cache=rope_cache,
    )
    assert out_slots.tolist() == [0, 1]
    assert pooled.shape == (2, 1, head_dim)
    assert first_positions.shape == (2, 3)

    expected_first = (
        torch.stack(
            (state_cache[0, 0, 0], state_cache[0, 1, 0], raw_keys[0, 0], raw_keys[1, 0])
        )
        .float()
        .mean(0)
    )
    torch.testing.assert_close(pooled[0, 0], expected_first.bfloat16())
    torch.testing.assert_close(
        pooled[1, 0], raw_keys[2:6, 0].float().mean(0).bfloat16()
    )

    if use_rope_cache:
        assert rope_cache is not None and raw_positions is not None
        assert first_positions[0].tolist() == [10, 20, 30]
        assert first_positions[1].tolist() == [14, 24, 34]
        slots = torch.arange(2, 8, dtype=torch.int64)
        qsa_store_cache_rows(state_cache, slots, raw_keys)
        qsa_store_cache_rows(rope_cache, slots, raw_positions)
        torch.testing.assert_close(state_cache[0, 2, 0], raw_keys[0, 0])
        torch.testing.assert_close(state_cache[0, 7, 0], raw_keys[5, 0])
        assert rope_cache[0, 2, 0].tolist() == [12, 22, 32]
        assert rope_cache[0, 7, 0].tolist() == [17, 27, 37]

        # Exercise parallel paths (num_rows > 256, num_valid > 64) and FP8 row store.
        n_par = 320
        rk_par = torch.randn(n_par, 1, head_dim, dtype=torch.bfloat16)
        c_slots = torch.full((n_par,), -1, dtype=torch.int64)
        c_slots[3::4] = torch.arange(n_par // 4, dtype=torch.int64)
        p_par, fp_par, s_par = qsa_compress_groups_with_ratio(
            rk_par,
            None,
            torch.zeros(1, 4, 1, head_dim, dtype=torch.bfloat16),
            block_table,
            torch.zeros(n_par, dtype=torch.int32),
            torch.tensor([0, n_par], dtype=torch.int32),
            torch.arange(n_par, dtype=torch.int64),
            c_slots,
            compress_ratio=4,
            rope_cache=None,
        )
        assert s_par.tolist() == list(range(n_par // 4))
        assert fp_par[:, 0].tolist() == list(range(0, n_par, 4))
        expected_par = rk_par.view(n_par // 4, 4, head_dim).float().mean(1).bfloat16()
        torch.testing.assert_close(p_par[:, 0], expected_par)
        dst_cache = torch.zeros(1, n_par, 1, head_dim, dtype=torch.bfloat16)
        qsa_store_cache_rows(dst_cache, torch.arange(n_par, dtype=torch.int64), rk_par)
        torch.testing.assert_close(dst_cache[0, :, 0], rk_par[:, 0])
        fp8_cache = torch.zeros(2, 8, 1, head_dim, dtype=torch.float8_e4m3fn)
        fp8_rows = rk_par[:3].to(torch.float8_e4m3fn)
        qsa_store_cache_rows(
            fp8_cache, torch.tensor([2, -1, 10], dtype=torch.int64), fp8_rows
        )
        assert torch.equal(
            fp8_cache[0, 2].view(torch.uint8), fp8_rows[0].view(torch.uint8)
        )
        assert torch.equal(
            fp8_cache[1, 2].view(torch.uint8), fp8_rows[2].view(torch.uint8)
        )
    else:
        assert first_positions[:, 0].tolist() == [0, 4]
        qsa_store_cache_rows(state_cache, torch.tensor([-1, 3, 0, 1, 2, -1]), raw_keys)
        torch.testing.assert_close(state_cache[0, 3, 0], raw_keys[1, 0])
        torch.testing.assert_close(state_cache[0, 0, 0], raw_keys[2, 0])


@pytest.mark.parametrize("mrope_interleaved", [False, True])
def test_qsa_cpu_apply_qsa_rope(
    default_vllm_config: None,
    mrope_interleaved: bool,
) -> None:
    del default_vllm_config
    torch.manual_seed(7)
    head_dim, rotary_dim = 64, 32
    mrope = MRotaryEmbedding(
        head_size=head_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=128,
        base=10000.0,
        is_neox_style=True,
        dtype=torch.bfloat16,
        mrope_section=[6, 5, 5],
        mrope_interleaved=mrope_interleaved,
        positions_factor=1,
    )
    positions = torch.tensor(
        [[0, 1, 2, 5, 6], [0, 1, 3, 5, 7], [0, 2, 4, 5, 8]], dtype=torch.int64
    )
    tensor = torch.randn(5, 4, head_dim, dtype=torch.bfloat16)

    actual = apply_qsa_rope(mrope, positions, tensor)
    expected, _ = mrope.forward_native(
        positions,
        tensor.reshape(5, -1).clone(),
        tensor[:, :1].reshape(5, -1).clone(),
    )
    torch.testing.assert_close(actual, expected.reshape_as(tensor))

    pos_1d = positions[0]
    torch.testing.assert_close(
        apply_qsa_rope(mrope, pos_1d.unsqueeze(0), tensor),
        apply_qsa_rope(mrope, pos_1d.unsqueeze(0).expand(3, -1), tensor),
    )
    rope_1d = RotaryEmbedding(
        head_size=head_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=128,
        base=10000.0,
        is_neox_style=True,
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(
        apply_qsa_rope(rope_1d, pos_1d.unsqueeze(0).expand(3, -1), tensor),
        apply_qsa_rope(rope_1d, pos_1d, tensor),
    )


@requires_amx_qsa
def test_qsa_cpu_kv_cache_update_handles_padded_kv_and_negative_slots() -> None:
    torch.manual_seed(5)
    num_heads, num_kv_heads, head_dim, block_size = 4, 2, 32, 64
    impl = Qwen4ExpQSACPUAttentionImpl(num_heads, head_dim, num_kv_heads, "bfloat16")
    kv_cache = torch.zeros(
        2, num_kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16
    )
    key = torch.randn(5, num_kv_heads, head_dim, dtype=torch.bfloat16)
    value = torch.randn(5, num_kv_heads, head_dim, dtype=torch.bfloat16)
    # 3 slots covering padded key/value (5 rows) and a negative padding slot.
    slot_mapping = torch.tensor([0, -1, 1], dtype=torch.int64)
    impl.do_kv_cache_update(torch.nn.Module(), key, value, kv_cache, slot_mapping)

    # Read back slots 0 and 1 via dense AMX attention to verify VNNI packing.
    query = torch.randn(1, num_heads, head_dim, dtype=torch.bfloat16)
    out = torch.empty_like(query)
    meta = _make_dense_amx_meta(
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len=2,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        slot=1,
        enable_kv_split=False,
    )
    impl.forward_dense(torch.nn.Module(), query, kv_cache, meta, out)

    k_valid = torch.stack((key[0], key[2]), dim=0).repeat_interleave(2, dim=1).float()
    v_valid = (
        torch.stack((value[0], value[2]), dim=0).repeat_interleave(2, dim=1).float()
    )
    expected = _sparse_attn_reference(
        query[0], k_valid, v_valid, torch.tensor([0, 1]), head_dim**-0.5
    )
    torch.testing.assert_close(out[0], expected, rtol=2e-2, atol=2e-2)
    assert torch.count_nonzero(kv_cache[1]) == 0


@requires_amx_qsa
def test_topk_raw_mode_keeps_lowest_indices_among_cutoff_ties() -> None:
    """Rows longer than the top-k width go through the heap; tied scores at the
    cutoff keep the lowest block indices, even after a later larger score
    evicts one of them."""
    scores = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0]])
    seq_lens = torch.tensor([scores.shape[1]], dtype=torch.int32)
    out_raw = torch.empty((1, 4), dtype=torch.int32)
    cpu_ops.topk_transform_512_cpu(scores, seq_lens, None, None, 0, out_raw)
    assert out_raw[0].tolist() == [1, 2, 3, 6]


@requires_amx_qsa
@pytest.mark.parametrize("seq_len", [6, 10], ids=["too-few-finite", "heap"])
def test_topk_raw_mode_skips_non_finite_scores(seq_len: int) -> None:
    """Blocks without a finite indexer score are never selected; unused slots
    are padded with -1 after the selected indices."""
    scores = torch.arange(10, dtype=torch.float32).unsqueeze(0)
    scores[0, 1] = float("-inf")
    scores[0, 3] = float("nan")
    scores[0, 5] = float("inf")
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    out_raw = torch.empty((1, 4), dtype=torch.int32)
    cpu_ops.topk_transform_512_cpu(scores, seq_lens, None, None, 0, out_raw)
    finite = [i for i in range(seq_len) if i not in (1, 3, 5)]
    expected = finite[-4:] + [-1] * (4 - len(finite[-4:]))
    assert out_raw[0].tolist() == expected


@requires_amx_qsa
@pytest.mark.parametrize(
    "indexer_dtype",
    [torch.bfloat16, torch.float8_e4m3fn],
    ids=["bf16", "fp8"],
)
def test_qsa_select_paged_blocks_cpu_parity(indexer_dtype: torch.dtype) -> None:
    torch.manual_seed(11)
    page_size = 288  # non-power-of-2 Mamba-aligned compressed page size (1152 // 4)
    compress_ratio = 4
    num_heads, head_dim = 4, 128
    seq_lens = torch.tensor([1024, 2048, 3600], dtype=torch.int32)
    max_blocks = int(seq_lens.max().item()) // compress_ratio
    pages_per_req = math.ceil(max_blocks / page_size)
    num_pages = pages_per_req * len(seq_lens) + 2

    k_cache = torch.randn(num_pages, page_size, 1, head_dim, dtype=torch.bfloat16).to(
        indexer_dtype
    )
    page_table = torch.tensor(
        [
            [2, -1, -1, -1],
            [0, 3, -1, -1],
            [1, 4, 5, 6],
        ],
        dtype=torch.int32,
    )
    token_to_req = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
    query_positions = torch.tensor([1023, 2047, 500, 2048, 3599], dtype=torch.int64)
    q = torch.randn(len(token_to_req), num_heads, head_dim, dtype=torch.bfloat16).to(
        indexer_dtype
    )

    ref_logits, ref_vis = _qsa_mqa_paged_reference(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        seq_lens,
        compress_ratio,
        max_blocks,
    )
    cpp_logits = cpu_ops.paged_mqa_logits_cpu(
        q,
        k_cache.view(num_pages, -1),
        None,
        ref_vis,
        page_table,
        page_size,
        max_blocks,
        has_k_scale=False,
        score_scale=1.0 / math.sqrt(head_dim),
        token_to_req=token_to_req,
    )
    # Exercise end-to-end qsa_select_paged_blocks dispatch (<=512 & >512 blocks).
    selected = qsa_select_paged_blocks(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        seq_lens,
        token_topk=2048,
        compress_ratio=compress_ratio,
    )
    for r in range(len(token_to_req)):
        vis = int(ref_vis[r].item())
        ref_row = ref_logits[r, :vis]
        row_scores = cpp_logits[r, :vis]
        finite = torch.isfinite(ref_row)
        assert torch.equal(torch.isfinite(row_scores), finite)
        torch.testing.assert_close(
            row_scores[finite], ref_row[finite], rtol=1e-3, atol=1e-3
        )
        finite_idx = torch.nonzero(torch.isfinite(row_scores), as_tuple=False).flatten()
        k = min(512, finite_idx.numel())
        if k == finite_idx.numel():
            expected_set = sorted(finite_idx.tolist())
        else:
            vals, idx = torch.topk(row_scores, k, largest=True, sorted=True)
            expected_set = sorted(idx[torch.isfinite(vals)].tolist())
        assert selected[r, :k].tolist() == expected_set
        assert all(x == -1 for x in selected[r, k:].tolist())

    with pytest.raises(ValueError, match="divisible by ratio"):
        qsa_select_paged_blocks(
            q[:1],
            k_cache,
            page_table,
            token_to_req[:1],
            query_positions[:1],
            seq_lens,
            token_topk=4,
            compress_ratio=0,
        )


@requires_amx_qsa
@pytest.mark.parametrize("indexer_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("num_heads", [4, 8])
def test_paged_mqa_logits_cpu_request_grouping_parity(
    indexer_dtype: torch.dtype, num_heads: int
) -> None:
    """Exercise multi-token prefill request grouping (TileGemm122 and
    TileGemm224), mixed invalid token_to_req, scattered seq_len jumps (>64),
    seq_len boundary values, and strided Q."""
    torch.manual_seed(17)
    page_size = 32
    head_dim = 128
    score_scale = 1.0 / math.sqrt(head_dim)
    max_blocks = 160
    pages_per_req = math.ceil(max_blocks / page_size)
    num_reqs = 3
    num_pages = num_reqs * pages_per_req

    k_cache = torch.randn(num_pages, page_size, 1, head_dim, dtype=torch.bfloat16).to(
        indexer_dtype
    )
    # Include an invalid page (-1) in req 1 to verify grouped invalid-page masking.
    page_table = torch.arange(num_pages, dtype=torch.int32).view(
        num_reqs, pages_per_req
    )
    page_table[1, 1] = -1

    # Mix:
    # - 12 causal prefill tokens for req 0 (forces M=32 grouping & tail)
    # - invalid token_to_req (-1 and >= num_reqs)
    # - req 1 boundary seq_lens (0, 1, 15, 16, 17, 63, 64, 65) + >64 jump (150)
    # - 8 tokens for req 2 with contiguous seq_lens around 128 and > max_blocks
    token_to_req = torch.tensor(
        [0] * 12 + [-1, num_reqs] + [1] * 9 + [2] * 8, dtype=torch.int32
    )
    visible_blocks = torch.tensor(
        [52 + i * 2 for i in range(12)]
        + [32, 40]
        + [0, 1, 15, 16, 17, 63, 64, 65, 150]
        + [124, 125, 126, 127, 128, 129, max_blocks + 10, max_blocks + 500],
        dtype=torch.int32,
    )
    num_tokens = len(token_to_req)
    q = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16).to(
        indexer_dtype
    )

    # Eager reference
    ref = torch.full((num_tokens, max_blocks), float("-inf"), dtype=torch.float32)
    for t in range(num_tokens):
        vis = min(int(visible_blocks[t].item()), max_blocks)
        req = int(token_to_req[t].item())
        if vis <= 0 or req < 0 or req >= num_reqs:
            continue
        q_t = q[t].float()
        for col in range(vis):
            phys = int(page_table[req, col // page_size].item())
            if phys < 0:
                continue
            k_c = k_cache[phys, col % page_size, 0].float()
            ref[t, col] = torch.relu(q_t @ k_c).sum() * score_scale

    q_padded = torch.zeros(num_tokens, num_heads + 2, head_dim, dtype=indexer_dtype)
    q_padded[:, :num_heads, :].copy_(q)

    # Cap threads so batch_size * num_col_tiles / num_threads >= 32 // num_heads
    # even on high-core-count hosts, ensuring multi-token grouping runs.
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(4, prev_threads))
        cpp_logits = cpu_ops.paged_mqa_logits_cpu(
            q,
            k_cache.view(num_pages, -1),
            None,
            visible_blocks,
            page_table,
            page_size,
            max_blocks,
            has_k_scale=False,
            score_scale=score_scale,
            token_to_req=token_to_req,
        )
        # Also exercise strided Q in grouped mode
        cpp_logits_strided = cpu_ops.paged_mqa_logits_cpu(
            q_padded[:, :num_heads, :],
            k_cache.view(num_pages, -1),
            None,
            visible_blocks,
            page_table,
            page_size,
            max_blocks,
            has_k_scale=False,
            score_scale=score_scale,
            token_to_req=token_to_req,
        )
    finally:
        torch.set_num_threads(prev_threads)

    for out in (cpp_logits, cpp_logits_strided):
        for t in range(num_tokens):
            vis = min(int(visible_blocks[t].item()), max_blocks)
            if vis == 0:
                continue
            ref_row = ref[t, :vis]
            out_row = out[t, :vis]
            finite = torch.isfinite(ref_row)
            assert torch.equal(torch.isfinite(out_row), finite)
            if finite.any():
                torch.testing.assert_close(
                    out_row[finite], ref_row[finite], rtol=1e-3, atol=1e-3
                )


def _run_qsa_sparse_parity(
    *,
    kv_cache_dtype: str,
    group_size: int,
    compress_ratio: int,
    seq_len: int,
    block_topk: int,
    block_size: int,
    k_scale: float,
    v_scale: float,
    block_table_dtype: torch.dtype,
    isa: str,
    seed: int,
) -> None:
    torch.manual_seed(seed)
    num_kv_heads, head_dim = 2, 256
    num_heads = num_kv_heads * group_size
    num_blocks = math.ceil(seq_len / block_size)

    k_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    cache_torch_dtype = (
        torch.bfloat16 if kv_cache_dtype in ("auto", "bfloat16") else torch.uint8
    )
    kv_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, 2 * head_dim, dtype=cache_torch_dtype
    )
    layer = _make_qsa_layer(k_scale=k_scale, v_scale=v_scale)
    impl = Qwen4ExpQSACPUAttentionImpl(
        num_heads, head_dim, num_kv_heads, kv_cache_dtype, isa=isa
    )
    slot_mapping = torch.arange(seq_len, dtype=torch.int64)
    impl.do_kv_cache_update(layer, k_all, v_all, kv_cache, slot_mapping)

    q_positions = torch.tensor(
        sorted({0, min(5, seq_len - 1), seq_len // 2, seq_len - 1}), dtype=torch.int64
    )
    num_q = q_positions.numel()
    query = torch.randn(num_q, num_heads, head_dim, dtype=torch.bfloat16)
    token_to_req = torch.zeros(num_q, dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    block_table = torch.arange(num_blocks, dtype=block_table_dtype).view(1, -1)

    block_indices = torch.full((num_q, block_topk), -1, dtype=torch.int32)
    for r, qp in enumerate(q_positions.tolist()):
        vis = (qp + 1) // compress_ratio
        if vis <= block_topk:
            block_indices[r, :vis] = torch.arange(vis, dtype=torch.int32)
        else:
            perm = torch.randperm(vis, dtype=torch.int32)[:block_topk]
            block_indices[r] = perm.sort().values

    actual = torch.empty_like(query)
    meta = Qwen4ExpQSACPUMetadata(
        num_actual_tokens=num_q,
        max_query_len=num_q,
        block_table=block_table,
        slot_mapping=slot_mapping[:num_q],
        max_seq_len=seq_len,
        seq_lens=seq_lens,
    )
    impl.forward_sparse_amx(
        layer,
        query,
        kv_cache,
        meta,
        actual,
        block_indices=block_indices,
        token_to_req=token_to_req,
        query_positions=q_positions,
        seq_lens=seq_lens,
        compress_ratio=compress_ratio,
    )

    scale = head_dim**-0.5
    flush_subnormals = isa != "amx_fp8"
    k_rep = _quantize_dequantize_fp8_kv(
        k_all, kv_cache_dtype, k_scale, flush_subnormals=flush_subnormals
    ).repeat_interleave(group_size, dim=1)
    v_rep = _quantize_dequantize_fp8_kv(
        v_all, kv_cache_dtype, v_scale, flush_subnormals=flush_subnormals
    ).repeat_interleave(group_size, dim=1)
    if isa == "amx_fp8":
        atol, rtol, min_cos = (
            (0.18, 0.12, 0.995) if kv_cache_dtype == "fp8_e5m2" else (0.12, 0.08, 0.998)
        )
    else:
        atol, rtol, min_cos = 2e-2, 2e-2, None
    for r, qp in enumerate(q_positions.tolist()):
        expected = _sparse_attn_reference(
            query[r],
            k_rep,
            v_rep,
            _expand_sparse_tokens(block_indices[r], qp, compress_ratio),
            scale,
        )
        torch.testing.assert_close(actual[r], expected, rtol=rtol, atol=atol)
        if min_cos is not None:
            cos = F.cosine_similarity(actual[r].float(), expected.float(), dim=-1)
            assert float(cos.min()) >= min_cos


@requires_amx_qsa
@pytest.mark.parametrize(
    (
        "kv_cache_dtype",
        "group_size",
        "compress_ratio",
        "seq_len",
        "block_topk",
        "k_scale",
        "v_scale",
        "block_table_dtype",
    ),
    [
        ("bfloat16", 8, 4, 64, 512, 1.0, 1.0, torch.int32),
        ("bfloat16", 8, 4, 2049, 512, 1.0, 1.0, torch.int32),
        ("bfloat16", 12, 4, 64, 512, 1.0, 1.0, torch.int32),
        ("bfloat16", 12, 4, 2049, 512, 1.0, 1.0, torch.int32),
        ("fp8_e4m3", 8, 4, 64, 12, 0.5, 1.5, torch.int32),
        ("fp8_e4m3", 20, 4, 2049, 512, 0.25, 0.5, torch.int32),
        ("fp8_e5m2", 12, 4, 2049, 512, 2.0, 1.5, torch.int64),
        ("fp8", 8, 2, 129, 64, 0.5, 2.0, torch.int32),
        ("fp8_e5m2", 8, 2, 65, 12, 0.75, 1.25, torch.int32),
    ],
    ids=[
        "bf16-qwen4_g8-seq64",
        "bf16-qwen4_g8-seq2049",
        "bf16-qwen38_g12-seq64",
        "bf16-qwen38_g12-seq2049",
        "e4m3-g8-cr4-s64-nosplit",
        "e4m3-g20-cr4-s2049-scaled-splitk",
        "e5m2-g12-cr4-s2049-scaled-i64bt",
        "fp8-alias-g8-cr2-s129-token-tile",
        "e5m2-g8-cr2-s65-token-tile-nosplit",
    ],
)
def test_qsa_sparse_attention_cpu_amx_parity(
    kv_cache_dtype: str,
    group_size: int,
    compress_ratio: int,
    seq_len: int,
    block_topk: int,
    k_scale: float,
    v_scale: float,
    block_table_dtype: torch.dtype,
) -> None:
    _run_qsa_sparse_parity(
        kv_cache_dtype=kv_cache_dtype,
        group_size=group_size,
        compress_ratio=compress_ratio,
        seq_len=seq_len,
        block_topk=block_topk,
        block_size=128,
        k_scale=k_scale,
        v_scale=v_scale,
        block_table_dtype=block_table_dtype,
        isa="amx",
        seed=17 + group_size + seq_len + compress_ratio,
    )


@requires_amx_fp8_qsa
@pytest.mark.parametrize(
    (
        "kv_cache_dtype",
        "group_size",
        "compress_ratio",
        "seq_len",
        "block_topk",
        "block_size",
        "k_scale",
        "v_scale",
        "block_table_dtype",
    ),
    [
        ("fp8_e4m3", 8, 4, 64, 12, 128, 0.5, 1.5, torch.int32),
        ("fp8_e4m3", 8, 4, 128, 16, 64, 1.0, 1.0, torch.int32),
        ("fp8_e4m3", 20, 4, 2049, 512, 128, 0.25, 0.5, torch.int32),
        ("fp8_e5m2", 12, 4, 2049, 512, 128, 2.0, 1.5, torch.int64),
        ("fp8", 8, 2, 129, 64, 64, 0.5, 2.0, torch.int32),
        ("fp8_e5m2", 8, 2, 65, 12, 64, 0.75, 1.25, torch.int32),
    ],
    ids=[
        "e4m3-g8-cr4-s64-partial",
        "e4m3-g8-cr4-s128-bs64-fulltile",
        "e4m3-g20-cr4-s2049-scaled-splitk",
        "e5m2-g12-cr4-s2049-scaled-i64bt",
        "fp8-alias-g8-cr2-s129-bs64-token-tile",
        "e5m2-g8-cr2-s65-bs64-token-tile-nosplit",
    ],
)
def test_qsa_sparse_attention_cpu_amx_fp8_parity(
    kv_cache_dtype: str,
    group_size: int,
    compress_ratio: int,
    seq_len: int,
    block_topk: int,
    block_size: int,
    k_scale: float,
    v_scale: float,
    block_table_dtype: torch.dtype,
) -> None:
    _run_qsa_sparse_parity(
        kv_cache_dtype=kv_cache_dtype,
        group_size=group_size,
        compress_ratio=compress_ratio,
        seq_len=seq_len,
        block_topk=block_topk,
        block_size=block_size,
        k_scale=k_scale,
        v_scale=v_scale,
        block_table_dtype=block_table_dtype,
        isa="amx_fp8",
        seed=31 + group_size + seq_len + compress_ratio + block_size,
    )


@requires_amx_fp8_qsa
def test_qsa_sparse_attention_cpu_amx_fp8_subnormals_and_dense_parity() -> None:
    torch.manual_seed(53)
    num_heads, num_kv_heads, head_dim, block_size = 16, 2, 256, 64
    group_size = num_heads // num_kv_heads
    seq_len = 128
    num_blocks = seq_len // block_size
    layer = _make_qsa_layer()
    impl = Qwen4ExpQSACPUAttentionImpl(
        num_heads, head_dim, num_kv_heads, "fp8_e4m3", isa="amx_fp8"
    )
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(1, -1)
    slot_mapping = torch.arange(seq_len, dtype=torch.int64)

    # 1. All-blocks-selected sparse parity against dense CPU_ATTN amx_fp8.
    k_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    kv_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, 2 * head_dim, dtype=torch.uint8
    )
    impl.do_kv_cache_update(layer, k_all, v_all, kv_cache, slot_mapping)

    q = torch.randn(1, num_heads, head_dim, dtype=torch.bfloat16)
    dense_out = torch.empty_like(q)
    dense_meta = _make_dense_amx_meta(
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len=seq_len,
        block_table=block_table,
        slot=seq_len - 1,
        enable_kv_split=False,
        kv_cache_dtype="fp8_e4m3",
        isa="amx_fp8",
    )
    impl.forward_dense(layer, q, kv_cache, dense_meta, dense_out)

    sparse_out = torch.empty_like(q)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    sparse_meta = Qwen4ExpQSACPUMetadata(
        num_actual_tokens=1,
        max_query_len=1,
        block_table=block_table,
        slot_mapping=torch.tensor([seq_len - 1], dtype=torch.int64),
        max_seq_len=seq_len,
        seq_lens=seq_lens,
    )
    impl.forward_sparse_amx(
        layer,
        q,
        kv_cache,
        sparse_meta,
        sparse_out,
        block_indices=torch.arange(seq_len // 4, dtype=torch.int32).view(1, -1),
        token_to_req=torch.zeros(1, dtype=torch.int32),
        query_positions=torch.tensor([seq_len - 1], dtype=torch.int64),
        seq_lens=seq_lens,
        compress_ratio=4,
    )
    torch.testing.assert_close(sparse_out, dense_out, rtol=3e-2, atol=3e-2)

    # 2. Subnormal FP8 E4M3 K/V (2^-8 < min normal 2^-6) are preserved natively.
    sub_val = 2.0**-8
    k_sub = torch.full((seq_len, num_kv_heads, head_dim), sub_val, dtype=torch.bfloat16)
    v_sub = torch.full((seq_len, num_kv_heads, head_dim), sub_val, dtype=torch.bfloat16)
    kv_sub_cache = torch.zeros_like(kv_cache)
    impl.do_kv_cache_update(layer, k_sub, v_sub, kv_sub_cache, slot_mapping)

    sub_out = torch.empty_like(q)
    impl.forward_sparse_amx(
        layer,
        q,
        kv_sub_cache,
        sparse_meta,
        sub_out,
        block_indices=torch.arange(seq_len // 4, dtype=torch.int32).view(1, -1),
        token_to_req=torch.zeros(1, dtype=torch.int32),
        query_positions=torch.tensor([seq_len - 1], dtype=torch.int64),
        seq_lens=seq_lens,
        compress_ratio=4,
    )
    k_sub_rep = _quantize_dequantize_fp8_kv(
        k_sub, "fp8_e4m3", 1.0, flush_subnormals=False
    ).repeat_interleave(group_size, dim=1)
    v_sub_rep = _quantize_dequantize_fp8_kv(
        v_sub, "fp8_e4m3", 1.0, flush_subnormals=False
    ).repeat_interleave(group_size, dim=1)
    expected_sub = _sparse_attn_reference(
        q[0], k_sub_rep, v_sub_rep, torch.arange(seq_len), head_dim**-0.5
    )
    assert torch.count_nonzero(sub_out) > 0
    torch.testing.assert_close(sub_out[0], expected_sub, rtol=2e-2, atol=1e-4)

    # 3. Extreme softmax underflow (y_in << -120) flushes cleanly without NaN.
    k_ext = torch.full((seq_len, num_kv_heads, head_dim), -16.0, dtype=torch.bfloat16)
    k_ext[0].fill_(16.0)
    v_ext = torch.full((seq_len, num_kv_heads, head_dim), -3.0, dtype=torch.bfloat16)
    v_ext[0].fill_(1.5)
    kv_ext_cache = torch.zeros_like(kv_cache)
    impl.do_kv_cache_update(layer, k_ext, v_ext, kv_ext_cache, slot_mapping)
    q_ext = torch.full((1, num_heads, head_dim), 16.0, dtype=torch.bfloat16)
    ext_out = torch.empty_like(q_ext)
    impl.forward_sparse_amx(
        layer,
        q_ext,
        kv_ext_cache,
        sparse_meta,
        ext_out,
        block_indices=torch.arange(seq_len // 4, dtype=torch.int32).view(1, -1),
        token_to_req=torch.zeros(1, dtype=torch.int32),
        query_positions=torch.tensor([seq_len - 1], dtype=torch.int64),
        seq_lens=seq_lens,
        compress_ratio=4,
    )
    assert torch.isfinite(ext_out).all()
    torch.testing.assert_close(
        ext_out, torch.full_like(ext_out, 1.5), rtol=2e-2, atol=2e-2
    )


@requires_amx_qsa
def test_qsa_sparse_attention_cpu_fp8_validation_and_metadata(
    tmp_path,
    dist_init: None,
) -> None:
    from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

    del dist_init

    with pytest.raises(NotImplementedError, match="kv_cache_dtype"):
        Qwen4ExpQSACPUAttentionImpl(8, 64, 2, "fp8_inc")
    with pytest.raises(NotImplementedError, match="isa"):
        Qwen4ExpQSACPUAttentionImpl(8, 64, 2, "fp8_e4m3", isa="vec")
    with pytest.raises(NotImplementedError, match="amx_fp8"):
        Qwen4ExpQSACPUAttentionImpl(8, 64, 2, "bfloat16", isa="amx_fp8")
    with pytest.raises(NotImplementedError, match="amx_fp8"):
        Qwen4ExpQSACPUAttentionImpl(8, 96, 2, "fp8_e4m3", isa="amx_fp8")

    q = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    kc_u8 = torch.zeros(1, 2, 32, 64, dtype=torch.uint8)
    vc_u8 = torch.zeros(1, 2, 32, 64, dtype=torch.uint8)
    kc_bf16 = torch.zeros(1, 2, 32, 64, dtype=torch.bfloat16)
    vc_bf16 = torch.zeros(1, 2, 32, 64, dtype=torch.bfloat16)
    bi = torch.zeros(1, 4, dtype=torch.int32)
    bt = torch.zeros(1, 1, dtype=torch.int32)
    t2r = torch.zeros(1, dtype=torch.int32)
    qpos = torch.zeros(1, dtype=torch.int64)
    slens = torch.ones(1, dtype=torch.int32)
    out = torch.empty_like(q)

    with pytest.raises(RuntimeError, match="unsupported kv_cache_dtype"):
        cpu_ops.qsa_sparse_attention_cpu(
            q, kc_u8, vc_u8, bi, bt, t2r, qpos, slens, 4, 0.125, out, 1.0, 1.0, "int8"
        )
    with pytest.raises(RuntimeError, match="unsupported isa"):
        cpu_ops.qsa_sparse_attention_cpu(
            q,
            kc_u8,
            vc_u8,
            bi,
            bt,
            t2r,
            qpos,
            slens,
            4,
            0.125,
            out,
            1.0,
            1.0,
            "fp8_e4m3",
            "vec",
        )
    with pytest.raises(RuntimeError, match="invalid tensor ranks or dtypes"):
        cpu_ops.qsa_sparse_attention_cpu(
            q,
            kc_bf16,
            vc_bf16,
            bi,
            bt,
            t2r,
            qpos,
            slens,
            4,
            0.125,
            out,
            1.0,
            1.0,
            "fp8_e4m3",
        )
    with pytest.raises(RuntimeError, match="invalid tensor ranks or dtypes"):
        cpu_ops.qsa_sparse_attention_cpu(
            q,
            kc_u8,
            vc_u8,
            bi,
            bt,
            t2r,
            qpos,
            slens,
            4,
            0.125,
            out,
            1.0,
            1.0,
            "bfloat16",
        )
    for bad_scale in (0.0, -0.5, float("nan"), float("inf"), 1e-45, 1e40):
        with pytest.raises(RuntimeError, match="finite and positive"):
            cpu_ops.qsa_sparse_attention_cpu(
                q,
                kc_u8,
                vc_u8,
                bi,
                bt,
                t2r,
                qpos,
                slens,
                4,
                0.125,
                out,
                bad_scale,
                1.0,
                "fp8_e4m3",
            )
    for bad_attn_scale in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(RuntimeError, match="scale must be finite"):
            cpu_ops.qsa_sparse_attention_cpu(
                q,
                kc_bf16,
                vc_bf16,
                bi,
                bt,
                t2r,
                qpos,
                slens,
                4,
                bad_attn_scale,
                out,
            )

    if cpu_ops.cpu_attn_has_isa("amx_fp8"):
        with pytest.raises(RuntimeError, match="requires an FP8 kv_cache_dtype"):
            cpu_ops.qsa_sparse_attention_cpu(
                q,
                kc_bf16,
                vc_bf16,
                bi,
                bt,
                t2r,
                qpos,
                slens,
                4,
                0.125,
                out,
                1.0,
                1.0,
                "bfloat16",
                "amx_fp8",
            )
        with pytest.raises(RuntimeError, match="invalid shapes or alignment"):
            cpu_ops.qsa_sparse_attention_cpu(
                q,
                kc_u8,
                vc_u8,
                bi,
                bt,
                t2r,
                qpos,
                slens,
                4,
                0.125,
                out,
                1.0,
                1.0,
                "fp8_e4m3",
                "amx_fp8",
            )
        q96 = torch.randn(1, 8, 96, dtype=torch.bfloat16)
        kc96 = torch.zeros(1, 2, 64, 96, dtype=torch.uint8)
        vc96 = torch.zeros(1, 2, 64, 96, dtype=torch.uint8)
        with pytest.raises(RuntimeError, match="invalid shapes or alignment"):
            cpu_ops.qsa_sparse_attention_cpu(
                q96,
                kc96,
                vc96,
                bi,
                bt,
                t2r,
                qpos,
                slens,
                4,
                0.125,
                torch.empty_like(q96),
                1.0,
                1.0,
                "fp8_e4m3",
                "amx_fp8",
            )

    # Verify backend block-size contract and _select_qsa_attn_isa fallback rules.
    assert Qwen4ExpQSACPUAttentionBackend.get_supported_kernel_block_sizes() == [
        MultipleOf(64)
    ]
    expected_fp8_isa = "amx_fp8" if cpu_ops.cpu_attn_has_isa("amx_fp8") else "amx"
    assert _select_qsa_attn_isa(256, 64, "fp8") == expected_fp8_isa
    assert _select_qsa_attn_isa(256, 128, "fp8_e5m2") == expected_fp8_isa
    assert _select_qsa_attn_isa(256, 32, "fp8") == "amx"
    assert _select_qsa_attn_isa(96, 64, "fp8") == "amx"
    assert _select_qsa_attn_isa(256, 64, "bfloat16") == "amx"

    # Construct real VllmConfig + Qwen4ExpQSAAttention layers to verify scale
    # syncing, per-group kv_cache_dtype resolution, mismatch rejection, and
    # ISA propagation to layer.impl.isa.
    text_config = Qwen4ExpTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=32,
        num_hidden_layers=2,
        layer_types=["indexed_attention", "indexed_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        output_gate_type="silu",
        eos_token_id=1,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=32,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        max_position_embeddings=256,
    )
    Qwen4ExpConfig(
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=text_config.to_dict(),
    ).save_pretrained(tmp_path)
    vllm_config = EngineArgs(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        block_size=64,
        max_model_len=256,
        max_num_batched_tokens=64,
        max_num_seqs=2,
        enforce_eager=True,
        enable_prefix_caching=False,
        language_model_only=True,
    ).create_engine_config()
    vllm_config.cache_config.kv_cache_dtype_skip_layers = ["0"]

    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
    ):
        skipped_layer = Qwen4ExpQSAAttention(
            vllm_config=vllm_config,
            config=text_config,
            layer_id=0,
            prefix="model.layers.0.self_attn",
        )
        fp8_layer = Qwen4ExpQSAAttention(
            vllm_config=vllm_config,
            config=text_config,
            layer_id=1,
            prefix="model.layers.1.self_attn",
        )

    with torch.no_grad():
        fp8_layer._k_scale.fill_(0.375)
        fp8_layer._v_scale.fill_(1.625)
    fp8_layer.process_weights_after_loading()
    assert fp8_layer._k_scale_float == pytest.approx(0.375)
    assert fp8_layer._v_scale_float == pytest.approx(1.625)
    assert skipped_layer.kv_cache_dtype == "auto"
    assert fp8_layer.kv_cache_dtype == "fp8"

    bf16_spec = AttentionSpec(
        block_size=64,
        num_kv_heads=2,
        head_size=256,
        dtype=torch.bfloat16,
        kv_quant_mode=KVQuantMode.NONE,
    )
    fp8_spec_bs64 = AttentionSpec(
        block_size=64,
        num_kv_heads=2,
        head_size=256,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    fp8_spec_bs32 = AttentionSpec(
        block_size=32,
        num_kv_heads=2,
        head_size=256,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )

    skipped_builder = Qwen4ExpQSACPUMetadataBuilder(
        bf16_spec, [skipped_layer.layer_name], vllm_config, torch.device("cpu")
    )
    spec_fallback_builder = Qwen4ExpQSACPUMetadataBuilder(
        bf16_spec, ["unregistered.attn"], vllm_config, torch.device("cpu")
    )
    fp8_bs64_builder = Qwen4ExpQSACPUMetadataBuilder(
        fp8_spec_bs64, [fp8_layer.layer_name], vllm_config, torch.device("cpu")
    )
    assert skipped_builder.kv_cache_dtype == "auto"
    assert skipped_builder.isa == "amx"
    assert skipped_layer.impl.isa == "amx"
    assert spec_fallback_builder.kv_cache_dtype == "auto"
    assert spec_fallback_builder.isa == "amx"
    assert fp8_bs64_builder.kv_cache_dtype == "fp8"
    assert fp8_bs64_builder.isa == expected_fp8_isa
    assert fp8_layer.impl.isa == expected_fp8_isa

    # block_size=32 is rejected by the MultipleOf(64) contract.
    with pytest.raises(NotImplementedError, match="block_size divisible by 64"):
        Qwen4ExpQSACPUMetadataBuilder(
            fp8_spec_bs32, [fp8_layer.layer_name], vllm_config, torch.device("cpu")
        )

    # Mixed kv_cache_dtype layers in the same group must fail closed.
    with pytest.raises(ValueError, match="mismatched kv_cache_dtype"):
        Qwen4ExpQSACPUMetadataBuilder(
            fp8_spec_bs64,
            [skipped_layer.layer_name, fp8_layer.layer_name],
            vllm_config,
            torch.device("cpu"),
        )


@requires_amx_qsa
@pytest.mark.parametrize(
    ("kv_cache_dtype", "isa", "k_scale", "v_scale"),
    [
        ("bfloat16", "amx", 1.0, 1.0),
        ("fp8_e4m3", "amx", 0.5, 1.5),
        ("fp8_e5m2", "amx", 1.25, 0.75),
        pytest.param("fp8_e4m3", "amx_fp8", 0.5, 1.5, marks=requires_amx_fp8_qsa),
        pytest.param("fp8_e5m2", "amx_fp8", 1.25, 0.75, marks=requires_amx_fp8_qsa),
    ],
    ids=[
        "bf16-amx",
        "fp8-e4m3-amx",
        "fp8-e5m2-amx",
        "fp8-e4m3-amx-fp8",
        "fp8-e5m2-amx-fp8",
    ],
)
def test_qsa_amx_dense_to_sparse_boundary_transition(
    kv_cache_dtype: str, isa: str, k_scale: float, v_scale: float
) -> None:
    """Verify seamless KV cache sharing as a request grows past token_topk=2048."""
    torch.manual_seed(42)
    num_heads, num_kv_heads, head_dim = 16, 2, 256
    group_size = num_heads // num_kv_heads
    block_size = 128
    compress_ratio = 4
    token_topk = 2048
    block_topk = token_topk // compress_ratio
    total_len = 2053
    num_blocks = math.ceil(total_len / block_size)

    k_all = torch.randn(total_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v_all = torch.randn(total_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    cache_torch_dtype = (
        torch.bfloat16 if kv_cache_dtype in ("auto", "bfloat16") else torch.uint8
    )
    kv_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, 2 * head_dim, dtype=cache_torch_dtype
    )
    layer = _make_qsa_layer(k_scale=k_scale, v_scale=v_scale)
    impl = Qwen4ExpQSACPUAttentionImpl(
        num_heads, head_dim, num_kv_heads, kv_cache_dtype, isa=isa
    )
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(1, -1)

    prefill_len = 2046
    impl.do_kv_cache_update(
        layer,
        k_all[:prefill_len],
        v_all[:prefill_len],
        kv_cache,
        torch.arange(prefill_len, dtype=torch.int64),
    )

    flush_subnormals = isa == "amx"
    k_rep = _quantize_dequantize_fp8_kv(
        k_all, kv_cache_dtype, k_scale, flush_subnormals=flush_subnormals
    ).repeat_interleave(group_size, dim=1)
    v_rep = _quantize_dequantize_fp8_kv(
        v_all, kv_cache_dtype, v_scale, flush_subnormals=flush_subnormals
    ).repeat_interleave(group_size, dim=1)
    scale = head_dim**-0.5
    tol = (
        6e-2
        if isa == "amx_fp8" and kv_cache_dtype == "fp8_e5m2"
        else 3e-2
        if isa == "amx_fp8"
        else 2e-2
    )
    check_lens = {2047, 2048, 2049, 2052}

    for pos in range(prefill_len, total_len):
        cur_seq_len = pos + 1
        impl.do_kv_cache_update(
            layer,
            k_all[pos : pos + 1],
            v_all[pos : pos + 1],
            kv_cache,
            torch.tensor([pos], dtype=torch.int64),
        )
        if cur_seq_len not in check_lens:
            continue
        q = torch.randn(1, num_heads, head_dim, dtype=torch.bfloat16)
        out = torch.empty_like(q)

        if cur_seq_len <= token_topk:
            meta = _make_dense_amx_meta(
                num_heads,
                num_kv_heads,
                head_dim,
                seq_len=cur_seq_len,
                block_table=block_table,
                slot=pos,
                enable_kv_split=True,
                kv_cache_dtype=kv_cache_dtype,
                isa=isa,
            )
            impl.forward_dense(layer, q, kv_cache, meta, out)
            expected_idx = torch.arange(cur_seq_len, dtype=torch.long)
        else:
            seq_lens = torch.tensor([cur_seq_len], dtype=torch.int32)
            vis_blocks = cur_seq_len // compress_ratio
            sel = torch.arange(vis_blocks - block_topk, vis_blocks, dtype=torch.int32)
            block_indices = sel.view(1, block_topk)
            meta = Qwen4ExpQSACPUMetadata(
                num_actual_tokens=1,
                max_query_len=1,
                block_table=block_table,
                slot_mapping=torch.tensor([pos], dtype=torch.int64),
                max_seq_len=cur_seq_len,
                seq_lens=seq_lens,
            )
            impl.forward_sparse_amx(
                layer,
                q,
                kv_cache,
                meta,
                out,
                block_indices=block_indices,
                token_to_req=torch.zeros(1, dtype=torch.int32),
                query_positions=torch.tensor([pos], dtype=torch.int64),
                seq_lens=seq_lens,
                compress_ratio=compress_ratio,
            )
            expected_idx = _expand_sparse_tokens(sel, pos, compress_ratio)

        expected = _sparse_attn_reference(q[0], k_rep, v_rep, expected_idx, scale)
        torch.testing.assert_close(out[0], expected, rtol=tol, atol=tol)


class _GDNLayer:
    """The attributes of a CPU GDN layer that its core reads, with real
    packed conv weights and caches."""

    rearrange_mixed_qkv = QwenGatedDeltaNetAttention.rearrange_mixed_qkv

    def __init__(self, gate: str, state_len: int) -> None:
        hk, dk, hv, dv, width, slots = 2, 128, 4, 128, 4, 16
        conv_dim = 2 * hk * dk + hv * dv
        generator = torch.Generator().manual_seed(0)

        def randn(*shape, dtype=torch.bfloat16, scale=1.0):
            return (torch.randn(*shape, generator=generator) * scale).to(dtype)

        self.num_k_heads, self.head_k_dim = hk, dk
        self.num_v_heads, self.head_v_dim = hv, dv
        self.key_dim, self.value_dim, self.tp_size = hk * dk, hv * dv, 1
        self.conv_kernel_size, self.activation = width, "silu"
        unpacked = randn(conv_dim, width, scale=0.5)
        self.conv1d = nn.Module()
        self.conv1d.weight = cpu_ops.causal_conv1d_weight_pack(unpacked)
        self.conv1d.bias = None
        self.conv1d._cpu_unpacked_conv_weight = unpacked
        self.A_log = randn(hv, dtype=torch.float32, scale=0.1)
        self.dt_bias = randn(hv, scale=0.1)
        self.norm = nn.Module()
        self.norm.weight = randn(dv, scale=0.1) + 1
        self.norm.eps, self.norm.activation = 1e-6, gate
        self.kv_cache = [
            randn(slots, state_len, conv_dim),
            randn(slots, hv, dv, dk, dtype=torch.float32, scale=0.1),
        ]
        self.inputs = (randn(96, conv_dim + hv * dv), randn(96, 2 * hv))


def _gdn_scenario(name: str) -> tuple[int, GDNAttentionMetadata]:
    """(conv state length, metadata) of one batch shape."""
    i32 = lambda *v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    i64 = lambda *v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
    narrow, wide = 3, 6  # width - 1, and width - 1 + three draft tokens
    if name in ("decode", "prefill", "mixed", "checkpoint"):
        decodes = {"decode": 3, "mixed": 2}.get(name, 0)
        prefill_lens = {"prefill": [5, 9], "mixed": [4, 7], "checkpoint": [80]}
        lens = [1] * decodes + prefill_lens.get(name, [])
        md = GDNAttentionMetadata(
            num_prefills=len(lens) - decodes,
            num_prefill_tokens=sum(lens) - decodes,
            num_decodes=decodes,
            num_decode_tokens=decodes,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=sum(lens),
            non_spec_query_start_loc=i32(0, *accumulate(lens)),
            non_spec_state_indices_tensor=i32(*range(3, 3 + len(lens))),
            has_initial_state=torch.tensor([i % 2 == 1 for i in range(len(lens))]),
        )
        if name == "checkpoint":
            md.has_initial_state = torch.tensor([False])
            md.checkpoint = MambaPrefillCheckpointMetadata(
                checkpoint_offsets=i32(64), state_indices=i32(12), offsets=[64]
            )
        return narrow, md
    if name == "wide-nonspec":
        lens = [1, 1, 6]
        return wide, GDNAttentionMetadata(
            num_prefills=1,
            num_prefill_tokens=6,
            num_decodes=2,
            num_decode_tokens=2,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=8,
            non_spec_query_start_loc=i32(0, *accumulate(lens)),
            non_spec_state_indices_tensor=i32(3, 7, 9),
            has_initial_state=torch.tensor([True, True, False]),
        )
    spec_lens = {"spec": [4, 4], "spec-ragged": [4, 2], "spec-mixed": [4]}[name]
    rows = len(spec_lens)
    md = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=rows,
        num_spec_decode_tokens=sum(spec_lens),
        num_actual_tokens=sum(spec_lens),
        spec_query_start_loc=i32(0, *accumulate(spec_lens)),
        spec_state_indices_tensor=i32(*range(rows * 4)).view(rows, 4),
        spec_sequence_masks=torch.ones(rows, dtype=torch.bool),
        num_accepted_tokens=i32(*[3, 1][:rows]),
        uniform_spec_sequence_length=4 if name == "spec" else None,
    )
    if name == "spec-mixed":
        # A five-token prefill chunk ahead of the speculative tokens.
        md.num_prefills, md.num_prefill_tokens, md.num_actual_tokens = 1, 5, 9
        md.uniform_spec_sequence_length = 4
        md.spec_token_indx = i64(5, 6, 7, 8)
        md.non_spec_token_indx = i64(0, 1, 2, 3, 4)
        # Metadata may hand out strided views.
        md.prefill_state_indices = i32(10, 0)[::2]
        md.prefill_query_start_loc = i32(0, 5)
        md.has_initial_state = torch.tensor([True])
    return wide, md


@pytest.mark.skipif(
    not hasattr(torch.ops._C, "gdn_forward_cpu"),
    reason="GDN CPU op is not built",
)
@pytest.mark.parametrize("gate", ["silu", "sigmoid"])
@pytest.mark.parametrize(
    "scenario",
    [
        "decode",
        "prefill",
        "mixed",
        "checkpoint",
        "wide-nonspec",
        "spec",
        "spec-ragged",
        "spec-mixed",
    ],
)
def test_gdn_forward_cpu_matches_shared_path(scenario: str, gate: str) -> None:
    """The one-op GDN core must reproduce the shared CPU path for every batch
    shape: the same output and the same conv and recurrent cache updates."""
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.model_executor.layers.mamba.ops.cpu import gdn_attention
    from vllm.models.qwen4_exp.cpu.gdn import gdn_forward

    state_len, md = _gdn_scenario(scenario)
    layer, ref = _GDNLayer(gate, state_len), _GDNLayer(gate, state_len)
    tokens = md.num_actual_tokens
    mixed_qkvz, ba = (t[:tokens] for t in layer.inputs)

    conv_dim = 2 * layer.key_dim + layer.value_dim
    mixed_qkv, z = mixed_qkvz.split([conv_dim, layer.value_dim], dim=-1)
    b, a = ba.chunk(2, dim=-1)
    core = torch.zeros(tokens, layer.num_v_heads, layer.head_v_dim)
    core = core.bfloat16()
    if md.spec_sequence_masks is None and state_len == 3:
        gdn_attention._cpu_gdn_attention_nonspec(ref, md, mixed_qkv, b, a, core)
    else:
        gdn_attention._cpu_gdn_attention_spec_aware(
            ref, md, mixed_qkv, b, a, core, 4, state_len
        )
    expected = RMSNormGated.forward_static(
        core,
        z.reshape(tokens, layer.num_v_heads, layer.head_v_dim),
        ref.norm.weight,
        ref.norm.eps,
        torch.bfloat16,
        norm_before_gate=True,
        activation=gate,
    ).reshape(tokens, -1)

    out = torch.empty(tokens, layer.value_dim, dtype=torch.bfloat16)
    gdn_forward(layer, md, mixed_qkvz, ba, out)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(layer.kv_cache[0], ref.kv_cache[0], rtol=0, atol=0)
    torch.testing.assert_close(layer.kv_cache[1], ref.kv_cache[1])


@pytest.mark.skipif(
    not hasattr(torch.ops._C, "qwen_moe_cpu") or not torch.cpu._is_amx_tile_supported(),
    reason="Qwen MoE CPU op needs an AMX build and host",
)
@pytest.mark.parametrize("num_tokens", [1, 4, 5, 40])
@pytest.mark.parametrize("expert_format", ["fp8", "mxfp4"])
def test_qwen_moe_cpu_matches_composed_block(
    num_tokens: int, expert_format: str
) -> None:
    """The one-op MoE block must match router top-k softmax, the block-FP8 or
    MXFP4 routed experts and the sigmoid-gated shared expert run separately."""
    from tests.kernels.moe.test_cpu_quant_fused_moe import (
        BLOCK_SIZE,
        MXFP4QuantizeUtil,
        _make_fp8_moe_weights,
        _prepack_experts,
        _prepack_mxfp4_experts,
    )

    hidden, inter, shared_inter, experts, top_k = 256, 256, 128, 16, 4
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
    router = torch.randn(experts, hidden, dtype=torch.bfloat16) / 16
    if expert_format == "fp8":
        method, block_size = cpu_ops.CPUQuantMethod.FP8_W8A16, BLOCK_SIZE
        w1, w2, w1_s, w2_s = _make_fp8_moe_weights(experts, inter, hidden, block_size)
        pw1, pw2 = _prepack_experts(w1), _prepack_experts(w2)
    else:
        method, block_size = cpu_ops.CPUQuantMethod.MXFP4, [1, 32]
        packed = []
        for shape in ((experts, 2 * inter, hidden), (experts, hidden, inter)):
            w, w_s = MXFP4QuantizeUtil.quantize(
                torch.randn(shape, dtype=torch.bfloat16) / 10
            )
            packed.append(
                _prepack_mxfp4_experts(w, w_s.reshape(*shape[:2], shape[2] // 32))
            )
        (pw1, w1_s), (pw2, w2_s) = packed
    gate_up = torch.randn(2 * shared_inter, hidden, dtype=torch.bfloat16) / 16
    down = torch.randn(hidden, shared_inter, dtype=torch.bfloat16) / 16
    shared_gate = torch.randn(1, hidden, dtype=torch.bfloat16) / 16

    logits = F.linear(x, router)
    topk_logits, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(topk_logits, dim=-1).float()
    routed = torch.empty_like(x)
    cpu_ops.fused_experts_cpu(
        routed,
        x.clone(),
        pw1,
        pw2,
        topk_weights,
        topk_ids.to(torch.int32),
        method,
        w1_s,
        w2_s,
        None,
        None,
        block_size,
        is_vnni=True,
    )
    g, u = F.linear(x, gate_up).float().chunk(2, dim=-1)
    act = (F.silu(g) * u).bfloat16()
    shared = torch.sigmoid(F.linear(x, shared_gate)) * F.linear(act, down)
    expected = routed + shared

    out = torch.ops._C.qwen_moe_cpu(
        x,
        torch.ops._C.convert_weight_packed(router),
        pw1,
        pw2,
        w1_s,
        w2_s,
        block_size,
        top_k,
        torch.ops._C.convert_weight_packed(gate_up),
        torch.ops._C.convert_weight_packed(down),
        shared_gate.view(-1),
    )
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
