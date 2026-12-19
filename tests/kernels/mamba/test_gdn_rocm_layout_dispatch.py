# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layout dispatch tests for `QwenGatedDeltaNetAttention._forward_core_rocm`.

The AITER fused reshape+conv kernel learned Qwen3.5's flat `[q|k|v|z]`
packing in https://github.com/ROCm/aiter/pull/3251, so flat-layout models take
the decode fast path too instead of falling back to the generic path.

The dispatch tests run host-side with recording stubs. The prefill numerical
tests exercise the production ChunkGatedDeltaRule wrapper on ROCm against a
token-wise Torch reference, including ragged state and output-buffer layouts.
The backend selection tests mock the device and op to check when the HIP
prefill backend is chosen.
"""

from __future__ import annotations

import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific tests"
)

PREFIX = "model.layers.0.linear_attn"
H = 2  # num key heads
HV = 4  # num value heads
K = 8  # head_k_dim
V = 8  # head_v_dim


def _make_metadata(
    *,
    num_prefills: int = 0,
    num_decodes: int = 2,
    spec_sequence_masks: torch.Tensor | None = None,
    **fields,
):
    """Only the fields the dispatch condition reads carry meaningful values."""
    return GDNAttentionMetadata(
        num_prefills=num_prefills,
        num_prefill_tokens=num_prefills,
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=num_prefills + num_decodes,
        spec_sequence_masks=spec_sequence_masks,
        **fields,
    )


def _make_layer(gqa_interleaved_layout: bool):
    """Stub layer running the real `_forward_core_rocm`, recording dispatch."""
    layer = types.SimpleNamespace()
    layer.prefix = PREFIX
    layer.gqa_interleaved_layout = gqa_interleaved_layout
    layer.qkvz_layout = "interleaved" if gqa_interleaved_layout else "flat"
    layer.use_aiter_fused_gdn_decode = False
    layer.use_replayssm = False

    layer.calls = []
    layer.inputs = {}  # the (qkvz, ba) the taken path received

    def decode(path):
        def run(**kw):
            layer.calls.append(path)
            layer.inputs = {"qkvz": kw["qkvz"], "ba": kw["ba"]}

        return run

    def prepare(qkvz, ba, n):
        layer.inputs = {"qkvz": qkvz, "ba": ba}
        return (
            torch.zeros(n, H * K * 2 + HV * V),
            torch.zeros(n, HV, V),
            torch.zeros(n, HV),
            torch.zeros(n, HV),
        )

    layer._forward_core_decode_aiter = decode("aiter")
    layer._forward_core_decode_aiter_fused = decode("fused")
    layer._forward_core = lambda **kw: layer.calls.append("generic")
    layer._rms_norm_gated_cuda = lambda *args: None
    layer.prepare_gdn_attention_core_inputs = prepare
    layer._forward_core_rocm = types.MethodType(
        QwenGatedDeltaNetAttention._forward_core_rocm, layer
    )
    return layer


def _run(layer, meta, qkvz=None, ba=None) -> str:
    num_tokens = max(meta.num_actual_tokens, 1)
    ctx = types.SimpleNamespace(attn_metadata={PREFIX: meta})
    with patch.object(qwen_gdn_linear_attn, "get_forward_context", return_value=ctx):
        layer._forward_core_rocm(
            qkvz=torch.zeros(num_tokens, 2 * H * K + 2 * HV * V)
            if qkvz is None
            else qkvz,
            ba=torch.zeros(num_tokens, 2 * HV) if ba is None else ba,
            z_out=None
            if layer.use_aiter_fused_gdn_decode
            else torch.zeros(num_tokens, HV, V),
            core_attn_out=torch.zeros(num_tokens, HV, V),
        )
    assert len(layer.calls) == 1
    return layer.calls[0]


@pytest.mark.parametrize("gqa_interleaved_layout", [True, False])
def test_pure_decode_takes_the_fast_path(gqa_interleaved_layout: bool) -> None:
    """Both packings reach the fast path; flat used to be guarded out."""
    layer = _make_layer(gqa_interleaved_layout)
    assert _run(layer, _make_metadata()) == "aiter"


@pytest.mark.parametrize("gqa_interleaved_layout", [True, False])
def test_replayssm_decode_skips_the_fast_path(gqa_interleaved_layout: bool) -> None:
    """ReplaySSM decodes through its ring kernel in `_forward_core`."""
    layer = _make_layer(gqa_interleaved_layout)
    layer.use_replayssm = True
    assert _run(layer, _make_metadata()) == "generic"


@pytest.mark.parametrize("gqa_interleaved_layout", [True, False])
def test_layout_string_matches_the_packing(gqa_interleaved_layout: bool) -> None:
    """The value handed to the kernel's `qkvz_layout` parameter."""
    layer = _make_layer(gqa_interleaved_layout)
    expected = "interleaved" if gqa_interleaved_layout else "flat"
    assert layer.qkvz_layout == expected


@pytest.mark.parametrize("gqa_interleaved_layout", [True, False])
@pytest.mark.parametrize(
    "meta_kwargs",
    [
        {"num_prefills": 1},
        {"num_decodes": 0},
        {"spec_sequence_masks": torch.zeros(1, dtype=torch.bool)},
    ],
    ids=["has_prefill", "no_decode", "spec_decode"],
)
def test_non_pure_decode_batches_use_the_generic_path(
    gqa_interleaved_layout: bool, meta_kwargs: dict
) -> None:
    layer = _make_layer(gqa_interleaved_layout)
    assert _run(layer, _make_metadata(**meta_kwargs)) == "generic"


@pytest.mark.parametrize("gqa_interleaved_layout", [True, False])
def test_ds_conv_state_uses_the_generic_path(gqa_interleaved_layout: bool) -> None:
    layer = _make_layer(gqa_interleaved_layout)
    with patch.object(
        qwen_gdn_linear_attn, "is_conv_state_dim_first", return_value=True
    ):
        assert _run(layer, _make_metadata()) == "generic"


@pytest.mark.parametrize("decode_only", [True, False], ids=["decode", "has_prefill"])
def test_ba_split_k_partials_handoff(decode_only: bool) -> None:
    """The fused in_proj hands over fp32 split-K ba partials and a row-strided
    qkvz: the fused decode takes both as is, the generic path gets the bf16 sum
    and a contiguous qkvz."""
    layer = _make_layer(gqa_interleaved_layout=False)
    layer.use_aiter_fused_gdn_decode = True
    meta = _make_metadata() if decode_only else _make_metadata(num_prefills=1)
    qkvz_size = 2 * H * K + 2 * HV * V
    qkvzba = torch.randn(
        meta.num_actual_tokens, qkvz_size + 2 * HV, dtype=torch.bfloat16
    )
    qkvz = qkvzba[:, :qkvz_size]
    ba = torch.randn(10, meta.num_actual_tokens, 2 * HV)
    path = _run(layer, meta, qkvz=qkvz, ba=ba)
    if decode_only:
        assert path == "fused"
        assert layer.inputs["qkvz"] is qkvz and layer.inputs["ba"] is ba
    else:
        assert path == "generic"
        assert layer.inputs["qkvz"].is_contiguous()
        torch.testing.assert_close(layer.inputs["qkvz"], qkvz, atol=0, rtol=0)
        torch.testing.assert_close(
            layer.inputs["ba"], ba.sum(0).to(torch.bfloat16), atol=0, rtol=0
        )


def _prefill_reference(q, k, v, g, beta, initial_state, lengths):
    """Independent token-wise recurrence in the layer's [value, key] layout."""
    q, k, v, g, beta, initial_state = (
        x.cpu().float() for x in (q, k, v, g, beta, initial_state)
    )
    q = q.repeat_interleave(v.shape[2] // q.shape[2], dim=2)
    k = k.repeat_interleave(v.shape[2] // k.shape[2], dim=2)
    q = q * q.shape[-1] ** -0.5
    output = torch.empty_like(v)
    final_state = torch.empty_like(initial_state)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        start = 0
        for sequence, length in enumerate(lengths):
            state = initial_state[sequence].clone()
            for token in range(start, start + length):
                state = state * g[0, token].exp()[:, None, None]
                key = k[0, token]
                prediction = (state * key[:, None, :]).sum(dim=-1)
                delta = (v[0, token] - prediction) * beta[0, token, :, None]
                state = state + delta[:, :, None] * key[:, None, :]
                output[0, token] = (state * q[0, token, :, None, :]).sum(dim=-1)
            final_state[sequence] = state
            start += length
    finally:
        torch.set_num_threads(previous_threads)
    return output, final_state


@pytest.mark.parametrize(
    "state_dtype,correlated",
    [(torch.bfloat16, False), (torch.float32, False), (torch.float32, True)],
    ids=["ragged-bf16-state", "ragged-fp32-state", "correlated-keys"],
)
@pytest.mark.parametrize("backend", ["triton", "hip"])
@torch.inference_mode()
def test_rocm_prefill_numerics_and_output_layout(state_dtype, correlated, backend):
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        ChunkGatedDeltaRule,
    )
    from vllm.model_executor.layers.mamba.ops.hip_gdn_chunk import (
        is_hip_gdn_available,
    )
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )

    if not torch.cuda.is_available():
        pytest.skip("ROCm prefill numerics require a GPU")
    if backend == "hip" and not is_hip_gdn_available():
        pytest.skip("The HIP GDN prefill kernel requires RDNA3.5")
    # Only the config is needed for production backend selection; no weights.
    config = VllmConfig(
        model_config=ModelConfig(
            model="Qwen/Qwen3.5-0.8B",
            revision="2fc06364715b967f1860aea9cf38778875588b17",
            max_model_len=1024,
        ),
        # auto picks AITER FlyDSL on gfx942/gfx950; this pins the path.
        additional_config={"gdn_prefill_backend": backend},
    )
    with set_current_vllm_config(config):
        prefill = ChunkGatedDeltaRule()
    assert prefill.gdn_prefill_backend == backend
    expected_forward = (
        prefill.forward_hip if backend == "hip" else prefill.forward_native
    )
    assert prefill._forward_method == expected_forward

    torch.manual_seed(1234)
    lengths = [64] if correlated else [1, 63, 64, 65, 129]
    tokens, key_heads, value_heads, dim = sum(lengths), 4, 8, 128
    q = torch.randn(1, tokens, key_heads, dim, device="cuda")
    q = torch.nn.functional.normalize(q, dim=-1).to(torch.bfloat16)
    k = torch.randn_like(q)
    k = torch.nn.functional.normalize(k.float(), dim=-1).to(q.dtype)
    v = torch.randn(1, tokens, value_heads, dim, device="cuda", dtype=q.dtype)
    g = -torch.rand(1, tokens, value_heads, device="cuda") * 0.1
    beta = torch.rand_like(g)
    state = (torch.randn(len(lengths), value_heads, dim, dim, device="cuda") * 0.05).to(
        state_dtype
    )
    if correlated:
        q.zero_()
        k.zero_()
        q[..., 0] = 1
        k[..., 0] = 1
        g.zero_()
        beta.fill_(0.9)
        state.zero_()
    expected, expected_state = _prefill_reference(q, k, v, g, beta, state, lengths)
    initial_state_copy = state.clone()
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=prepare_chunk_indices(cu_seqlens, 64),
        chunk_offsets=prepare_chunk_offsets(cu_seqlens, 64),
        use_qk_l2norm_in_kernel=False,
    )
    storage = torch.full(
        (tokens + 3, value_heads, dim), float("nan"), device="cuda", dtype=q.dtype
    )
    output, final_state = prefill(**kwargs, core_attn_out=storage[:tokens])
    assert output.data_ptr() == storage.data_ptr()
    assert output.shape == v.shape
    assert final_state.shape == state.shape
    assert torch.isnan(storage[tokens:]).all()
    torch.testing.assert_close(state, initial_state_copy, atol=0, rtol=0)

    # Preserve the upstream prefill suite's numerical budgets. The reference
    # here is a token-wise recurrence, independent of the chunk implementation.
    output_error = (output.cpu().float() - expected).abs()
    state_error = (final_state.cpu().float() - expected_state).abs()
    assert torch.isfinite(output).all() and torch.isfinite(final_state).all()
    assert output_error.max() < (1e-1 if correlated else 2e-3)
    assert output_error.mean() < (2e-3 if correlated else 6e-5)
    assert state_error.max() < (2e-1 if correlated else 2e-2)
    assert state_error.mean() < 6e-4

    no_buffer_output, no_buffer_state = prefill(**kwargs)
    torch.testing.assert_close(no_buffer_output, output, atol=0, rtol=0)
    torch.testing.assert_close(no_buffer_state, final_state, atol=0, rtol=0)


def _make_backend_config(
    backend: str | None,
    *,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
):
    return SimpleNamespace(
        additional_config={} if backend is None else {"gdn_prefill_backend": backend},
        model_config=SimpleNamespace(
            dtype=dtype,
            hf_text_config=SimpleNamespace(
                linear_key_head_dim=head_k_dim,
                linear_value_head_dim=head_v_dim,
            ),
        ),
    )


def _resolve_prefill_backend(config, *, gfx1151: bool = True, available: bool = True):
    # Imported here: vllm.platforms.rocm resolves the GPU arch on import.
    import vllm.platforms.rocm as rocm_platform

    with (
        patch.object(rocm_platform, "on_mi3xx", return_value=False),
        patch.object(rocm_platform, "on_gfx1151", return_value=gfx1151),
        patch.object(
            qwen_gdn_linear_attn, "is_hip_gdn_available", return_value=available
        ),
    ):
        return qwen_gdn_linear_attn._resolve_gdn_prefill_backend(config)[1]


@pytest.mark.parametrize("backend", [None, "auto", "hip"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hip_prefill_backend_selected_on_gfx1151(backend, dtype):
    config = _make_backend_config(backend, dtype=dtype)
    assert _resolve_prefill_backend(config) == "hip"


def test_auto_prefill_backend_stays_on_triton_off_gfx1151():
    """Auto is limited to gfx1151, the only RDNA3.5 part run on hardware."""
    assert _resolve_prefill_backend(_make_backend_config("auto"), gfx1151=False) == (
        "triton"
    )
    assert _resolve_prefill_backend(_make_backend_config("hip"), gfx1151=False) == (
        "hip"
    )


@pytest.mark.parametrize(
    "overrides",
    [{"head_k_dim": 64}, {"head_v_dim": 64}, {"dtype": torch.float32}],
)
@pytest.mark.parametrize("backend", ["auto", "hip"])
def test_hip_prefill_backend_unsupported_model_uses_triton(backend, overrides):
    config = _make_backend_config(backend, **overrides)
    assert _resolve_prefill_backend(config) == "triton"


def test_hip_prefill_backend_without_kernel():
    """Auto falls back to Triton; an explicit request fails closed."""
    assert (
        _resolve_prefill_backend(_make_backend_config("auto"), available=False)
        == "triton"
    )
    with pytest.raises(RuntimeError, match="'hip'"):
        _resolve_prefill_backend(_make_backend_config("hip"), available=False)


@pytest.mark.parametrize(
    ("ratio", "qkvz_layout", "state_dtype"),
    [
        (3, "flat", torch.float32),
        (3, "flat", torch.bfloat16),
        (2, "interleaved", torch.float32),
    ],
)
# Key heads per rank of a 16-key-head model at TP 8..1; the kernel supports
# K = V = 128 only.
@pytest.mark.parametrize("heads", [2, 4, 8, 16])
@pytest.mark.parametrize("decodes", [1, 6, 33, 64])
@pytest.mark.parametrize("ba_form", ["dense", "splitk_partials"])
@torch.inference_mode()
def test_fused_decode_matches_unfused(
    ratio, qkvz_layout, state_dtype, heads, decodes, ba_form, default_vllm_config
):
    """The fused AITER decode (conv1d + recurrence + gated RMSNorm) matches the
    unfused AITER decode followed by `RMSNormGated`, output and both states.
    With `splitk_partials` the fused arm gets what the fused in_proj produces:
    fp32 split-K ba partials and qkvz as a column view of the qkvzba buffer."""
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateShapeCalculator,
    )

    if not qwen_gdn_linear_attn.GDN_AITER_FUSED_DECODE_AVAILABLE:
        pytest.skip("needs AITER's fused GDN decode kernel (gfx950)")
    torch.manual_seed(0)
    dim = 128
    v_heads = heads * ratio
    qkv_dim = (2 * heads + v_heads) * dim
    conv_shape, ssm_shape = MambaStateShapeCalculator.gated_delta_net_state_shape(
        1, heads, v_heads, dim, dim, 4
    )
    pool = 2 * decodes + 1
    conv_state = 0.05 * torch.randn(pool, *conv_shape, device="cuda").bfloat16()
    ssm_state = (0.05 * torch.randn(pool, *ssm_shape, device="cuda")).to(state_dtype)
    qkvz = (0.1 * torch.randn(decodes, qkv_dim + v_heads * dim)).bfloat16().cuda()
    ba = (0.1 * torch.randn(decodes, 2 * v_heads)).bfloat16().cuda()
    norm = RMSNormGated(
        dim, eps=1e-6, norm_before_gate=True, activation="silu", device="cuda"
    ).bfloat16()
    norm.weight.uniform_(0.5, 1.5)
    layer = types.SimpleNamespace(
        prefix=PREFIX,
        qkvz_layout=qkvz_layout,
        tp_size=1,
        num_k_heads=heads,
        num_v_heads=v_heads,
        head_k_dim=dim,
        head_v_dim=dim,
        key_dim=heads * dim,
        value_dim=v_heads * dim,
        activation="silu",
        A_log=0.1 * torch.randn(v_heads, device="cuda"),
        dt_bias=0.1 * torch.randn(v_heads, device="cuda").bfloat16(),
        conv1d=types.SimpleNamespace(
            weight=(0.1 * torch.randn(qkv_dim, 1, 4)).bfloat16().cuda(), bias=None
        ),
        norm=norm,
        _aiter_fused_conv_bias=torch.zeros(
            qkv_dim, device="cuda", dtype=torch.bfloat16
        ),
        use_replayssm=False,
    )
    for name in (
        "_forward_core_rocm",
        "_forward_core_decode_aiter",
        "_forward_core_decode_aiter_fused",
    ):
        method = getattr(QwenGatedDeltaNetAttention, name)
        setattr(layer, name, types.MethodType(method, layer))
    meta = _make_metadata(
        num_decodes=decodes,
        non_spec_query_start_loc=torch.arange(
            decodes + 1, device="cuda", dtype=torch.int32
        ),
        non_spec_state_indices_tensor=torch.randperm(pool - 1, device="cuda")[
            :decodes
        ].int()
        + 1,
    )
    ctx = types.SimpleNamespace(attn_metadata={PREFIX: meta})
    fused_qkvz, fused_ba = qkvz, ba
    if ba_form == "splitk_partials":
        fused_qkvz = torch.cat([qkvz, ba], dim=-1)[:, : qkvz.shape[1]]
        fused_ba = 0.01 * torch.randn(10, *ba.shape, device="cuda")
        fused_ba[-1] += ba.float() - fused_ba.sum(0)

    results = []
    for fused in (True, False):
        layer.use_aiter_fused_gdn_decode = fused
        layer.kv_cache = (conv_state.clone(), ssm_state.clone())
        out = torch.empty(decodes, v_heads, dim, device="cuda", dtype=torch.bfloat16)
        z = None if fused else torch.empty_like(out)
        with patch.object(
            qwen_gdn_linear_attn, "get_forward_context", return_value=ctx
        ):
            layer._forward_core_rocm(
                qkvz=fused_qkvz if fused else qkvz,
                ba=fused_ba if fused else ba,
                z_out=z,
                core_attn_out=out,
            )
        # forward_cuda: the Triton kernel ROCm enables for unquantized models.
        results.append((out if fused else norm.forward_cuda(out, z), *layer.kv_cache))

    # The fused kernel rounds a few steps differently from the unfused kernels:
    # about 1 bf16 ULP on the output and 1e-4 on the state.
    for actual, expected, atol in zip(*results, (4e-3, 0.0, 1e-3)):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=1.6e-2)
