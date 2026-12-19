# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Precision tests for vllm's chunk_kda Triton operator.

Compares chunk_kda against a naive recurrent reference (float32).
Uses torch.rand for q/k/v to match FLA's test pattern.
"""

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    FlashKDAPrefillCheckpointExporter,
)
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.models.kimi_k3.amd.ops.third_party.kda import (
    chunk_kda_with_fused_gate as chunk_kda_with_fused_gate_amd,
)
from vllm.models.kimi_k3.amd.ops.third_party.kda import (
    fused_recurrent_kda as fused_recurrent_kda_amd,
)
from vllm.models.kimi_k3.amd.ops.third_party.kda import (
    fused_recurrent_kda_packed_decode as fused_recurrent_kda_packed_decode_amd,
)
from vllm.models.kimi_k3.nvidia import kda as nvidia_kda
from vllm.models.kimi_k3.nvidia.kda import (
    KimiK3DeltaAttention,
    _flashinfer_kda_prefill,
    _flashkda_prefill,
    is_flashinfer_fused_kda_decode_supported,
    is_flashinfer_fused_kda_spec_decode_supported,
    is_flashinfer_recurrent_kda_prefill_supported,
    is_flashkda_supported,
    is_fused_kda_decode_supported,
    resolve_kda_spec_decode_backend,
)
from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadata
from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM
from vllm.models.kimi_k3.nvidia.ops import recoverssm as recoverssm_ops
from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
    KDARecoverSSMCommitContext,
    KDARecoverSSMRecords,
    kda_recoverssm_verify,
)
from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (
    chunk_kda,
    chunk_kda_with_fused_gate,
    fused_kda_gate,
    fused_recurrent_kda_fwd,
    fused_recurrent_kda_packed_decode,
)
from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (
    fused_recurrent_kda as fused_recurrent_kda_nvidia,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.context import (
    KDADeferredCommitContext,
)
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.kda import chunk_kda as fla_chunk_kda
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm.triton_utils.allocation import set_triton_allocator
from vllm.utils.flashinfer import flashinfer_fused_kda_decode
from vllm.v1.attention.backends.gdn_attn import build_flashinfer_kda_checkpoint_plan
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

DEVICE = current_platform.device_type

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="The KDA kernels require a CUDA-alike or XPU device.",
)

# The AMD and NVIDIA copies of the KDA kernels are vendored separately and are
# free to diverge, so the shared-semantics tests below run against both.
PACKED_DECODE_IMPLS = {
    "nvidia": fused_recurrent_kda_packed_decode,
    "amd": fused_recurrent_kda_packed_decode_amd,
}
SPEC_DECODE_IMPLS: dict[str, Callable[..., tuple[torch.Tensor, torch.Tensor]]] = {
    "nvidia": fused_recurrent_kda_nvidia,
    "amd": fused_recurrent_kda_amd,
}


def test_kda_warmup_skips_missing_metadata(monkeypatch):
    monkeypatch.setattr(
        nvidia_kda,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={}),
    )
    layer = object.__new__(nvidia_kda.KimiK3DeltaAttention)
    object.__setattr__(layer, "prefix", "language_model.model.layers.0.self_attn")
    empty = torch.empty(0, device=DEVICE)

    assert layer._forward(empty, empty, empty, empty, empty) is None


def test_resolve_kda_spec_decode_backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.kda.is_flashinfer_fused_kda_spec_decode_supported",
        lambda *args: True,
    )
    args = (12, 128, 4, 6, torch.bfloat16, torch.bfloat16, torch.float32, -5.0)
    assert resolve_kda_spec_decode_backend("auto", *args, False) == "flashinfer"
    assert resolve_kda_spec_decode_backend("native", *args, False) == "native"
    assert resolve_kda_spec_decode_backend("flashinfer", *args, False) == "flashinfer"

    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.kda.is_flashinfer_fused_kda_spec_decode_supported",
        lambda *args: False,
    )
    assert resolve_kda_spec_decode_backend("auto", *args, False) == "native"
    with pytest.raises(RuntimeError, match="packed_fused_kda_decode"):
        resolve_kda_spec_decode_backend("flashinfer", *args, False)


def test_kda_recoverssm_config_state_layout():
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(
                linear_attn_config={
                    "num_heads": 4,
                    "head_dim": 32,
                    "short_conv_kernel_size": 4,
                }
            ),
        ),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            use_kda_recoverssm=True,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(num_speculative_tokens=2),
    )

    # The verify records are kept outside the KV cache: the Mamba page holds the
    # stock conv and SSM state.
    assert KimiLinearForCausalLM.get_mamba_state_dtype_from_config(vllm_config) == (
        torch.bfloat16,
        torch.float32,
    )
    assert KimiLinearForCausalLM.get_mamba_state_shape_from_config(
        vllm_config
    ) == MambaStateShapeCalculator.kda_state_shape(1, 4, 32, num_spec=2)


def naive_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Naive recurrent KDA reference, ported from FLA's naive.py."""
    dtype = v.dtype
    B, T, H, K = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K**-0.5

    q, k, v, g, beta = (x.to(torch.float) for x in [q, k, v, g, beta])
    q = q * scale

    S = k.new_zeros(B, H, K, V).to(q)
    if initial_state is not None:
        S += initial_state
    o = torch.zeros_like(v)
    for i in range(T):
        q_i, k_i, v_i, g_i, b_i = q[:, i], k[:, i], v[:, i], g[:, i], beta[:, i]
        S = S * g_i[..., None].exp()
        S = S + torch.einsum(
            "bhk,bhv->bhkv",
            b_i[..., None] * k_i,
            v_i - (k_i[..., None] * S).sum(-2),
        )
        o[:, i] = torch.einsum("bhk,bhkv->bhv", q_i, S)
    if not output_final_state:
        S = None
    return o.to(dtype), S


def assert_close(
    name: str,
    ref: torch.Tensor,
    tri: torch.Tensor,
    ratio: float,
    err_atol: float = 1e-6,
):
    """RMSE-based relative error comparison."""
    abs_err = (ref.detach() - tri.detach()).flatten().abs().max().item()
    rmse_diff = (ref.detach() - tri.detach()).flatten().square().mean().sqrt().item()
    rmse_base = ref.detach().flatten().square().mean().sqrt().item()
    rel_err = rmse_diff / (rmse_base + 1e-8)
    print(f"{name:>4} | abs={abs_err:.6f} | rmse={rel_err:.6f} | thr={ratio}")
    if abs_err <= err_atol:
        return
    assert not torch.isnan(ref).any(), f"{name}: NaN detected in ref"
    assert not torch.isnan(tri).any(), f"{name}: NaN detected in tri"
    assert rel_err < ratio, (
        f"{name}: max abs err {abs_err:.6f}, rmse ratio {rel_err:.6f} >= {ratio}"
    )


@pytest.mark.parametrize(
    ("H", "D", "cu_seqlens", "dtype"),
    [
        pytest.param(
            *test,
            id="H{}-D{}-cu{}-{}".format(*test),
        )
        for test in [
            (32, 128, [0, 64], torch.float16),
            (32, 128, [0, 1024], torch.float16),
            (32, 128, [0, 15], torch.float16),
            (32, 128, [0, 256, 512, 768, 1024], torch.float16),
            (32, 128, [0, 15, 100, 300, 1200], torch.float16),
            (64, 128, [0, 256, 500, 1000], torch.float16),
            (32, 128, [0, 8192], torch.float16),
            (32, 128, [0, 256, 500, 1000], torch.bfloat16),
        ]
    ],
)
@torch.inference_mode()
def test_chunk_kda(
    H: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    T = cu_seqlens[-1]
    torch.manual_seed(42)
    B = 1
    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(DEVICE)
    N = len(cu_seqlens) - 1

    q = torch.rand(B, T, H, D, dtype=dtype, device=DEVICE)
    k = torch.rand(B, T, H, D, dtype=dtype, device=DEVICE)
    v = torch.rand(B, T, H, D, dtype=dtype, device=DEVICE)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE)).to(
        dtype
    )
    beta = torch.rand(B, T, H, dtype=dtype, device=DEVICE).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=DEVICE)

    # Naive reference with l2norm_fwd (same kernel as chunk_kda)
    ref_outputs = []
    ref_states = []
    for i in range(N):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        q_i = l2norm_fwd(q[:, s:e].contiguous())
        k_i = l2norm_fwd(k[:, s:e].contiguous())
        o_i, ht_i = naive_recurrent_kda(
            q_i,
            k_i,
            v[:, s:e],
            g[:, s:e],
            beta[:, s:e],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref_outputs.append(o_i)
        ref_states.append(ht_i)
    ref_o = torch.cat(ref_outputs, dim=1)
    ref_ht = torch.cat(ref_states, dim=0)

    # h0 transposed to (V, K) layout for the kernel; naive uses (K, V)
    tri_o, tri_ht = chunk_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.transpose(-1, -2).contiguous().clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
        use_qk_l2norm_in_kernel=True,
    )

    assert not torch.isnan(tri_o).any(), "Triton output o contains NaN"
    assert not torch.isnan(tri_ht).any(), "Triton output ht contains NaN"
    assert_close("o", ref_o, tri_o, 0.005)
    assert_close("ht", ref_ht, tri_ht.transpose(-1, -2).contiguous(), 0.005)


@pytest.mark.parametrize(
    ("cu_seqlens", "dtype", "lower_bound"),
    [
        ([0, 64], torch.float16, None),
        ([0, 15, 100, 300], torch.bfloat16, None),
        ([0, 15, 100, 300], torch.bfloat16, -3.0),
    ],
)
@torch.inference_mode()
def test_chunk_kda_fused_gate_cumsum_matches_unfused(
    cu_seqlens: list[int],
    dtype: torch.dtype,
    lower_bound: float | None,
):
    H, D = 8, 64
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1
    torch.manual_seed(123)

    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.int32, device=DEVICE)
    q = torch.randn(1, T, H, D, dtype=dtype, device=DEVICE)
    k = torch.randn(1, T, H, D, dtype=dtype, device=DEVICE)
    v = torch.randn(1, T, H, D, dtype=dtype, device=DEVICE)
    raw_g = torch.randn(1, T, H, D, dtype=dtype, device=DEVICE)
    beta_storage = torch.randn(1, T, 2 * H + 3, dtype=dtype, device=DEVICE)
    raw_beta = beta_storage[..., 1 : 2 * H + 1 : 2]
    beta = raw_beta.float().sigmoid()
    A_log = (torch.randn(H, dtype=torch.float32, device=DEVICE) * 0.5).contiguous()
    dt_bias = (
        torch.randn(H * D, dtype=torch.float32, device=DEVICE) * 0.1
    ).contiguous()
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=DEVICE)
    initial_state = h0.transpose(-1, -2).contiguous()

    gate = fused_kda_gate(
        raw_g.reshape(T, H * D),
        A_log,
        D,
        g_bias=dt_bias,
        lower_bound=lower_bound,
    )
    if lower_bound is not None:
        expected_gate = lower_bound * torch.sigmoid(
            A_log.exp()[None, :, None]
            * (raw_g.float().view(T, H, D) + dt_bias.view(H, D))
        )
        torch.testing.assert_close(gate, expected_gate)
    gate = gate.unsqueeze(0)
    old_o, old_ht = chunk_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=gate,
        beta=beta,
        initial_state=initial_state.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
        use_qk_l2norm_in_kernel=True,
    )
    output = torch.empty_like(v)
    new_o, new_ht = chunk_kda_with_fused_gate(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        g_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=initial_state.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
        use_qk_l2norm_in_kernel=True,
        out=output,
    )

    assert new_o.data_ptr() == output.data_ptr()
    assert_close("o", old_o, new_o, 1e-3, err_atol=1e-3)
    assert_close("ht", old_ht, new_ht, 1e-3, err_atol=1e-3)


@pytest.mark.parametrize("num_seqs", [1, 8, 32])
@pytest.mark.parametrize("lower_bound", [-5.0, None])
@pytest.mark.parametrize("state_indices_stride", [1, 8])
@pytest.mark.parametrize("impl", PACKED_DECODE_IMPLS.keys())
@torch.inference_mode()
def test_packed_kda_decode_correctness(
    num_seqs: int,
    lower_bound: float | None,
    state_indices_stride: int,
    impl: str,
):
    H, D = 8, 128
    torch.manual_seed(321)

    packed_storage = torch.randn(
        num_seqs,
        3 * H * D + 1,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    mixed_qkv = packed_storage[:, : 3 * H * D]
    assert mixed_qkv.stride(0) == 3 * H * D + 1
    q, k, v = (
        x.contiguous().view(1, num_seqs, H, D) for x in mixed_qkv.split(H * D, dim=-1)
    )
    raw_g = torch.randn(
        1,
        num_seqs,
        H,
        D,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    raw_beta = torch.randn(
        1,
        num_seqs,
        H,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    beta = raw_beta.float().sigmoid()
    A_log = torch.randn(H, dtype=torch.float32, device=DEVICE) * 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device=DEVICE) * 0.1
    state_storage = torch.randn(
        num_seqs + 1,
        H * D * D + 17,
        dtype=torch.float32,
        device=DEVICE,
    )
    state = state_storage[:, : H * D * D].view(num_seqs + 1, H, D, D)
    assert not state.is_contiguous()
    assert state.stride()[1:] == (D * D, D, 1)
    state_indices_storage = torch.zeros(
        num_seqs,
        state_indices_stride,
        dtype=torch.int32,
        device=DEVICE,
    )
    state_indices = state_indices_storage[:, 0]
    state_indices.copy_(
        torch.arange(
            1,
            num_seqs + 1,
            dtype=torch.int32,
            device=DEVICE,
        )
    )
    gate = fused_kda_gate(
        raw_g.reshape(num_seqs, H * D),
        A_log,
        D,
        g_bias=dt_bias,
        lower_bound=lower_bound,
    ).unsqueeze(0)
    dense_state = state.clone()
    dense_out, _ = fused_recurrent_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=gate,
        beta=beta,
        scale=D**-0.5,
        initial_state=dense_state,
        inplace_final_state=True,
        cu_seqlens=torch.arange(
            num_seqs + 1,
            dtype=torch.int32,
            device=DEVICE,
        ),
        ssm_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True,
    )
    packed_state = state
    packed_output = torch.empty_like(dense_out)
    packed_out, _ = PACKED_DECODE_IMPLS[impl](
        mixed_qkv=mixed_qkv,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=packed_state,
        state_indices=state_indices,
        **({"out": packed_output} if impl == "nvidia" else {}),
    )

    if impl == "nvidia":
        assert packed_out.data_ptr() == packed_output.data_ptr()
    assert_close("o", dense_out, packed_out, 1e-3, err_atol=1e-3)
    assert_close("ht", dense_state, packed_state, 1e-3, err_atol=1e-3)


@pytest.mark.parametrize(
    ("impl", "H", "fuse_gate", "num_seqs", "query_len"),
    [
        *[
            pytest.param(
                impl,
                H,
                fuse_gate,
                3,
                3,
                id=f"{impl}-H{H}-fuse-{fuse_gate}",
            )
            for impl in SPEC_DECODE_IMPLS
            for H, fuse_gate in [
                (12, True),
                (12, False),
                (12, None),
                (96, None),
            ]
        ],
        pytest.param("amd", 12, True, 1, 1, id="amd-single-token"),
        pytest.param("amd", 12, True, 1, 8, id="amd-single-sequence-short"),
        pytest.param(
            "amd",
            96,
            None,
            1,
            8,
            id="amd-single-sequence-many-heads",
        ),
        pytest.param("amd", 12, True, 2, 4, id="amd-uniform-two-sequences"),
        pytest.param("amd", 12, True, 4, 4, id="amd-uniform-four-sequences"),
        pytest.param("amd", 12, True, 8, 7, id="amd-uniform-eight-sequences"),
    ],
)
@pytest.mark.parametrize("lower_bound", [-5.0, None])
@torch.inference_mode()
def test_kda_spec_decode_correctness(
    H: int,
    fuse_gate: bool | None,
    num_seqs: int,
    query_len: int,
    lower_bound: float | None,
    impl: str,
):
    D = 128
    T = num_seqs * query_len
    torch.manual_seed(1234)

    qkv_storage = torch.randn(
        1,
        T,
        3 * H * D + 7,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    packed_qkv = qkv_storage[..., : 3 * H * D]
    q, k, v = (x.view(1, T, H, D) for x in packed_qkv.split(H * D, dim=-1))
    gate_storage = torch.randn(
        1,
        T,
        H * D + 5,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    raw_g = gate_storage[..., : H * D].view(1, T, H, D)
    beta_storage = torch.randn(
        1,
        T,
        H + 1,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    raw_beta = beta_storage[..., :H]
    A_log = 0.5 * torch.randn(H, dtype=torch.float32, device=DEVICE)
    dt_bias = 0.1 * torch.randn(H, D, dtype=torch.float32, device=DEVICE)
    cu_seqlens = torch.arange(
        0,
        T + 1,
        query_len,
        dtype=torch.int32,
        device=DEVICE,
    )
    state_indices = torch.arange(
        1,
        T + 1,
        dtype=torch.int32,
        device=DEVICE,
    ).view(num_seqs, query_len)
    num_accepted_tokens = (
        torch.arange(num_seqs, dtype=torch.int32, device=DEVICE) % query_len + 1
    )
    state_storage = 0.01 * torch.randn(
        T + 1,
        H * D * D + 17,
        dtype=torch.float32,
        device=DEVICE,
    )
    state = state_storage[:, : H * D * D].view(T + 1, H, D, D)
    output_storage = torch.full(
        (1, T, H * D + 11),
        torch.nan,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    output = output_storage[..., : H * D].view(1, T, H, D)

    gate = fused_kda_gate(
        raw_g.contiguous().view(T, H * D),
        A_log,
        D,
        g_bias=dt_bias,
        lower_bound=lower_bound,
    ).unsqueeze(0)
    beta = raw_beta.float().sigmoid()
    q_norm = l2norm_fwd(q.contiguous())
    k_norm = l2norm_fwd(k.contiguous())
    expected_state = state.clone()
    expected_outputs = []
    for seq, accepted in enumerate(num_accepted_tokens.tolist()):
        recurrent_state = expected_state[state_indices[seq, accepted - 1]].transpose(
            -1, -2
        )
        start = seq * query_len
        for token in range(query_len):
            token_slice = slice(start + token, start + token + 1)
            token_output, recurrent_state = naive_recurrent_kda(
                q_norm[:, token_slice],
                k_norm[:, token_slice],
                v[:, token_slice],
                gate[:, token_slice],
                beta[:, token_slice],
                initial_state=recurrent_state,
                output_final_state=True,
            )
            assert recurrent_state is not None
            expected_outputs.append(token_output)
            expected_state[state_indices[seq, token]] = recurrent_state.transpose(
                -1, -2
            )
    expected = torch.cat(expected_outputs, dim=1)

    actual_state = state.clone()
    extra_args = (
        {"uniform_sequence_length": query_len}
        if impl == "amd" and num_seqs in (2, 4, 8)
        else {}
    )
    actual, _ = SPEC_DECODE_IMPLS[impl](
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=actual_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted_tokens,
        out=output,
        fuse_gate=fuse_gate,
        **extra_args,
    )

    assert actual.data_ptr() == output.data_ptr()
    assert_close("o", expected, actual, 1e-3, err_atol=1e-3)
    used_states = state_indices.flatten().long()
    assert_close(
        "ht",
        expected_state[used_states],
        actual_state[used_states],
        3e-3,
        err_atol=3e-3,
    )
    assert torch.isnan(output_storage[..., H * D :]).all()


@pytest.mark.parametrize(
    (
        "conv_state_dim_first",
        "use_request_indices",
        "lower_bound",
        "align_mode",
    ),
    [
        pytest.param(False, False, None, False, id="baseline"),
        pytest.param(True, True, -5.0, True, id="all-features"),
        pytest.param(False, True, -5.0, False, id="request-indexed"),
        pytest.param(True, False, None, True, id="aligned"),
    ],
)
@pytest.mark.parametrize("accepted", [(2, 8), (3, 4), (5, 8)])
@torch.inference_mode()
def test_kda_recoverssm_verify_and_group_commit(
    accepted: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
    lower_bound: float | None,
    use_request_indices: bool,
    conv_state_dim_first: bool,
    align_mode: bool,
):
    monkeypatch.setattr(
        recoverssm_ops,
        "is_conv_state_dim_first",
        lambda: conv_state_dim_first,
    )
    num_layers, num_seqs, query_len = 2, 2, 8
    num_blocks, num_heads, dim = (7 if align_mode else 3), 4, 128
    total_tokens = num_seqs * query_len
    torch.manual_seed(20260808)

    q, k, v, raw_g = [
        torch.randn(
            1,
            total_tokens,
            num_heads,
            dim,
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        for _ in range(4)
    ]
    raw_beta = torch.randn(
        1,
        total_tokens,
        num_heads,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    query_start_loc = torch.arange(
        0,
        total_tokens + 1,
        query_len,
        dtype=torch.int32,
        device=DEVICE,
    )
    state_indices = torch.tensor(
        [5, 6] if align_mode else [1, 2], dtype=torch.int32, device=DEVICE
    )
    if use_request_indices:
        global_num_accepted = torch.tensor(
            [0, accepted[0], 0, accepted[1]],
            dtype=torch.int32,
            device=DEVICE,
        )
        request_indices = torch.tensor([1, 3], dtype=torch.int32, device=DEVICE)
    else:
        global_num_accepted = torch.tensor(accepted, dtype=torch.int32, device=DEVICE)
        request_indices = None

    block_table = None
    num_computed_tokens = None
    mamba_block_size = None
    if align_mode:
        batch_size = 4 if use_request_indices else num_seqs
        block_table = torch.full((batch_size, 2), -1, dtype=torch.int32, device=DEVICE)
        rows = (
            request_indices
            if request_indices is not None
            else torch.arange(num_seqs, device=DEVICE)
        )
        block_table[rows] = torch.tensor(
            [[1, 5], [2, 6]],
            dtype=torch.int32,
            device=DEVICE,
        )
        num_computed_tokens = torch.zeros(batch_size, dtype=torch.int32, device=DEVICE)
        num_computed_tokens[rows] = 4
        mamba_block_size = 8

    layers = []
    expected_outputs = []
    expected_states = []
    initial_states = []
    initial_conv_states = []
    history_len, conv_dim = 3, 12
    for layer_idx in range(num_layers):
        A_log = (
            0.2 * torch.randn(num_heads, dtype=torch.float32, device=DEVICE)
            + layer_idx * 0.03
        ).contiguous()
        dt_bias = (
            0.1 * torch.randn(num_heads, dim, dtype=torch.float32, device=DEVICE)
        ).contiguous()
        checkpoint = 0.01 * torch.randn(
            num_blocks,
            num_heads,
            dim,
            dim,
            dtype=torch.float32,
            device=DEVICE,
        )
        conv_shape = (
            (num_blocks, conv_dim, history_len + query_len - 1)
            if conv_state_dim_first
            else (num_blocks, history_len + query_len - 1, conv_dim)
        )
        conv_state = torch.randn(conv_shape, dtype=torch.bfloat16, device=DEVICE)
        records = KDARecoverSSMRecords.allocate(
            global_num_accepted.shape[0],
            num_heads,
            query_len,
            dim,
            torch.bfloat16,
            DEVICE,
        )
        layer = SimpleNamespace(
            kv_cache=(conv_state, checkpoint),
            recoverssm_records=records,
            A_log=A_log,
            dt_bias=dt_bias,
            local_num_heads=num_heads,
            head_dim=dim,
            gate_lower_bound=lower_bound,
        )
        layers.append(layer)
        initial_states.append(checkpoint.clone())
        initial_conv_states.append(conv_state.clone())

        actual_output = kda_recoverssm_verify(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            checkpoint_state=checkpoint,
            records=records,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            spec_query_len=query_len,
            record_rows=(request_indices if use_request_indices else None),
        )

        normalized_q = q.float() * torch.rsqrt(
            q.float().square().sum(dim=-1, keepdim=True) + 1e-6
        )
        normalized_k = k.float() * torch.rsqrt(
            k.float().square().sum(dim=-1, keepdim=True) + 1e-6
        )
        gate_input = raw_g.float() + dt_bias.view(1, 1, num_heads, dim)
        if lower_bound is None:
            gate = -A_log.exp().view(1, 1, num_heads, 1) * F.softplus(gate_input)
        else:
            gate = lower_bound * torch.sigmoid(
                A_log.exp().view(1, 1, num_heads, 1) * gate_input
            )
        beta = raw_beta.float().sigmoid()

        reference_output = []
        committed_states = checkpoint.clone()
        for seq_idx, commit_len in enumerate(accepted):
            start = seq_idx * query_len
            end = start + query_len
            output, _ = naive_recurrent_kda(
                normalized_q[:, start:end],
                normalized_k[:, start:end],
                v[:, start:end],
                gate[:, start:end],
                beta[:, start:end],
                initial_state=checkpoint[state_indices[seq_idx]].transpose(-1, -2),
            )
            reference_output.append(output)
            _, committed_state = naive_recurrent_kda(
                normalized_q[:, start : start + commit_len],
                normalized_k[:, start : start + commit_len],
                v[:, start : start + commit_len],
                gate[:, start : start + commit_len],
                beta[:, start : start + commit_len],
                initial_state=checkpoint[state_indices[seq_idx]].transpose(-1, -2),
                output_final_state=True,
            )
            assert committed_state is not None
            final_block = state_indices[seq_idx]
            if align_mode:
                assert block_table is not None
                row = request_indices[seq_idx] if use_request_indices else seq_idx
                final_block = block_table[
                    row, {2: 0, 3: 0, 4: 0, 5: 1, 8: 1}[commit_len]
                ]
            committed_states[final_block] = committed_state.transpose(-1, -2)
            if align_mode and 4 + commit_len >= 8:
                _, boundary_state = naive_recurrent_kda(
                    normalized_q[:, start : start + 4],
                    normalized_k[:, start : start + 4],
                    v[:, start : start + 4],
                    gate[:, start : start + 4],
                    beta[:, start : start + 4],
                    initial_state=checkpoint[state_indices[seq_idx]].transpose(-1, -2),
                    output_final_state=True,
                )
                assert boundary_state is not None
                assert block_table is not None
                row = request_indices[seq_idx] if use_request_indices else seq_idx
                committed_states[block_table[row, 0]] = boundary_state.transpose(-1, -2)
        expected_outputs.append(torch.cat(reference_output, dim=1))
        expected_states.append(committed_states)
        torch.testing.assert_close(checkpoint, initial_states[-1])
        torch.testing.assert_close(
            actual_output,
            expected_outputs[-1],
            atol=3e-2,
            rtol=3e-2,
        )

    context = KDARecoverSSMCommitContext.create(
        layers,
        spec_query_len=query_len,
        max_num_reqs=global_num_accepted.shape[0],
    )
    context.commit(
        global_num_accepted,
        state_indices,
        query_start_loc,
        request_indices=request_indices,
        block_table=block_table,
        num_computed_tokens=num_computed_tokens,
        mamba_block_size=mamba_block_size,
        record_rows=request_indices,
    )

    for layer_idx, layer in enumerate(layers):
        torch.testing.assert_close(
            layer.kv_cache[1],
            expected_states[layer_idx],
            atol=3e-3,
            rtol=3e-3,
        )
        for seq_idx, commit_len in enumerate(accepted):
            block = state_indices[seq_idx]
            if align_mode:
                assert block_table is not None
                row = request_indices[seq_idx] if use_request_indices else seq_idx
                block = block_table[row, {2: 0, 3: 0, 4: 0, 5: 1, 8: 1}[commit_len]]
            source_block = state_indices[seq_idx] if align_mode else block
            if conv_state_dim_first:
                actual_conv = layer.kv_cache[0][block, :, :history_len]
                expected_conv = initial_conv_states[layer_idx][
                    source_block,
                    :,
                    commit_len - 1 : commit_len - 1 + history_len,
                ]
            else:
                actual_conv = layer.kv_cache[0][block, :history_len]
                expected_conv = initial_conv_states[layer_idx][
                    source_block,
                    commit_len - 1 : commit_len - 1 + history_len,
                ]
            torch.testing.assert_close(actual_conv, expected_conv)
            if align_mode and 4 + commit_len >= 8:
                assert block_table is not None
                boundary_block = block_table[row, 0]
                if conv_state_dim_first:
                    actual_boundary_conv = layer.kv_cache[0][
                        boundary_block, :, :history_len
                    ]
                    expected_boundary_conv = initial_conv_states[layer_idx][
                        state_indices[seq_idx], :, 3 : 3 + history_len
                    ]
                else:
                    actual_boundary_conv = layer.kv_cache[0][
                        boundary_block, :history_len
                    ]
                    expected_boundary_conv = initial_conv_states[layer_idx][
                        state_indices[seq_idx], 3 : 3 + history_len
                    ]
                torch.testing.assert_close(actual_boundary_conv, expected_boundary_conv)


@torch.inference_mode()
def test_recoverssm_commit_skips_freed_pp_request(monkeypatch):
    monkeypatch.setattr(recoverssm_ops, "is_conv_state_dim_first", lambda: True)
    heads, dim, window = 2, 128, 3
    conv = torch.randn(3, 3 * heads * dim, window + 2, device=DEVICE).bfloat16()
    state = torch.randn(3, heads, dim, dim, device=DEVICE) * 0.1
    records = KDARecoverSSMRecords.allocate(
        4, heads, window, dim, torch.bfloat16, DEVICE
    )
    records.correction.normal_()
    records.key_gate.normal_()
    layer = SimpleNamespace(
        kv_cache=(conv, state),
        recoverssm_records=records,
        A_log=torch.randn(heads, device=DEVICE),
        dt_bias=torch.randn(heads, dim, device=DEVICE),
        local_num_heads=heads,
        head_dim=dim,
        gate_lower_bound=-5.0,
    )
    before_conv, before_state = conv.clone(), state.clone()
    context = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=window, max_num_reqs=4
    )
    context.commit(
        torch.tensor([2, 3], dtype=torch.int32, device=DEVICE),
        torch.tensor([1, 2], dtype=torch.int32, device=DEVICE),
        torch.tensor([0, window, 2 * window], dtype=torch.int32, device=DEVICE),
        record_rows=torch.tensor([0, 1], dtype=torch.int32, device=DEVICE),
        idx_mapping=torch.tensor([0, -1], dtype=torch.int32, device=DEVICE),
    )
    assert context.commit_lens[:2].tolist() == [2, 0]
    assert not torch.equal(state[1], before_state[1])
    torch.testing.assert_close(state[2], before_state[2], atol=0, rtol=0)
    torch.testing.assert_close(conv[2], before_conv[2], atol=0, rtol=0)


@torch.inference_mode()
def test_recoverssm_deferred_triton_fold_uses_indexed_records(monkeypatch):
    monkeypatch.setattr(recoverssm_ops, "is_conv_state_dim_first", lambda: True)
    heads, dim, window = 2, 128, 2
    state = 0.01 * torch.randn(3, heads, dim, dim, device=DEVICE)
    records = KDARecoverSSMRecords.allocate(
        4, heads, window, dim, torch.bfloat16, DEVICE
    )
    records.correction.normal_()
    records.key_gate.normal_()
    layer = SimpleNamespace(
        kv_cache=(
            torch.randn(3, 3 * heads * dim, window + 2, device=DEVICE),
            state,
        ),
        recoverssm_records=records,
        A_log=torch.randn(heads, device=DEVICE),
        dt_bias=torch.randn(heads, dim, device=DEVICE),
        local_num_heads=heads,
        head_dim=dim,
        gate_lower_bound=None,
    )
    context = KDADeferredCommitContext.create(
        [layer], spec_query_len=window, max_num_reqs=4
    )
    assert context.backend == "triton"
    state_indices = torch.tensor([1], dtype=torch.int32, device=DEVICE)
    query_start_loc = torch.tensor([0, window], dtype=torch.int32, device=DEVICE)
    accepted = torch.full((1,), window, dtype=torch.int32, device=DEVICE)
    reference_layer = SimpleNamespace(**vars(layer))
    reference_layer.kv_cache = tuple(t.clone() for t in layer.kv_cache)
    reference_context = KDARecoverSSMCommitContext.create(
        [reference_layer], spec_query_len=window, max_num_reqs=4
    )
    reference_context.commit(accepted, state_indices, query_start_loc)
    expected = reference_layer.kv_cache[1].clone()

    records.correction[3].copy_(records.correction[0])
    records.key_gate[3].copy_(records.key_gate[0])
    records.correction[0].zero_()
    records.key_gate[0].zero_()
    context.commit_lens[0] = window
    context.final_state_indices[0] = state_indices[0]
    context.boundary_state_indices[0] = NULL_BLOCK_ID
    context.boundary_recovery_lens[0] = 0
    before = state.clone()
    context._fold(
        state_indices,
        1,
        False,
        torch.tensor([3], dtype=torch.int32, device=DEVICE),
    )
    torch.testing.assert_close(state, expected, atol=3e-3, rtol=3e-3)
    assert not torch.equal(state[1], before[1])


@torch.inference_mode()
def test_recoverssm_full_graph_replays_high_record_rows(monkeypatch):
    monkeypatch.setattr(recoverssm_ops, "is_conv_state_dim_first", lambda: True)
    torch.manual_seed(20261215)
    heads, window, dim = 2, 2, 128
    total_tokens = 2 * window
    q, k, v, raw_g = [
        torch.randn(1, total_tokens, heads, dim, dtype=torch.bfloat16, device=DEVICE)
        for _ in range(4)
    ]
    raw_beta = torch.randn(1, total_tokens, heads, dtype=torch.bfloat16, device=DEVICE)
    query_start_loc = torch.tensor(
        [0, window, total_tokens], dtype=torch.int32, device=DEVICE
    )
    padded_state_indices = torch.tensor(
        [1, 2, NULL_BLOCK_ID, NULL_BLOCK_ID], dtype=torch.int32, device=DEVICE
    )
    padded_query_start_loc = torch.tensor(
        [0, window, total_tokens, total_tokens, total_tokens],
        dtype=torch.int32,
        device=DEVICE,
    )
    padded_record_rows = torch.tensor([5, 7, 0, 0], dtype=torch.int32, device=DEVICE)
    state_indices = padded_state_indices[:2]
    record_rows = padded_record_rows

    def make_layer():
        return SimpleNamespace(
            kv_cache=(
                torch.randn(3, 3 * heads * dim, window + 2, device=DEVICE).bfloat16(),
                torch.randn(3, heads, dim, dim, device=DEVICE) * 0.1,
            ),
            A_log=torch.randn(heads, device=DEVICE),
            dt_bias=torch.randn(heads, dim, device=DEVICE),
            local_num_heads=heads,
            head_dim=dim,
            gate_lower_bound=-5.0,
        )

    layer = make_layer()
    reference_layer = SimpleNamespace(**vars(layer))
    reference_layer.kv_cache = tuple(t.clone() for t in layer.kv_cache)
    layer.recoverssm_records = KDARecoverSSMRecords.allocate(
        8, heads, window, dim, torch.bfloat16, DEVICE
    )
    layer.recoverssm_records.correction.fill_(17)
    layer.recoverssm_records.key_gate.fill_(17)
    initial_checkpoint = layer.kv_cache[1].clone()
    reference_layer.recoverssm_records = KDARecoverSSMRecords.allocate(
        8, heads, window, dim, torch.bfloat16, DEVICE
    )
    verify_args = dict(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        lower_bound=-5.0,
        query_start_loc=padded_query_start_loc,
        state_indices=padded_state_indices,
        spec_query_len=window,
    )
    reference_verify_checkpoint = initial_checkpoint.clone()
    kda_recoverssm_verify(
        **verify_args,
        checkpoint_state=reference_verify_checkpoint,
        records=reference_layer.recoverssm_records,
    )
    graph_verify_checkpoint = initial_checkpoint.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kda_recoverssm_verify(
            **verify_args,
            checkpoint_state=graph_verify_checkpoint,
            records=layer.recoverssm_records,
            record_rows=record_rows,
        )
    graph.replay()
    torch.accelerator.synchronize()
    records = layer.recoverssm_records
    reference_records = reference_layer.recoverssm_records
    torch.testing.assert_close(
        records.correction[[5, 7]], reference_records.correction[:2]
    )
    torch.testing.assert_close(records.key_gate[[5, 7]], reference_records.key_gate[:2])
    assert records.correction[:5].eq(17).all()
    assert records.correction[6].eq(17).all()
    assert not torch.equal(records.correction[:2], reference_records.correction[:2])

    record_rows[:2].copy_(torch.tensor([4, 6], device=DEVICE))
    graph.replay()
    torch.accelerator.synchronize()
    reference_records = reference_layer.recoverssm_records
    torch.testing.assert_close(
        records.correction[[4, 6]], reference_records.correction[:2]
    )
    torch.testing.assert_close(records.key_gate[[4, 6]], reference_records.key_gate[:2])
    layer.recoverssm_records = records
    commit_layer = make_layer()
    reference_layer = SimpleNamespace(**vars(commit_layer))
    reference_layer.kv_cache = tuple(t.clone() for t in commit_layer.kv_cache)
    reference_layer.recoverssm_records = KDARecoverSSMRecords.allocate(
        8, heads, window, dim, torch.bfloat16, DEVICE
    )
    reference_layer.recoverssm_records.correction[:2].copy_(records.correction[[4, 6]])
    reference_layer.recoverssm_records.key_gate[:2].copy_(records.key_gate[[4, 6]])
    layer = commit_layer
    layer.recoverssm_records = records
    context = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=window, max_num_reqs=8
    )
    reference_context = KDARecoverSSMCommitContext.create(
        [reference_layer], spec_query_len=window, max_num_reqs=8
    )
    accepted = torch.ones(2, dtype=torch.int32, device=DEVICE)
    context.commit(
        accepted,
        state_indices,
        query_start_loc,
        record_rows=record_rows[:2],
        idx_mapping=torch.tensor([4, 6], dtype=torch.int32, device=DEVICE),
    )
    reference_context.commit(accepted, state_indices, query_start_loc)
    for actual, expected in zip(layer.kv_cache, reference_layer.kv_cache):
        torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize(
    ("num_heads", "num_seqs", "lower_bound", "fuse_output_norm", "conv_layout"),
    [
        (12, 1, -5.0, True, "SD"),
        (12, 4, None, False, "SD"),
        (24, 4, None, False, "SD"),
        (48, 1, -5.0, True, "SD"),
        (96, 1, -5.0, True, "SD"),
        (12, 1, -5.0, True, "DS"),
        (12, 4, None, False, "DS"),
        (24, 4, None, False, "DS"),
        (48, 1, -5.0, True, "DS"),
        (96, 1, -5.0, True, "DS"),
    ],
)
@pytest.mark.parametrize("decode_backend", ["native", "flashinfer"])
@torch.inference_mode()
def test_fused_kda_decode_correctness(
    num_heads: int,
    num_seqs: int,
    lower_bound: float | None,
    fuse_output_norm: bool,
    conv_layout: str,
    decode_backend: str,
):
    D, W = 128, 4
    state_dtype = torch.bfloat16 if decode_backend == "flashinfer" else torch.float32
    if decode_backend == "flashinfer":
        if conv_layout == "DS":
            pytest.skip("FlashInfer fused decode requires SD conv-state layout")
        if not fuse_output_norm:
            pytest.skip("FlashInfer's fused decode always applies output norm")
        supported = is_flashinfer_fused_kda_decode_supported(
            num_heads,
            D,
            W,
            num_spec=0,
            input_dtype=torch.bfloat16,
            conv_state_dtype=torch.bfloat16,
            recurrent_state_dtype=state_dtype,
        )
    else:
        supported = is_fused_kda_decode_supported(
            num_heads,
            D,
            W,
            num_spec=0,
            input_dtype=torch.bfloat16,
            conv_state_dtype=torch.bfloat16,
            recurrent_state_dtype=state_dtype,
        )
    if not supported:
        pytest.skip(f"{decode_backend} fused KDA decode is not supported")
    torch.manual_seed(967 + num_heads + num_seqs + (conv_layout == "DS"))
    dim = num_heads * D
    slots = num_seqs + 2
    packed_x_storage = torch.randn(
        num_seqs, 3 * dim + 17, dtype=torch.bfloat16, device=DEVICE
    )
    packed_x = packed_x_storage[:, : 3 * dim]
    weight = 0.1 * torch.randn(3 * dim, W, dtype=torch.float32, device=DEVICE)
    if conv_layout == "DS":
        # DS cache layout: per slot the taps are innermost
        # (stride (W-1, 1)), matching VLLM_SSM_CONV_STATE_LAYOUT=DS.
        conv_seed = 0.1 * torch.randn(
            slots,
            3 * dim,
            W - 1,
            dtype=torch.bfloat16,
            device=DEVICE,
        )
    else:
        # SD cache layout: per slot the channels are innermost.
        conv_seed = 0.1 * torch.randn(
            slots,
            W - 1,
            3 * dim,
            dtype=torch.bfloat16,
            device=DEVICE,
        ).transpose(1, 2)
    raw_g = torch.randn(
        1,
        num_seqs,
        num_heads,
        D,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    raw_beta_storage = torch.randn(
        1,
        num_seqs,
        num_heads + 1,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    raw_beta = raw_beta_storage[:, :, :num_heads]
    output_gate_storage = torch.randn(
        num_seqs,
        dim + 7,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    output_gate = output_gate_storage[:, :dim].view(num_seqs, num_heads, D)
    norm_weight = torch.randn(D, dtype=torch.float32, device=DEVICE)
    norm_eps = 1e-5
    A_log = 0.5 * torch.randn(num_heads, dtype=torch.float32, device=DEVICE)
    dt_bias = 0.1 * torch.randn(dim, dtype=torch.float32, device=DEVICE)
    state_indices = torch.arange(
        num_seqs,
        0,
        -1,
        dtype=torch.int32,
        device=DEVICE,
    )
    state_seed = 0.01 * torch.randn(
        slots,
        num_heads,
        D,
        D,
        dtype=torch.float32,
        device=DEVICE,
    ).to(state_dtype)

    conv_ref = conv_seed.clone()
    state_ref = state_seed.clone()
    mixed_qkv = causal_conv1d_update(
        packed_x,
        conv_ref,
        weight,
        activation="silu",
        conv_state_indices=state_indices,
        validate_data=True,
        out=torch.empty_like(packed_x),
    )
    expected, _ = fused_recurrent_kda_packed_decode(
        mixed_qkv=mixed_qkv,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=state_ref,
        state_indices=state_indices,
    )
    if fuse_output_norm:
        expected_float = expected.float()
        expected = (
            expected_float
            * torch.rsqrt(expected_float.square().mean(dim=-1, keepdim=True) + norm_eps)
            * norm_weight
            * output_gate.float().sigmoid().unsqueeze(0)
        ).to(expected.dtype)

    conv_slot_elements = 3 * dim * (W - 1)
    state_slot_elements = num_heads * D * D
    conv_slot_bytes = conv_slot_elements * torch.bfloat16.itemsize
    page_bytes = conv_slot_bytes + state_slot_elements * state_dtype.itemsize
    cache_storage = torch.empty(slots * page_bytes, dtype=torch.uint8, device=DEVICE)
    conv_actual = torch.as_strided(
        cache_storage.view(torch.bfloat16),
        size=(slots, 3 * dim, W - 1),
        stride=(
            page_bytes // torch.bfloat16.itemsize,
            (W - 1) if conv_layout == "DS" else 1,
            1 if conv_layout == "DS" else 3 * dim,
        ),
    )
    state_actual = torch.as_strided(
        cache_storage.view(state_dtype),
        size=(slots, num_heads, D, D),
        stride=(page_bytes // state_dtype.itemsize, D * D, D, 1),
        storage_offset=conv_slot_bytes // state_dtype.itemsize,
    )
    conv_actual.copy_(conv_seed)
    state_actual.copy_(state_seed)
    fused_weight = weight.reshape(3, dim, W).transpose(1, 2).contiguous()
    if decode_backend == "flashinfer":
        output = torch.empty(
            1,
            num_seqs,
            num_heads,
            D,
            dtype=torch.bfloat16,
            device=DEVICE,
        )

        actual = flashinfer_fused_kda_decode(
            x=packed_x,
            weight=fused_weight,
            conv_state=conv_actual,
            raw_gate=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            state_indices=state_indices,
            state=state_actual,
            output_gate=output_gate,
            norm_weight=norm_weight,
            lower_bound=lower_bound,
            norm_eps=norm_eps,
            output=output,
        )
    else:
        actual = ops.fused_kda_decode(
            x=packed_x,
            weight=fused_weight,
            bias=None,
            conv_state=conv_actual,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            state_indices=state_indices,
            state=state_actual,
            lower_bound=lower_bound,
            output_gate=output_gate if fuse_output_norm else None,
            norm_weight=norm_weight if fuse_output_norm else None,
            norm_eps=norm_eps,
        )

    torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(conv_actual, conv_ref, atol=0, rtol=0)
    torch.testing.assert_close(state_actual, state_ref, atol=3e-2, rtol=3e-2)


@torch.inference_mode()
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_flashinfer_fused_kda_spec_decode_integration(
    monkeypatch: pytest.MonkeyPatch,
    state_dtype: torch.dtype,
):
    if not is_flashinfer_fused_kda_spec_decode_supported(
        num_heads=12,
        head_dim=128,
        conv_width=4,
        num_spec=6,
        input_dtype=torch.bfloat16,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=state_dtype,
        lower_bound=-5.0,
        use_recoverssm=False,
    ):
        pytest.skip("FlashInfer packed fused KDA decode is not supported")

    generator = torch.Generator(device=DEVICE).manual_seed(20260820)
    H, D, W, T = 12, 128, 4, 7
    hidden_size = H * D
    num_rows = 10
    num_slots = 16

    x = torch.randn(
        num_rows,
        3 * hidden_size,
        dtype=torch.bfloat16,
        device=DEVICE,
        generator=generator,
    )
    conv_weight = 0.1 * torch.randn(
        3 * hidden_size,
        W,
        dtype=torch.float32,
        device=DEVICE,
        generator=generator,
    )
    fused_weight = conv_weight.view(3, hidden_size, W).transpose(1, 2).contiguous()
    raw_gate = torch.randn(
        1, num_rows, H, D, dtype=torch.bfloat16, device=DEVICE, generator=generator
    )
    raw_beta = torch.randn(
        1, num_rows, H, dtype=torch.bfloat16, device=DEVICE, generator=generator
    )
    output_gate = torch.randn(
        num_rows, H, D, dtype=torch.bfloat16, device=DEVICE, generator=generator
    )
    A_log = torch.log(torch.arange(1, H + 1, dtype=torch.float32, device=DEVICE))
    dt_bias = torch.empty(hidden_size, dtype=torch.float32, device=DEVICE).uniform_(
        -7.0, -4.0, generator=generator
    )
    norm_weight = torch.randn(
        D, dtype=torch.float32, device=DEVICE, generator=generator
    )
    norm_eps = 1e-5
    state_indices = torch.tensor(
        [
            list(range(1, T + 1)),
            list(range(T + 1, 2 * T + 1)),
            [0] * T,
        ],
        dtype=torch.int32,
        device=DEVICE,
    )
    query_start_loc = torch.tensor([0, 7, 10, 10], dtype=torch.int32, device=DEVICE)
    num_accepted_tokens = torch.tensor([1, 4, 1], dtype=torch.int32, device=DEVICE)
    conv_seed = (
        0.5
        * torch.randn(
            num_slots,
            T + W - 2,
            3 * hidden_size,
            dtype=torch.bfloat16,
            device=DEVICE,
            generator=generator,
        )
    ).transpose(1, 2)
    state_seed = (
        0.5
        * torch.randn(
            num_slots,
            H,
            D,
            D,
            dtype=torch.float32,
            device=DEVICE,
            generator=generator,
        )
    ).to(state_dtype)
    metadata = KimiK3KDAMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=2,
        num_spec_decode_tokens=num_rows,
        num_actual_tokens=num_rows,
        spec_query_start_loc=query_start_loc,
        spec_state_indices_tensor=state_indices,
        num_accepted_tokens=num_accepted_tokens,
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.kda.get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"test.layer": metadata}),
    )

    def clone_strided(tensor: torch.Tensor) -> torch.Tensor:
        clone = torch.empty_strided(
            tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device
        )
        clone.copy_(tensor)
        return clone

    def composed_reference(
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
    ) -> torch.Tensor:
        mixed_qkv = causal_conv1d_update(
            x,
            conv_state,
            conv_weight,
            bias=None,
            activation="silu",
            conv_state_indices=state_indices[:, 0],
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=T,
            validate_data=False,
            out=torch.empty_like(x),
        )
        q, k, v = mixed_qkv.view(num_rows, 3, H, D).unbind(1)
        recurrent_out, _ = fused_recurrent_kda_nvidia(
            q=q.unsqueeze(0),
            k=k.unsqueeze(0),
            v=v.unsqueeze(0),
            raw_g=raw_gate,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=-5.0,
            initial_state=recurrent_state,
            cu_seqlens=query_start_loc,
            ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted_tokens,
        )
        recurrent_float = recurrent_out.float()
        return (
            recurrent_float
            * torch.rsqrt(
                recurrent_float.square().mean(dim=-1, keepdim=True) + norm_eps
            )
            * norm_weight
            * output_gate.float().sigmoid().unsqueeze(0)
        ).to(torch.bfloat16)

    def run_flashinfer(
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        layer = SimpleNamespace(
            prefix="test.layer",
            kv_cache=(conv_state.transpose(-1, -2), recurrent_state),
            kda_spec_decode_backend="flashinfer",
            decode_conv1d_weight=fused_weight,
            decode_norm_weight=norm_weight,
            gate_lower_bound=-5.0,
            A_log=A_log,
            dt_bias=dt_bias,
            o_norm=SimpleNamespace(eps=norm_eps),
        )
        KimiK3DeltaAttention._forward(
            layer,
            mixed_qkv=x,
            g1=raw_gate,
            g2=output_gate,
            beta=raw_beta,
            core_attn_out=output,
        )
        return output

    expected_conv = clone_strided(conv_seed)
    expected_state = state_seed.clone()
    expected = composed_reference(expected_conv, expected_state)
    actual_conv = clone_strided(conv_seed)
    actual_state = state_seed.clone()
    output = torch.empty_like(expected)
    actual = run_flashinfer(actual_conv, actual_state, output)

    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(actual_conv, expected_conv, atol=0, rtol=0)
    torch.testing.assert_close(actual_state, expected_state, atol=2e-3, rtol=3e-2)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=3e-2)
    assert torch.count_nonzero(actual[:, :7]) > 0
    torch.testing.assert_close(actual_state[0], state_seed[0], atol=0, rtol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run_flashinfer(actual_conv, actual_state, output)

    actual_conv.copy_(conv_seed)
    actual_state.copy_(state_seed)
    query_start_loc.copy_(torch.tensor([0, 6, 10, 10], device=DEVICE))
    num_accepted_tokens.copy_(torch.tensor([3, 2, 1], device=DEVICE))
    expected_conv.copy_(conv_seed)
    expected_state.copy_(state_seed)
    expected = composed_reference(expected_conv, expected_state)
    graph.replay()
    torch.accelerator.synchronize()

    assert captured.data_ptr() == output.data_ptr()
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(actual_conv, expected_conv, atol=0, rtol=0)
    torch.testing.assert_close(actual_state, expected_state, atol=2e-3, rtol=3e-2)


def test_fused_kda_decode_rejects_speculative_conv_state():
    assert not is_fused_kda_decode_supported(
        num_heads=12,
        head_dim=128,
        conv_width=4,
        num_spec=2,
        input_dtype=torch.bfloat16,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=torch.float32,
    )


def _make_kda_prefill_inputs(
    state_dtype: torch.dtype,
    *,
    lower_bound: float,
) -> SimpleNamespace:
    B, T, H, D = 1, 48, 2, 128
    torch.manual_seed(11)
    q, k, v, raw_g = [
        torch.randn(B, T, H, D, dtype=torch.bfloat16, device=DEVICE) for _ in range(4)
    ]
    raw_beta = torch.randn(B, T, H, dtype=torch.bfloat16, device=DEVICE)
    A_log = torch.randn(H, dtype=torch.float32, device=DEVICE) * 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device=DEVICE) * 0.1
    initial_state = torch.randn(2, H, D, D, dtype=torch.float32, device=DEVICE).to(
        state_dtype
    )
    cu_seqlens = torch.tensor([0, 17, T], dtype=torch.int32, device=DEVICE)
    return SimpleNamespace(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        lower_bound=lower_bound,
    )


def _require_kda_prefill_backend(
    backend: str,
    state_dtype: torch.dtype,
    lower_bound: float,
) -> None:
    if backend == "flashinfer":
        supported = is_flashinfer_recurrent_kda_prefill_supported(
            128, torch.bfloat16, state_dtype, lower_bound
        )
    else:
        assert backend == "flashkda"
        supported = is_flashkda_supported(128, torch.bfloat16, state_dtype, lower_bound)
    if not supported:
        pytest.skip(f"{backend} KDA prefill is not supported on this platform")


def _run_kda_prefill_backend(
    backend: str,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lower_bound: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    initial_state = initial_state.clone()
    output = torch.empty_like(v)
    if backend == "flashinfer":
        flashinfer_query_start_loc = cu_seqlens.to(torch.int64)
        seq_order = None
        if q.shape[1] > initial_state.shape[0]:
            seq_order = torch.argsort(
                flashinfer_query_start_loc.diff(), descending=True
            ).to(torch.int32)
        return _flashinfer_kda_prefill(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            initial_state=initial_state,
            cu_seqlens=flashinfer_query_start_loc,
            out=output,
            seq_order=seq_order,
        )

    assert backend == "flashkda"
    import vllm._flashkda_C  # noqa: F401

    final_state = torch.empty_like(initial_state)
    workspace = torch.empty(
        torch.ops._flashkda_C.get_workspace_size(
            q.shape[1], q.shape[2], cu_seqlens.numel() - 1
        ),
        dtype=torch.uint8,
        device=q.device,
    )
    return _flashkda_prefill(
        q=q,
        k=k,
        v=v,
        g=raw_g,
        beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        out=output,
        final_state=final_state,
        workspace=workspace,
    )


def _kda_prefill_reference(
    inputs: SimpleNamespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    gate = inputs.lower_bound * torch.sigmoid(
        inputs.A_log.exp()[None, None, :, None]
        * (inputs.raw_g.float() + inputs.dt_bias[None, None])
    )
    beta = inputs.raw_beta.float().sigmoid()
    q_norm = l2norm_fwd(inputs.q.contiguous())
    k_norm = l2norm_fwd(inputs.k.contiguous())
    expected_outputs = []
    expected_states = []
    for i, (start, end) in enumerate(
        zip(inputs.cu_seqlens[:-1].tolist(), inputs.cu_seqlens[1:].tolist())
    ):
        output, final_state = naive_recurrent_kda(
            q_norm[:, start:end],
            k_norm[:, start:end],
            inputs.v[:, start:end],
            gate[:, start:end],
            beta[:, start:end],
            initial_state=inputs.initial_state[i : i + 1].transpose(-1, -2),
            output_final_state=True,
        )
        assert final_state is not None
        expected_outputs.append(output)
        expected_states.append(final_state)
    return (
        torch.cat(expected_outputs, dim=1),
        torch.cat(expected_states).transpose(-1, -2).contiguous(),
    )


@pytest.mark.parametrize(
    ("backend", "state_dtype"),
    [
        pytest.param("flashkda", torch.float32, id="flashkda"),
        pytest.param("flashinfer", torch.bfloat16, id="flashinfer"),
    ],
)
@torch.inference_mode()
def test_kda_prefill_near_collinear_keys_remain_finite(
    backend: str,
    state_dtype: torch.dtype,
):
    """Guard against unstable inversion of near-collinear key blocks."""
    lower_bound = -5.0
    _require_kda_prefill_backend(backend, state_dtype, lower_bound)

    T, H, D = 16384, 1, 128
    torch.manual_seed(0)
    key = torch.randn(1, 1, H, D, dtype=torch.bfloat16, device=DEVICE)
    qk = key.expand(1, T, H, D).contiguous()
    value_block = torch.randn(1, 16, H, D, dtype=torch.bfloat16, device=DEVICE)
    value = value_block.repeat(1, T // 16, 1, 1)
    raw_gate = torch.full_like(qk, -12.0)
    raw_beta = torch.full((1, T, H), 8.0, dtype=qk.dtype, device=DEVICE)
    A_log = torch.zeros(H, dtype=torch.float32, device=DEVICE)
    dt_bias = torch.zeros(H, D, dtype=torch.float32, device=DEVICE)
    initial_state = torch.zeros(1, H, D, D, dtype=state_dtype, device=DEVICE)
    cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=DEVICE)
    output, final_state = _run_kda_prefill_backend(
        backend,
        q=qk,
        k=qk,
        v=value,
        raw_g=raw_gate,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        lower_bound=lower_bound,
    )

    assert torch.isfinite(output).all()
    assert torch.isfinite(final_state).all()


@pytest.mark.parametrize(
    ("backend", "state_dtype", "tolerance"),
    [
        pytest.param("flashinfer", torch.bfloat16, 0.03, id="flashinfer-bf16"),
        pytest.param("flashkda", torch.bfloat16, 0.03, id="flashkda-bf16"),
        pytest.param("flashkda", torch.float32, 0.01, id="flashkda-fp32"),
    ],
)
@torch.inference_mode()
def test_kda_prefill_correctness(
    backend: str,
    state_dtype: torch.dtype,
    tolerance: float,
):
    lower_bound = -5.0
    _require_kda_prefill_backend(backend, state_dtype, lower_bound)
    inputs = _make_kda_prefill_inputs(state_dtype, lower_bound=lower_bound)
    expected_out, expected_state = _kda_prefill_reference(inputs)
    actual_out, actual_state = _run_kda_prefill_backend(
        backend,
        **vars(inputs),
    )

    assert_close("o", expected_out, actual_out, tolerance)
    assert_close("ht", expected_state, actual_state, tolerance)


@torch.inference_mode()
def test_flashinfer_kda_prefill_breakable_graph_cross_stream():
    if not is_flashinfer_recurrent_kda_prefill_supported(
        128,
        torch.bfloat16,
        torch.bfloat16,
        -5.0,
    ):
        pytest.skip("FlashInfer KDA prefill is not supported on this platform")

    B, T, H, D = 1, 8, 12, 128
    q, k, v, raw_g = [
        torch.randn(B, T, H, D, dtype=torch.bfloat16, device=DEVICE) for _ in range(4)
    ]
    raw_beta = torch.randn(B, T, H, dtype=torch.bfloat16, device=DEVICE)
    initial_state = torch.randn(
        B,
        H,
        D,
        D,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "raw_g": raw_g,
        "raw_beta": raw_beta,
        "A_log": torch.randn(H, dtype=torch.float32, device=DEVICE),
        "dt_bias": torch.randn(H, D, dtype=torch.float32, device=DEVICE),
        "lower_bound": -5.0,
        "initial_state": initial_state,
        "cu_seqlens": torch.tensor([0, T], dtype=torch.int64, device=DEVICE),
        "out": torch.empty_like(q),
        "seq_order": torch.zeros(B, dtype=torch.int32, device=DEVICE),
    }

    capture_stream = torch.Stream(device=DEVICE)
    original_stream = torch.accelerator.current_stream()
    torch.accelerator.set_stream(capture_stream)
    try:
        graph_value = torch.zeros(1, device=DEVICE)
        capture = BreakableCUDAGraphCapture()
        with capture:
            graph_value.add_(1)
            capture.add_eager(lambda: _flashinfer_kda_prefill(**kwargs))
            graph_value.add_(1)
        capture_stream.synchronize()
    finally:
        torch.accelerator.set_stream(original_stream)

    torch.testing.assert_close(graph_value, torch.zeros_like(graph_value))
    capture.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(graph_value, torch.full_like(graph_value, 2))


@pytest.mark.parametrize(
    ("state_dtype", "tolerance"),
    [
        pytest.param(torch.bfloat16, 0.03, id="bf16"),
        pytest.param(torch.float32, 0.01, id="fp32"),
    ],
)
@torch.inference_mode()
def test_flashkda_checkpoint_correctness(state_dtype: torch.dtype, tolerance: float):
    lower_bound = -3.0
    _require_kda_prefill_backend("flashkda", state_dtype, lower_bound)

    import vllm._flashkda_C  # noqa: F401

    inputs = _make_kda_prefill_inputs(state_dtype, lower_bound=lower_bound)
    q, k, v = inputs.q, inputs.k, inputs.v
    raw_g, raw_beta = inputs.raw_g, inputs.raw_beta
    A_log, dt_bias = inputs.A_log, inputs.dt_bias
    initial_state, cu_seqlens = inputs.initial_state, inputs.cu_seqlens
    _, T, H, D = q.shape
    expected_out, expected_state = _kda_prefill_reference(inputs)
    gate = lower_bound * torch.sigmoid(
        A_log.exp()[None, None, :, None] * (raw_g.float() + dt_bias[None, None, :, :])
    )
    beta = raw_beta.float().sigmoid()
    q_norm = l2norm_fwd(q.contiguous())
    k_norm = l2norm_fwd(k.contiguous())
    _, expected_checkpoint = naive_recurrent_kda(
        q_norm[:, :16],
        k_norm[:, :16],
        v[:, :16],
        gate[:, :16],
        beta[:, :16],
        initial_state=initial_state[0:1].transpose(-1, -2),
        output_final_state=True,
    )
    assert expected_checkpoint is not None
    expected_checkpoint = expected_checkpoint.transpose(-1, -2).contiguous()

    workspace = torch.empty(
        torch.ops._flashkda_C.get_workspace_size(T, H, cu_seqlens.numel() - 1),
        dtype=torch.uint8,
        device=DEVICE,
    )
    checkpoint_out = torch.empty_like(v)
    checkpoint_final_state = torch.empty_like(initial_state)
    checkpoint_state = torch.empty_like(initial_state)
    checkpoint_offsets = torch.tensor([16, 31], dtype=torch.int32, device=DEVICE)
    _flashkda_prefill(
        q=q,
        k=k,
        v=v,
        g=raw_g,
        beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        out=checkpoint_out,
        final_state=checkpoint_final_state,
        workspace=workspace,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
    )

    assert_close("checkpoint_o", expected_out, checkpoint_out, tolerance)
    assert_close("checkpoint_ht", expected_state, checkpoint_final_state, tolerance)
    assert_close("checkpoint", expected_checkpoint, checkpoint_state[:1], tolerance)

    conv_state = torch.zeros(2, H * D, 3, dtype=q.dtype, device=DEVICE)
    recurrent_storage = torch.zeros(2, H * D * D + 8, dtype=state_dtype, device=DEVICE)
    recurrent_state = recurrent_storage[:, : H * D * D].view(2, H, D, D)
    conv_input = q[0].flatten(1)
    checkpoint_state_indices = torch.tensor(
        [1, NULL_BLOCK_ID], dtype=torch.int32, device=DEVICE
    )
    FlashKDAPrefillCheckpointExporter().export(
        MambaPrefillCheckpointMetadata(checkpoint_offsets, checkpoint_state_indices),
        raw_qkv=conv_input,
        conv_state=conv_state,
        recurrent_checkpoint=checkpoint_state,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
    )
    torch.testing.assert_close(conv_state[1], q[0, 13:16].flatten(1).transpose(0, 1))
    torch.testing.assert_close(recurrent_state[1], checkpoint_state[0])


def _kda_gate(raw_g, A_log, g_bias, lower_bound):
    return lower_bound * torch.sigmoid(
        A_log.exp()[None, None, :, None] * (raw_g.float() + g_bias[None, None])
    )


def _fla_chunk_kda(*, raw_g, raw_beta, A_log, g_bias, lower_bound, **kwargs):
    # Bailing V3 gates outside the shared FLA entry point.
    return fla_chunk_kda(
        g=_kda_gate(raw_g, A_log, g_bias, lower_bound),
        beta=raw_beta.float().sigmoid(),
        **kwargs,
    )


def _amd_chunk_kda_with_fused_gate(**kwargs):
    # Its tensor descriptors need a scratch allocator off ROCm.
    set_triton_allocator(torch.device(DEVICE))
    return chunk_kda_with_fused_gate_amd(**kwargs)


# Kimi-K3 and Kimi-Linear (NVIDIA), Kimi-Linear (ROCm), Bailing V3.
TRITON_CHECKPOINT_IMPLS: dict[str, Callable[..., tuple[torch.Tensor, torch.Tensor]]] = {
    "kimi_nvidia": chunk_kda_with_fused_gate,
    "kimi_amd": _amd_chunk_kda_with_fused_gate,
    "fla": _fla_chunk_kda,
}


@pytest.mark.parametrize("impl", TRITON_CHECKPOINT_IMPLS)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_triton_kda_checkpoint_correctness(state_dtype: torch.dtype, impl: str):
    """The Triton chunk path stores each row's chunk-aligned checkpoint, leaves
    rows without one untouched, and keeps its output and final state."""
    lower_bound = -3.0
    H, D = 2, 128
    torch.manual_seed(5)
    cu_seqlens_list = [0, 200, 330, 400, 600]
    offsets = [128, 64, 0, 192]
    T, N = cu_seqlens_list[-1], len(offsets)
    q, k, v, raw_g = [
        torch.randn(1, T, H, D, dtype=torch.bfloat16, device=DEVICE) for _ in range(4)
    ]
    raw_beta = torch.randn(1, T, H, dtype=torch.bfloat16, device=DEVICE)
    A_log = torch.randn(H, dtype=torch.float32, device=DEVICE) * 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device=DEVICE) * 0.1
    initial_state = torch.randn(N, H, D, D, dtype=torch.float32, device=DEVICE)
    cu_seqlens = torch.tensor(cu_seqlens_list, dtype=torch.int32, device=DEVICE)

    def run(**checkpoint_kwargs):
        return TRITON_CHECKPOINT_IMPLS[impl](
            q=q,
            k=k,
            v=v.clone(),
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            g_bias=dt_bias,
            lower_bound=lower_bound,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
            **checkpoint_kwargs,
        )

    out, final_state = run()
    checkpoint_state = torch.full(
        (N, H, D, D), float("nan"), dtype=state_dtype, device=DEVICE
    )
    checkpoint_out, checkpoint_final_state = run(
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32, device=DEVICE),
    )
    torch.testing.assert_close(checkpoint_out, out)
    torch.testing.assert_close(checkpoint_final_state, final_state)
    assert checkpoint_state[offsets.index(0)].isnan().all()

    gate = _kda_gate(raw_g, A_log, dt_bias, lower_bound)
    beta = raw_beta.float().sigmoid()
    q_norm = l2norm_fwd(q.contiguous())
    k_norm = l2norm_fwd(k.contiguous())
    for i, offset in enumerate(offsets):
        if offset == 0:
            continue
        tokens = slice(cu_seqlens_list[i], cu_seqlens_list[i] + offset)
        _, expected = naive_recurrent_kda(
            q_norm[:, tokens],
            k_norm[:, tokens],
            v[:, tokens],
            gate[:, tokens],
            beta[:, tokens],
            initial_state=initial_state[i : i + 1].transpose(-1, -2),
            output_final_state=True,
        )
        assert expected is not None
        assert_close(
            f"checkpoint{i}",
            expected[0].transpose(-1, -2).to(state_dtype),
            checkpoint_state[i],
            0.005,
        )


@torch.inference_mode()
def test_flashinfer_kda_checkpoint_correctness():
    """FlashInfer KDA prefill writes 32-aligned checkpoints under seq_order and
    exports them into row-strided conv and recurrent cache pools."""
    lower_bound = -5.0
    H, D, state_dtype = 2, 128, torch.bfloat16
    _require_kda_prefill_backend("flashinfer", state_dtype, lower_bound)
    torch.manual_seed(7)
    query_lens = [1, 200, 50, 260]
    offsets = [0, 96, 0, 128]
    cu_seqlens_list = [0, 1, 201, 251, 511]
    T, N = cu_seqlens_list[-1], len(offsets)
    q, k, v, raw_g = [
        torch.randn(1, T, H, D, dtype=torch.bfloat16, device=DEVICE) for _ in range(4)
    ]
    raw_beta = torch.randn(1, T, H, dtype=torch.bfloat16, device=DEVICE)
    A_log = torch.randn(H, dtype=torch.float32, device=DEVICE) * 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device=DEVICE) * 0.1
    initial_state = torch.randn(N, H, D, D, dtype=state_dtype, device=DEVICE)
    cu_seqlens_i32 = torch.tensor(cu_seqlens_list, dtype=torch.int32, device=DEVICE)
    cu_seqlens_i64 = cu_seqlens_i32.to(torch.int64)
    seq_order = torch.argsort(cu_seqlens_i64.diff(), descending=True).to(torch.int32)

    def run(**ckpt_kwargs):
        return _flashinfer_kda_prefill(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            initial_state=initial_state.clone(),
            cu_seqlens=cu_seqlens_i64,
            out=torch.empty_like(v),
            seq_order=seq_order,
            **ckpt_kwargs,
        )

    out, final_state = run()
    state_indices = torch.tensor(
        [NULL_BLOCK_ID, 1, NULL_BLOCK_ID, 2], dtype=torch.int32, device=DEVICE
    )
    checkpoint = MambaPrefillCheckpointMetadata(
        torch.tensor(offsets, dtype=torch.int32, device=DEVICE),
        state_indices,
        offsets=offsets,
        query_lens=query_lens,
    )
    plan = build_flashinfer_kda_checkpoint_plan(checkpoint, torch.device(DEVICE))
    state_checkpoints = torch.full(
        (plan.num_checkpoints, H, D, D), float("nan"), dtype=state_dtype, device=DEVICE
    )
    ckpt_out, ckpt_final_state = run(
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=plan.cu_starts,
        checkpoint_every_n_tokens=plan.every_n_tokens,
        checkpoint_state_indices=plan.slots,
    )
    # Baseline backend="auto" may route small B*H to small-bh while checkpoints
    # run on the bt16 CuTe DSL kernel, so compare within bf16 kernel tolerance.
    assert_close("o", out, ckpt_out, 0.01)
    assert_close("ht", final_state, ckpt_final_state, 0.01)

    conv_state = torch.zeros(3, H * D, 3, dtype=q.dtype, device=DEVICE)
    recurrent_storage = torch.zeros(3, H * D * D + 8, dtype=state_dtype, device=DEVICE)
    recurrent_state = recurrent_storage[:, : H * D * D].view(3, H, D, D)
    FlashKDAPrefillCheckpointExporter().export(
        checkpoint,
        raw_qkv=q[0].flatten(1),
        conv_state=conv_state,
        recurrent_checkpoint=state_checkpoints,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens_i32,
        recurrent_rows=plan.rows,
    )
    assert torch.count_nonzero(conv_state[0]) == 0
    assert torch.count_nonzero(recurrent_state[0]) == 0

    gate = _kda_gate(raw_g, A_log, dt_bias, lower_bound)
    beta = raw_beta.float().sigmoid()
    q_norm, k_norm = l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous())
    for i, offset in enumerate(offsets):
        if offset == 0:
            continue
        start = cu_seqlens_list[i]
        slot = int(state_indices[i])
        torch.testing.assert_close(
            conv_state[slot], q[0, start + offset - 3 : start + offset].flatten(1).T
        )
        tokens = slice(start, start + offset)
        _, expected = naive_recurrent_kda(
            q_norm[:, tokens],
            k_norm[:, tokens],
            v[:, tokens],
            gate[:, tokens],
            beta[:, tokens],
            initial_state=initial_state[i : i + 1].float().transpose(-1, -2),
            output_final_state=True,
        )
        assert expected is not None
        assert_close(
            f"fi_ckpt{i}",
            expected[0].transpose(-1, -2).to(state_dtype),
            recurrent_state[slot],
            0.03,
        )
