# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for true NO-OP NULL_BLOCK_ID=0 semantics (#63620).

Verifies:
1. Bitwise sentinel immutability of slot 0 (NULL_BLOCK_ID).
2. Hardware MMU verification via mprotect(PROT_NONE) on slot 0 (Linux CPU):
   proves ZERO load and ZERO store to slot 0 (writing the same value back
   would still trigger SIGSEGV).
3. Real-request outputs and final states match pad-free references bit-for-bit.
4. Speculative decode (src, dst) sentinel combinations on GPU Triton kernels.
"""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
    causal_conv1d_fn_cpu,
    causal_conv1d_fn_cpu_dispatch,
)
from vllm.model_executor.layers.mamba.short_conv import ShortConv
from vllm.platforms import CpuArchEnum, current_platform
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

_PROT_NONE = 0x0
_PROT_READ_WRITE = 0x3


def _make_short_conv_layer(
    vllm_config: VllmConfig, prefix: str, dim: int = 16, l_cache: int = 4
) -> ShortConv:
    config = SimpleNamespace(conv_L_cache=l_cache, conv_bias=True)
    with (
        patch(
            "vllm.model_executor.layers.linear.get_tensor_model_parallel_rank",
            return_value=0,
        ),
        patch(
            "vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size",
            return_value=1,
        ),
        patch(
            "vllm.distributed.parallel_state.model_parallel_is_initialized",
            return_value=True,
        ),
        patch(
            "vllm.distributed.parallel_state.get_tp_group",
            return_value=MagicMock(rank_in_group=0),
        ),
        set_current_vllm_config(vllm_config),
    ):
        layer = ShortConv(config=config, dim=dim, layer_idx=0, prefix=prefix)
    layer.to("cpu")
    torch.manual_seed(7)
    for param in layer.parameters():
        torch.nn.init.normal_(param, std=0.25)
    return layer


def _run_short_conv_arm_decode(
    layer: ShortConv,
    vllm_config: VllmConfig,
    prefix: str,
    conv_state: torch.Tensor,
    hidden_states: torch.Tensor,
    state_indices_d: torch.Tensor,
) -> torch.Tensor:
    num_decodes = hidden_states.shape[0]
    attn_metadata = ShortConvAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        num_reqs=num_decodes,
        query_start_loc_p=None,
        has_initial_states_p=None,
        state_indices_tensor_p=torch.empty((0,), dtype=torch.int32),
        state_indices_tensor_d=state_indices_d,
        num_accepted_tokens=None,
        query_start_loc_d=torch.arange(num_decodes + 1, dtype=torch.int32),
        seq_lens=torch.ones(num_decodes, dtype=torch.int32),
    )
    layer.kv_cache = (conv_state,)
    output = torch.zeros_like(hidden_states)
    with (
        patch.object(
            current_platform,
            "get_cpu_architecture",
            return_value=CpuArchEnum.ARM,
        ),
        set_forward_context(
            attn_metadata={prefix: attn_metadata}, vllm_config=vllm_config
        ),
    ):
        layer.forward_native(hidden_states, output)
    return output


def test_short_conv_arm_decode_null_block_noop_and_correctness() -> None:
    """ShortConv ARM decode must leave NULL_BLOCK_ID=0 untouched (even with NaN
    poison) and match pad-free execution bit-for-bit on real slots."""
    vllm_config = VllmConfig(compilation_config=CompilationConfig())
    prefix = "short_conv_arm_noop"
    dim, l_cache = 16, 4
    layer = _make_short_conv_layer(vllm_config, prefix, dim=dim, l_cache=l_cache)

    torch.manual_seed(11)
    base_state = torch.randn((4, l_cache - 1, dim), dtype=torch.float32)
    # Poison slot 0 with NaN: any read from slot 0 contaminates output/state;
    # any write to slot 0 alters sentinel bytes.
    base_state[NULL_BLOCK_ID].fill_(float("nan"))

    hidden_full = torch.randn((4, dim), dtype=torch.float32)
    padded_indices = torch.tensor(
        [1, NULL_BLOCK_ID, 2, NULL_BLOCK_ID], dtype=torch.int32
    )

    state_padded = base_state.clone()
    out_padded = _run_short_conv_arm_decode(
        layer, vllm_config, prefix, state_padded, hidden_full, padded_indices
    )

    # Reference without padding rows: only rows 0 (slot 1) and 2 (slot 2).
    state_ref = base_state.clone()
    ref_hidden = hidden_full[[0, 2]].contiguous()
    ref_indices = torch.tensor([1, 2], dtype=torch.int32)
    out_ref = _run_short_conv_arm_decode(
        layer, vllm_config, prefix, state_ref, ref_hidden, ref_indices
    )

    # Slot 0 must remain bit-exact NaN (never mutated).
    assert torch.isnan(state_padded[NULL_BLOCK_ID]).all()
    # Real slots & outputs must match pad-free reference bit-for-bit.
    torch.testing.assert_close(state_padded[1], state_ref[1], rtol=0, atol=0)
    torch.testing.assert_close(state_padded[2], state_ref[2], rtol=0, atol=0)
    torch.testing.assert_close(out_padded[0], out_ref[0], rtol=0, atol=0)
    torch.testing.assert_close(out_padded[2], out_ref[1], rtol=0, atol=0)
    assert torch.isfinite(out_padded).all()

    # All-padding batch must be a full NO-OP on slot 0.
    state_all_pad = base_state.clone()
    all_pad_idx = torch.tensor([NULL_BLOCK_ID, NULL_BLOCK_ID], dtype=torch.int32)
    out_all_pad = _run_short_conv_arm_decode(
        layer, vllm_config, prefix, state_all_pad, hidden_full[:2], all_pad_idx
    )
    assert torch.isnan(state_all_pad[NULL_BLOCK_ID]).all()
    assert torch.isfinite(out_all_pad).all()


def test_causal_conv1d_fn_cpu_null_block_noop_and_correctness() -> None:
    """causal_conv1d_fn_cpu must treat NULL_BLOCK_ID=0 as NO-OP by default,
    leaving slot 0 untouched and zeroing padded output slices."""
    torch.manual_seed(13)
    dim, width = 16, 4
    state_len = width - 1
    weight = torch.randn((dim, width), dtype=torch.float32)
    bias = torch.randn((dim,), dtype=torch.float32)
    x_full = torch.randn((dim, 9), dtype=torch.float32)  # seqs: len 3, 2(pad), 4
    query_start_loc = torch.tensor([0, 3, 5, 9], dtype=torch.int32)
    cache_indices = torch.tensor([1, NULL_BLOCK_ID, 2], dtype=torch.int32)
    has_initial_state = torch.tensor([True, True, True], dtype=torch.bool)

    base_state = torch.randn((4, dim, state_len), dtype=torch.float32)
    base_state[NULL_BLOCK_ID].fill_(float("nan"))

    state_padded = base_state.clone()
    out_padded = causal_conv1d_fn_cpu(
        x_full,
        weight,
        bias,
        state_padded,
        query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation="silu",
    )

    # Pad-free reference for seq 0 (slot 1) and seq 2 (slot 2).
    x_ref = torch.cat([x_full[:, :3], x_full[:, 5:9]], dim=1)
    qsl_ref = torch.tensor([0, 3, 7], dtype=torch.int32)
    idx_ref = torch.tensor([1, 2], dtype=torch.int32)
    his_ref = torch.tensor([True, True], dtype=torch.bool)
    state_ref = base_state.clone()
    out_ref = causal_conv1d_fn_cpu(
        x_ref,
        weight,
        bias,
        state_ref,
        qsl_ref,
        cache_indices=idx_ref,
        has_initial_state=his_ref,
        activation="silu",
    )

    assert torch.isnan(state_padded[NULL_BLOCK_ID]).all()
    torch.testing.assert_close(state_padded[1], state_ref[1], rtol=0, atol=0)
    torch.testing.assert_close(state_padded[2], state_ref[2], rtol=0, atol=0)
    torch.testing.assert_close(out_padded[:, :3], out_ref[:, :3], rtol=0, atol=0)
    torch.testing.assert_close(out_padded[:, 5:9], out_ref[:, 3:7], rtol=0, atol=0)
    # Padded sequence output must be deterministic zeros (no uninit garbage).
    torch.testing.assert_close(
        out_padded[:, 3:5], torch.zeros((dim, 2), dtype=torch.float32), rtol=0, atol=0
    )


def test_causal_conv1d_fn_cpu_dispatch_threads_null_block_id() -> None:
    """causal_conv1d_fn_cpu_dispatch must pass NULL_BLOCK_ID=0 to the C++
    kernel by default so prefill rows on slot 0 remain a NO-OP."""
    dim, width = 32, 4
    x = torch.randn((dim, 4), dtype=torch.bfloat16)
    weight = torch.randn((dim, width), dtype=torch.bfloat16)
    conv_states = torch.randn((4, width - 1, dim), dtype=torch.bfloat16).transpose(
        -1, -2
    )
    qsl = torch.tensor([0, 2, 4], dtype=torch.int32)
    cache_indices = torch.tensor([1, NULL_BLOCK_ID], dtype=torch.int32)
    seen_pad_slots: list[int] = []

    def fake_fwd_cpu(**kwargs):
        seen_pad_slots.append(kwargs["pad_slot_id"])
        return torch.zeros_like(kwargs["x"])

    with (
        patch(
            "vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d._use_cpp_conv",
            return_value=True,
        ),
        patch(
            "vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d._packed_conv_weight",
            side_effect=lambda w: w,
        ),
        patch(
            "vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d.ops.causal_conv1d_fwd_cpu",
            side_effect=fake_fwd_cpu,
        ),
    ):
        causal_conv1d_fn_cpu_dispatch(x, weight, None, conv_states, qsl, cache_indices)
        causal_conv1d_fn_cpu_dispatch(
            x, weight, None, conv_states, qsl, cache_indices, null_block_id=None
        )
        # Distinct non-negative pad_slot_id + null_block_id falls back safely.
        conv_states_fb = conv_states.clone()
        conv_states_fb[NULL_BLOCK_ID].fill_(float("nan"))
        conv_states_fb[3].fill_(float("nan"))
        causal_conv1d_fn_cpu_dispatch(
            x,
            weight,
            None,
            conv_states_fb,
            qsl,
            torch.tensor([3, NULL_BLOCK_ID], dtype=torch.int32),
            pad_slot_id=3,
        )

    assert seen_pad_slots == [NULL_BLOCK_ID, PAD_SLOT_ID]
    assert torch.isnan(conv_states_fb[NULL_BLOCK_ID]).all()
    assert torch.isnan(conv_states_fb[3]).all()


@pytest.mark.skipif(sys.platform != "linux", reason="mprotect guard requires Linux")
@pytest.mark.parametrize("target", ["short_conv_arm", "causal_conv1d_fn_cpu"])
def test_null_block_mprotect_prot_none_zero_memory_access(target: str) -> None:
    """Hardware MMU proof: placing NULL_BLOCK_ID=0 on a PROT_NONE page ensures
    ANY load or store (even rewriting the same value) triggers SIGSEGV."""
    probe = f"""
import ctypes, mmap, sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import torch
from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import causal_conv1d_fn_cpu
from vllm.model_executor.layers.mamba.short_conv import ShortConv
from vllm.platforms import CpuArchEnum, current_platform
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadata

ps = mmap.PAGESIZE
num_slots = 4
buf = mmap.mmap(-1, num_slots * ps, prot=mmap.PROT_READ | mmap.PROT_WRITE)
raw = torch.frombuffer(buf, dtype=torch.float32)
floats_per_page = ps // 4
libc = ctypes.CDLL("libc.so.6")
base_addr = raw.data_ptr()

if {target!r} == "short_conv_arm":
    dim, l_cache = 16, 4
    # Each slot lives on its own 4KiB page; slot 0 is page 0.
    conv_state = torch.as_strided(
        raw, size=(num_slots, l_cache - 1, dim), stride=(floats_per_page, dim, 1)
    )
    conv_state[1:].normal_()
    assert libc.mprotect(ctypes.c_void_p(base_addr), ps, 0) == 0
    vllm_config = VllmConfig(compilation_config=CompilationConfig())
    prefix = "mmu_guard"
    _lin = "vllm.model_executor.layers.linear"
    _ps = "vllm.distributed.parallel_state"
    with (
        patch(f"{{_lin}}.get_tensor_model_parallel_rank", return_value=0),
        patch(f"{{_lin}}.get_tensor_model_parallel_world_size", return_value=1),
        patch(f"{{_ps}}.model_parallel_is_initialized", return_value=True),
        patch(f"{{_ps}}.get_tp_group", return_value=MagicMock(rank_in_group=0)),
        set_current_vllm_config(vllm_config),
    ):
        cfg = SimpleNamespace(conv_L_cache=l_cache, conv_bias=True)
        layer = ShortConv(config=cfg, dim=dim, layer_idx=0, prefix=prefix)
    layer.to("cpu")
    for p in layer.parameters():
        torch.nn.init.normal_(p, std=0.1)
    layer.kv_cache = (conv_state,)
    hidden = torch.randn((3, dim))
    out = torch.zeros_like(hidden)
    meta = ShortConvAttentionMetadata(
        num_prefills=0, num_prefill_tokens=0, num_decodes=3,
        num_decode_tokens=3, num_reqs=3,
        query_start_loc_p=None, has_initial_states_p=None,
        state_indices_tensor_p=torch.empty((0,), dtype=torch.int32),
        state_indices_tensor_d=torch.tensor([1, 0, 2], dtype=torch.int32),
        num_accepted_tokens=None,
        query_start_loc_d=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        seq_lens=torch.tensor([1, 1, 1], dtype=torch.int32),
    )
    with (
        patch.object(
            current_platform, "get_cpu_architecture", return_value=CpuArchEnum.ARM
        ),
        set_forward_context(attn_metadata={{prefix: meta}}, vllm_config=vllm_config),
    ):
        layer.forward_native(hidden, out)
else:
    dim, width = 16, 4
    state_len = width - 1
    conv_states = torch.as_strided(
        raw, size=(num_slots, dim, state_len), stride=(floats_per_page, state_len, 1)
    )
    conv_states[1:].normal_()
    assert libc.mprotect(ctypes.c_void_p(base_addr), ps, 0) == 0
    x = torch.randn((dim, 6))
    w = torch.randn((dim, width))
    b = torch.randn((dim,))
    causal_conv1d_fn_cpu(
        x, w, b, conv_states,
        query_start_loc=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        cache_indices=torch.tensor([1, 0, 2], dtype=torch.int32),
        has_initial_state=torch.tensor([True, True, True], dtype=torch.bool),
        activation="silu",
    )
# Restore RW before mmap teardown.
libc.mprotect(ctypes.c_void_p(base_addr), ps, 3)
print("MMU_GUARD_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Slot 0 PROT_NONE guard triggered (rc={proc.returncode}): "
        f"stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    )
    assert "MMU_GUARD_OK" in proc.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_gpu_triton_spec_decode_src_dst_sentinel_semantics() -> None:
    """Test all (src, dst) NULL_BLOCK_ID=0 speculative semantics on GPU Triton
    fused_sigmoid_gating_delta_rule_update:
      - (src=0, dst=[0,0]): pad row, zero mutation of slot 0, finite output.
      - (src=1, dst=[2,0]): valid src, trailing null dst -> slot 2 updated,
        slot 0 untouched.
      - (src=0, dst=[3,0]): null src, non-null dst -> request skipped,
        slots 0 & 3 untouched.
      - Real row matches pad-free reference bit-for-bit even with NaN in slot 0.
    """
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    H, HV, K, V = 2, 4, 32, 32
    torch.manual_seed(23)

    # 3 requests in padded batch, each 2 tokens (total T = 6):
    # req 0: src=1 (accepted=1 -> col 0), dst=[1, 0] (trailing null spec slot)
    # req 1: src=0 (pad),                 dst=[0, 0]
    # req 2: src=0 (null src),            dst=[3, 0] (non-null dst untouched)
    num_slots = 5
    state_init = torch.randn((num_slots, HV, V, K), device=device, dtype=torch.float32)
    state_init[NULL_BLOCK_ID].fill_(float("nan"))
    slot3_before = state_init[3].clone()

    A_log = torch.randn((HV,), device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn((HV,), device=device, dtype=torch.float32) * 0.1
    q = torch.randn((1, 6, H, K), device=device, dtype=dtype)
    k = torch.randn((1, 6, H, K), device=device, dtype=dtype)
    v = torch.randn((1, 6, HV, V), device=device, dtype=dtype)
    a = torch.randn((6, HV), device=device, dtype=dtype)
    b = torch.randn((6, HV), device=device, dtype=dtype)
    cu_seqlens = torch.tensor([0, 2, 4, 6], device=device, dtype=torch.int32)
    ssm_indices = torch.tensor(
        [[1, 0], [0, 0], [0, 3]], device=device, dtype=torch.int32
    )
    # req 0 reads col 0 (slot 1), req 1 reads col 0 (slot 0), req 2 reads col 0 (slot 0)
    num_accepted = torch.tensor([1, 1, 1], device=device, dtype=torch.int32)

    state_padded = state_init.clone()
    out_padded, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        initial_state=state_padded,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_indices,
        num_accepted_tokens=num_accepted,
        use_qk_l2norm_in_kernel=True,
    )

    # Pad-free reference for req 0 only (src=1, dst=[1, 0]).
    state_ref = state_init.clone()
    out_ref, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        a=a[:2],
        b=b[:2],
        dt_bias=dt_bias,
        q=q[:, :2],
        k=k[:, :2],
        v=v[:, :2],
        initial_state=state_ref,
        inplace_final_state=True,
        cu_seqlens=torch.tensor([0, 2], device=device, dtype=torch.int32),
        ssm_state_indices=torch.tensor([[1, 0]], device=device, dtype=torch.int32),
        num_accepted_tokens=torch.tensor([1], device=device, dtype=torch.int32),
        use_qk_l2norm_in_kernel=True,
    )

    # 1. Slot 0 bit-exact untouched (NaN preserved).
    assert torch.isnan(state_padded[NULL_BLOCK_ID]).all()
    # 2. Req 2 had src=0, dst=[0, 3]: kernel skips req on src<=0, so slot 3 untouched!
    torch.testing.assert_close(state_padded[3], slot3_before, rtol=0, atol=0)
    # 3. Req 0 real state & output match pad-free reference bit-for-bit.
    torch.testing.assert_close(state_padded[1], state_ref[1], rtol=0, atol=0)
    torch.testing.assert_close(out_padded[:, :2], out_ref, rtol=0, atol=0)
    assert torch.isfinite(out_padded[:, :2]).all()


def test_gdn_ds_conv_state_staging_null_block_noop() -> None:
    """_stage_ds_conv_states/_scatter_ds_conv_states must never load or store
    slot 0 (NULL_BLOCK_ID) when staging DS layout conv states."""
    from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import (
        _scatter_ds_conv_states,
        _stage_ds_conv_states,
    )

    torch.manual_seed(29)
    conv_states = torch.randn((5, 16, 3), dtype=torch.bfloat16)
    conv_states[NULL_BLOCK_ID].fill_(float("nan"))
    indices = torch.tensor([2, NULL_BLOCK_ID, 4, NULL_BLOCK_ID], dtype=torch.int32)

    scratch, staged_indices, valid_indices = _stage_ds_conv_states(conv_states, indices)
    assert staged_indices.tolist() == [0, -1, 1, -1]
    assert valid_indices.tolist() == [2, 4]
    assert torch.isfinite(scratch).all()

    scratch.add_(1.0)
    _scatter_ds_conv_states(conv_states, valid_indices, scratch)
    assert torch.isnan(conv_states[NULL_BLOCK_ID]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_gpu_triton_mamba2_selective_state_update_src_dst_sentinels() -> None:
    """Verify selective_state_update (Mamba2) handles all (src, dst) sentinel
    combinations without touching NULL_BLOCK_ID=0:
      - (src=0, dst=0): full padding row
      - (src=1, dst=0): valid src, null dst (read-only / drop write)
      - (src=0, dst=3): null src, valid dst (skip entirely, slot 3 untouched)
      - (src=2, dst=4): normal update (bit-exact vs pad-free reference)
    """
    from vllm.model_executor.layers.mamba.ops.mamba_ssm import selective_state_update

    device = torch.device("cuda")
    dtype = torch.bfloat16
    nheads, dim, dstate, ngroups = 4, 16, 16, 1
    num_slots = 6
    torch.manual_seed(31)

    state_init = torch.randn(
        (num_slots, nheads, dim, dstate), device=device, dtype=torch.float32
    )
    state_init[NULL_BLOCK_ID].fill_(float("nan"))
    slot1_before = state_init[1].clone()
    slot3_before = state_init[3].clone()

    batch = 4
    x = torch.randn((batch, nheads, dim), device=device, dtype=dtype)
    dt = torch.randn((batch, nheads, dim), device=device, dtype=dtype)
    A = -torch.rand((nheads, dim, dstate), device=device, dtype=torch.float32) - 0.1
    B = torch.randn((batch, ngroups, dstate), device=device, dtype=dtype)
    C = torch.randn((batch, ngroups, dstate), device=device, dtype=dtype)
    D = torch.randn((nheads, dim), device=device, dtype=torch.float32)
    dt_bias = torch.randn((nheads, dim), device=device, dtype=torch.float32)

    src_idx = torch.tensor([0, 1, 0, 2], device=device, dtype=torch.int32)
    dst_idx = torch.tensor([0, 0, 3, 4], device=device, dtype=torch.int32)

    state_padded = state_init.clone()
    out_padded = torch.zeros_like(x)
    selective_state_update(
        state_padded,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        dt_softplus=True,
        state_batch_indices=src_idx,
        dst_state_batch_indices=dst_idx,
        out=out_padded,
    )

    # Pad-free reference for row 3: (src=2, dst=4).
    state_ref = state_init.clone()
    out_ref = torch.zeros_like(x[3:4])
    selective_state_update(
        state_ref,
        x[3:4],
        dt[3:4],
        A,
        B[3:4],
        C[3:4],
        D,
        dt_bias,
        dt_softplus=True,
        state_batch_indices=torch.tensor([2], device=device, dtype=torch.int32),
        dst_state_batch_indices=torch.tensor([4], device=device, dtype=torch.int32),
        out=out_ref,
    )

    assert torch.isnan(state_padded[NULL_BLOCK_ID]).all()
    torch.testing.assert_close(state_padded[1], slot1_before, rtol=0, atol=0)
    torch.testing.assert_close(state_padded[3], slot3_before, rtol=0, atol=0)
    torch.testing.assert_close(state_padded[4], state_ref[4], rtol=0, atol=0)
    torch.testing.assert_close(out_padded[3:4], out_ref, rtol=0, atol=0)
    assert torch.isfinite(out_padded[1]).all()
    assert torch.isfinite(out_padded[3]).all()


_GPU_VMM_SUBPROCESS_SCRIPT = r"""
import ctypes
import sys
import torch
from vllm.utils.extensible_tensor import (
    _VirtualBuffer,
    granule_size,
    uint8_tensor_from_ptr,
)
from vllm.utils.vmm_driver import _MEM_LOCATION_TYPE_DEVICE, _MemAccessDesc

mode = sys.argv[1]
torch.cuda.init()
dev = 0
gran = granule_size(dev)
num_slots = 5
buf = _VirtualBuffer(num_slots * gran, device_index=dev)
try:
    if mode in (
        "positive_control_store_slot0",
        "mamba2_slot0_prot_read",
        "fla_slot0_prot_read",
    ):
        # Map slot 0 [0, gran) with hardware PROT_READ (stores fault with
        # CUDA_ERROR_ILLEGAL_ADDRESS while Triton's base-pointer check passes).
        buf._map_chunk_at(0, gran)
        desc = _MemAccessDesc()
        desc.location.type = _MEM_LOCATION_TYPE_DEVICE
        desc.location.id = dev
        desc.flags = 1  # CU_MEM_ACCESS_FLAGS_PROT_READ
        buf._driver._check(
            buf._driver._fns["set_access"](buf.base_ptr, gran, ctypes.byref(desc), 1)
        )
        # Map live slots 1..4 with PROT_READWRITE.
        buf.ensure_committed_range(gran, num_slots * gran)
    else:
        # Map slot 0 [0, gran) RW (satisfies Triton's base_ptr check), leave
        # slot 1 [gran, 2*gran) COMPLETELY UNMAPPED (catches BOTH loads and
        # stores on GPU MMU), and map slots 2..4 RW.
        buf.ensure_committed_range(0, gran)
        buf.ensure_committed_range(2 * gran, num_slots * gran)

    raw = uint8_tensor_from_ptr(buf.base_ptr, num_slots * gran, dev)

    if mode == "positive_control_store_slot0":
        raw[0] = 1
        torch.cuda.synchronize()
        sys.exit(0)

    if mode == "positive_control_load_unmapped":
        _ = raw.view(torch.float32)[gran // 4].item()
        torch.cuda.synchronize()
        sys.exit(0)

    if mode in ("mamba2_slot0_prot_read", "mamba2_slot1_unmapped"):
        from vllm.model_executor.layers.mamba.ops.mamba_ssm import (
            selective_state_update,
        )

        nheads, dim, dstate, ngroups = 4, 16, 16, 1
        slot_elems = gran // 4
        state = torch.as_strided(
            raw.view(torch.float32),
            size=(num_slots, nheads, dim, dstate),
            stride=(slot_elems, dim * dstate, dstate, 1),
        )
        torch.manual_seed(7)
        if mode == "mamba2_slot0_prot_read":
            null_id = 0
            state[1:].copy_(
                torch.randn((num_slots - 1, nheads, dim, dstate), device="cuda")
            )
            src_idx = torch.tensor([0, 1, 0, 2], device="cuda", dtype=torch.int32)
            dst_idx = torch.tensor([0, 0, 3, 4], device="cuda", dtype=torch.int32)
            live_unchanged = (1, 3)
        else:
            null_id = 1
            state[2:].copy_(
                torch.randn((num_slots - 2, nheads, dim, dstate), device="cuda")
            )
            src_idx = torch.tensor([1, 2, 1, 2], device="cuda", dtype=torch.int32)
            dst_idx = torch.tensor([1, 1, 3, 4], device="cuda", dtype=torch.int32)
            live_unchanged = (2, 3)
        saved = {s: state[s].clone() for s in live_unchanged}

        batch = 4
        dtype = torch.bfloat16
        x = torch.randn((batch, nheads, dim), device="cuda", dtype=dtype)
        dt = torch.randn((batch, nheads, dim), device="cuda", dtype=dtype)
        A = -torch.rand((nheads, dim, dstate), device="cuda") - 0.1
        B = torch.randn((batch, ngroups, dstate), device="cuda", dtype=dtype)
        C = torch.randn((batch, ngroups, dstate), device="cuda", dtype=dtype)
        D = torch.randn((nheads, dim), device="cuda")
        dt_bias = torch.randn((nheads, dim), device="cuda")
        out = torch.zeros_like(x)
        selective_state_update(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            dt_softplus=True,
            state_batch_indices=src_idx,
            dst_state_batch_indices=dst_idx,
            null_block_id=null_id,
            out=out,
        )
        torch.cuda.synchronize()
        for s, ref in saved.items():
            assert torch.equal(state[s], ref)
        assert torch.isfinite(out).all()
        print(f"VMM_OK {mode}")
    elif mode == "fla_slot0_prot_read":
        from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
            fused_sigmoid_gating_delta_rule_update,
        )

        hv, hk, dk, dv = 4, 2, 32, 32
        slot_elems = gran // 4
        state = torch.as_strided(
            raw.view(torch.float32),
            size=(num_slots, hv, dv, dk),
            stride=(slot_elems, dv * dk, dk, 1),
        )
        torch.manual_seed(9)
        state[1:].copy_(torch.randn((num_slots - 1, hv, dv, dk), device="cuda"))
        slot3_before = state[3].clone()

        dtype = torch.bfloat16
        A_log = torch.randn(hv, device="cuda") * 0.1
        dt_bias = torch.randn(hv, device="cuda") * 0.1
        q = torch.randn((1, 6, hk, dk), device="cuda", dtype=dtype)
        k = torch.randn((1, 6, hk, dk), device="cuda", dtype=dtype)
        v = torch.randn((1, 6, hv, dv), device="cuda", dtype=dtype)
        a = torch.randn((6, hv), device="cuda", dtype=dtype)
        b = torch.randn((6, hv), device="cuda", dtype=dtype)
        ssm_indices = torch.tensor(
            [[1, 0], [0, 0], [0, 3]], device="cuda", dtype=torch.int32
        )
        cu = torch.tensor([0, 2, 4, 6], device="cuda", dtype=torch.int32)
        num_accepted = torch.tensor([1, 1, 1], device="cuda", dtype=torch.int32)
        out, _ = fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            initial_state=state,
            inplace_final_state=True,
            cu_seqlens=cu,
            ssm_state_indices=ssm_indices,
            num_accepted_tokens=num_accepted,
            use_qk_l2norm_in_kernel=True,
        )
        torch.cuda.synchronize()
        assert torch.equal(state[3], slot3_before)
        assert torch.isfinite(out[:, :2]).all()
        print("VMM_OK fla_slot0_prot_read")
    else:
        raise ValueError(mode)
finally:
    buf.free()
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_vmm_unmapped_null_block_zero_access() -> None:
    """Hardware GPU MMU proof via CUDA VMM:
      1. Mapping slot 0 (NULL_BLOCK_ID) with CU_MEM_ACCESS_FLAGS_PROT_READ
         faults on any store (including rewriting the same value).
      2. Leaving null_block_id=1 completely unmapped in the GPU page table
         faults on both loads and stores.
    Verifies both positive controls fault on hardware and both Mamba2
    selective_state_update and FLA fused_sigmoid_gating_delta_rule_update pass."""
    from vllm.utils.vmm_driver import get_vmm_driver

    reason = get_vmm_driver().unusable_runtime_reason(0)
    if reason is not None:
        pytest.skip(f"CUDA VMM unavailable: {reason}")

    for ctrl_mode in ("positive_control_store_slot0", "positive_control_load_unmapped"):
        ctrl = subprocess.run(
            [sys.executable, "-c", _GPU_VMM_SUBPROCESS_SCRIPT, ctrl_mode],
            capture_output=True,
            text=True,
        )
        assert ctrl.returncode != 0, (
            f"Expected hardware CUDA illegal memory access for {ctrl_mode}"
        )

    for mode in (
        "mamba2_slot0_prot_read",
        "mamba2_slot1_unmapped",
        "fla_slot0_prot_read",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", _GPU_VMM_SUBPROCESS_SCRIPT, mode],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"GPU VMM zero-access check failed for {mode}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
