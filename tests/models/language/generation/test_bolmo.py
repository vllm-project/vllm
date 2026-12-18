# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Bolmo mLSTM kernels, GPU reverse trie, and config registration."""

import pytest
import torch

from vllm.models.bolmo.configs import BolmoConfig
from vllm.models.bolmo.ops import (
    GPUReverseTrie,
    fused_mlstm_step_norm_gate,
    mlstm_sequence_scan,
    mlstm_varlen_sequence_scan,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Bolmo Triton kernels"
)


def test_bolmo_config_defaults() -> None:
    cfg = BolmoConfig()
    assert cfg.model_type == "bolmo"
    assert cfg.vocab_size == 520
    assert cfg.num_key_value_heads == cfg.num_attention_heads


def test_mlstm_step_seq_and_varlen_parity() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    num_heads, dh_qk, dh_v = 4, 32, 64
    seq_len = 12
    proj_dim = num_heads * (2 * dh_qk + 2 * dh_v + 2)
    proj = torch.randn((seq_len, proj_dim), device=device, dtype=torch.bfloat16) * 0.25
    norm_w = torch.randn((num_heads * dh_v,), device=device, dtype=torch.bfloat16)

    c_pool = torch.zeros(
        (4, num_heads, dh_qk, dh_v), device=device, dtype=torch.float32
    )
    n_pool = torch.zeros((4, num_heads, dh_qk), device=device, dtype=torch.float32)
    m_pool = torch.zeros((4, num_heads), device=device, dtype=torch.float32)

    # 1. Single-sequence scan on slot 0
    seq_out = mlstm_sequence_scan(
        proj,
        slot_id=0,
        mat_c_pool=c_pool,
        vec_n_pool=n_pool,
        sca_m_pool=m_pool,
        norm_weight=norm_w,
        num_heads=num_heads,
        dh_qk=dh_qk,
        dh_v=dh_v,
        reset_first_step=True,
    )

    # 2. Step-by-step fused decode kernel on slot 1 must match sequence scan
    s1 = torch.tensor([1], device=device, dtype=torch.int32)
    step_outs = []
    for t in range(seq_len):
        step_outs.append(
            fused_mlstm_step_norm_gate(
                s1,
                proj[t : t + 1],
                c_pool,
                n_pool,
                m_pool,
                norm_w,
                num_heads,
                dh_qk,
                dh_v,
            )
        )
    step_cat = torch.cat(step_outs, dim=0)
    torch.testing.assert_close(step_cat, seq_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(c_pool[1], c_pool[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(n_pool[1], n_pool[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(m_pool[1], m_pool[0], atol=2e-2, rtol=2e-2)

    # 3. Packed varlen scan over two independent slices [0:5] and [5:12]
    cu_seqlens = torch.tensor([0, 5, 12], device=device, dtype=torch.int32)
    slot_ids = torch.tensor([2, 3], device=device, dtype=torch.int32)
    reset_flags = torch.tensor([1, 1], device=device, dtype=torch.int32)
    vl_out = mlstm_varlen_sequence_scan(
        proj,
        cu_seqlens,
        slot_ids,
        reset_flags,
        c_pool,
        n_pool,
        m_pool,
        norm_w,
        num_heads,
        dh_qk,
        dh_v,
    )
    # First slice [0:5] starts from zero state and must match seq_out[:5].
    torch.testing.assert_close(vl_out[:5], seq_out[:5], atol=2e-2, rtol=2e-2)

    # Second slice [5:12] starts from zero state and must match a fresh single scan.
    c_ref = torch.zeros_like(c_pool[:1])
    n_ref = torch.zeros_like(n_pool[:1])
    m_ref = torch.zeros_like(m_pool[:1])
    ref_second = mlstm_sequence_scan(
        proj[5:],
        slot_id=0,
        mat_c_pool=c_ref,
        vec_n_pool=n_ref,
        sca_m_pool=m_ref,
        norm_weight=norm_w,
        num_heads=num_heads,
        dh_qk=dh_qk,
        dh_v=dh_v,
        reset_first_step=True,
    )
    torch.testing.assert_close(vl_out[5:], ref_second, atol=2e-2, rtol=2e-2)


def test_gpu_reverse_trie_step_and_prefill_parity() -> None:
    device = torch.device("cuda")
    # Reverse byte trie mapping reversed suffixes to subword IDs:
    # b"a" -> 5, b"ab" -> 10, b"abc" -> 11
    a, b, c = ord("a") + 4, ord("b") + 4, ord("c") + 4
    byte_trie = {
        a: {-1: 5},
        b: {a: {-1: 10}},
        c: {b: {a: {-1: 11}}},
    }
    trie = GPUReverseTrie(
        byte_trie=byte_trie,
        byte_vocab_size=260,
        bpe_token_end_id=3,
        max_slots=4,
        max_token_bytes=8,
        device=device,
    )
    seq = torch.tensor([[a, b, c]], device=device, dtype=torch.int32)
    prefill_ids = trie.expand_prefill(seq)[0]
    assert prefill_ids.tolist() == [5, 10, 11]

    # Step-by-step decode expansion on slot 0 must match prefill bit-for-bit.
    trie.reset_slot(0)
    slots = torch.tensor([0], device=device, dtype=torch.int32)
    stepped = [
        int(trie.step_expand(slots, seq[0, idx : idx + 1]).item()) for idx in range(3)
    ]
    assert stepped == prefill_ids.tolist()
