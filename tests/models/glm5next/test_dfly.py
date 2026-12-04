# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused unit and kernel tests for GLM-5.3-Flash DFly2 support."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from vllm.models.glm5next.common.dfly_config import (
    GLM53_DFLY_ARCHITECTURE,
    Glm5NextDFlyConfig,
    Glm5NextDFlySpeculatorConfig,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    get_method_config_class,
)


def _draft_hf(**overrides) -> SimpleNamespace:
    cfg = dict(
        architectures=[GLM53_DFLY_ARCHITECTURE],
        model_type="glm5_next_text",
        vocab_size=154880,
        hidden_size=4096,
        num_hidden_layers=3,
        num_attention_heads=64,
        kv_lora_rank=512,
        qk_nope_head_dim=256,
        qk_rope_head_dim=0,
        v_head_dim=256,
        mla_use_nope=True,
        mhc=True,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        rms_norm_eps=1e-5,
        index_topk=2048,
        index_kpool=4,
        dflash_config={
            "block_size": 6,
            "mask_token_id": 154821,
            "causal": True,
            "target_kv_layers": [35, 39, 43],
            "target_index_topk": 2048,
            "mtp_fusion": "slot0",
            "hidden_correction": {
                "intermediate_size": 4096,
                "attentive": {
                    "source_layer": -1,
                    "block_mode": "gated",
                    "block_kv_in": "hidden_embed",
                },
            },
        },
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


def _make_spec(**overrides) -> SimpleNamespace:
    draft_hf = overrides.pop("draft_hf", None) or _draft_hf()
    layer_types = [
        "deepseek_sparse_attention" if i % 4 == 3 else "linear_attention"
        for i in range(45)
    ]
    target_hf = SimpleNamespace(
        model_type="glm5_next_text",
        vocab_size=154880,
        hidden_size=4096,
        num_hidden_layers=45,
        num_attention_heads=64,
        kv_lora_rank=512,
        qk_nope_head_dim=256,
        qk_rope_head_dim=0,
        v_head_dim=256,
        mla_use_nope=True,
        index_topk=2048,
        index_kpool=4,
        layer_types=layer_types,
    )
    parallel = SimpleNamespace(
        tensor_parallel_size=overrides.pop("tp", 4),
        pipeline_parallel_size=overrides.pop("pp", 1),
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    base = dict(
        custom_method=None,
        method="dfly",
        model="AngelSlim/GLM-5.3-Flash-DFly2-B6",
        num_speculative_tokens=None,
        target_model_config=SimpleNamespace(
            model="zai-org/GLM-5.3-Flash",
            hf_config=target_hf,
            hf_text_config=target_hf,
            dtype=torch.bfloat16,
        ),
        draft_model_config=SimpleNamespace(
            model="AngelSlim/GLM-5.3-Flash-DFly2-B6",
            architectures=list(draft_hf.architectures),
            hf_config=draft_hf,
            hf_text_config=draft_hf,
        ),
        target_parallel_config=parallel,
        draft_tensor_parallel_size=None,
        kv_cache_dtype=None,
        attention_backend=None,
        enable_adaptive_verification=False,
        rejection_sample_method="standard",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_dfly_config_and_speculator_registration():
    cfg = Glm5NextDFlyConfig.from_hf_config(_draft_hf())
    assert cfg.block_size == 6
    assert cfg.mask_token_id == 154821
    assert cfg.target_kv_layers == (35, 39, 43)
    assert cfg.attentive_source_layer == 2

    spec = _make_spec()
    assert get_method_config_class(spec) is Glm5NextDFlySpeculatorConfig
    Glm5NextDFlySpeculatorConfig.adapt_draft_model_config(spec)
    Glm5NextDFlySpeculatorConfig.resolve_num_speculative_tokens(spec)
    assert spec.num_speculative_tokens == 5
    Glm5NextDFlySpeculatorConfig.apply_options(spec)

    # Newer Transformers versions alias `deepseek_sparse_attention` as
    # `indexed_attention`.
    alias_spec = _make_spec()
    alias_spec.target_model_config.hf_text_config.layer_types = [
        "indexed_attention" if i % 4 == 3 else "linear_attention" for i in range(45)
    ]
    Glm5NextDFlySpeculatorConfig.adapt_draft_model_config(alias_spec)


def test_dfly_config_rejects_invalid_settings():
    bad_dflash = _draft_hf()
    bad_dflash.dflash_config = deepcopy(bad_dflash.dflash_config)
    bad_dflash.dflash_config["mtp_fusion"] = "slot1"
    with pytest.raises(ValueError, match="slot0"):
        Glm5NextDFlyConfig.from_hf_config(bad_dflash)

    non_dsa = _draft_hf()
    non_dsa.dflash_config = deepcopy(non_dsa.dflash_config)
    non_dsa.dflash_config["target_kv_layers"] = [34, 39, 43]
    with pytest.raises(ValueError, match="deepseek_sparse_attention"):
        Glm5NextDFlySpeculatorConfig.adapt_draft_model_config(
            _make_spec(draft_hf=non_dsa)
        )

    with pytest.raises(ValueError, match="pipeline_parallel_size=1"):
        Glm5NextDFlySpeculatorConfig.adapt_draft_model_config(_make_spec(pp=2))
    with pytest.raises(ValueError, match="same TP size"):
        Glm5NextDFlySpeculatorConfig.adapt_draft_model_config(
            _make_spec(tp=4, draft_tensor_parallel_size=1)
        )
    with pytest.raises(ValueError, match="MLA KV cache"):
        Glm5NextDFlySpeculatorConfig.apply_options(_make_spec(kv_cache_dtype="int8"))

    from vllm._aiter_ops import rocm_aiter_ops

    raw = {"NUM_KSPLIT": 5, "TILE_K": 128}
    assert rocm_aiter_ops._sanitize_mhc_delayed_rmsnorm_config(raw, 5120) is None
    adjusted = rocm_aiter_ops._sanitize_mhc_delayed_rmsnorm_config(raw, 4096)
    assert adjusted == {"NUM_KSPLIT": 4, "TILE_K": 128}
    assert raw["NUM_KSPLIT"] == 5  # original table entry must not be mutated


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="CUDA or ROCm required for Triton kernel",
)
@pytest.mark.parametrize("padded_batch", [1, 4])
def test_build_acorr_context_indices(padded_batch: int):
    from vllm.models.glm5next.common.dfly_speculator import (
        build_acorr_context_indices,
    )

    device = torch.device("cuda")
    width, local_window, out_width = 8, 2, 128
    snapshot = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 5, 10, 15, 20, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1],
            [0, 1, 2, -1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    active = torch.tensor([True, True, True, False], device=device)[:padded_batch]
    source_rows = torch.arange(padded_batch, dtype=torch.int64, device=device)
    anchors = torch.tensor([8, 18, 0, 5], dtype=torch.int64, device=device)[
        :padded_batch
    ]

    out = torch.full((padded_batch, out_width), -7, dtype=torch.int32, device=device)
    alive = torch.zeros(padded_batch, dtype=torch.bool, device=device)
    seq_lens = torch.zeros(padded_batch, dtype=torch.int32, device=device)
    qsl = torch.full((padded_batch + 1,), -7, dtype=torch.int32, device=device)
    positions = torch.full((padded_batch,), -7, dtype=torch.int64, device=device)

    build_acorr_context_indices(
        out=out,
        alive=alive,
        seq_lens=seq_lens,
        query_start_loc=qsl,
        positions=positions,
        snapshot=snapshot,
        active=active,
        source_rows=source_rows,
        anchors=anchors,
        target_history_width=width,
        local_window=local_window,
        padded_batch=padded_batch,
    )

    expected = torch.full(
        (padded_batch, out_width), -1, dtype=torch.int32, device=device
    )
    for b in range(padded_batch):
        if not active[b]:
            continue
        a = int(anchors[b].item())
        w_start = a - local_window
        hist = snapshot[source_rows[b], :width]
        expected[b, :width] = torch.where((hist >= 0) & (hist < w_start), hist, -1)
        win = torch.arange(local_window, device=device, dtype=torch.int32) + w_start
        expected[b, width : width + local_window] = win.clamp(min=-1)

    expected_alive = active & (expected >= 0).any(dim=-1)
    torch.testing.assert_close(out, expected)
    assert alive.tolist() == expected_alive.tolist()
    assert seq_lens.tolist() == [
        int(anchors[b].item()) if expected_alive[b] else 1 for b in range(padded_batch)
    ]
    assert positions.tolist() == [
        int(anchors[b].item()) if expected_alive[b] else 0 for b in range(padded_batch)
    ]
    assert qsl.tolist() == list(range(padded_batch + 1))


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="CUDA or ROCm required for Triton kernel",
)
def test_rocm_compact_req_index_to_global_index():
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        triton_compact_req_index_to_global_index,
    )

    device = torch.device("cuda")
    block_size, block_stride, width = 16, 16, 2176
    req_id = torch.tensor([0, 1, 0], dtype=torch.int32, device=device)
    block_table = torch.tensor(
        [[3, 7, 2, 9], [5, 1, 8, 4]], dtype=torch.int32, device=device
    )
    token_indices = torch.full((3, width), -1, dtype=torch.int32, device=device)
    # Row 0: short history followed by -1 holes and trailing causal draft slots.
    token_indices[0, :3] = torch.tensor([0, 17, 33], dtype=torch.int32, device=device)
    token_indices[0, 2051:2054] = torch.tensor(
        [48, 49, 50], dtype=torch.int32, device=device
    )
    # Row 1: empty (inactive padding row).
    # Row 2: spans multiple BLOCK_N=1024 tiles including an out-of-bounds entry.
    token_indices[2, 5] = 15
    token_indices[2, 1500] = 32
    token_indices[2, 2170] = 63
    token_indices[2, 2171] = 64  # out-of-bounds (>= 4 * 16)

    cu_seqlens = torch.full((4,), -7, dtype=torch.int32, device=device)
    paged_kv = torch.full((3 * width,), -7, dtype=torch.int32, device=device)
    triton_compact_req_index_to_global_index(
        req_id,
        block_table,
        token_indices,
        cu_seqlens,
        paged_kv,
        BLOCK_STRIDE_ROWS=block_stride,
        BLOCK_SIZE=block_size,
    )

    assert cu_seqlens.tolist() == [0, 6, 6, 9]
    expected_row0 = [
        3 * 16 + 0,
        7 * 16 + 1,
        2 * 16 + 1,
        9 * 16 + 0,
        9 * 16 + 1,
        9 * 16 + 2,
    ]
    expected_row2 = [3 * 16 + 15, 2 * 16 + 0, 9 * 16 + 15]
    assert paged_kv[:6].tolist() == expected_row0
    assert paged_kv[6:9].tolist() == expected_row2
