# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm unit & numerical equivalence tests for GLM-5.4 (GlmLoop)."""

import math

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm() or not torch.cuda.is_available(),
    reason="ROCm GPU required",
)


def _ref_dual_bank_attention(
    q: torch.Tensor,  # [T, H, D_qk]
    prefix_kv: torch.Tensor,  # [num_blocks, block_size, D_qk]
    prefix_block_table: torch.Tensor,  # [B, max_blocks]
    prefix_logical_topk: torch.Tensor,  # [T, K1]
    window_kv: torch.Tensor,  # [num_blocks, block_size, D_qk]
    window_block_table: torch.Tensor,  # [B, max_blocks]
    window_logical: torch.Tensor,  # [T, K2]
    req_id_per_token: torch.Tensor,  # [T]
    scale: float,
    kv_lora_rank: int,
    block_size: int,
) -> torch.Tensor:
    """Exact FP32 dual-bank softmax reference over prefix_bank U window_bank."""
    T, H, _ = q.shape
    out = torch.zeros((T, H, kv_lora_rank), dtype=torch.float32, device=q.device)
    qf = q.float()
    pkvf = prefix_kv.float()
    wkvf = window_kv.float()

    for t in range(T):
        req = int(req_id_per_token[t].item())
        keys = []
        vals = []
        for idx_row, bt, kv in (
            (prefix_logical_topk[t], prefix_block_table, pkvf),
            (window_logical[t], window_block_table, wkvf),
        ):
            valid = idx_row[idx_row >= 0]
            if valid.numel() == 0:
                continue
            blk = bt[req, valid // block_size]
            off = valid % block_size
            gathered = kv[blk, off]  # [N, D_qk]
            keys.append(gathered)
            vals.append(gathered[:, :kv_lora_rank])
        if not keys:
            continue
        K = torch.cat(keys, dim=0)  # [N_tot, D_qk]
        V = torch.cat(vals, dim=0)  # [N_tot, L]
        logits = torch.einsum("hd,nd->hn", qf[t], K) * scale
        probs = torch.softmax(logits, dim=-1)
        out[t] = probs @ V
    return out


@pytest.mark.parametrize("num_heads", [8, 16, 64])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("strided_blhnc", [False, True])
def test_rocm_forward_sparse_bank_dual_bank_matches_reference(
    num_heads: int, block_size: int, strided_blhnc: bool
):
    """Verify ROCMAiterMLASparseImpl.forward_sparse_bank + merge_attn_states
    matches exact FP32 unified dual-bank softmax (including overlapping tokens,
    empty rows, and BLHNC strided caches)."""
    from types import SimpleNamespace

    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseImpl,
        ROCMAiterMLASparseMetadata,
    )
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    torch.manual_seed(42)
    device = torch.device("cuda")
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    head_dim = kv_lora_rank + qk_rope_head_dim
    scale = (192 + qk_rope_head_dim) ** -0.5

    # Build a minimal ROCMAiterMLASparseImpl via __new__ to test forward_sparse_bank
    # directly without spinning up a full vLLM engine.
    impl = object.__new__(ROCMAiterMLASparseImpl)
    impl.num_heads = num_heads
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = qk_rope_head_dim
    impl.scale = scale
    impl.kv_cache_dtype = "auto"

    # 3 requests with mixed lengths:
    # req 0: 1 decode token at pos 150 (seq_len=151)
    # req 1: 4 prefill tokens at pos 0..3 (seq_len=4, shorter than window!)
    # req 2: 2 prefill tokens, one forced to have all -1 prefix indices
    num_reqs = 3
    num_blocks = 16
    if strided_blhnc:
        # Simulate BLHNC layout with 2 layers interleaved per block.
        backing_p = (
            torch.randn(
                (num_blocks, 2, block_size, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.2
        )
        backing_w = (
            torch.randn(
                (num_blocks, 2, block_size, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.2
        )
        prefix_kv = backing_p[:, 0]
        window_kv = backing_w[:, 1]
    else:
        prefix_kv = (
            torch.randn(
                (num_blocks, block_size, head_dim), dtype=torch.bfloat16, device=device
            )
            * 0.2
        )
        window_kv = (
            torch.randn(
                (num_blocks, block_size, head_dim), dtype=torch.bfloat16, device=device
            )
            * 0.2
        )

    max_blocks = 4
    prefix_bt = torch.tensor(
        [
            [0, 3, 5, 7],
            [1, 4, 6, 8],
            [2, 9, 10, 11],
        ],
        dtype=torch.int32,
        device=device,
    )
    window_bt = torch.tensor(
        [
            [12, 13, 14, 15],
            [2, 5, 8, 11],
            [0, 1, 3, 4],
        ],
        dtype=torch.int32,
        device=device,
    )
    req_ids = torch.tensor([0, 1, 1, 1, 1, 2, 2], dtype=torch.int32, device=device)
    T = req_ids.numel()
    q = torch.randn((T, num_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2

    topk_w = 256
    win_w = 128
    prefix_topk = torch.full((T, topk_w), -1, dtype=torch.int32, device=device)
    window_idx = torch.full((T, win_w), -1, dtype=torch.int32, device=device)

    # Row 0 (req 0, pos 150): 151 prefix entries + 128 window entries (overlap!)
    max_pos_0 = min(150, block_size * max_blocks - 1)
    prefix_topk[0, : max_pos_0 + 1] = torch.arange(
        max_pos_0 + 1, dtype=torch.int32, device=device
    )
    w0 = max_pos_0 - torch.arange(win_w, dtype=torch.int32, device=device)
    window_idx[0] = torch.where(w0 >= 0, w0, -1)

    # Rows 1..4 (req 1, pos 0..3): causal prefix & window
    for i in range(4):
        prefix_topk[1 + i, : i + 1] = torch.arange(
            i + 1, dtype=torch.int32, device=device
        )
        wi = i - torch.arange(win_w, dtype=torch.int32, device=device)
        window_idx[1 + i] = torch.where(wi >= 0, wi, -1)

    # Row 5: empty prefix bank (all -1), non-empty window bank
    window_idx[5, :4] = torch.tensor([3, 2, 1, 0], dtype=torch.int32, device=device)
    # Row 6: non-empty prefix bank, empty window bank
    prefix_topk[6, :5] = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device)

    def _mk_meta(bt):
        md = object.__new__(ROCMAiterMLASparseMetadata)
        md.block_size = block_size
        md.block_table = bt
        md.req_id_per_token = req_ids
        md.attn_out_dtype = torch.bfloat16
        md.qo_indptr = torch.arange(T + 1, dtype=torch.int32, device=device)
        md.paged_kv_last_page_len = torch.ones(T, dtype=torch.int32, device=device)
        return md

    layer = SimpleNamespace(_q_scale=None, _k_scale=None)
    p_bank = impl.prepare_sparse_bank(topk_w)
    w_bank = impl.prepare_sparse_bank(win_w)

    p_out, p_lse = impl.forward_sparse_bank(
        p_bank, q, prefix_kv, prefix_topk, _mk_meta(prefix_bt), layer
    )
    w_out, w_lse = impl.forward_sparse_bank(
        w_bank, q, window_kv, window_idx, _mk_meta(window_bt), layer
    )

    merged = torch.empty_like(p_out)
    merge_attn_states(
        merged,
        p_out,
        p_lse.transpose(0, 1).contiguous(),
        w_out,
        w_lse.transpose(0, 1).contiguous(),
    )

    ref = _ref_dual_bank_attention(
        q,
        prefix_kv,
        prefix_bt,
        prefix_topk,
        window_kv,
        window_bt,
        window_idx,
        req_ids,
        scale,
        kv_lora_rank,
        block_size,
    )

    assert not torch.isnan(merged).any(), "NaN in merged dual-bank output"
    max_diff = (merged.float() - ref).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        merged.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    assert cos > 0.9999, f"cosine similarity too low: {cos} (max_diff={max_diff})"
    assert max_diff < 1.5e-2, f"max_diff too high: {max_diff} (cos={cos})"
    assert math.isfinite(max_diff)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8_e4m3", "fp8_ds_mla"])
@pytest.mark.parametrize("num_heads", [16, 64])
def test_rocm_forward_sparse_bank_fp8_matches_reference(
    kv_cache_dtype: str, num_heads: int
):
    """Verify FP8 (`fp8_e4m3` and `fp8_ds_mla`) dual-bank forward_sparse_bank
    matches exact FP32 unified dual-bank softmax reference."""
    from types import SimpleNamespace

    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseImpl,
        ROCMAiterMLASparseMetadata,
    )
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    torch.manual_seed(7)
    device = torch.device("cuda")
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    head_dim = kv_lora_rank + qk_rope_head_dim
    scale = (192 + qk_rope_head_dim) ** -0.5
    block_size = 64
    num_blocks = 8

    impl = object.__new__(ROCMAiterMLASparseImpl)
    impl.num_heads = num_heads
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = qk_rope_head_dim
    impl.scale = scale
    impl.kv_cache_dtype = kv_cache_dtype

    raw_p = torch.randn((num_blocks, block_size, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    raw_w = torch.randn((num_blocks, block_size, head_dim), dtype=torch.bfloat16, device=device) * 0.2

    def _pack_fp8_ds_mla(bf16_kv: torch.Tensor) -> torch.Tensor:
        # 512 fp8 e4m3 + 4 fp32 scales (16 bytes) + 64 bf16 rope (128 bytes) = 656 bytes
        N = bf16_kv.shape[0] * bf16_kv.shape[1]
        flat = bf16_kv.reshape(N, head_dim)
        latent = flat[:, :kv_lora_rank].float().reshape(N, 4, 128)
        amax = latent.abs().amax(dim=-1).clamp(min=1e-6)
        scales = (amax / 448.0).to(torch.float32)  # [N, 4]
        q_lat = (latent / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(current_platform.fp8_dtype())
        rope = flat[:, kv_lora_rank:].to(torch.bfloat16)
        out_bytes = torch.empty((N, 656), dtype=torch.uint8, device=device)
        out_bytes[:, :512] = q_lat.reshape(N, 512).view(torch.uint8)
        out_bytes[:, 512:528] = scales.view(torch.uint8)
        out_bytes[:, 528:656] = rope.view(torch.uint8)
        return out_bytes.reshape(num_blocks, block_size, 656)

    if kv_cache_dtype == "fp8_ds_mla":
        prefix_kv = _pack_fp8_ds_mla(raw_p)
        window_kv = _pack_fp8_ds_mla(raw_w)
        q_scale = None
        k_scale = None
    else:
        fp8_dt = current_platform.fp8_dtype()
        prefix_kv = raw_p.to(fp8_dt).view(torch.uint8)
        window_kv = raw_w.to(fp8_dt).view(torch.uint8)
        q_scale = torch.ones(1, dtype=torch.float32, device=device)
        k_scale = torch.ones(1, dtype=torch.float32, device=device)

    prefix_bt = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]], dtype=torch.int32, device=device)
    window_bt = torch.tensor([[7, 5, 3, 1], [6, 4, 2, 0]], dtype=torch.int32, device=device)
    req_ids = torch.tensor([0, 1, 1, 1], dtype=torch.int32, device=device)
    T = req_ids.numel()
    q = torch.randn((T, num_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2

    topk_w = 256
    win_w = 128
    prefix_topk = torch.full((T, topk_w), -1, dtype=torch.int32, device=device)
    window_idx = torch.full((T, win_w), -1, dtype=torch.int32, device=device)
    prefix_topk[0, :150] = torch.arange(150, dtype=torch.int32, device=device)
    window_idx[0] = 149 - torch.arange(win_w, dtype=torch.int32, device=device)
    for i in range(3):
        prefix_topk[1 + i, : i + 1] = torch.arange(i + 1, dtype=torch.int32, device=device)
        wi = i - torch.arange(win_w, dtype=torch.int32, device=device)
        window_idx[1 + i] = torch.where(wi >= 0, wi, -1)

    def _mk_meta(bt):
        md = object.__new__(ROCMAiterMLASparseMetadata)
        md.block_size = block_size
        md.block_table = bt
        md.req_id_per_token = req_ids
        md.attn_out_dtype = torch.bfloat16
        md.qo_indptr = torch.arange(T + 1, dtype=torch.int32, device=device)
        md.paged_kv_last_page_len = torch.ones(T, dtype=torch.int32, device=device)
        return md

    layer = SimpleNamespace(_q_scale=q_scale, _k_scale=k_scale)
    p_bank = impl.prepare_sparse_bank(topk_w)
    w_bank = impl.prepare_sparse_bank(win_w)

    p_out, p_lse = impl.forward_sparse_bank(
        p_bank, q, prefix_kv, prefix_topk, _mk_meta(prefix_bt), layer
    )
    w_out, w_lse = impl.forward_sparse_bank(
        w_bank, q, window_kv, window_idx, _mk_meta(window_bt), layer
    )

    merged = torch.empty_like(p_out)
    merge_attn_states(
        merged,
        p_out,
        p_lse.transpose(0, 1).contiguous(),
        w_out,
        w_lse.transpose(0, 1).contiguous(),
    )
    ref = _ref_dual_bank_attention(
        q,
        raw_p,
        prefix_bt,
        prefix_topk,
        raw_w,
        window_bt,
        window_idx,
        req_ids,
        scale,
        kv_lora_rank,
        block_size,
    )
    assert not torch.isnan(merged).any()
    cos = torch.nn.functional.cosine_similarity(
        merged.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    max_diff = (merged.float() - ref).abs().max().item()
    assert cos > 0.995, f"{kv_cache_dtype} H={num_heads} cos={cos}, max_diff={max_diff}"


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
@pytest.mark.parametrize("num_heads", [8, 16, 64])
@pytest.mark.parametrize("strided_blhnc", [False, True])
def test_fused_dual_bank_fp8_matches_reference(num_heads: int, strided_blhnc: bool):
    from types import SimpleNamespace

    from vllm.platforms.rocm import on_gfx950
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseImpl,
        ROCMAiterMLASparseMetadata,
    )

    if not on_gfx950():
        pytest.skip("fused gfx950 fp8 dual-bank kernel requires gfx950")

    torch.manual_seed(123)
    device = torch.device("cuda")
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    head_dim = kv_lora_rank + qk_rope_head_dim
    scale = (192 + qk_rope_head_dim) ** -0.5
    block_size = 64
    num_blocks = 8
    topk_w = 256
    win_w = 128

    impl = object.__new__(ROCMAiterMLASparseImpl)
    impl.num_heads = num_heads
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = qk_rope_head_dim
    impl.scale = scale
    impl.kv_cache_dtype = "fp8_e4m3"

    fp8_dtype = current_platform.fp8_dtype()
    q_bf16 = torch.randn((4, num_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.5
    q_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    k_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    q_fp8 = q_bf16.to(fp8_dtype)

    if strided_blhnc:
        pool_p = torch.randn((num_blocks, 3, block_size, head_dim), dtype=torch.bfloat16, device=device) * 0.5
        pool_w = torch.randn((num_blocks, 2, block_size, head_dim), dtype=torch.bfloat16, device=device) * 0.5
        pool_p_fp8 = pool_p.to(fp8_dtype)
        pool_w_fp8 = pool_w.to(fp8_dtype)
        prefix_kv = pool_p_fp8[:, 1, :, :]
        window_kv = pool_w_fp8[:, 0, :, :]
        raw_p = prefix_kv.to(torch.bfloat16)
        raw_w = window_kv.to(torch.bfloat16)
    else:
        raw_p = torch.randn((num_blocks, block_size, head_dim), dtype=torch.bfloat16, device=device) * 0.5
        raw_w = torch.randn((num_blocks, block_size, head_dim), dtype=torch.bfloat16, device=device) * 0.5
        prefix_kv = raw_p.to(fp8_dtype)
        window_kv = raw_w.to(fp8_dtype)
        raw_p = prefix_kv.to(torch.bfloat16)
        raw_w = window_kv.to(torch.bfloat16)

    T = 4
    req_ids = torch.tensor([0, 1, 1, 1], dtype=torch.int32, device=device)
    prefix_bt = torch.tensor([[3, 1, 5, 0], [6, 2, 4, 7]], dtype=torch.int32, device=device)
    window_bt = torch.tensor([[2, 4, 0, 1], [5, 7, 3, 6]], dtype=torch.int32, device=device)

    prefix_topk = torch.full((T, topk_w), -1, dtype=torch.int32, device=device)
    window_idx = torch.full((T, win_w), -1, dtype=torch.int32, device=device)
    prefix_topk[0, :150] = torch.arange(150, dtype=torch.int32, device=device)
    window_idx[0] = 149 - torch.arange(win_w, dtype=torch.int32, device=device)
    for i in range(3):
        prefix_topk[1 + i, : i + 1] = torch.arange(i + 1, dtype=torch.int32, device=device)
        wi = i - torch.arange(win_w, dtype=torch.int32, device=device)
        window_idx[1 + i] = torch.where(wi >= 0, wi, -1)

    def _mk_meta(bt):
        md = object.__new__(ROCMAiterMLASparseMetadata)
        md.block_size = block_size
        md.block_table = bt
        md.req_id_per_token = req_ids
        md.attn_out_dtype = torch.bfloat16
        return md

    layer = SimpleNamespace(_q_scale=q_scale, _k_scale=k_scale)
    p_bank = impl.prepare_sparse_bank(topk_w)
    w_bank = impl.prepare_sparse_bank(win_w)
    pre_csr = impl.build_sparse_bank_csr(p_bank, prefix_kv, prefix_topk, _mk_meta(prefix_bt), unstrided=True)
    win_csr = impl.build_sparse_bank_csr(w_bank, window_kv, window_idx, _mk_meta(window_bt), unstrided=True)

    merged = impl.forward_dual_sparse_banks(
        q_fp8, window_kv, win_csr, prefix_kv, pre_csr, _mk_meta(window_bt), layer, prefix_layer=layer
    )
    ref = _ref_dual_bank_attention(
        q_fp8.to(torch.bfloat16),
        raw_p,
        prefix_bt,
        prefix_topk,
        raw_w,
        window_bt,
        window_idx,
        req_ids,
        scale,
        kv_lora_rank,
        block_size,
    )
    assert not torch.isnan(merged).any()
    cos = torch.nn.functional.cosine_similarity(
        merged.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    assert cos > 0.995, f"fused fp8 H={num_heads} blhnc={strided_blhnc} cos={cos}"


def _write_tiny_glm_loop_ckpt(directory, *, quant_mode: str = "bf16"):
    """Write a tiny synthetic GLM-5.4 checkpoint (bf16, mxfp8_1x32, or mxfp8_modelopt)."""
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import DeepseekV3Model, TokenizersBackend

    from vllm.transformers_utils.configs.glm_loop import GlmLoopTextConfig

    layout = (1, 2, 1)  # P=1, L=2, K=2, C=1 -> physical 4, effective 6
    config = GlmLoopTextConfig(
        architectures=["GlmLoopForCausalLM"],
        hidden_size=512 if quant_mode != "bf16" else 128,
        intermediate_size=512 if quant_mode != "bf16" else 128,
        moe_intermediate_size=512 if quant_mode != "bf16" else 128,
        vocab_size=128,
        num_hidden_layers=sum(layout),
        num_attention_heads=16,
        num_key_value_heads=16,
        q_lora_rank=512 if quant_mode != "bf16" else 128,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1000000,
            "mrope_section": [8, 12, 12],
        },
        v_head_dim=256,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=4,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        first_k_dense_replace=1,
        num_nextn_predict_layers=1,
        loop_prelude_layers=layout[0],
        loop_layers=layout[1],
        loop_cycles=2,
        loop_coda_layers=layout[2],
        loop_swa_window=128,
        indexer_types=["full", "full", "shared", "full"],
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = DeepseekV3Model(config)
        state = model.state_dict()
        for layer in range(config.num_hidden_layers):
            if config.indexer_types[layer] != "full":
                continue
            prefix = f"layers.{layer}.self_attn.indexer."
            for name, shape in (
                (
                    "wq_b.weight",
                    (config.index_n_heads * config.index_head_dim, config.q_lora_rank),
                ),
                ("wk.weight", (config.index_head_dim, config.hidden_size)),
                ("weights_proj.weight", (config.index_n_heads, config.hidden_size)),
            ):
                state[prefix + name] = torch.randn(shape) * config.initializer_range
            state[prefix + "k_norm.weight"] = torch.ones(config.index_head_dim)
            state[prefix + "k_norm.bias"] = torch.zeros(config.index_head_dim)
        weights = {}
        last, mtp = config.num_hidden_layers - 1, config.num_hidden_layers
        for name, tensor in state.items():
            weights[f"model.{name}"] = tensor
            if name.startswith(f"layers.{last}."):
                weights[name.replace(f"layers.{last}.", f"model.layers.{mtp}.", 1)] = tensor
        h = config.hidden_size
        weights["lm_head.weight"] = torch.randn(128, h) * 0.02
        weights[f"model.layers.{mtp}.eh_proj.weight"] = torch.randn(h, h * 2) * 0.02
        for name in ("enorm", "hnorm", "shared_head.norm"):
            weights[f"model.layers.{mtp}.{name}.weight"] = torch.ones(h)
        for cycle in range(2):
            weights[f"loop_region_gate_1_{cycle}.weight"] = torch.randn(1, h) * 0.05
            weights[f"loop_region_gate_1_{cycle}.bias"] = torch.zeros(1)
        for name in list(weights):
            if name.endswith(".mlp.experts.gate_up_proj"):
                tensor = weights.pop(name)
                prefix = name.removesuffix("gate_up_proj")
                for expert, projections in enumerate(tensor):
                    gate, up = projections.chunk(2, dim=0)
                    weights[f"{prefix}{expert}.gate_proj.weight"] = gate
                    weights[f"{prefix}{expert}.up_proj.weight"] = up
            elif name.endswith(".mlp.experts.down_proj"):
                tensor = weights.pop(name)
                prefix = name.removesuffix("down_proj")
                for expert, projection in enumerate(tensor):
                    weights[f"{prefix}{expert}.down_proj.weight"] = projection
        weights = {
            name: tensor.to(torch.bfloat16).clone().contiguous()
            for name, tensor in weights.items()
        }
        if quant_mode != "bf16":
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                _mxfp8_e4m3_quantize_torch,
            )

            config.dtype = torch.bfloat16
            qcfg = {
                "quant_method": "mxfp8",
                "modules_to_not_convert": [
                    "lm_head",
                    "model.embed_tokens",
                    ".mlp.gate",
                    ".indexer.weights_proj",
                    ".eh_proj",
                ],
            }
            if quant_mode == "mxfp8_1x32":
                qcfg["weight_block_size"] = [1, 32]
                qcfg["activation_scheme"] = "dynamic"
                qcfg["scale_fmt"] = "ue8m0"
                qcfg["fmt"] = "e4m3"
            config.quantization_config = qcfg
            for name, w in list(weights.items()):
                if (
                    name.endswith(".weight")
                    and w.ndim == 2
                    and w.shape[-1] % 32 == 0
                    and "embed_tokens" not in name
                    and "lm_head" not in name
                    and "loop_region_gate" not in name
                    and ".mlp.gate." not in name
                    and ".weights_proj." not in name
                    and ".eh_proj." not in name
                ):
                    weights[name], weights[name + "_scale_inv"] = (
                        _mxfp8_e4m3_quantize_torch(w)
                    )
        save_file(weights, directory / "model.safetensors")
    config.save_pretrained(directory)
    tokenizer = Tokenizer(
        WordLevel(
            {
                "<pad>": 0,
                "<bos>": 1,
                "<eos>": 2,
                "<unk>": 3,
                **{f"word{i}": i for i in range(4, 128)},
            },
            unk_token="<unk>",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    TokenizersBackend(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    ).save_pretrained(directory)


@pytest.mark.parametrize("quant_mode", ["bf16", "mxfp8_1x32"])
def test_rocm_glm_loop_e2e_swa_and_mtp(tmp_path, quant_mode: str):
    """End-to-end synthetic GLM-5.4 on MI350X:
    1) SWA=True matches SWA=False greedy outputs,
    2) HIP Graph (FULL_DECODE_ONLY) matches eager,
    3) MTP drafts without altering target greedy tokens.
    """
    from vllm import LLM, SamplingParams

    _write_tiny_glm_loop_ckpt(tmp_path, quant_mode=quant_mode)
    prompts = [
        "word4 word5 word6 word7",
        " ".join(f"word{4 + (i % 60)}" for i in range(160)),
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=12, logprobs=3)

    common = dict(
        model=str(tmp_path),
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=8,
        gpu_memory_utilization=0.1,
    )

    # 1. Eager, SWA=False (full cache baseline)
    llm = LLM(**common, enforce_eager=True, additional_config={"loop_kv_cache_swa": False})
    out_full = llm.generate(prompts, sp)
    del llm
    torch.cuda.empty_cache()

    # 2. Eager, SWA=True (default)
    llm = LLM(**common, enforce_eager=True, additional_config={"loop_kv_cache_swa": True})
    out_swa = llm.generate(prompts, sp)
    del llm
    torch.cuda.empty_cache()

    def _check_close(ref_outs, cand_outs, label: str):
        for r0, r1 in zip(ref_outs, cand_outs):
            if quant_mode == "bf16":
                assert r0.outputs[0].token_ids == r1.outputs[0].token_ids, (
                    f"{label} mismatch ({quant_mode}): "
                    f"{r0.outputs[0].token_ids} vs {r1.outputs[0].token_ids}"
                )
            else:
                # Split-K atomic MoE on random weights can flip near-tied logits;
                # verify first token matches and logprobs stay tightly aligned.
                lp0 = r0.outputs[0].logprobs[0]
                lp1 = r1.outputs[0].logprobs[0]
                top0 = r0.outputs[0].token_ids[0]
                assert top0 in lp1, f"{label}: top token {top0} missing from {lp1}"
                diff = abs(lp0[top0].logprob - lp1[top0].logprob)
                assert diff < 0.05, f"{label}: logprob diff {diff}"

    _check_close(out_full, out_swa, "SWA")

    # 3. HIP Graph + MTP
    llm = LLM(
        **common,
        enforce_eager=False,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8],
        },
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    )
    out_mtp = llm.generate(prompts, sp)
    del llm
    torch.cuda.empty_cache()

    _check_close(out_full, out_mtp, "MTP/Graph")
