# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""T2 model/layer tests for Qwen3.8-Flash-Next specialized decode, at TP2 on two
GPUs and at TP1 on one (at TP1 vLLM's QSA indexer and attention run between
`qsa_front` and `qsa_back`):

- Two-sided decode accuracy across widths (1, 5, 16, 48): `SpecializedDecode`
  and stock `Qwen4ExpForCausalLM.forward` against a pure-torch float64
  reference on identical weights and caches, with execution proof (`epoch`
  increment and `SpecializedDecode.run` call count).
- Clean fallback at `Shard.MAX_TOKENS + 1` (TP2: 193; TP1: 65, or 129 on 128
  CUs) and at an uncaptured width (`M = 7`).
- Weight-reload refusal (`model.load_weights([])` raises `RuntimeError`).
- Padded `FULL_DECODE_ONLY` CUDA-graph capture & replay (`5 -> 8`, `45 -> 48`)
  with `NULL_BLOCK_ID` / `-1` state-slot padding.
- The TP exchange's line codec: built under QuickReduce at INT4 with a 40 KB
  floor for the INT4 codec, every layer build and the launch state take exact
  bf16 lines at TP1; at TP2, INT4 lines from 8 rows and bf16 lines below.
  With QuickReduce unset again, every build is bf16.
- A late workgroup at TP1: with one workgroup's fold arrivals delayed, the step's
  output is bit-identical to an undelayed step's, and no in-kernel wait gives up.

And for Qwen4-35B-A3B's steps of 17 to 128 rows (`runtime.one`) at TP1, on vLLM's
modules with its PLE block: accuracy, the steps that stay with `runtime.mono` or
vLLM, the reload refusal, and padded graphs.
"""

import os
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "1")
os.environ.setdefault("AITER_BYPASS_TUNE_CONFIG", "1")

import pytest
import torch
import torch.multiprocessing as mp
from transformers import Qwen4ExpTextConfig

from tests.utils import multi_gpu_test
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("the wide kernels need ROCm", allow_module_level=True)

from vllm.platforms.rocm import on_gfx950  # noqa: E402

if not on_gfx950():
    pytest.skip("the wide kernels need gfx950 (MI355X)", allow_module_level=True)

fx = pytest.importorskip("flydsl.expr")
pytest.importorskip("aiter")

from tests.models.qwen4_exp.amd_specialized_decode import reference as ref  # noqa: E402
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L  # noqa: E402

CAPTURE_WIDTHS = [1, 5, 8, 16, 48]
# 3-layer worst-row rel L2 vs exact f64; measured at widths 1-48: <=5.6e-2 on
# MI355X at TP1 and TP2, <=5.7e-2 on MI350X at TP1
T2_EXACT_RTOL = 7e-2
T2_TWO_SIDED_SLACK = 1.05  # mono error <= 1.05x stock error vs exact f64
T2_GRAPH_RTOL = 2e-3  # measured ~9e-4 (within 1 bf16 ulp across 3 layers)
ONE_SIZES = [16, 17, 32, 64, 128]  # Qwen4-35B-A3B's decode graphs
# QuickReduce at INT4, no floor for QuickReduce, a 40 KB floor for its INT4
# codec: TP2's exchange takes INT4 lines from 8 rows, whose bf16 payload (8 x
# 2560 x 2 bytes) is the floor exactly; so at capture widths 8 (the MoE's small
# path), 16 and 48, and bf16 lines at 1 and 5. One rank reduces nothing, so
# TP1's stay exact at every width.
QR_INT4 = {
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "INT4",
    "VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB": "0",
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB": "40",
}
QR_INT4_FROM = 8  # rows, under QR_INT4 at TP2


def _row_errors(a: torch.Tensor, b: torch.Tensor, floor: float = 1e-12) -> torch.Tensor:
    a2 = a.double().cpu().reshape(a.shape[0], -1)
    b2 = b.double().cpu().reshape(b.shape[0], -1)
    return (a2 - b2).norm(dim=1) / b2.norm(dim=1).clamp(min=floor)


def _row_rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return _row_errors(a, b).max().item()


def _make_vllm_config(capture_sizes: list[int], tp: int, name: str = L.FLASH_NEXT):
    from types import SimpleNamespace

    from vllm.config import (
        CacheConfig,
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
        KernelConfig,
        ParallelConfig,
        VllmConfig,
    )
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    sizes = L.MODELS[name]
    # Qwen4-35B-A3B is served with only its routed experts in MXFP4
    targets = ["*mlp.experts*"]
    ple = dict(ple_layer_ids=[2], ple_embed_dim=2048, ple_conv_kernel_size=4)
    ple |= dict(ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=64)
    if name == L.FLASH_NEXT:
        targets += [
            "*mlp.shared_expert*",
            "*in_proj_qkvz*",
            "*linear_attn.out_proj*",
        ]
        ple = dict(ple_layer_ids=[])
    text_cfg = Qwen4ExpTextConfig(  # type: ignore[call-arg]
        vocab_size=256,
        eos_token_id=0,
        **dict(zip(L.SHAPE_NAMES, sizes.SHAPES)),
        intermediate_size=sizes.MOE_INTER,
        num_hidden_layers=3,
        layer_types=["linear_attention", "linear_attention", "indexed_attention"],
        norm_topk_prob=True,
        output_gate_type="sigmoid",
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_topk=2048,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        rotary_dim=64,
        partial_rotary_factor=0.25,
        rope_parameters={
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
            "rope_theta": 1000000.0,
        },
        rms_norm_eps=1e-6,
        **ple,
    )
    quant_cfg = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets=dict.fromkeys(targets, "mxfp4"))
    )
    cfg = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=tp),
        cache_config=CacheConfig(
            enable_prefix_caching=False,
            mamba_ssm_cache_dtype="float32",
        ),
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE,
            cudagraph_capture_sizes=capture_sizes,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        ),
        kernel_config=KernelConfig(monokernel=True),
        quant_config=quant_cfg,
    )
    cfg.model_config = SimpleNamespace(
        architecture="Qwen4ExpForCausalLM",
        is_moe=True,
        sleep_mode_offload_cudagraph=False,
        enable_sleep_mode=False,
        multimodal_config=None,
        disable_cascade_attn=False,
        max_model_len=32768,
        use_mla=False,
        uses_mrope=True,
        word_embeddings_untied_by_checkpoint=False,
        quantization="online",
        quantization_config=None,
        hf_config=text_cfg,
        hf_text_config=text_cfg,
        dtype=torch.bfloat16,
        head_dtype=torch.bfloat16,
        compile_factors=lambda: [],
        using_transformers_backend=lambda: False,
    )
    cfg.compilation_config.cudagraph_capture_sizes = list(capture_sizes)
    cfg.compilation_config.decode_cudagraph_capture_request_sizes = list(capture_sizes)
    return cfg


def _init_weights(
    model: torch.nn.Module, sh: L.Shard, seed: int = 42, rank: int = 0
) -> None:
    """Materialize any meta tensors on CUDA and initialize all parameters
    deterministically with well-scaled values (distinct per TP rank where
    sharded, identical on replicated weights); `sh`: the rank's shapes."""
    with torch.no_grad():
        for mod in model.modules():
            for pname, p in list(mod._parameters.items()):
                if p is not None and p.is_meta:
                    new_p = torch.nn.Parameter(
                        torch.zeros(p.shape, dtype=p.dtype, device="cuda"),
                        requires_grad=False,
                    )
                    new_p.__dict__.update(p.__dict__)
                    mod._parameters[pname] = new_p
            for bname, b in list(mod._buffers.items()):
                if b is not None and b.is_meta:
                    mod._buffers[bname] = torch.zeros(
                        b.shape, dtype=b.dtype, device="cuda"
                    )
        sharded_keys = (
            "in_proj_qkvz",
            "in_proj_ba",
            "conv1d",
            "A_log",
            "dt_bias",
            "linear_attn.norm",
            "linear_attn.out_proj",
            "qkv_proj",
            "o_proj",
            "routed_experts",
            "shared_experts",
        )
        for idx, (name, param) in enumerate(model.named_parameters()):
            replicated = not any(k in name for k in sharded_keys)
            g = torch.Generator(device="cpu").manual_seed(
                seed + idx * 17 + (0 if replicated else rank * 1009)
            )
            if param.dtype in (torch.bfloat16, torch.float32):
                if "embed_tokens" in name:
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.5
                elif "ngram_embedding" in name:
                    # as large as the state that the PLE block adds it to
                    val = torch.randn(param.shape, generator=g, device="cpu")
                elif "norm" in name or "hc_norm" in name:
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.05
                elif "A_log" in name:
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.3
                elif name.endswith("mlp.gate.weight"):
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.20
                elif name.endswith("routed_experts.w13_weight"):
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.02
                    rip = param.shape[1] // 2
                    val[:, sh.RI : rip] = 0.0
                    val[:, rip + sh.RI :] = 0.0
                elif name.endswith("routed_experts.w2_weight"):
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.02
                    val[:, :, sh.RI :] = 0.0
                else:
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.02
                param.copy_(val.to(dtype=param.dtype, device=param.device))
            elif param.dtype == torch.float8_e8m0fnu or "scale" in name:
                codes = torch.randint(
                    118, 122, param.shape, generator=g, dtype=torch.uint8
                )
                param.view(torch.uint8).copy_(codes.to(device=param.device))
            elif param.element_size() == 1:
                raw = torch.randint(0, 256, param.shape, generator=g, dtype=torch.uint8)
                param.view(torch.uint8).copy_(raw.to(device=param.device))


def _bind_test_caches(
    model, sh: L.Shard, max_rows: int, rank: int = 0, page: int = 64, cpage: int = 64
):
    """Allocate and bind GDN conv/recurrent states and QSA main/indexer caches
    at the rank's shapes `sh`."""
    dev = next(model.parameters()).device
    slots = max_rows + 8
    g_sharded = torch.Generator(device=dev).manual_seed(777 + rank * 31)
    g_rep = torch.Generator(device=dev).manual_seed(888)
    gdn_caches = []
    for layer in model.model.layers:
        if layer.ple is not None:
            (shape,) = layer.ple.get_state_shape()
            layer.ple.kv_cache = (
                torch.zeros(slots, *shape, dtype=torch.bfloat16)
                .normal_(std=0.1, generator=g_rep)
                .to(dev),
            )
        if layer.layer_type == "linear_attention":
            conv = (
                torch.randn(
                    slots,
                    L.CONV_TAPS - 1,
                    sh.CONV_DIM,
                    generator=g_sharded,
                    dtype=torch.bfloat16,
                ).to(dev)
                * 0.1
            )
            ssm = (
                torch.randn(
                    slots,
                    sh.NV,
                    L.GDN_DV,
                    L.GDN_DK,
                    generator=g_sharded,
                    dtype=torch.float32,
                ).to(dev)
                * 0.02
            )
            layer.linear_attn.kv_cache = [conv, ssm]
            gdn_caches.append((conv, ssm))
        else:
            attn = layer.self_attn
            ix = attn.indexer
            blocks = slots * 4
            attn.kv_cache = (
                torch.randn(
                    blocks,
                    attn.num_kv_heads,
                    page,
                    2 * L.QSA_DIM,
                    generator=g_sharded,
                    dtype=torch.bfloat16,
                ).to(dev)
                * 0.1
            )
            raw_ring = (
                torch.randn(slots, 4, 1, 140, generator=g_rep, dtype=torch.bfloat16).to(
                    dev
                )
                * 0.1
            )
            raw_ring[..., 128:].view(torch.int64).zero_()
            ix.raw_key_cache.kv_cache = raw_ring
            ix.compressed_key_cache.kv_cache = (
                torch.randn(
                    blocks, cpage, 1, 128, generator=g_rep, dtype=torch.bfloat16
                ).to(dev)
                * 0.1
            )
    return gdn_caches


def _make_step_inputs(
    model,
    rows: int,
    real_rows: int | None = None,
    seed: int = 0,
    page: int = 64,
    cpage: int = 64,
):
    """Build decode `input_ids`, `positions`, and `attn_metadata` for `rows`
    (with `rows - real_rows` padded rows using NULL_BLOCK_ID / -1)."""
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata
    from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadata
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.short_conv_attn import (
        PleShortConvAttentionMetadata,
    )

    if real_rows is None:
        real_rows = rows
    dev = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(1, 200, (rows,), generator=g, dtype=torch.long).to(dev)
    seq_lens_cpu = torch.tensor(
        [16 + (r % 20) if r < real_rows else 1 for r in range(rows)],
        dtype=torch.int32,
    )
    lp_cpu = (seq_lens_cpu - 1).clamp(min=0)
    positions = lp_cpu.to(torch.int64).unsqueeze(0).expand(3, -1).contiguous().to(dev)

    st_idx = torch.zeros(rows, dtype=torch.int32, device=dev)
    st_idx[:real_rows] = torch.arange(1, real_rows + 1, dtype=torch.int32, device=dev)
    has_init = torch.zeros(rows, dtype=torch.bool, device=dev)
    has_init[:real_rows] = True
    qsl = torch.arange(rows + 1, dtype=torch.int32, device=dev)

    md = {}
    for layer in model.model.layers:
        if layer.ple is not None:
            md[layer.ple.prefix] = PleShortConvAttentionMetadata(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=rows,
                num_decode_tokens=rows,
                num_reqs=rows,
                num_actual_tokens=rows,
                has_initial_states_p=None,
                query_start_loc_p=None,
                state_indices_tensor_p=None,
                state_indices_tensor_d=st_idx,
                query_start_loc_d=None,
                num_accepted_tokens=None,
                seq_lens=seq_lens_cpu,
                query_start_loc=qsl,
                state_indices_tensor=st_idx,
                has_initial_states_d=has_init,
            )
        if layer.layer_type == "linear_attention":
            md[layer.linear_attn.prefix] = GDNAttentionMetadata(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=rows,
                num_decode_tokens=rows,
                num_spec_decodes=0,
                num_spec_decode_tokens=0,
                num_actual_tokens=rows,
                has_initial_state=has_init,
                non_spec_query_start_loc=qsl,
                non_spec_state_indices_tensor=st_idx,
            )
        else:
            attn = layer.self_attn
            ix = attn.indexer
            t2r = torch.full((rows,), -1, dtype=torch.int32, device=dev)
            t2r[:real_rows] = torch.arange(real_rows, dtype=torch.int32, device=dev)
            seq_d = seq_lens_cpu.to(dev)
            lp_d = lp_cpu.to(dev).to(torch.int64)

            main_tbl = torch.arange(1, rows + 1, dtype=torch.int32, device=dev).view(
                rows, 1
            )
            main_slots = torch.full((rows,), -1, dtype=torch.int64, device=dev)
            main_slots[:real_rows] = (
                main_tbl[:real_rows, 0].to(torch.int64) * page + lp_d[:real_rows] % page
            )
            md[attn.layer_name] = Qwen4ExpQSAMetadata(
                num_actual_tokens=rows,
                max_query_len=1,
                block_table=main_tbl,
                slot_mapping=main_slots,
            )

            ring_tbl = torch.arange(1, rows + 1, dtype=torch.int32, device=dev).view(
                rows, 1
            )
            ring_slots = torch.full((rows,), -1, dtype=torch.int64, device=dev)
            ring_slots[:real_rows] = (
                ring_tbl[:real_rows, 0].to(torch.int64) * 4 + lp_d[:real_rows] % 4
            )
            md[ix.raw_key_cache.prefix] = QSAIndexerMetadata(
                block_table=ring_tbl,
                slot_mapping=ring_slots,
                seq_lens=seq_d,
                query_start_loc=qsl,
                token_to_req=t2r,
                logical_positions=lp_d,
                visible_blocks=seq_d // 4,
                k_work_metadata=torch.empty(0, 2, dtype=torch.int32, device=dev),
                common_slot_mapping=ring_slots,
                num_actual_tokens=rows,
                num_decodes=rows,
                num_decode_tokens=rows,
                num_prefills=0,
                num_prefill_tokens=0,
                max_query_len=1,
                decode_query_len=1,
                max_seq_len=int(seq_lens_cpu.max()),
                storage_block_size=4,
                compress_ratio=4,
            )

            comp_tbl = torch.arange(1, rows + 1, dtype=torch.int32, device=dev).view(
                rows, 1
            )
            comp_slots = torch.full((rows,), -1, dtype=torch.int64, device=dev)
            for r in range(real_rows):
                if (int(lp_cpu[r]) + 1) % 4 == 0:
                    b = int(lp_cpu[r]) // 4
                    comp_slots[r] = int(comp_tbl[r, 0]) * cpage + b % cpage
            md[ix.compressed_key_cache.prefix] = QSAIndexerMetadata(
                block_table=comp_tbl,
                slot_mapping=comp_slots,
                seq_lens=seq_d,
                query_start_loc=qsl,
                token_to_req=t2r,
                logical_positions=lp_d,
                visible_blocks=seq_d // 4,
                k_work_metadata=torch.stack(
                    [t2r.long(), torch.zeros(rows, dtype=torch.long, device=dev)], 1
                ).to(torch.int32),
                common_slot_mapping=comp_slots,
                num_actual_tokens=rows,
                num_decodes=rows,
                num_decode_tokens=rows,
                num_prefills=0,
                num_prefill_tokens=0,
                max_query_len=1,
                decode_query_len=1,
                max_seq_len=int(seq_lens_cpu.max()),
                storage_block_size=cpage,
                compress_ratio=4,
            )
    return input_ids, positions, md


def _caches(layer) -> tuple:
    """The layer's attention or GDN caches, then its PLE block's."""
    ple = () if layer.ple is None else layer.ple.kv_cache
    if layer.layer_type == "linear_attention":
        return (*layer.linear_attn.kv_cache, *ple)
    a = layer.self_attn
    ix = a.indexer
    return (
        a.kv_cache,
        ix.raw_key_cache.kv_cache,
        ix.compressed_key_cache.kv_cache,
        *ple,
    )


def _snapshot_caches(model) -> dict:
    return {
        i: tuple(c.clone() for c in _caches(layer))
        for i, layer in enumerate(model.model.layers)
    }


def _restore_caches(model, snap: dict) -> None:
    for i, layer in enumerate(model.model.layers):
        for cache, was in zip(_caches(layer), snap[i]):
            cache.copy_(was)


def _dequant_linear(linear) -> torch.Tensor:
    """A linear layer's weight in float64, dequantized from online MXFP4."""
    w = linear.weight.data
    if w.dtype == torch.bfloat16:
        return w.cpu().double()
    ws = linear.weight_scale.data
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.guards import (
        mxfp4_shuffled,
    )

    n = w.shape[0]
    k = w.shape[1] * 2
    if mxfp4_shuffled(linear):
        # Unshuffle (16, 16) data and e8m0_shuffle scales via AITER inverse
        # or dequantize on CPU from the unshuffled layout.
        w_cpu = w.cpu().view(torch.uint8)
        kb = k // 2
        w_unshuf = (
            w_cpu.view(n // 16, kb // 16, 16, 16)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(n, kb)
        )
        cols = k // 32
        pad = (cols + 7) // 8 * 8
        ws_cpu = ws.cpu().view(torch.uint8)
        ws_unshuf = (
            ws_cpu.view(n // 32, pad // 8, 4, 16, 2, 2)
            .permute(0, 5, 3, 1, 4, 2)
            .contiguous()
            .view(n, pad)[:, :cols]
        )
        return ref.dequant_mx(w_unshuf, ws_unshuf)
    return ref.dequant_mx(w.cpu(), ws.T.contiguous().cpu())


def _dequant_moe_weights(mlp, shared: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize shuffled routed+shared MoE weights `[E, N, K]` to float64. An
    unfused bf16 shared expert comes last, as it is or as its MXFP4 copy
    (`shared`)."""
    ex = mlp.experts.routed_experts
    w13 = ex.w13_weight.data.cpu().view(torch.uint8)
    w13s = ex.w13_weight_scale.data.cpu().view(torch.uint8)
    w2 = ex.w2_weight.data.cpu().view(torch.uint8)
    w2s = ex.w2_weight_scale.data.cpu().view(torch.uint8)
    e_all, n13, kb13 = w13.shape
    w13_u = (
        w13.view(e_all, n13 // 16, kb13 // 16, 16, 16)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(e_all, n13, kb13)
    )
    cols13 = kb13 // 16
    pad13 = (cols13 + 7) // 8 * 8
    w13s_u = (
        w13s.view(e_all * n13 // 32, pad13 // 8, 4, 16, 2, 2)
        .permute(0, 5, 3, 1, 4, 2)
        .contiguous()
        .view(e_all, n13, pad13)[:, :, :cols13]
    )
    _, n2, kb2 = w2.shape
    w2_u = (
        w2.view(e_all, n2 // 16, kb2 // 16, 16, 16)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(e_all, n2, kb2)
    )
    cols2 = kb2 // 16
    pad2 = (cols2 + 7) // 8 * 8
    w2s_u = (
        w2s.view(e_all * n2 // 32, pad2 // 8, 4, 16, 2, 2)
        .permute(0, 5, 3, 1, 4, 2)
        .contiguous()
        .view(e_all, n2, pad2)[:, :, :cols2]
    )
    out = ref.dequant_mx(w13_u, w13s_u), ref.dequant_mx(w2_u, w2s_u)
    if (own := mlp.shared_expert) is None:
        return out
    tail = [w.weight.cpu().double() for w in (own.gate_up_proj, own.down_proj)]
    if shared == "mxfp4":
        tail = [ref.dequant_mx(*ref.mxfp4_quant(w)) for w in tail]
    return torch.cat([out[0], tail[0][None]]), torch.cat([out[1], tail[1][None]])


# Weights this copies (norm weights, A_log, dt_bias) require grad. Without no_grad
# the output's graph keeps the dequantized experts alive, and ref.gated_delta_net's
# in-place state writes make reference cycles that are never freed.
@torch.no_grad()
def _ref_model_f64(
    model,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    md: dict,
    snap: dict,
    tp_group,
    sh: L.Shard,
    *,
    exact_activations: bool = False,
    shared: str = "bf16",
    ngram_context: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-torch float64 reference of the 3-layer model at the rank's shapes
    `sh` on identical weights and caches (`exact_activations=True` keeps
    unquantized float64 activations throughout per RFC #68016; `False`
    emulates MXFP4 MoE activation quantization and bf16 rounding points).
    `shared`: the format of an unfused shared expert. A PLE block is vLLM's own."""
    import torch.distributed as dist

    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.guards import (
        experts_rip,
        router_gate,
    )

    rows = input_ids.shape[0]
    dev = input_ids.device
    embeds = model.model.embed_input_ids(input_ids).double().cpu()
    state = embeds.repeat(1, L.HC)

    for i, layer in enumerate(model.model.layers):
        if layer.ple is not None:
            layer.ple.kv_cache[0].copy_(snap[i][-1])
            qsl = md[layer.ple.prefix].query_start_loc
            hidden = ref.bf(state).to(dev, torch.bfloat16)  # exact: rounded already
            state = layer.ple(hidden, input_ids, qsl, ngram_context)
            state = state.double().cpu()
        eps = layer.attn_hyper_connection.config.rms_norm_eps
        ahc = layer.attn_hyper_connection
        mixed, inj_a, _, _, _ = ref.gated_residual(
            state,
            ahc.hc_norm.weight.cpu(),
            ahc.input_mix_weight_down_block_inject.weight.cpu(),
            ahc.input_mix_weight_up.weight.cpu(),
            torch.zeros(rows, sh.HIDDEN, dtype=torch.float64),
            L.HC,
            sh.LOWRANK,
            eps,
        )
        if layer.layer_type == "linear_attention":
            g = layer.linear_attn
            m = md[g.prefix]
            conv_s, ssm_s, *_ = snap[i]
            wq = _dequant_linear(g.in_proj_qkvz)
            wo = _dequant_linear(g.out_proj)
            _, _, _, _, _, y_loc = ref.gated_delta_net(
                mixed,
                wq,
                g.in_proj_ba.weight.cpu(),
                g.conv1d.weight.cpu(),
                g.A_log.cpu(),
                g.dt_bias.cpu(),
                g.norm.weight.cpu(),
                wo,
                m.non_spec_state_indices_tensor.cpu(),
                conv_s.cpu(),
                ssm_s.cpu(),
                g.norm.eps,
            )
        else:
            attn = layer.self_attn
            ix = attn.indexer
            kv_s, ring_s, kc_s = snap[i]
            main_m = md[attn.layer_name]
            raw_m = md[ix.raw_key_cache.prefix]
            comp_m = md[ix.compressed_key_cache.prefix]
            qkv = mixed @ attn.qkv_proj.weight.cpu().double().T
            ixqk = mixed @ ix.index_qk_proj.weight.cpu().double().T
            hd = L.QSA_DIM
            heads, kv_heads = attn.num_heads, attn.num_kv_heads
            group = heads // kv_heads  # query heads a KV head serves
            q_end = 2 * heads * hd  # [q | gate] a head, then k and v
            # the prepare reference reads one KV head's layout: its query
            # heads' [q | gate], then its k and v
            preps = [
                ref.qsa_prepare_ref(
                    ixqk,
                    torch.cat(
                        [
                            qkv[:, 2 * j * group * hd : 2 * (j + 1) * group * hd],
                            qkv[:, q_end + j * hd : q_end + (j + 1) * hd],
                            qkv[
                                :,
                                q_end + (kv_heads + j) * hd : q_end
                                + (kv_heads + j + 1) * hd,
                            ],
                        ],
                        dim=1,
                    ),
                    positions.cpu(),
                    ix.rotary_emb.cos_sin_cache.cpu(),
                    attn.q_norm.weight.cpu(),
                    attn.k_norm.weight.cpu(),
                    ix.q_layernorm.weight.cpu(),
                    ix.k_layernorm.weight.cpu(),
                    attn.q_norm.variance_epsilon,
                    ix.q_layernorm.variance_epsilon,
                    (11, 10),
                    ring_s.squeeze(2).cpu(),
                    raw_m.block_table.cpu(),
                    comp_m.token_to_req.cpu(),
                    comp_m.logical_positions.cpu(),
                    comp_m.slot_mapping.cpu(),
                    4,
                    main_heads=group,
                )
                for j in range(kv_heads)
            ]
            mq = torch.cat([p[0] for p in preps], dim=1)
            mgate = torch.cat([p[1] for p in preps], dim=1)
            mk = torch.stack([p[2] for p in preps], dim=1)
            mv = torch.stack([p[3] for p in preps], dim=1)
            ix_q = preps[0][4]
            _, _, sel = ref.qsa_score_select(
                ix_q,
                kc_s.cpu(),
                comp_m.block_table.cpu(),
                comp_m.token_to_req.cpu(),
                comp_m.seq_lens.cpu(),
                4,
                512,
            )
            page = kv_s.shape[2]
            attn_out = torch.zeros(rows, heads, hd, dtype=torch.float64)
            kv_cpu = kv_s.cpu().double().clone()
            ms_cpu = main_m.slot_mapping.cpu()
            for r in range(rows):
                ms = int(ms_cpu[r])
                if ms >= 0:
                    kv_cpu[ms // page, :, ms % page, :hd] = mk[r]
                    kv_cpu[ms // page, :, ms % page, hd:] = mv[r]
            tbl_cpu = main_m.block_table.cpu()
            seq_cpu = comp_m.seq_lens.cpu()
            t2r_cpu = comp_m.token_to_req.cpu()
            for r in range(rows):
                c = int(seq_cpu[r])
                if int(t2r_cpu[r]) < 0 or c <= 0:
                    continue
                chosen = sel[r][sel[r] >= 0].long()
                t = torch.cat(
                    [
                        (chosen[:, None] * 4 + torch.arange(4)).flatten(),
                        torch.arange(c // 4 * 4, c),
                    ]
                )
                for j in range(kv_heads):
                    rec = kv_cpu[tbl_cpu[r, t // page].long(), j, t % page]
                    k, v = rec[:, :hd], rec[:, hd:]
                    hs = slice(j * group, (j + 1) * group)
                    p = torch.softmax(mq[r, hs] @ k.T / hd**0.5, dim=-1)
                    attn_out[r, hs] = p @ v
            core = (attn_out * torch.sigmoid(mgate)).reshape(rows, -1)
            y_loc = core @ attn.o_proj.weight.cpu().double().T

        y_d = y_loc.to(dev)
        dist.all_reduce(y_d, group=tp_group)
        y_attn = y_d.cpu()
        state = (
            state.view(rows, L.HC, sh.HIDDEN) + y_attn[:, None, :] * inj_a[..., None]
        )
        state = state.view(rows, sh.HC_HIDDEN)

        mhc = layer.mlp_hyper_connection
        mixed_m, inj_m, _, _, _ = ref.gated_residual(
            state,
            mhc.hc_norm.weight.cpu(),
            mhc.input_mix_weight_down_block_inject.weight.cpu(),
            mhc.input_mix_weight_up.weight.cpu(),
            torch.zeros(rows, sh.HIDDEN, dtype=torch.float64),
            L.HC,
            sh.LOWRANK,
            eps,
        )
        rip = experts_rip(layer.mlp)
        w_gate = router_gate(layer.mlp).cpu()
        w13d, w2d = _dequant_moe_weights(layer.mlp, shared)
        moe_fn = ref.exact_moe if exact_activations else ref.moe
        y_mlp_loc, _, _ = moe_fn(
            mixed_m, w_gate, w13d, w2d, sh.EXPERTS, sh.TOPK, sh.RI, rip
        )
        ym_d = y_mlp_loc.to(dev)
        dist.all_reduce(ym_d, group=tp_group)
        y_mlp = ym_d.cpu()
        state = state.view(rows, L.HC, sh.HIDDEN) + y_mlp[:, None, :] * inj_m[..., None]
        state = state.view(rows, sh.HC_HIDDEN)

    mixer = model.model.hyper_connection_mixer
    x_f = state.double().view(rows, L.HC, sh.HIDDEN)
    rrms = torch.rsqrt(x_f.pow(2).mean(-1) + mixer.config.rms_norm_eps)
    yn = x_f * rrms[..., None]
    hc_w = mixer.hc_norm.weight.cpu().double().view(L.HC, sh.HIDDEN)
    xn = ref.bf(yn + yn * hc_w).view(rows, sh.HC_HIDDEN)
    dn = ref.bf(xn @ mixer.input_mix_weight_down.weight.cpu().double().T)
    low = ref.bf(torch.nn.functional.silu(dn / L.HC))
    gate = ref.bf(low @ mixer.input_mix_weight_up.weight.cpu().double().T)
    return ref.bf((torch.sigmoid(gate) * xn).view(rows, L.HC, sh.HIDDEN).sum(1) / L.HC)


def _builds(decode) -> set:
    """Every layer build of every width, as `SpecializedDecode` compiles them
    at its build (`_keys`: both input-state kinds)."""
    return {key for width in decode.config.widths for key in decode._keys(width)}


def _codecs(decode) -> set:
    """(TP, rows, line codec) of every layer build."""
    return {(key.tp, key.tokens, key.allreduce) for key in _builds(decode)}


# A workgroup late at its fold arrivals. At 16 rows and fewer the GDN projection
# and the GDN output run in one phase; while they shared fold counters and a
# partial buffer, these (rows, workgroup) cases changed the output or left a wait
# without its arrival, by grid. A wait that gives up spoils the following
# launches, so its cases come last. All cases were found on MI350X, 128's with the
# grid forced to 128. The delay must outlast the output units of the other
# workgroups: if it is too short on another GPU, the test passes without the fix.
LATE_US = 250
LATE_CASES = {
    128: ((5, 10), (5, 60), (5, 100), (16, 60), (16, 100), (1, 20), (5, 3), (16, 2)),
    256: ((1, 20), (5, 20), (16, 2)),
}


@contextmanager
def _late_workgroup(bid: int, us: int):
    """Kernels built inside run every fold arrival of workgroup `bid` `us`
    microseconds late. The delay is part of their JIT cache key."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layer as K
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import ops, plan
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import moe, tiled

    fold_arrive = tiled.fold_arrive
    digest = f"{plan.source_digest()} late {bid} {us}"

    @ops.traced
    def late_arrive(g, counter, arrivals):
        if g.bid == bid:
            start = ops.memrealtime()
            now = start
            while now - start < fx.Int64(us * 100):  # a 100 MHz clock
                now = ops.memrealtime()
        return fold_arrive(g, counter, arrivals)

    with (
        patch.object(tiled, "fold_arrive", late_arrive),
        patch.object(moe, "fold_arrive", late_arrive),
        patch.object(plan, "source_digest", lambda: digest),
        patch.object(K, "_BUILDS", {}),
    ):
        yield


def _check_late_workgroups(model, cfg) -> None:
    """Every `LATE_CASES` step against the undelayed step from the same caches."""
    from vllm.forward_context import set_forward_context

    decode = model.specialized_decode
    cases = LATE_CASES[L.BLOCKS]
    steps, undelayed, bad = {}, {}, []

    def run(rows):
        ids, pos, md, snap = steps[rows]
        _restore_caches(model, snap)
        with set_forward_context(md, cfg):
            out = model(ids, pos).clone()
            model.after_specialized_decode_step()
        torch.accelerator.synchronize()
        return out

    for rows in sorted({rows for rows, _ in cases}):
        step = _make_step_inputs(model, rows, seed=100 + rows)
        steps[rows] = (*step, _snapshot_caches(model))
        undelayed[rows] = run(rows)
        assert torch.equal(run(rows), undelayed[rows]), f"{rows} rows: not repeatable"
    for rows, bid in cases:
        epoch = decode.launch.epoch[0].item()
        with _late_workgroup(bid, LATE_US):
            out = run(rows)
        # one step of the kernels, built with the delay: `_BUILDS` starts empty
        assert decode.launch.epoch[0].item() == epoch + 1
        case = f"{rows} rows, workgroup {bid}"
        if int(decode.launch.health[0]):
            bad.append(f"{case}: a wait gave up")
            break
        changed = (out != undelayed[rows]).any(dim=1).nonzero().flatten().tolist()
        if changed:
            bad.append(f"{case}: output rows {changed} changed")
        print(f"[late {LATE_US} us] {case}: {changed or 'bit-identical'}", flush=True)
    assert not bad, "; ".join(bad)


@contextmanager
def _loaded_model(rank: int, port: int, tp: int, sizes: list[int], name: str):
    """`(model, config, GDN caches)`: the 3-layer model `name` on random weights
    and caches, captured at `sizes`, in this process's rank."""
    import torch.distributed as dist

    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.fused_moe import utils as moe_utils
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    os.environ["VLLM_ROCM_USE_AITER"] = "1"
    os.environ["VLLM_ROCM_USE_AITER_MOE"] = "1"
    os.environ["VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS"] = "1"
    os.environ["AITER_BYPASS_TUNE_CONFIG"] = "1"
    torch.accelerator.set_device_index(rank)
    sh = L.shard(tp, name)
    cfg = _make_vllm_config(sizes, tp, name)
    # Flash-Next's shared expert, quantized online, runs as a routed one
    fuse = nullcontext()
    if name == L.FLASH_NEXT:
        fuse = patch.object(
            moe_utils,
            "is_shared_expert_quant_fse_compatible",
            return_value=(True, None),
        )
    try:
        with set_current_vllm_config(cfg):
            init_distributed_environment(
                world_size=tp,
                rank=rank,
                distributed_init_method=f"tcp://127.0.0.1:{port}",
                local_rank=rank,
                backend="nccl",
            )
            initialize_model_parallel(tensor_model_parallel_size=tp)
            init_workspace_manager(torch.device("cuda"))
            prev_default_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                with torch.device("cuda"), fuse:
                    model = Qwen4ExpForCausalLM(vllm_config=cfg)
            finally:
                torch.set_default_dtype(prev_default_dtype)
            with torch.device("cuda"):
                _init_weights(model, sh, seed=42, rank=rank)
                process_weights_after_loading(
                    model, cfg.model_config, torch.device("cuda")
                )
                gdn_caches = _bind_test_caches(
                    model, sh, max_rows=sh.MAX_TOKENS + 16, rank=rank
                )
        yield model, cfg, gdn_caches
        dist.barrier()
    finally:
        reset_workspace_manager()
        cleanup_dist_env_and_memory()


def _check_padded_graph(model, cfg, gdn_caches, step, real_rows, **kwargs) -> None:
    """The step `(input_ids, positions, attn_metadata)`, whose rows from
    `real_rows` on are padding: a graph of it gives the eager step's rows and
    leaves the null block's GDN states alone."""
    from vllm.forward_context import set_forward_context

    ids, pos, md = step
    what = f"padded graph ({real_rows}->{len(ids)})"
    snap = _snapshot_caches(model)
    null_before = [[state[0].clone() for state in states] for states in gdn_caches]

    # Eager reference on the exact padded batch, then a warm-up before the capture
    with set_forward_context(md, cfg):
        eager_out = model(ids, pos, **kwargs).clone()
        torch.accelerator.synchronize()
        _restore_caches(model, snap)
        model(ids, pos, **kwargs)
    torch.accelerator.synchronize()
    _restore_caches(model, snap)

    graph = torch.cuda.CUDAGraph()
    with set_forward_context(md, cfg), torch.cuda.graph(graph):
        graph_out = model(ids, pos, **kwargs)
    torch.accelerator.synchronize()
    _restore_caches(model, snap)
    epoch = model.specialized_decode.launch.epoch[0].item()
    graph.replay()
    torch.accelerator.synchronize()
    assert model.specialized_decode.launch.epoch[0].item() == epoch + 1

    graph_diff = _row_rel_l2(graph_out[:real_rows], eager_out[:real_rows])
    assert graph_diff < T2_GRAPH_RTOL, f"{what}: rel L2 {graph_diff:.4e}"
    for states, before in zip(gdn_caches, null_before):
        for state, was in zip(states, before):
            assert torch.equal(state[0], was), what


def _worker(rank: int, port: int, tp: int, late: bool = False) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.qwen4_exp.amd.specialized_decode import runtime
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.decode import (
        SpecializedDecode,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layer as K

    # `--monokernel` refuses TP2 at startup; the TP2 test runs the TP2 kernels.
    runtime.SERVED_TPS = L.TPS
    sh = L.shard(tp)
    loaded = _loaded_model(rank, port, tp, CAPTURE_WIDTHS, L.FLASH_NEXT)
    with loaded as (model, cfg, gdn_caches):
        with set_current_vllm_config(cfg):
            # vLLM's communicators read QuickReduce's settings once, above; the
            # decode reads them at its build (the launch state) and in each
            # `Launcher.keys` call (the builds a step runs)
            with patch.dict(os.environ, QR_INT4):
                model.build_specialized_decode()
                decode = model.specialized_decode
                assert decode is not None
                codecs = _codecs(decode)
                assert codecs == {
                    (tp, w, "int4" if tp == 2 and w >= QR_INT4_FROM else "bf16")
                    for w in CAPTURE_WIDTHS
                }, f"TP{tp} layer builds: {sorted(codecs)}"
                label = "bf16/int4 (int4 from 8 rows)" if tp == 2 else "bf16"
                assert decode.launch.allreduce == label, (
                    f"TP{tp} launch state: {decode.launch.allreduce} lines"
                )
            # the steps below run exact bf16 lines, which the T2 bounds are for
            # (the launch state keeps its start-up label); compile their builds
            # before any launch, as the decode's build does
            codecs = _codecs(decode)
            assert codecs == {(tp, w, "bf16") for w in CAPTURE_WIDTHS}, (
                f"TP{tp} layer builds after the restore: {sorted(codecs)}"
            )
            for key in _builds(decode):
                K.compile_only(key)
            decode.bind_caches()

        if late:
            _check_late_workgroups(model, cfg)
            return
        run_calls = 0
        orig_run = SpecializedDecode.run

        def _tracked_run(self, *args, **kwargs):
            nonlocal run_calls
            run_calls += 1
            return orig_run(self, *args, **kwargs)

        SpecializedDecode.run = _tracked_run  # type: ignore[method-assign]

        # (a) T2 two-sided accuracy & execution proof across widths
        for width in (1, 5, 16, 48):
            ids, pos, md = _make_step_inputs(model, width, seed=100 + width)
            snap = _snapshot_caches(model)

            prev_epoch = decode.launch.epoch[0].item()
            prev_calls = run_calls
            with set_forward_context(md, cfg):
                mono_out = model(ids, pos)
                model.after_specialized_decode_step()
            torch.accelerator.synchronize()
            assert decode.launch.epoch[0].item() == prev_epoch + 1
            assert run_calls == prev_calls + 1

            _restore_caches(model, snap)
            model.specialized_decode = None
            with set_forward_context(md, cfg):
                stock_out = model(ids, pos)
            torch.accelerator.synchronize()
            model.specialized_decode = decode

            # Two-sided comparison against pure-torch unquantized float64
            # reference (RFC #68016 T2 contract: |mono - f64| <= |stock - f64|).
            from vllm.distributed import get_tp_group

            tp_dev_group = get_tp_group().device_group
            f64_exact = _ref_model_f64(
                model, ids, pos, md, snap, tp_dev_group, sh, exact_activations=True
            )
            mono_exact_err = _row_rel_l2(mono_out, f64_exact)
            stock_exact_err = _row_rel_l2(stock_out, f64_exact)
            if rank == 0:
                print(
                    f"[T2 width={width}] mono vs exact_f64={mono_exact_err:.4e}, "
                    f"stock vs exact_f64={stock_exact_err:.4e}",
                    flush=True,
                )
            assert mono_exact_err < T2_EXACT_RTOL, (
                f"width={width}: mono vs exact_f64 {mono_exact_err:.4e} >= "
                f"{T2_EXACT_RTOL}"
            )
            assert mono_exact_err <= max(T2_TWO_SIDED_SLACK * stock_exact_err, 1e-2), (
                f"width={width}: mono vs exact_f64 ({mono_exact_err:.4e}) worse than "
                f"stock vs exact_f64 ({stock_exact_err:.4e})"
            )

        # (b) M = Shard.MAX_TOKENS + 1 and an uncaptured width (M = 7):
        # clean fallback
        for fb_rows in (7, sh.MAX_TOKENS + 1):
            ids, pos, md = _make_step_inputs(model, fb_rows, seed=500 + fb_rows)
            prev_epoch = decode.launch.epoch[0].item()
            prev_calls = run_calls
            with set_forward_context(md, cfg):
                assert model.plan_specialized_decode(ids, pos, None) is None
                fb_out = model(ids, pos)
            torch.accelerator.synchronize()
            assert fb_out.shape == (fb_rows, sh.HIDDEN)
            assert decode.launch.epoch[0].item() == prev_epoch
            assert run_calls == prev_calls

        # (c) Weight-reload refusal
        with pytest.raises(RuntimeError, match="does not support reloading"):
            model.load_weights([])

        # (d) Padded FULL_DECODE_ONLY CUDA-graph capture & replay
        for real_rows, cap_width in ((5, 8), (45, 48)):
            step = _make_step_inputs(
                model, cap_width, real_rows=real_rows, seed=900 + cap_width
            )
            _check_padded_graph(model, cfg, gdn_caches, step, real_rows)


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(L.BLOCKS < 256, reason=f"TP2 on {L.BLOCKS} CUs")
def test_tp2_specialized_decode_layers():
    """Run the 3-layer TP2 specialized-decode verification across 2 GPUs."""
    from vllm.utils.network_utils import get_open_port

    port = get_open_port()
    mp.spawn(_worker, args=(port, 2), nprocs=2, join=True)


def test_tp1_specialized_decode_layers():
    """The same verification at TP1 on one GPU, with vLLM's QSA indexer and
    attention between `qsa_front` and `qsa_back`."""
    from vllm.utils.network_utils import get_open_port

    port = get_open_port()
    mp.spawn(_worker, args=(port, 1), nprocs=1, join=True)


def test_tp1_late_workgroup():
    """A workgroup that arrives late at the folds of a TP1 step changes no output
    bit and stops no wait."""
    from vllm.utils.network_utils import get_open_port

    port = get_open_port()
    mp.spawn(_worker, args=(port, 1, True), nprocs=1, join=True)


def _one_worker(rank: int, port: int) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.distributed import get_tp_group
    from vllm.forward_context import set_forward_context
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.mono import MonoDecode
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.one import OneDecode

    sh = L.shard(1, L.QWEN4_35B)
    loaded = _loaded_model(rank, port, 1, ONE_SIZES, L.QWEN4_35B)
    with loaded as (model, cfg, gdn_caches):
        with set_current_vllm_config(cfg):
            model.build_specialized_decode()
        decode = model.specialized_decode
        assert isinstance(decode, OneDecode)
        assert decode.config.widths == (16, 17, 32, 64, 128)
        decode.bind_caches()

        def inputs(rows, **kwargs):
            """A step, and what its PLE block reads beside the token ids."""
            step = _make_step_inputs(model, rows, seed=rows, **kwargs)
            g = torch.Generator().manual_seed(rows)
            context = torch.randint(1, 200, (rows, 2), generator=g, dtype=torch.int32)
            qsl = step[2][model.model.layers[1].ple.prefix].query_start_loc
            ple = dict(query_start_loc=qsl, ngram_context=context.to(qsl.device))
            return step, ple

        def run(step, ple):
            """The step's output, and how many steps the launches ran for it."""
            ids, pos, md = step
            epoch = decode.launch.epoch[0].item()
            with set_forward_context(md, cfg):
                out = model(ids, pos, **ple)
                model.after_specialized_decode_step()
            torch.accelerator.synchronize()
            return out, decode.launch.epoch[0].item() - epoch

        def exact(step, ple, snap, shared, exact_activations=True):
            args = model, *step, snap, get_tp_group().device_group, sh
            with set_forward_context(step[2], cfg):
                return _ref_model_f64(
                    *args,
                    exact_activations=exact_activations,
                    shared=shared,
                    ngram_context=ple["ngram_context"],
                )

        # Accuracy. The launches run the bf16 shared expert from an MXFP4 copy, so
        # their error is measured against, and bounded by, those formats' own: the
        # reference with their activations and rounding. The bound is on the rows'
        # root mean square, which moves less from input to input than the worst row.
        for width in decode.config.widths:
            step = inputs(width)
            snap = _snapshot_caches(model)
            out, launched = run(*step)
            assert launched == 1
            caches = _snapshot_caches(model)
            _restore_caches(model, snap)
            model.specialized_decode = None
            stock, launched = run(*step)
            assert launched == 0
            model.specialized_decode = decode
            for i, layer in enumerate(model.model.layers):
                for j, (got, want) in enumerate(zip(caches[i], _caches(layer))):
                    err = _row_rel_l2(got, want)
                    assert err < T2_EXACT_RTOL, (width, i, j, err)
            copy, own = (exact(*step, snap, fmt) for fmt in ("mxfp4", "bf16"))
            errors = {
                "launches": _row_errors(out, copy),
                "their formats": _row_errors(exact(*step, snap, "mxfp4", False), copy),
                "stock": _row_errors(stock, own),
                "launches, bf16 shared expert": _row_errors(out, own),
            }
            rms = {what: e.square().mean().sqrt().item() for what, e in errors.items()}
            for what, e in errors.items():
                print(
                    f"[Qwen4-35B-A3B width={width}] to exact f64: rms "
                    f"{rms[what]:.4e}, worst row {e.max():.4e}: {what}",
                    flush=True,
                )
            assert errors["launches"].max() < T2_EXACT_RTOL, width
            assert rms["launches"] <= T2_TWO_SIDED_SLACK * rms["their formats"], width

        # Steps without a wide graph: 8 rows are `runtime.mono`'s, the others vLLM's
        narrow = []

        def narrow_forward(self, step, input_ids, *args):
            narrow.append(step.nreq)
            return torch.zeros(len(input_ids), sh.HIDDEN, device="cuda")

        with patch.object(MonoDecode, "forward", narrow_forward):
            for rows in (8, 12, 24, 129):
                out, launched = run(*inputs(rows))
                assert (len(out), launched) == (rows, 0)
        assert narrow == [8]

        with pytest.raises(RuntimeError, match="does not support reloading"):
            model.load_weights([])

        for real_rows, width in ((9, 16), (20, 32), (100, 128)):
            step, ple = inputs(width, real_rows=real_rows)
            _check_padded_graph(model, cfg, gdn_caches, step, real_rows, **ple)


@pytest.mark.skipif(L.BLOCKS < 256, reason=f"Qwen4-35B-A3B on {L.BLOCKS} CUs")
def test_qwen4_35b_wide_steps():
    """Three layers of Qwen4-35B-A3B on vLLM's modules, a GDN layer, one behind the
    PLE block and a QSA layer: its wide steps on one GPU."""
    from vllm.utils.network_utils import get_open_port

    mp.spawn(_one_worker, args=(get_open_port(),), nprocs=1, join=True)
