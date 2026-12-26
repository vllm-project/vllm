# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""T2 model/layer tests for Qwen3.8-Flash-Next specialized decode (TP2):

- Two-sided decode accuracy across widths (1, 5, 16, 48): `SpecializedDecode`
  and stock `Qwen4ExpForCausalLM.forward` against a pure-torch float64
  reference on identical weights and caches, with execution proof (`epoch`
  increment and `SpecializedDecode.run` call count).
- Clean fallback at `M = 193` (`MAX_TOKENS + 1`) and uncaptured width (`M = 7`).
- Weight-reload refusal (`model.load_weights([])` raises `RuntimeError`).
- Padded `FULL_DECODE_ONLY` CUDA-graph capture & replay (`5 -> 8`, `45 -> 48`)
  with `NULL_BLOCK_ID` / `-1` state-slot padding.
- The same with `--enable-hc-sp-replicated-moe` in each decode layout (`copy`,
  `shares`), at widths up to `MAX_TOKENS` (192), and proof that a fallback
  step runs the whole experts.
"""

import os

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

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from tests.models.qwen4_exp.amd_specialized_decode import reference as ref  # noqa: E402
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L  # noqa: E402

CAPTURE_WIDTHS = [1, 5, 8, 16, 48]
T2_EXACT_RTOL = 7e-2  # 3-layer TP2 worst-row rel L2 vs exact f64 (meas <=5.5e-2)
T2_TWO_SIDED_SLACK = 1.05  # mono error <= 1.05x stock error vs exact f64
T2_GRAPH_RTOL = 2e-3  # measured ~9e-4 (within 1 bf16 ulp across 3 layers)


def _row_rel_l2(a: torch.Tensor, b: torch.Tensor, floor: float = 1e-12) -> float:
    a2 = a.double().cpu().reshape(a.shape[0], -1)
    b2 = b.double().cpu().reshape(b.shape[0], -1)
    return ((a2 - b2).norm(dim=1) / b2.norm(dim=1).clamp(min=floor)).max().item()


def _make_vllm_config(capture_sizes: list[int], layout: str | None = None):
    """`layout`: with `--enable-hc-sp-replicated-moe` (and the `--enable-hc-sp`
    it needs), the decode layout `copy` or `shares`; None for neither."""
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

    text_cfg = Qwen4ExpTextConfig(  # type: ignore[call-arg]
        vocab_size=256,
        eos_token_id=0,
        hidden_size=L.HIDDEN,
        intermediate_size=L.MOE_INTER,
        hc_count=L.HC,
        hc_lowrank=L.LOWRANK,
        num_hidden_layers=3,
        layer_types=["linear_attention", "linear_attention", "indexed_attention"],
        linear_num_key_heads=L.GDN_NK,
        linear_num_value_heads=L.GDN_NV,
        linear_key_head_dim=L.GDN_DK,
        linear_value_head_dim=L.GDN_DV,
        linear_conv_kernel_dim=L.CONV_TAPS,
        num_attention_heads=L.QSA_HEADS,
        num_key_value_heads=L.QSA_KV_HEADS,
        head_dim=L.QSA_DIM,
        num_experts=L.EXPERTS,
        num_experts_per_tok=L.TOPK,
        moe_intermediate_size=L.MOE_INTER,
        shared_expert_intermediate_size=L.SHARED_INTER,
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
        ple_layer_ids=[],
        rms_norm_eps=1e-6,
    )
    quant_cfg = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={
                "*mlp.experts*": "mxfp4",
                # `copy`'s whole experts (`mlp.replicated.experts`)
                "*mlp.replicated.experts*": "mxfp4",
                "*mlp.shared_expert*": "mxfp4",
                "*in_proj_qkvz*": "mxfp4",
                "*linear_attn.out_proj*": "mxfp4",
            },
        )
    )
    replicated = (
        dict(
            enable_hc_sp=True,
            enable_hc_sp_replicated_moe=True,
            hc_sp_replicated_moe_decode_layout=layout,
        )
        if layout
        else {}
    )
    cfg = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=L.TP, **replicated),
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
    return cfg


def _init_weights(model: torch.nn.Module, seed: int = 42, rank: int = 0) -> None:
    """Materialize any meta tensors on CUDA and initialize all parameters
    deterministically with well-scaled values (distinct per TP rank where
    sharded, identical on replicated weights)."""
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
                elif "norm" in name or "hc_norm" in name:
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.05
                elif "A_log" in name:
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.3
                elif name.endswith("mlp.gate.weight"):
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.20
                elif name.endswith("routed_experts.w13_weight"):
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.02
                    rip = param.shape[1] // 2
                    val[:, L.RI : rip] = 0.0
                    val[:, rip + L.RI :] = 0.0
                elif name.endswith("routed_experts.w2_weight"):
                    val = torch.randn(param.shape, generator=g, device="cpu") * 0.02
                    val[:, :, L.RI :] = 0.0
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


def _whole_experts(mlp):
    """The replicated MoE's whole experts: `copy` keeps them beside the TP2
    shards, `shares` in place of them."""
    return mlp.replicated["experts"] if mlp.replicated is not None else mlp.experts


def _init_whole_experts(model, rank: int, seed: int = 4242) -> None:
    """Replicated MoE: one set of whole experts, the same on both ranks (as
    every rank loads them from the checkpoint), and with `copy` each rank's
    TP2 shard of them beside it, padded as vLLM pads a shard (as the model's
    loader tees the checkpoint into both). Stock steps, kernels and the f64
    reference then read the same experts. bf16, before the online MXFP4
    quantization; `RI` (320) is a whole number of its 32-wide blocks, so a
    shard's codes and scales are the whole experts' rows and columns."""
    with torch.no_grad():
        for i, layer in enumerate(model.model.layers):
            mlp = layer.mlp
            shards = mlp.experts.routed_experts if mlp.replicated is not None else None
            ex = _whole_experts(mlp).routed_experts
            g = torch.Generator(device="cuda").manual_seed(seed + i)
            w13 = torch.randn(ex.w13_weight.shape, generator=g, device="cuda") * 0.02
            w2 = torch.randn(ex.w2_weight.shape, generator=g, device="cuda") * 0.02
            ex.w13_weight.copy_(w13)
            ex.w2_weight.copy_(w2)
            if shards is None:
                continue
            rip = shards.w13_weight.shape[1] // 2
            shards.w13_weight.zero_()
            shards.w2_weight.zero_()
            for h in range(2):  # gate, up
                src = slice(
                    h * L.MOE_INTER + rank * L.RI, h * L.MOE_INTER + (rank + 1) * L.RI
                )
                shards.w13_weight[:, h * rip : h * rip + L.RI] = w13[:, src]
            shards.w2_weight[..., : L.RI] = w2[..., rank * L.RI : (rank + 1) * L.RI]


def _bind_test_caches(
    model, max_rows: int, rank: int = 0, page: int = 64, cpage: int = 64
):
    """Allocate and bind GDN conv/recurrent states and QSA main/indexer caches."""
    dev = next(model.parameters()).device
    slots = max_rows + 8
    g_sharded = torch.Generator(device=dev).manual_seed(777 + rank * 31)
    g_rep = torch.Generator(device=dev).manual_seed(888)
    gdn_caches = []
    for layer in model.model.layers:
        if layer.layer_type == "linear_attention":
            conv = (
                torch.randn(
                    slots,
                    L.CONV_TAPS - 1,
                    L.CONV_DIM,
                    generator=g_sharded,
                    dtype=torch.bfloat16,
                ).to(dev)
                * 0.1
            )
            ssm = (
                torch.randn(
                    slots,
                    L.NV,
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
                    1,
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


def _snapshot_caches(model) -> dict:
    snap: dict = {}
    for i, layer in enumerate(model.model.layers):
        if layer.layer_type == "linear_attention":
            c, s = layer.linear_attn.kv_cache
            snap[i] = (c.clone(), s.clone())
        else:
            a = layer.self_attn
            snap[i] = (
                a.kv_cache.clone(),
                a.indexer.raw_key_cache.kv_cache.clone(),
                a.indexer.compressed_key_cache.kv_cache.clone(),
            )
    return snap


def _restore_caches(model, snap: dict) -> None:
    for i, layer in enumerate(model.model.layers):
        if layer.layer_type == "linear_attention":
            c, s = layer.linear_attn.kv_cache
            c.copy_(snap[i][0])
            s.copy_(snap[i][1])
        else:
            a = layer.self_attn
            a.kv_cache.copy_(snap[i][0])
            a.indexer.raw_key_cache.kv_cache.copy_(snap[i][1])
            a.indexer.compressed_key_cache.kv_cache.copy_(snap[i][2])


def _dequant_linear(linear) -> torch.Tensor:
    """Dequantize an online-MXFP4 linear layer's weight to float64."""
    w = linear.weight.data
    ws = linear.weight_scale.data
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.guards import (
        mxfp4_shuffled,
    )

    if mxfp4_shuffled(linear):
        return _dequant_shuffled(w, ws)
    return ref.dequant_mx(w.cpu(), ws.T.contiguous().cpu())


def _dequant_shuffled(w: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    """Float64 `[N, K]` of MXFP4 codes `w` `[N, K / 2]` and E8M0 scales `ws`
    (`N` rows of `K / 32` padded to 8) in AITER's shuffled layouts
    (`shuffle_weight` with layout (16, 16), `e8m0_shuffle`), unshuffled on
    the host."""
    w = w.cpu().view(torch.uint8)
    n, kb = w.shape
    cols = kb // 16
    pad = (cols + 7) // 8 * 8
    w_u = w.view(n // 16, kb // 16, 16, 16).permute(0, 2, 1, 3).contiguous().view(n, kb)
    ws_u = (
        ws.cpu()
        .view(torch.uint8)
        .view(n // 32, pad // 8, 4, 16, 2, 2)
        .permute(0, 5, 3, 1, 4, 2)
        .contiguous()
        .view(n, pad)[:, :cols]
    )
    return ref.dequant_mx(w_u, ws_u)


class _DequantExperts:
    """Shuffled MXFP4 experts `[E, N, K / 2]` as the MoE references read
    them: `self[e]` is expert `e` dequantized to float64 `[N, K]` at each
    read, from one host copy of the layer's codes and scales. Every expert at
    once would hold 11.3 GiB a layer of TP2 shards, or 18.8 GiB of whole
    experts, on each rank, and about twice that while `dequant_mx` runs."""

    def __init__(self, w: torch.Tensor, ws: torch.Tensor):
        self.w = w.data.cpu().view(torch.uint8)
        e_all, n, kb = self.w.shape
        pad = (kb // 16 + 7) // 8 * 8
        self.ws = ws.data.cpu().view(torch.uint8).view(e_all, n, pad)

    def __getitem__(self, e: int) -> torch.Tensor:
        return _dequant_shuffled(self.w[e], self.ws[e])


def _dequant_moe_weights(ex) -> tuple[_DequantExperts, _DequantExperts]:
    """Shuffled routed+shared MoE weights `[E, N, K]`, dequantized to float64
    an expert at a time (`_DequantExperts`)."""
    return (
        _DequantExperts(ex.w13_weight, ex.w13_weight_scale),
        _DequantExperts(ex.w2_weight, ex.w2_weight_scale),
    )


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
    *,
    exact_activations: bool = False,
) -> torch.Tensor:
    """Pure-torch float64 reference of the 3-layer TP2 model on identical
    weights and caches (`exact_activations=True` keeps unquantized float64
    activations throughout per RFC #68016; `False` emulates MXFP4 MoE
    activation quantization and bf16 rounding points)."""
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
        eps = layer.attn_hyper_connection.config.rms_norm_eps
        ahc = layer.attn_hyper_connection
        mixed, inj_a, _, _, _ = ref.gated_residual(
            state,
            ahc.hc_norm.weight.cpu(),
            ahc.input_mix_weight_down_block_inject.weight.cpu(),
            ahc.input_mix_weight_up.weight.cpu(),
            torch.zeros(rows, L.HIDDEN, dtype=torch.float64),
            L.HC,
            L.LOWRANK,
            eps,
        )
        if layer.layer_type == "linear_attention":
            g = layer.linear_attn
            m = md[g.prefix]
            conv_s, ssm_s = snap[i]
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
            mq, mgate, mk, mv, ix_q, _, _ = ref.qsa_prepare_ref(
                ixqk,
                qkv,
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
            )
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
            hd = L.QSA_DIM
            attn_out = torch.zeros(rows, L.QSA_HEADS // L.TP, hd, dtype=torch.float64)
            kv_cpu = kv_s.cpu().double().clone()
            ms_cpu = main_m.slot_mapping.cpu()
            for r in range(rows):
                ms = int(ms_cpu[r])
                if ms >= 0:
                    kv_cpu[ms // page, 0, ms % page, :hd] = mk[r]
                    kv_cpu[ms // page, 0, ms % page, hd:] = mv[r]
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
                rec = kv_cpu[tbl_cpu[r, t // page].long(), 0, t % page]
                k, v = rec[:, :hd], rec[:, hd:]
                p = torch.softmax(mq[r] @ k.T / hd**0.5, dim=-1)
                attn_out[r] = p @ v
            core = (attn_out * torch.sigmoid(mgate)).reshape(rows, -1)
            y_loc = core @ attn.o_proj.weight.cpu().double().T

        y_d = y_loc.to(dev)
        dist.all_reduce(y_d, group=tp_group)
        y_attn = y_d.cpu()
        state = state.view(rows, L.HC, L.HIDDEN) + y_attn[:, None, :] * inj_a[..., None]
        state = state.view(rows, L.HC_HIDDEN)

        mhc = layer.mlp_hyper_connection
        mixed_m, inj_m, _, _, _ = ref.gated_residual(
            state,
            mhc.hc_norm.weight.cpu(),
            mhc.input_mix_weight_down_block_inject.weight.cpu(),
            mhc.input_mix_weight_up.weight.cpu(),
            torch.zeros(rows, L.HIDDEN, dtype=torch.float64),
            L.HC,
            L.LOWRANK,
            eps,
        )
        rip = experts_rip(layer.mlp)
        w_gate = router_gate(layer.mlp).cpu()
        w13d, w2d = _dequant_moe_weights(layer.mlp.experts.routed_experts)
        moe_fn = ref.exact_moe if exact_activations else ref.moe
        # `shares`: each rank holds the whole experts, the sum of both shares
        whole = layer.mlp.experts.moe_config.tp_size == 1
        y_mlp_loc, _, _ = moe_fn(
            mixed_m, w_gate, w13d, w2d, L.EXPERTS, L.TOPK, rip if whole else L.RI, rip
        )
        del w13d, w2d  # the next layer's host copy then replaces this one
        ym_d = y_mlp_loc.to(dev)
        if not whole:
            dist.all_reduce(ym_d, group=tp_group)
        y_mlp = ym_d.cpu()
        state = state.view(rows, L.HC, L.HIDDEN) + y_mlp[:, None, :] * inj_m[..., None]
        state = state.view(rows, L.HC_HIDDEN)

    mixer = model.model.hyper_connection_mixer
    x_f = state.double().view(rows, L.HC, L.HIDDEN)
    rrms = torch.rsqrt(x_f.pow(2).mean(-1) + mixer.config.rms_norm_eps)
    yn = x_f * rrms[..., None]
    hc_w = mixer.hc_norm.weight.cpu().double().view(L.HC, L.HIDDEN)
    xn = ref.bf(yn + yn * hc_w).view(rows, L.HC_HIDDEN)
    dn = ref.bf(xn @ mixer.input_mix_weight_down.weight.cpu().double().T)
    low = ref.bf(torch.nn.functional.silu(dn / L.HC))
    gate = ref.bf(low @ mixer.input_mix_weight_up.weight.cpu().double().T)
    return ref.bf((torch.sigmoid(gate) * xn).view(rows, L.HC, L.HIDDEN).sum(1) / L.HC)


def _tp2_worker(rank: int, port: int, layout: str | None = None) -> None:
    import torch.distributed as dist

    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.decode import (
        SpecializedDecode,
    )
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    os.environ["VLLM_ROCM_USE_AITER"] = "1"
    os.environ["VLLM_ROCM_USE_AITER_MOE"] = "1"
    os.environ["VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS"] = "1"
    os.environ["AITER_BYPASS_TUNE_CONFIG"] = "1"
    torch.accelerator.set_device_index(rank)
    widths = (1, 5, 16, 48) + ((L.MAX_TOKENS,) if layout else ())
    cfg = _make_vllm_config(sorted(set(CAPTURE_WIDTHS) | set(widths)), layout)
    try:
        with set_current_vllm_config(cfg):
            init_distributed_environment(
                world_size=2,
                rank=rank,
                distributed_init_method=f"tcp://127.0.0.1:{port}",
                local_rank=rank,
                backend="nccl",
            )
            initialize_model_parallel(tensor_model_parallel_size=2)
            init_workspace_manager(torch.device("cuda"))

            from unittest.mock import patch

            from vllm.model_executor.layers.fused_moe import utils as moe_utils

            prev_default_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                with (
                    torch.device("cuda"),
                    patch.object(
                        moe_utils,
                        "is_shared_expert_quant_fse_compatible",
                        return_value=(True, None),
                    ),
                ):
                    model = Qwen4ExpForCausalLM(vllm_config=cfg)
            finally:
                torch.set_default_dtype(prev_default_dtype)
            with torch.device("cuda"):
                _init_weights(model, seed=42, rank=rank)
                if layout:
                    _init_whole_experts(model, rank)
                process_weights_after_loading(
                    model, cfg.model_config, torch.device("cuda")
                )
                gdn_caches = _bind_test_caches(
                    model, max_rows=L.MAX_TOKENS + 16, rank=rank
                )
            model.build_specialized_decode()
            assert model.specialized_decode is not None
            model.specialized_decode.bind_caches()

        decode = model.specialized_decode
        run_calls = 0
        orig_run = SpecializedDecode.run

        def _tracked_run(self, *args, **kwargs):
            nonlocal run_calls
            run_calls += 1
            return orig_run(self, *args, **kwargs)

        SpecializedDecode.run = _tracked_run  # type: ignore[method-assign]

        # (a) T2 two-sided accuracy & execution proof across widths
        for width in widths:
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
                model, ids, pos, md, snap, tp_dev_group, exact_activations=True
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

        # (b) M = 193 (MAX_TOKENS + 1) and uncaptured width (M = 7) clean fallback;
        # with the replicated MoE every layer's stock step runs the whole experts
        # (`copy`: `mlp.replicated.experts`, not the shards the kernels read)
        stock_moe = {"whole": 0, "shards": 0}

        def count(name):
            return lambda *_: stock_moe.__setitem__(name, stock_moe[name] + 1)

        for layer in model.model.layers if layout else ():
            _whole_experts(layer.mlp).register_forward_hook(count("whole"))
            if layer.mlp.replicated is not None:
                layer.mlp.experts.register_forward_hook(count("shards"))
        for fb_rows in (7, L.MAX_TOKENS + 1):
            ids, pos, md = _make_step_inputs(model, fb_rows, seed=500 + fb_rows)
            prev_epoch = decode.launch.epoch[0].item()
            prev_calls = run_calls
            stock_moe.update(whole=0, shards=0)
            with set_forward_context(md, cfg):
                assert model.plan_specialized_decode(ids, pos, None) is None
                fb_out = model(ids, pos)
            torch.accelerator.synchronize()
            assert fb_out.shape == (fb_rows, L.HIDDEN)
            assert decode.launch.epoch[0].item() == prev_epoch
            assert run_calls == prev_calls
            if layout:
                assert stock_moe == {"whole": len(model.model.layers), "shards": 0}

        # (c) Weight-reload refusal
        with pytest.raises(RuntimeError, match="does not support reloading"):
            model.load_weights([])

        # (d) Padded FULL_DECODE_ONLY CUDA-graph capture & replay
        for real_rows, cap_width in ((5, 8), (45, 48)):
            ids, pos, md = _make_step_inputs(
                model, cap_width, real_rows=real_rows, seed=900 + cap_width
            )
            snap = _snapshot_caches(model)
            null_conv_before = [c[0].clone() for c, _ in gdn_caches]
            null_ssm_before = [s[0].clone() for _, s in gdn_caches]

            # Eager reference on the exact padded batch
            with set_forward_context(md, cfg):
                eager_out = model(ids, pos).clone()
            torch.accelerator.synchronize()

            # Capture CUDA graph at cap_width
            _restore_caches(model, snap)
            graph = torch.cuda.CUDAGraph()
            # Warmup once before capture
            with set_forward_context(md, cfg):
                _ = model(ids, pos)
            torch.accelerator.synchronize()
            _restore_caches(model, snap)

            with set_forward_context(md, cfg), torch.cuda.graph(graph):
                graph_out = model(ids, pos)
            torch.accelerator.synchronize()

            _restore_caches(model, snap)
            graph.replay()
            torch.accelerator.synchronize()

            graph_diff = _row_rel_l2(graph_out[:real_rows], eager_out[:real_rows])
            assert graph_diff < T2_GRAPH_RTOL, (
                f"padded graph ({real_rows}->{cap_width}): rel L2 {graph_diff:.4e}"
            )
            for idx, (c, s) in enumerate(gdn_caches):
                assert torch.equal(c[0], null_conv_before[idx])
                assert torch.equal(s[0], null_ssm_before[idx])

        dist.barrier()
    finally:
        reset_workspace_manager()
        cleanup_dist_env_and_memory()


def _spawn_tp2(layout: str | None = None) -> None:
    """Run `_tp2_worker` on two ranks, each with at most 16 CPU threads and at
    most half the CPUs this process may use, unless `OMP_NUM_THREADS` is set:
    at torch's default of one a core, the two ranks oversubscribe the host and
    the float64 reference's small CPU ops wait on spinning threads."""
    from vllm.utils.network_utils import get_open_port
    from vllm.utils.system_utils import set_env_var
    from vllm.utils.torch_utils import startup_omp_num_threads

    port = get_open_port()
    threads = str(min(16, startup_omp_num_threads(2)))
    # Under a CPU quota the harness sizes the test's own process, never the ranks; a
    # spawned rank reads OMP_NUM_THREADS on import, as vLLM's engine startup relies on.
    with set_env_var("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", threads)):
        mp.spawn(_tp2_worker, args=(port, layout), nprocs=2, join=True)


@multi_gpu_test(num_gpus=2)
def test_tp2_specialized_decode_layers():
    """Run the 3-layer TP2 specialized-decode verification across 2 GPUs."""
    _spawn_tp2()


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("layout", ["copy", "shares"])
def test_tp2_replicated_moe_specialized_decode_layers(layout: str):
    """The 3-layer TP2 verification with `--enable-hc-sp-replicated-moe`: the
    kernels read the TP2 shards (`copy`) or each rank's share of the whole
    experts (`shares`) at widths up to 192, and stock steps run the whole
    experts."""
    _spawn_tp2(layout)
