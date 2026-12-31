# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-level tests of the specialized decode at TP1: a GDN, GDN, QSA model's steps,
eager and as padded CUDA graphs, against vLLM's forward and a float64 reference on the
same weights and caches, for Qwen3.8-Flash-Next and, with a PLE block, for
Qwen4-35B-A3B (`wide.runtime.one`)."""

import os
from contextlib import contextmanager
from unittest.mock import patch

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "1")
os.environ.setdefault("AITER_BYPASS_TUNE_CONFIG", "1")

import pytest
import torch
import torch.multiprocessing as mp
from transformers import Qwen4ExpTextConfig

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("the wide kernels need ROCm", allow_module_level=True)

from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import (  # noqa: E402
    platform_reasons,
)

if _why := platform_reasons(1):
    pytest.skip("; ".join(_why), allow_module_level=True)

fx = pytest.importorskip("flydsl.expr")
pytest.importorskip("aiter")

from tests.models.qwen4_exp.amd_specialized_decode import reference as ref  # noqa: E402
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L  # noqa: E402

CAPTURE_WIDTHS = [1, 5, 8, 16, 48, L.shard(1).MAX_TOKENS]
# 3-layer worst-row rel L2 vs exact f64; measured at widths 1-48: <=5.6e-2 on
# MI355X, <=5.7e-2 on MI350X
T2_EXACT_RTOL = 7e-2
T2_TWO_SIDED_SLACK = 1.05  # mono error <= 1.05x stock error vs exact f64
SLOT_PADDING = 4096  # bytes after a GDN slot's states
T2_GRAPH_RTOL = 2e-3  # measured ~9e-4 (within 1 bf16 ulp across 3 layers)
ONE_SIZES = [1, 2, 4, 8, 16, 17, 32, 64, 128]  # Qwen4-35B-A3B's decode graphs


def _row_errors(a: torch.Tensor, b: torch.Tensor, floor: float = 1e-12) -> torch.Tensor:
    a2 = a.double().cpu().reshape(a.shape[0], -1)
    b2 = b.double().cpu().reshape(b.shape[0], -1)
    return (a2 - b2).norm(dim=1) / b2.norm(dim=1).clamp(min=floor)


def _row_rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return _row_errors(a, b).max().item()


def _make_vllm_config(capture_sizes: list[int], name: str = L.FLASH_NEXT):
    from tests.config_utils import create_test_model_config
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
    from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig

    sizes = L.MODELS[name]
    # Qwen4-35B-A3B is served with only its routed experts in MXFP4
    quantized, online = "experts", []
    ple = dict(ple_layer_ids=[2], ple_embed_dim=2048, ple_conv_kernel_size=4)
    ple |= dict(ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=64)
    if name == L.FLASH_NEXT:
        quantized = "experts|shared_expert"
        online = ["*in_proj_qkvz*", "*linear_attn.out_proj*"]
        ple = dict(ple_layer_ids=[])
    text_cfg = Qwen4ExpTextConfig(  # type: ignore[call-arg]
        architectures=["Qwen4ExpForCausalLM"],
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
    # as served: the checkpoint's Quark MXFP4 experts; Flash-Next's GDN projections
    # online
    mxfp4 = {
        "dtype": "fp4",
        "qscheme": "per_group",
        "ch_axis": -1,
        "group_size": 32,
        "symmetric": None,
        "round_method": "half_even",
        "scale_type": "float",
        "scale_format": "e8m0",
        "scale_calculation_mode": "even",
    }
    quant_cfg = QuarkConfig(
        {
            "global_quant_config": {
                "input_tensors": mxfp4 | {"is_dynamic": True},
                "output_tensors": None,
                "weight": mxfp4 | {"is_dynamic": False},
                "bias": None,
            },
            "layer_quant_config": {},
            "layer_type_quant_config": {},
            "exclude": [rf"re:^(?!.*\.mlp\.({quantized})(\.|$)).*$"],
        }
    )
    if online:
        quant_cfg.online_quantization_config = OnlineQuantizationConfig(
            QuantizationConfigArgs(targets=dict.fromkeys(online, "mxfp4"))
        )
    cfg = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        cache_config=CacheConfig(
            enable_prefix_caching=True,
            mamba_ssm_cache_dtype="float32",
        ),
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE,
            decode_cudagraph_capture_request_sizes=capture_sizes,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        ),
        kernel_config=KernelConfig(monokernel=True),
        quant_config=quant_cfg,
    )
    cfg.model_config = create_test_model_config(
        text_cfg, dtype=torch.bfloat16, max_model_len=32768
    )
    cfg.compilation_config.decode_cudagraph_capture_request_sizes = list(capture_sizes)
    return cfg


def _init_weights(model: torch.nn.Module, sh: L.Shard, seed: int = 42) -> None:
    """Materialize any meta tensors on CUDA and initialize all parameters
    deterministically with well-scaled values."""
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        mxfp4_quantize,
    )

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
        params = dict(model.named_parameters())
        for idx, (name, param) in enumerate(params.items()):
            g = torch.Generator(device="cpu").manual_seed(seed + idx * 17)
            if name.endswith(("routed_experts.w13_weight", "routed_experts.w2_weight")):
                # packed codes and block scales, zero past the unpadded size
                scale = params[name + "_scale"]
                experts, out_dim, packed = param.shape
                val = torch.randn(
                    experts, out_dim, 2 * packed, generator=g, device="cpu"
                )
                val *= 0.02
                if name.endswith("w13_weight"):
                    rip = out_dim // 2
                    val[:, sh.RI : rip] = 0.0
                    val[:, rip + sh.RI :] = 0.0
                else:
                    val[:, :, sh.RI :] = 0.0
                for e in range(experts):
                    codes, scales = mxfp4_quantize(
                        val[e].to(param.device, torch.bfloat16)
                    )
                    param[e].copy_(codes.view(torch.uint8))
                    scale[e].copy_(scales.view(torch.uint8))
                continue
            if name.endswith("_weight_scale") and "routed_experts." in name:
                continue
            assert param.dtype in (torch.bfloat16, torch.float32), (name, param.dtype)
            std = 0.02
            if "embed_tokens" in name:
                std = 0.5
            elif "ngram_embedding" in name:
                std = 1.0  # as large as the state that the PLE block adds it to
            elif "norm" in name:
                std = 0.05
            elif "A_log" in name:
                std = 0.3
            elif name.endswith("mlp.gate.weight"):
                std = 0.20
            val = torch.randn(param.shape, generator=g, device="cpu") * std
            param.copy_(val.to(dtype=param.dtype, device=param.device))


@contextmanager
def _record_modules(model: torch.nn.Module):
    """Yield the list of (name, output tensors) of every module call."""
    calls: list[tuple[str, list[torch.Tensor]]] = []

    def record(name: str, output) -> None:
        outputs = output if isinstance(output, (tuple, list)) else (output,)
        tensors = [t.detach().clone() for t in outputs if isinstance(t, torch.Tensor)]
        calls.append((name, tensors))

    hooks = [
        module.register_forward_hook(lambda *args, name=name: record(name, args[-1]))
        for name, module in model.named_modules()
        if name
    ]
    try:
        yield calls
    finally:
        for hook in hooks:
            hook.remove()


def _bind_test_caches(
    model, sh: L.Shard, max_rows: int, page: int = 64, cpage: int = 64
):
    """Allocate and bind GDN conv/recurrent states and QSA main/indexer caches. A
    GDN slot is laid out as with prefix caching: the conv state, the recurrent
    state, then padding up to the attention page."""
    dev = next(model.parameters()).device
    slots = max_rows + 8
    g_sharded = torch.Generator(device=dev).manual_seed(777)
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
            conv_bytes, ssm_bytes = conv[0].numel() * 2, ssm[0].numel() * 4
            slot = conv_bytes + ssm_bytes + SLOT_PADDING
            pool = torch.zeros(slots * slot, dtype=torch.uint8, device=dev)
            views = []
            for state, offset in ((conv, 0), (ssm, conv_bytes)):
                size = state.element_size()
                view = pool.view(state.dtype).as_strided(
                    state.shape, (slot // size, *state.stride()[1:]), offset // size
                )
                views.append(view.copy_(state))
            layer.linear_attn.kv_cache = views
            gdn_caches.append(tuple(views))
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
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.guards import (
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
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.guards import (
        experts_rip,
    )

    rows = input_ids.shape[0]
    embeds = model.model.embed_input_ids(input_ids).double().cpu()
    state = embeds.repeat(1, L.HC)

    for i, layer in enumerate(model.model.layers):
        if layer.ple is not None:
            layer.ple.kv_cache[0].copy_(snap[i][-1])
            qsl = md[layer.ple.prefix].query_start_loc
            hidden = ref.bf(state).to(qsl.device, torch.bfloat16)  # rounded already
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

        state = state.view(rows, L.HC, sh.HIDDEN) + y_loc[:, None, :] * inj_a[..., None]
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
        w_gate = torch.cat(
            [layer.mlp.gate.weight, layer.mlp.shared_expert_gate.weight]
        ).cpu()
        w13d, w2d = _dequant_moe_weights(layer.mlp, shared)
        moe_fn = ref.exact_moe if exact_activations else ref.moe
        y_mlp, _, _ = moe_fn(
            mixed_m, w_gate, w13d, w2d, sh.EXPERTS, sh.TOPK, sh.RI, rip
        )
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


# (rows, workgroup) cases by grid that changed the output, or left a wait without
# its arrival, while the GDN projection and output shared fold counters. The last
# ones made a wait give up, which spoils later launches. Found on MI350X (128: with
# the grid forced). The delay must outlast the other workgroups' output units.
LATE_US = 250
# words of the health header no kernel uses: the late workgroup's fold arrivals,
# and those after every other arrival of their fold
LATE_WORDS = (1, 2)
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
        last = fold_arrive(g, counter, arrivals)
        if (g.bid == bid) & (g.tid == 0):
            ops.atomic_add(g.health + fx.Int64(4 * LATE_WORDS[0]), 1)
            if last:
                ops.atomic_add(g.health + fx.Int64(4 * LATE_WORDS[1]), 1)
        return last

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
            decode.after_step()
        torch.accelerator.synchronize()
        return out

    for rows in sorted({rows for rows, _ in cases}):
        step = _make_step_inputs(model, rows, seed=100 + rows)
        steps[rows] = (*step, _snapshot_caches(model))
        undelayed[rows] = run(rows)
        assert torch.equal(run(rows), undelayed[rows]), f"{rows} rows: not repeatable"
    for rows, bid in cases:
        epoch = decode.launch.epoch[0].item()
        decode.launch.health[list(LATE_WORDS)] = 0
        with _late_workgroup(bid, LATE_US):
            out = run(rows)
        # one step of the kernels, built with the delay: `_BUILDS` starts empty
        assert decode.launch.epoch[0].item() == epoch + 1
        case = f"{rows} rows, workgroup {bid}"
        if int(decode.launch.health[0]):
            bad.append(f"{case}: a wait gave up")
            break
        arrivals, last = decode.launch.health[list(LATE_WORDS)].tolist()
        assert 0 < last == arrivals, f"{case}: last in {last} of {arrivals} folds"
        changed = (out != undelayed[rows]).any(dim=1).nonzero().flatten().tolist()
        if changed:
            bad.append(f"{case}: output rows {changed} changed")
        print(
            f"[late {LATE_US} us] {case}: last in {last} of {arrivals} folds, "
            f"{changed or 'bit-identical'}",
            flush=True,
        )
    assert not bad, "; ".join(bad)


@contextmanager
def _loaded_model(port: int, sizes: list[int], name: str):
    """`(model, config, GDN caches)`: the 3-layer model `name` on random weights
    and caches, with decode graphs of `sizes`."""
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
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
    torch.accelerator.set_device_index(0)
    sh = L.shard(1, name)
    cfg = _make_vllm_config(sizes, name)
    try:
        with set_current_vllm_config(cfg):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"tcp://127.0.0.1:{port}",
                local_rank=0,
                backend="nccl",
            )
            initialize_model_parallel(tensor_model_parallel_size=1)
            init_workspace_manager(torch.device("cuda"))

            prev_default_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                with torch.device("cuda"):
                    model = Qwen4ExpForCausalLM(vllm_config=cfg)
            finally:
                torch.set_default_dtype(prev_default_dtype)
            with torch.device("cuda"):
                _init_weights(model, sh, seed=42)
                process_weights_after_loading(
                    model, cfg.model_config, torch.device("cuda")
                )
                gdn_caches = _bind_test_caches(model, sh, max_rows=sh.MAX_TOKENS + 16)
        yield model, cfg, gdn_caches
    finally:
        reset_workspace_manager()
        cleanup_dist_env_and_memory()


def _check_padded_graph(model, cfg, gdn_caches, step, real_rows, **kwargs) -> None:
    """The step `(input_ids, positions, attn_metadata)`, whose rows from
    `real_rows` on are padding: a graph of it gives the eager step's rows, close to
    vLLM's, and leaves the null block's GDN states alone."""
    from vllm.forward_context import set_forward_context

    ids, pos, md = step
    what = f"padded step ({real_rows}->{len(ids)})"
    decode = model.specialized_decode
    snap = _snapshot_caches(model)
    null_before = [[state[0].clone() for state in states] for states in gdn_caches]

    def run():
        _restore_caches(model, snap)
        with set_forward_context(md, cfg):
            out = model(ids, pos, **kwargs).clone()
        torch.accelerator.synchronize()
        return out

    model.specialized_decode = None
    stock_out = run()
    model.specialized_decode = decode
    eager_out = run()
    stock_diff = _row_rel_l2(eager_out[:real_rows], stock_out[:real_rows])
    assert stock_diff < 2 * T2_EXACT_RTOL, f"{what}: rel L2 {stock_diff:.4e}"

    run()  # a warm-up before the capture
    _restore_caches(model, snap)
    graph = torch.cuda.CUDAGraph()
    with set_forward_context(md, cfg), torch.cuda.graph(graph):
        graph_out = model(ids, pos, **kwargs)
    torch.accelerator.synchronize()
    _restore_caches(model, snap)
    epoch = decode.launch.epoch[0].item()
    graph.replay()
    torch.accelerator.synchronize()
    assert decode.launch.epoch[0].item() == epoch + 1

    graph_diff = _row_rel_l2(graph_out[:real_rows], eager_out[:real_rows])
    assert graph_diff < T2_GRAPH_RTOL, f"{what}: rel L2 {graph_diff:.4e}"
    for states, before in zip(gdn_caches, null_before):
        for state, was in zip(states, before):
            assert torch.equal(state[0], was), what


def _worker(_index: int, port: int, late: bool = False) -> None:
    from vllm.config import CUDAGraphMode, set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.decode import (
        SpecializedDecode,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.guards import (
        cache_reasons,
        model_reasons,
    )

    sh = L.shard(1)
    loaded = _loaded_model(port, CAPTURE_WIDTHS, L.FLASH_NEXT)
    with loaded as (model, cfg, gdn_caches):
        with set_current_vllm_config(cfg):
            model.build_specialized_decode()
            decode = model.specialized_decode
            assert decode is not None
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
        # calls of vLLM's own index_qk_proj, which qsa_front already computes
        projections: list[str] = []
        for name, module in model.named_modules():
            if name.endswith(".index_qk_proj"):
                module.register_forward_hook(
                    lambda *_, name=name: projections.append(name)
                )

        # (a) T2 two-sided accuracy & execution proof across widths
        for width in (1, 5, 16, 48, sh.MAX_TOKENS):
            ids, pos, md = _make_step_inputs(model, width, seed=100 + width)
            snap = _snapshot_caches(model)

            prev_epoch = decode.launch.epoch[0].item()
            prev_calls = run_calls
            with set_forward_context(md, cfg):
                mono_out = model(ids, pos)
                decode.after_step()
            torch.accelerator.synchronize()
            assert decode.launch.epoch[0].item() == prev_epoch + 1
            assert run_calls == prev_calls + 1
            assert not projections, f"projected twice: {projections}"

            _restore_caches(model, snap)
            model.specialized_decode = None
            with set_forward_context(md, cfg):
                stock_out = model(ids, pos)
            torch.accelerator.synchronize()
            model.specialized_decode = decode
            assert projections, "vLLM's step did not project"
            projections.clear()

            # Two-sided comparison against pure-torch unquantized float64
            # reference (RFC #68016 T2 contract: |mono - f64| <= |stock - f64|).
            f64_exact = _ref_model_f64(
                model, ids, pos, md, snap, sh, exact_activations=True
            )
            mono_exact_err = _row_rel_l2(mono_out, f64_exact)
            stock_exact_err = _row_rel_l2(stock_out, f64_exact)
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

        # (b) vLLM's own forward: an uncaptured width (M = 7), M =
        # Shard.MAX_TOKENS + 1, and a built width in a PIECEWISE graph. The same
        # modules run in the same order, bit for bit up to the first MoE kernel,
        # which does not repeat its own output (rel L2 3.0e-2 to 4.5e-2 between
        # two stock runs of these steps)
        for fb_rows, mode in (
            (7, CUDAGraphMode.NONE),
            (sh.MAX_TOKENS + 1, CUDAGraphMode.NONE),
            (8, CUDAGraphMode.PIECEWISE),
        ):
            ids, pos, md = _make_step_inputs(model, fb_rows, seed=500 + fb_rows)
            snap = _snapshot_caches(model)
            prev_epoch = decode.launch.epoch[0].item()
            prev_calls = run_calls
            with (
                _record_modules(model) as fb_trace,
                set_forward_context(md, cfg, cudagraph_runtime_mode=mode),
            ):
                fb_out = model(ids, pos).clone()
            assert decode.launch.epoch[0].item() == prev_epoch
            assert run_calls == prev_calls
            _restore_caches(model, snap)
            model.specialized_decode = None
            with (
                _record_modules(model) as stock_trace,
                set_forward_context(md, cfg, cudagraph_runtime_mode=mode),
            ):
                stock_out = model(ids, pos)
            model.specialized_decode = decode
            step = f"{fb_rows} rows, {mode.name}"
            names = [name for name, _ in stock_trace]
            assert [name for name, _ in fb_trace] == names, step
            first_moe = next(
                i for i, name in enumerate(names) if name.endswith(".mlp.experts")
            )
            assert first_moe > 0
            for (name, fb), (_, stock) in zip(
                fb_trace[:first_moe], stock_trace[:first_moe]
            ):
                assert all(map(torch.equal, fb, stock)), f"{step}: {name}"
            assert _row_rel_l2(fb_out, stock_out) < T2_EXACT_RTOL, step

        # a captured width with auxiliary hidden states: vLLM's forward, which
        # returns them
        ids, pos, md = _make_step_inputs(model, 5, seed=600)
        model.model.aux_hidden_state_layers = (1,)
        with set_forward_context(md, cfg):
            _, aux = model(ids, pos)
        model.model.aux_hidden_state_layers = ()
        assert [a.shape for a in aux] == [(5, sh.HIDDEN)]

        # (c) Weight-reload refusal, before vLLM resets any layer
        from vllm.model_executor.model_loader.reload.inplace import (
            reload_weights,
        )

        with pytest.raises(RuntimeError, match="does not support reloading"):
            reload_weights(cfg, model, iter(()), None, True)

        # (d) Padded FULL_DECODE_ONLY CUDA-graph capture & replay
        for real_rows, cap_width in ((5, 8), (45, 48)):
            step = _make_step_inputs(
                model, cap_width, real_rows=real_rows, seed=900 + cap_width
            )
            prev_calls = run_calls
            _check_padded_graph(model, cfg, gdn_caches, step, real_rows)
            assert run_calls == prev_calls + 3  # eager, warm-up, capture

        # (e) A capture's warm-up (all rows padding) runs vLLM's forward too
        ids, pos, md = _make_step_inputs(model, 8, real_rows=0, seed=700)
        prev_calls = run_calls
        projections.clear()
        padding = torch.ones(8, dtype=torch.bool, device="cuda")
        with set_forward_context(md, cfg, is_padding=padding):
            model(ids, pos)
        assert run_calls == prev_calls + 1
        assert projections, "vLLM's forward did not run"

        # (f) A weight or a cache the kernels would misread is refused
        w13 = model.model.layers[1].mlp.experts.routed_experts.w13_weight
        assert not model_reasons(model.model, 1)
        w13.is_shuffled = False
        assert model_reasons(model.model, 1) == [
            "routed experts not shuffled (layers 1)"
        ]
        w13.is_shuffled = True
        attn = model.model.layers[0].linear_attn
        conv, ssm = attn.kv_cache
        assert not cache_reasons(model.model, 1)
        attn.kv_cache = [conv.float(), ssm]
        (why,) = cache_reasons(model.model, 1)
        assert why.startswith("conv state torch.float32"), why
        attn.kv_cache = [conv, ssm]

        # (g) A wait that gave up stops the engine within three steps: the first
        # may read a copy queued before it, the second queues the one the third reads
        torch.accelerator.synchronize()
        decode.launch.health[0] = 1
        with pytest.raises(RuntimeError, match="gave up an in-kernel wait"):
            for _ in range(3):
                decode.after_step()
                torch.accelerator.synchronize()


def test_tp1_specialized_decode_layers():
    """Fails if a specialized step of a GDN, GDN, QSA model is less accurate than
    vLLM's, does not run on the kernels, or runs where vLLM's forward must; if a
    padded graph replay differs from the eager step; if weights reload; or if a
    misread weight or cache, or a wait that gave up, goes unnoticed."""
    from vllm.utils.network_utils import get_open_port

    port = get_open_port()
    mp.spawn(_worker, args=(port,), nprocs=1, join=True)


def test_tp1_late_workgroup():
    """Fails if a workgroup that arrives last at its folds changes an output bit or
    leaves a wait without its arrival."""
    from vllm.utils.network_utils import get_open_port

    port = get_open_port()
    mp.spawn(_worker, args=(port, True), nprocs=1, join=True)


def _one_worker(_index: int, port: int) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.one import OneDecode

    sh = L.shard(1, L.QWEN4_35B)
    loaded = _loaded_model(port, ONE_SIZES, L.QWEN4_35B)
    with loaded as (model, cfg, gdn_caches):
        experts = model.model.layers[0].mlp.experts.routed_experts

        def memory():
            """The allocated bytes, and the reserved ones beyond them."""
            torch.accelerator.empty_cache()
            used = torch.accelerator.memory_allocated()
            return used, torch.accelerator.memory_reserved() - used

        before = memory()
        with set_current_vllm_config(cfg):
            model.build_specialized_decode()
        grown, pinned = (now - then for now, then in zip(memory(), before))
        print(f"the build: {grown >> 20} MiB allocated, {pinned >> 20} MiB pinned")
        # the experts' tensors that got the shared one appended are not held twice, and
        # the new ones pin no freed block
        assert grown < experts.w13_weight.nbytes, grown
        assert pinned < experts.w13_weight.nbytes // 2, pinned
        decode = model.specialized_decode
        assert isinstance(decode, OneDecode)
        assert decode.config.widths == tuple(ONE_SIZES)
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
                decode.after_step()
            torch.accelerator.synchronize()
            return out, decode.launch.epoch[0].item() - epoch

        def exact(step, ple, snap, shared, exact_activations=True):
            args = model, *step, snap, sh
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

        # Steps without a wide graph are vLLM's
        for rows in (7, 12, 24, 129):
            out, launched = run(*inputs(rows))
            assert (len(out), launched) == (rows, 0)

        with pytest.raises(RuntimeError, match="does not support reloading"):
            model.load_weights([])

        for real_rows, width in ((3, 4), (9, 16), (20, 32), (100, 128)):
            step, ple = inputs(width, real_rows=real_rows)
            _check_padded_graph(model, cfg, gdn_caches, step, real_rows, **ple)


@pytest.mark.skipif(L.BLOCKS < 256, reason=f"Qwen4-35B-A3B on {L.BLOCKS} CUs")
def test_qwen4_35b_wide_steps():
    """Three layers of Qwen4-35B-A3B on vLLM's modules, a GDN layer, one behind the
    PLE block and a QSA layer: its steps on the wide kernels on one GPU."""
    from vllm.utils.network_utils import get_open_port

    mp.spawn(_one_worker, args=(get_open_port(),), nprocs=1, join=True)
