# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM runtime for the NVIDIA SM90 Qwen4-35B-A3B monokernel (`--monokernel`).

Collapses the 30 GDN layers, 40 MoE blocks (routed + shared), 81 HyperConnection
modules, and all 10 QSA `qkv_proj` (+ fused indexer Q/K) + `o_proj` projections
(plus all 80/80 cross-GPU AllReduces on TP=2/4/8) of a decode or uniform
MTP-verify step (`num_tokens <= MAX_T`) into 11 persistent SM90 CuTe-DSL launches
(`2 CTAs/SM x 512 threads`), while keeping the embedding, PLE block, and QSA
indexer + sparse-attention core in stock vLLM inside the same FULL CUDA graph.
Also fuses the MTP draft model (`Qwen4ExpMultiTokenPredictor`) into 2 persistent
launches per draft step (`SM90MonoMTP`).

Zero extra weight copies for the 256 routed experts: `w13_weight` and `w2_weight`
are read directly in-place from vLLM's FusedMoE parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from vllm.logger import init_logger

from .mono import config as C

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    from .mono.p2p import SM90P2PComm
    from .mono.runner import LaunchKey, SM90MonoRunner

logger = init_logger(__name__)


@dataclass(frozen=True)
class _LaunchSpec:
    """One persistent launch in the 40-layer Qwen4-35B-A3B split plan."""

    lead_qsa: int | None  # QSA layer whose (mlp_hc -> MoE) opens this launch
    gdn_layers: tuple[int, ...]  # Consecutive GDN layers in this launch
    trail_qsa: int | None  # Next QSA layer whose attn_hc closes this launch
    final_mix: bool = False  # Ends with model-level hyper_connection_mixer


def _build_split_plan(
    layer_types: list[str], ple_layers: set[int]
) -> list[_LaunchSpec]:
    """Partition Qwen4-35B-A3B layers into persistent launches:
    `[0] [1,2|3] [3|4,5,6|7] ... [35|36,37,38|39] [39+final]`."""
    n = len(layer_types)
    specs: list[_LaunchSpec] = []
    i = 0
    while i < n:
        lead_qsa: int | None = None
        if layer_types[i] != "linear_attention":
            lead_qsa = i
            i += 1
        gdns: list[int] = []
        while i < n and layer_types[i] == "linear_attention":
            if gdns and i in ple_layers:
                # PLE materializes `h` before layer `i`; end current launch first.
                break
            if lead_qsa is not None and i in ple_layers:
                break
            gdns.append(i)
            i += 1
        trail_qsa: int | None = None
        if i < n and layer_types[i] != "linear_attention" and i not in ple_layers:
            trail_qsa = i
        final_mix = i == n
        specs.append(
            _LaunchSpec(
                lead_qsa=lead_qsa,
                gdn_layers=tuple(gdns),
                trail_qsa=trail_qsa,
                final_mix=final_mix,
            )
        )
    return specs


def unsupported(vllm_config: VllmConfig) -> list[str]:
    """Reasons `--monokernel` cannot run on this NVIDIA deployment (empty = OK)."""
    from vllm.platforms import current_platform

    reasons: list[str] = []
    pc, mc, cc = (
        vllm_config.parallel_config,
        vllm_config.model_config,
        vllm_config.cache_config,
    )
    if not current_platform.is_cuda():
        reasons.append("not CUDA")
    elif not current_platform.is_device_capability(90):
        cap = current_platform.get_device_capability()
        reasons.append(f"compute capability {cap} (SM90 Hopper only)")
    try:
        import cutlass.cute  # noqa: F401
    except ImportError:
        reasons.append("cutlass.cute (CuTe-DSL) is not installed")

    if pc.tensor_parallel_size not in (1, 2, 4, 8):
        reasons.append(
            f"tensor parallel size {pc.tensor_parallel_size} (supported: 1, 2, 4, 8)"
        )
    for what, size in (
        ("pipeline", pc.pipeline_parallel_size),
        ("data", pc.data_parallel_size),
    ):
        if size != 1:
            reasons.append(f"{what} parallel size {size}")
    if pc.enable_expert_parallel:
        reasons.append("expert parallelism")
    if getattr(pc, "use_sequence_parallel_moe", False):
        reasons.append("sequence-parallel MoE / HC")
    if getattr(cc, "use_replayssm", False):
        reasons.append("ReplaySSM")
    if mc.dtype != torch.bfloat16:
        reasons.append(f"model dtype {mc.dtype} (requires bfloat16)")
    qc = vllm_config.quant_config
    if qc is not None:
        qname = qc.get_name()
        if qname == "fp8":
            wb = getattr(qc, "weight_block_size", None)
            if wb is not None and list(wb) != [128, 128]:
                reasons.append(
                    f"fp8 weight_block_size={wb} (supported: None or [128, 128])"
                )
        elif qname == "online":
            qargs = getattr(qc, "config_args", None) or getattr(
                vllm_config.model_config, "quantization_config", None
            )
            ok_fp8 = True
            if qargs is not None:
                for spec_attr in ("linear", "moe"):
                    qspec = getattr(qargs, spec_attr, None)
                    wkey = getattr(qspec, "weight", None)
                    if wkey is not None and wkey.dtype != torch.float8_e4m3fn:
                        ok_fp8 = False
            if not ok_fp8:
                reasons.append("online quantization requires float8_e4m3fn weights")
        else:
            reasons.append(
                f"quantization {qname} (supported: BF16 or FP8 per-tensor/block-128)"
            )
    if vllm_config.lora_config is not None:
        reasons.append("LoRA")

    spec = vllm_config.speculative_config
    if spec is not None:
        if spec.method != "mtp":
            reasons.append(f"speculative method {spec.method}")
        elif spec.num_speculative_tokens + 1 > C.MAX_L:
            reasons.append(
                f"{spec.num_speculative_tokens} speculative tokens (max {C.MAX_L - 1})"
            )

    t = mc.hf_text_config
    expected = {
        "hidden_size": C.HIDDEN,
        "hc_count": C.HC,
        "hc_lowrank": C.HC_LOWRANK,
        "linear_num_value_heads": C.GDN_HV,
        "linear_num_key_heads": C.GDN_HK,
        "linear_key_head_dim": C.GDN_DK,
        "linear_value_head_dim": C.GDN_DV,
        "linear_conv_kernel_dim": C.GDN_CONV_K,
        "num_experts": C.N_EXPERTS,
        "num_experts_per_tok": C.TOPK,
        "moe_intermediate_size": C.MOE_INTER,
        "shared_expert_intermediate_size": C.MOE_INTER,
    }
    for attr, want in expected.items():
        got = getattr(t, attr, None)
        if got != want:
            reasons.append(f"{attr}={got} (expected {want})")
    return reasons


def _routed_experts(experts):
    return getattr(experts, "routed_experts", experts)


def _keep_contiguous_tensor(
    aux: list[torch.Tensor], t: torch.Tensor, dtype: torch.dtype | None = None
) -> torch.Tensor:
    out = t.detach()
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    if not out.is_contiguous():
        out = out.contiguous()
    if out is not t:
        aux.append(out)
    return out


def _row_major_weight_tensor(
    aux: list[torch.Tensor], t: torch.Tensor, expected_n: int, expected_k: int
) -> torch.Tensor:
    """Return contiguous `[N, K]` view (zero-copy for col-major `[K, N]`)."""
    w = t.detach()
    if tuple(w.shape) == (expected_k, expected_n) and (
        expected_n != expected_k or (not w.is_contiguous() and w.t().is_contiguous())
    ):
        w = w.t()
    assert tuple(w.shape) == (expected_n, expected_k), (
        f"weight shape {tuple(w.shape)} != ({expected_n}, {expected_k})"
    )
    if not w.is_contiguous():
        w = w.contiguous()
        aux.append(w)
    return w


def _fp8_linear_scale_tensor(
    aux: list[torch.Tensor],
    mod,
    fp8_mode: int,
    expected_n: int,
    expected_k: int,
    *,
    repeat_n_to: int | None = None,
) -> torch.Tensor:
    sc = (
        getattr(mod, "weight_scale_inv", None)
        if fp8_mode == 2
        else getattr(mod, "weight_scale", None)
    )
    if sc is None:
        sc = getattr(mod, "weight_scale", None) or getattr(
            mod, "weight_scale_inv", None
        )
    assert sc is not None, f"missing FP8 weight scale on {type(mod).__name__}"
    sc = _keep_contiguous_tensor(aux, sc, torch.float32)
    if fp8_mode == 1:
        assert sc.numel() == 1, f"expected scalar FP8 scale, got {sc.shape}"
    else:
        want_nb = (expected_n + 127) // 128
        want_kb = (expected_k + 127) // 128
        assert tuple(sc.shape) == (want_nb, want_kb), (
            f"block FP8 scale {tuple(sc.shape)} != ({want_nb}, {want_kb})"
        )
        if repeat_n_to is not None and want_nb == 1 and repeat_n_to == 2:
            sc = sc.repeat(2, 1).contiguous()
            aux.append(sc)
    return sc


def _try_extract_qsa_proj(
    aux: list[torch.Tensor],
    att,
    fp8_mode: int,
    want_w_dtype: torch.dtype,
    gdn_val_local: int,
) -> tuple[int, int, int, int, int, int, int] | None:
    """Return `(qkv_dim, num_heads, head_dim, w_qkv, s_qkv, w_o, s_o)` or None."""
    if not (
        getattr(att, "fuse_indexer_projection", False)
        and getattr(att, "use_fused_qsa_prepare", False)
    ):
        return None
    if att.num_heads * att.head_dim != gdn_val_local:
        return None
    qkv_dim = 2 * att.q_size + 2 * att.kv_size + att.index_qk_size
    if qkv_dim <= 0 or qkv_dim % 128 != 0:
        return None
    qkv_w_raw = getattr(att.qkv_proj, "weight", None)
    o_w_raw = getattr(att.o_proj, "weight", None)
    if (
        qkv_w_raw is None
        or o_w_raw is None
        or qkv_w_raw.dtype != want_w_dtype
        or o_w_raw.dtype != want_w_dtype
    ):
        return None
    try:
        w_qkv = _row_major_weight_tensor(aux, qkv_w_raw, qkv_dim, C.HIDDEN)
        w_o = _row_major_weight_tensor(aux, o_w_raw, C.HIDDEN, gdn_val_local)
        s_qkv_ptr = 0
        s_o_ptr = 0
        if fp8_mode != 0:
            s_qkv = _fp8_linear_scale_tensor(
                aux, att.qkv_proj, fp8_mode, qkv_dim, C.HIDDEN
            )
            s_o = _fp8_linear_scale_tensor(
                aux, att.o_proj, fp8_mode, C.HIDDEN, gdn_val_local
            )
            s_qkv_ptr = s_qkv.data_ptr()
            s_o_ptr = s_o.data_ptr()
    except AssertionError:
        return None
    return (
        qkv_dim,
        att.num_heads,
        att.head_dim,
        w_qkv.data_ptr(),
        s_qkv_ptr,
        w_o.data_ptr(),
        s_o_ptr,
    )


def _populate_hc_moe_row(
    aux: list[torch.Tensor],
    row: list[int],
    layer,
    layer_idx: int,
    *,
    fp8_mode: int,
    want_w_dtype: torch.dtype,
    moe_inter_local: int,
    n_blks_shard: int,
    k_blks_w2: int,
) -> None:
    """Populate attn_hc (0..2), mlp_hc (12..14), and moe (15..20, 25..28) ptrs."""
    ahc = layer.attn_hyper_connection
    t0 = _keep_contiguous_tensor(aux, ahc.hc_norm.weight)
    t1 = _keep_contiguous_tensor(aux, ahc.input_mix_weight_down_block_inject.weight)
    t2 = _keep_contiguous_tensor(aux, ahc.input_mix_weight_up.weight)
    assert t0.numel() == C.HC_DIM, f"ahc norm {t0.shape}"
    assert t1.shape[0] >= C.HC_LOWRANK + C.HC and t1.shape[1] == C.HC_DIM, (
        f"ahc down {t1.shape}"
    )
    assert tuple(t2.shape) == (C.HC_DIM, C.HC_LOWRANK), f"ahc up {t2.shape}"
    row[0], row[1], row[2] = t0.data_ptr(), t1.data_ptr(), t2.data_ptr()

    mhc = layer.mlp_hyper_connection
    m0 = _keep_contiguous_tensor(aux, mhc.hc_norm.weight)
    m1 = _keep_contiguous_tensor(aux, mhc.input_mix_weight_down_block_inject.weight)
    m2 = _keep_contiguous_tensor(aux, mhc.input_mix_weight_up.weight)
    assert m0.numel() == C.HC_DIM, f"mhc norm {m0.shape}"
    assert m1.shape[0] >= C.HC_LOWRANK + C.HC and m1.shape[1] == C.HC_DIM, (
        f"mhc down {m1.shape}"
    )
    assert tuple(m2.shape) == (C.HC_DIM, C.HC_LOWRANK), f"mhc up {m2.shape}"
    row[12], row[13], row[14] = m0.data_ptr(), m1.data_ptr(), m2.data_ptr()

    mlp = layer.mlp
    experts = _routed_experts(mlp.experts)
    w13 = experts.w13_weight.data
    w2 = experts.w2_weight.data
    if not (w13.is_contiguous() and w2.is_contiguous()):
        raise ValueError(
            f"SM90 monokernel requires contiguous w13/w2 on layer {layer_idx}"
        )
    assert w13.dtype == want_w_dtype and w2.dtype == want_w_dtype, (
        f"MoE weight dtype mismatch: {w13.dtype}, {w2.dtype}"
    )
    assert w13.shape[0] >= C.N_EXPERTS and tuple(w13.shape[1:]) == (
        2 * moe_inter_local,
        C.HIDDEN,
    ), f"w13 {w13.shape}"
    assert w2.shape[0] >= C.N_EXPERTS and tuple(w2.shape[1:]) == (
        C.HIDDEN,
        moe_inter_local,
    ), f"w2 {w2.shape}"
    wg = _keep_contiguous_tensor(aux, mlp.gate.weight, torch.bfloat16)
    wsg = _keep_contiguous_tensor(aux, mlp.shared_expert_gate.weight, torch.bfloat16)
    assert tuple(wg.shape) == (C.N_EXPERTS, C.HIDDEN), f"gate {wg.shape}"
    assert wsg.shape[0] >= 1 and wsg.shape[1] == C.HIDDEN, f"sh_gate {wsg.shape}"
    row[15] = wg.data_ptr()
    row[16] = wsg.data_ptr()
    row[17] = w13.data_ptr()
    row[18] = w2.data_ptr()

    w13_sc = None
    w2_sc = None
    if fp8_mode != 0:
        sc_attr13 = "w13_weight_scale_inv" if fp8_mode == 2 else "w13_weight_scale"
        sc_attr2 = "w2_weight_scale_inv" if fp8_mode == 2 else "w2_weight_scale"
        w13_sc = _keep_contiguous_tensor(
            aux, getattr(experts, sc_attr13), torch.float32
        )
        w2_sc = _keep_contiguous_tensor(aux, getattr(experts, sc_attr2), torch.float32)
        if fp8_mode == 1:
            assert w13_sc.ndim == 1 and w13_sc.shape[0] >= C.N_EXPERTS, (
                f"w13_scale {w13_sc.shape}"
            )
            assert w2_sc.ndim == 1 and w2_sc.shape[0] >= C.N_EXPERTS, (
                f"w2_scale {w2_sc.shape}"
            )
        else:
            assert tuple(w13_sc.shape[1:]) == (2 * n_blks_shard, 16), (
                f"w13_scale_inv {w13_sc.shape}"
            )
            assert tuple(w2_sc.shape[1:]) == (16, k_blks_w2), (
                f"w2_scale_inv {w2_sc.shape}"
            )
        row[25] = w13_sc.data_ptr()
        row[26] = w2_sc.data_ptr()

    if mlp.shared_expert is not None:
        wsh13 = _row_major_weight_tensor(
            aux,
            mlp.shared_expert.gate_up_proj.weight,
            2 * moe_inter_local,
            C.HIDDEN,
        )
        wsh2 = _row_major_weight_tensor(
            aux, mlp.shared_expert.down_proj.weight, C.HIDDEN, moe_inter_local
        )
        assert wsh13.dtype == want_w_dtype and wsh2.dtype == want_w_dtype, (
            f"shared expert dtype {wsh13.dtype}, {wsh2.dtype}"
        )
        row[19] = wsh13.data_ptr()
        row[20] = wsh2.data_ptr()
        if fp8_mode != 0:
            s_sh13 = _fp8_linear_scale_tensor(
                aux,
                mlp.shared_expert.gate_up_proj,
                fp8_mode,
                2 * moe_inter_local,
                C.HIDDEN,
                repeat_n_to=2 * n_blks_shard,
            )
            s_sh2 = _fp8_linear_scale_tensor(
                aux,
                mlp.shared_expert.down_proj,
                fp8_mode,
                C.HIDDEN,
                moe_inter_local,
            )
            row[27] = s_sh13.data_ptr()
            row[28] = s_sh2.data_ptr()
    else:
        row[19] = w13[C.N_EXPERTS].data_ptr()
        row[20] = w2[C.N_EXPERTS].data_ptr()
        if fp8_mode != 0:
            assert w13_sc is not None and w2_sc is not None
            row[27] = w13_sc[C.N_EXPERTS].data_ptr()
            row[28] = w2_sc[C.N_EXPERTS].data_ptr()


def _try_extract_lm_head(
    aux: list[torch.Tensor],
    lm_head,
    logits_processor,
) -> tuple[int, int, int, int] | None:
    """Return `(vocab_local, lm_head_fp8_mode, w_ptr, s_ptr)` or None."""
    if lm_head is None or logits_processor is None:
        return None
    if getattr(lm_head, "bias", None) is not None:
        return None
    if (
        getattr(logits_processor, "logits_as_input", False)
        or getattr(logits_processor, "soft_cap", None) is not None
        or getattr(logits_processor, "scale", 1.0) != 1.0
    ):
        return None
    head_dtype = getattr(logits_processor, "head_dtype", None)
    if head_dtype is not None and head_dtype != torch.bfloat16:
        return None
    w_raw = getattr(lm_head, "weight", None)
    if w_raw is None or w_raw.ndim != 2 or not w_raw.is_cuda:
        return None
    if w_raw.dtype == torch.bfloat16:
        lm_fp8 = 0
    elif w_raw.dtype == torch.float8_e4m3fn:
        lm_fp8 = 2 if getattr(lm_head, "weight_scale_inv", None) is not None else 1
    else:
        return None
    if w_raw.shape[1] == C.HIDDEN:
        vocab_local = int(w_raw.shape[0])
    elif w_raw.shape[0] == C.HIDDEN:
        vocab_local = int(w_raw.shape[1])
    else:
        return None
    if vocab_local <= 0:
        return None
    try:
        w = _row_major_weight_tensor(aux, w_raw, vocab_local, C.HIDDEN)
        s_ptr = 0
        if lm_fp8 != 0:
            sc = _fp8_linear_scale_tensor(aux, lm_head, lm_fp8, vocab_local, C.HIDDEN)
            s_ptr = sc.data_ptr()
    except AssertionError:
        return None
    return vocab_local, lm_fp8, w.data_ptr(), s_ptr


def _consume_fused_logits(
    logits_buf: torch.Tensor,
    n_rows: int,
    logits_processor,
    lm_head,
) -> torch.Tensor | None:
    logits = logits_buf[:n_rows]
    if lm_head.tp_size > 1:
        logits = logits_processor._gather_logits(logits)
    if logits is not None:
        logits = logits[..., : logits_processor.org_vocab_size]
    return logits


def _detect_fp8_mode(layer0) -> int:
    ex0 = _routed_experts(layer0.mlp.experts)
    if ex0.w13_weight.dtype == torch.float8_e4m3fn:
        if getattr(ex0, "w13_weight_scale_inv", None) is not None:
            return 2
        return 1
    if ex0.w13_weight.dtype == torch.bfloat16:
        return 0
    raise ValueError(
        f"SM90 monokernel unsupported weight dtype: {ex0.w13_weight.dtype}"
    )


def _detect_bf16_w13_layout(layer0, fp8_mode: int) -> int:
    """Detect physical `w13_weight` row layout for unquantized BF16 MoE backends.

    Returns:
      0: standard `[gate; up]` (Triton / vLLM CUTLASS / CPU / OOT)
      1: swapped `[up; gate]` (FlashInfer CUTLASS)
      2: 32-row interleaved `[up 0:32 | gate 0:32 | ...]` (FlashInfer CuTe-DSL)

    """
    if fp8_mode != 0:
        return 0
    ex0 = _routed_experts(layer0.mlp.experts)
    qm = getattr(ex0, "quant_method", None)
    backend = getattr(qm, "unquantized_backend", None)
    if backend is None:
        return 0
    bname = getattr(backend, "name", str(backend)).upper()
    if bname in ("TRITON", "VLLM_CUTLASS", "CPU", "OOT"):
        return 0
    if bname == "FLASHINFER_CUTLASS":
        return 1
    if bname == "FLASHINFER_CUTEDSL":
        return 2
    raise ValueError(
        f"SM90 monokernel unsupported BF16 MoE weight layout for backend={backend}"
    )


def _is_capture_warmup() -> bool:
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    ctx = get_forward_context()
    if (
        ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE
        or ctx.is_padding is None
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    with gpu_sync_allowed():
        return bool(ctx.is_padding.all())


class SM90MonoDecode:
    """NVIDIA SM90 persistent monokernel executor for one `Qwen4ExpModel`."""

    def __init__(self, model, vllm_config: VllmConfig) -> None:
        self.model = model
        self.vllm_config = vllm_config
        t = vllm_config.model_config.hf_text_config
        spec = vllm_config.speculative_config
        self.L = 1 if spec is None else spec.num_speculative_tokens + 1
        self.max_reqs = min(C.MAX_R, C.MAX_T // self.L)
        self.ple_layers = {i - 1 for i in (t.ple_layer_ids or [])}
        self.specs = _build_split_plan(list(t.layer_types), self.ple_layers)
        self.first_gdn_layer = next(
            i for i, k in enumerate(t.layer_types) if k == "linear_attention"
        )
        self.gate_sigmoid = getattr(t, "output_gate_type", "silu") == "sigmoid"

        self.runner: SM90MonoRunner | None = None
        self.p2p: SM90P2PComm | None = None
        self.tp_size: int = 1
        self.tp_rank: int = 0
        self.max_dispatch_t: int = 8
        self.fp8_mode: int = 0  # 0=BF16, 1=per-tensor/expert FP8, 2=block-128x128 FP8
        self.w13_layout: int = 0
        self.fuse_qsa_proj: bool = False
        self.qsa_qkv_dim: int = 0
        self.qsa_num_heads: int = 0
        self.qsa_head_dim: int = 0
        self.fuse_lm_head: bool = False
        self.lm_head_vocab: int = 0
        self.lm_head_fp8_mode: int = 0
        self._lm_head_mod = None
        self._logits_processor = None
        self._captured_fused_lm_head_sizes: set[int] = set()
        self._step_fused_lm_head_n: int = 0
        self._last_eager_fused_lm_head_n: int = 0
        # Keep small FP32/contiguous parameter views alive for the lifetime of the model
        self._aux_tensors: list[torch.Tensor] = []
        self._layer_static_ptrs: dict[int, list[int]] = {}
        self._final_mix_ptrs: list[int] = []
        self._tables: list[torch.Tensor] = []
        self._cache_key: tuple | None = None
        self._kv_group_rep: dict[int, int] = {}
        self._conv_strides: tuple[int, int, int] | None = None
        self._ssm_stride: int = 0
        self._ssm_bf16: bool = True

        # Fixed CUDA-graph-safe working buffers
        self.h_buf: torch.Tensor | None = None
        self.blk_buf: torch.Tensor | None = None
        self.inj_buf: torch.Tensor | None = None
        self.sample_out: torch.Tensor | None = None
        self.logits_buf: torch.Tensor | None = None
        self.qsa_qkv_buf: torch.Tensor | None = None
        self.qsa_attn_buf: torch.Tensor | None = None
        self.sidx: torch.Tensor | None = None
        self.nacc: torch.Tensor | None = None

    def attach_lm_head(self, lm_head, logits_processor) -> None:
        """Register target LM head & logits processor for fused M==1 tail."""
        self._lm_head_mod = lm_head
        self._logits_processor = logits_processor

    def build(self) -> None:
        """Capture weight pointers, setup NVLink P2P (TP>1), and allocate buffers."""
        from vllm.distributed.parallel_state import get_tp_group

        from .mono.p2p import SM90P2PComm
        from .mono.runner import SM90MonoRunner

        layers = self.model.layers
        dev = next(p.device for p in self.model.parameters() if p.is_cuda)
        tp_group = get_tp_group()
        self.tp_size = tp_group.world_size
        self.tp_rank = tp_group.rank_in_group
        tp = self.tp_size
        # Pareto crossover: on TP<=4 stock cuBLAS/W8A8 wins above M=8 (c=16 decode,
        # c=4 MTP3); on TP>=8 80+ fused NVLink P2P AllReduces keep M=16 ahead.
        self.max_dispatch_t = C.MAX_T if tp >= 8 else min(8, C.MAX_T)
        self.max_reqs = min(C.MAX_R, self.max_dispatch_t // self.L)

        self.runner = SM90MonoRunner(dev, ctas_per_sm=2)
        if tp > 1:
            self.p2p = SM90P2PComm(tp_group.cpu_group, dev)
        else:
            self.p2p = None

        self._aux_tensors.clear()
        self._layer_static_ptrs.clear()

        moe_inter_local = C.MOE_INTER // tp
        gdn_qkvz_local = C.GDN_QKVZ // tp
        gdn_ba_local = (2 * C.GDN_HV) // tp
        gdn_conv_local = C.GDN_CONV_DIM // tp
        gdn_hv_local = C.GDN_HV // tp
        gdn_val_local = C.GDN_VAL_DIM // tp

        # Detect BF16 vs FP8 (per-tensor/expert vs block-128x128) from layer 0 MoE
        self.fp8_mode = _detect_fp8_mode(layers[0])
        self.w13_layout = _detect_bf16_w13_layout(layers[0], self.fp8_mode)
        fp8_mode = self.fp8_mode
        want_w_dtype = torch.float8_e4m3fn if fp8_mode != 0 else torch.bfloat16
        n_blks_shard = max(1, moe_inter_local // 128)
        k_blks_w2 = max(1, moe_inter_local // 128)

        qsa_proj_ok = True
        qsa_qkv_dim = 0
        qsa_num_heads = 0
        qsa_head_dim = 0

        for i, layer in enumerate(layers):
            row = [0] * C.PTRS_PER_LAYER
            _populate_hc_moe_row(
                self._aux_tensors,
                row,
                layer,
                i,
                fp8_mode=fp8_mode,
                want_w_dtype=want_w_dtype,
                moe_inter_local=moe_inter_local,
                n_blks_shard=n_blks_shard,
                k_blks_w2=k_blks_w2,
            )

            # 3..9: gdn weights (10..11 filled by _bind() once KV caches exist)
            if layer.layer_type == "linear_attention":
                att = layer.linear_attn
                g3 = _row_major_weight_tensor(
                    self._aux_tensors, att.in_proj_qkvz.weight, gdn_qkvz_local, C.HIDDEN
                )
                g4 = _row_major_weight_tensor(
                    self._aux_tensors, att.in_proj_ba.weight, gdn_ba_local, C.HIDDEN
                )
                g5 = _keep_contiguous_tensor(
                    self._aux_tensors, att.conv1d.weight.squeeze(1), torch.bfloat16
                )
                g6 = _keep_contiguous_tensor(
                    self._aux_tensors, att.A_log, torch.float32
                )
                g7 = _keep_contiguous_tensor(
                    self._aux_tensors, att.dt_bias, torch.float32
                )
                g8 = _keep_contiguous_tensor(
                    self._aux_tensors, att.norm.weight, torch.float32
                )
                g9 = _row_major_weight_tensor(
                    self._aux_tensors, att.out_proj.weight, C.HIDDEN, gdn_val_local
                )
                assert g3.dtype == want_w_dtype, f"qkvz dtype {g3.dtype}"
                assert g4.dtype == want_w_dtype, f"ba dtype {g4.dtype}"
                assert g9.dtype == want_w_dtype, f"out_proj dtype {g9.dtype}"
                assert tuple(g5.shape) == (gdn_conv_local, C.GDN_CONV_K), (
                    f"conv {g5.shape}"
                )
                assert tuple(g6.shape) == (gdn_hv_local,), f"A_log {g6.shape}"
                assert tuple(g7.shape) == (gdn_hv_local,), f"dt_bias {g7.shape}"
                assert tuple(g8.shape) == (C.GDN_DV,), f"gdn norm {g8.shape}"
                row[3], row[4], row[5] = g3.data_ptr(), g4.data_ptr(), g5.data_ptr()
                row[6], row[7], row[8], row[9] = (
                    g6.data_ptr(),
                    g7.data_ptr(),
                    g8.data_ptr(),
                    g9.data_ptr(),
                )
                if fp8_mode != 0:
                    s_qkvz = _fp8_linear_scale_tensor(
                        self._aux_tensors,
                        att.in_proj_qkvz,
                        fp8_mode,
                        gdn_qkvz_local,
                        C.HIDDEN,
                    )
                    s_ba = _fp8_linear_scale_tensor(
                        self._aux_tensors,
                        att.in_proj_ba,
                        fp8_mode,
                        gdn_ba_local,
                        C.HIDDEN,
                    )
                    s_out = _fp8_linear_scale_tensor(
                        self._aux_tensors,
                        att.out_proj,
                        fp8_mode,
                        C.HIDDEN,
                        gdn_val_local,
                    )
                    row[22] = s_qkvz.data_ptr()
                    row[23] = s_ba.data_ptr()
                    row[24] = s_out.data_ptr()
            else:
                qsa_info = _try_extract_qsa_proj(
                    self._aux_tensors,
                    layer.self_attn,
                    fp8_mode,
                    want_w_dtype,
                    gdn_val_local,
                )
                if qsa_info is None:
                    qsa_proj_ok = False
                else:
                    qd, nh, hd, w_qkv_p, s_qkv_p, w_o_p, s_o_p = qsa_info
                    if qsa_qkv_dim == 0:
                        qsa_qkv_dim, qsa_num_heads, qsa_head_dim = qd, nh, hd
                    elif qd != qsa_qkv_dim or nh != qsa_num_heads or hd != qsa_head_dim:
                        qsa_proj_ok = False
                    row[29] = w_qkv_p
                    row[30] = s_qkv_p
                    row[31] = w_o_p
                    row[32] = s_o_p

            self._layer_static_ptrs[i] = row

        self.fuse_qsa_proj = qsa_proj_ok and qsa_qkv_dim > 0
        self.qsa_qkv_dim = qsa_qkv_dim if self.fuse_qsa_proj else 0
        self.qsa_num_heads = qsa_num_heads if self.fuse_qsa_proj else 0
        self.qsa_head_dim = qsa_head_dim if self.fuse_qsa_proj else 0

        # Final mixer (+ optional fused M==1 LM Head) pointers
        fm = self.model.hyper_connection_mixer
        assert fm is not None
        f_row = [0] * C.PTRS_PER_LAYER
        f_row[0] = _keep_contiguous_tensor(
            self._aux_tensors, fm.hc_norm.weight
        ).data_ptr()
        f_row[1] = _keep_contiguous_tensor(
            self._aux_tensors, fm.input_mix_weight_down.weight
        ).data_ptr()
        f_row[2] = _keep_contiguous_tensor(
            self._aux_tensors, fm.input_mix_weight_up.weight
        ).data_ptr()

        lm_info = _try_extract_lm_head(
            self._aux_tensors, self._lm_head_mod, self._logits_processor
        )
        if lm_info is not None:
            vl, lm_fp8, w_lm_p, s_lm_p = lm_info
            self.fuse_lm_head = True
            self.lm_head_vocab = vl
            self.lm_head_fp8_mode = lm_fp8
            self.logits_buf = torch.empty(C.MAX_T, vl, dtype=torch.bfloat16, device=dev)
            f_row[29] = w_lm_p
            f_row[30] = s_lm_p
            f_row[31] = self.logits_buf.data_ptr()
        else:
            self.fuse_lm_head = False
            self.lm_head_vocab = 0
            self.lm_head_fp8_mode = 0
            self.logits_buf = None
        self._final_mix_ptrs = f_row

        # Fixed working buffers (tiny: < 1 MB total!)
        self.h_buf = torch.empty(2, C.MAX_T, C.HC_DIM, dtype=torch.bfloat16, device=dev)
        self.blk_buf = torch.empty(
            2, C.MAX_T, C.HIDDEN, dtype=torch.bfloat16, device=dev
        )
        self.inj_buf = torch.empty(2, C.MAX_T, C.HC, dtype=torch.bfloat16, device=dev)
        self.sample_out = torch.empty(
            C.MAX_T, C.HIDDEN, dtype=torch.bfloat16, device=dev
        )
        if self.fuse_qsa_proj:
            self.qsa_qkv_buf = torch.empty(
                C.MAX_T, self.qsa_qkv_dim, dtype=torch.bfloat16, device=dev
            )
            self.qsa_attn_buf = torch.empty(
                C.MAX_T,
                self.qsa_num_heads,
                self.qsa_head_dim,
                dtype=torch.bfloat16,
                device=dev,
            )
        # Up to num_gdn_layers KV-cache groups (Qwen4-35B-A3B has 3 GDN groups)
        n_gdn_total = sum(1 for lyr in layers if lyr.layer_type == "linear_attention")
        self.sidx = torch.zeros(
            n_gdn_total, C.MAX_R, self.L, dtype=torch.int32, device=dev
        )
        self.nacc = torch.ones(C.MAX_R, dtype=torch.int32, device=dev)

        mode_name = {0: "BF16", 1: "FP8(per-tensor)", 2: "FP8(block-128)"}[
            self.fp8_mode
        ]
        logger.info(
            "Qwen4 SM90 monokernel ready (dtype=%s, TP=%d, rank=%d, NVLink P2P=%s, "
            "fused_qsa_proj=%s, fused_lm_head=%s): %d launches (%d CTAs = %dx%d SMs), "
            "up to %d reqs x %d tok, zero extra expert weight copies.",
            mode_name,
            self.tp_size,
            self.tp_rank,
            self.p2p is not None,
            self.fuse_qsa_proj,
            self.fuse_lm_head,
            len(self.specs),
            self.runner.num_blocks,
            self.runner.ctas_per_sm,
            self.runner.num_sms,
            self.max_reqs,
            self.L,
        )

    def _caches_unbound(self) -> bool:
        kv = self.model.layers[self.first_gdn_layer].linear_attn.kv_cache
        return not kv or kv[0].numel() == 0

    def _bind_caches(self, md: dict) -> None:
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        caches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        group_ids: dict[int, int] = {}
        layer_to_group: dict[int, int] = {}
        group_rep: dict[int, int] = {}
        for i, layer in enumerate(self.model.layers):
            if layer.layer_type != "linear_attention":
                continue
            kv = layer.linear_attn.kv_cache
            conv = kv[0] if is_conv_state_dim_first() else kv[0].transpose(-1, -2)
            caches[i] = (conv, kv[1])
            mid = id(md[layer.linear_attn.prefix])
            gid = group_ids.setdefault(mid, len(group_ids))
            layer_to_group[i] = gid
            group_rep.setdefault(gid, i)

        key = (
            tuple((c.data_ptr(), s.data_ptr()) for c, s in caches.values()),
            tuple(layer_to_group.items()),
        )
        if key == self._cache_key:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "SM90 monokernel _bind_caches called inside CUDA graph capture"
            )

        conv0, ssm0 = next(iter(caches.values()))
        self._conv_strides = (conv0.stride(0), conv0.stride(1), conv0.stride(2))
        self._ssm_stride = ssm0.stride(0)
        self._ssm_bf16 = ssm0.dtype == torch.bfloat16
        self._kv_group_rep = group_rep

        assert self.runner is not None and self.sidx is not None
        dev = self.runner.device
        tables: list[torch.Tensor] = []
        for spec in self.specs:
            rows: list[list[int]] = []
            if spec.lead_qsa is not None:
                rows.append(list(self._layer_static_ptrs[spec.lead_qsa]))
            for gi in spec.gdn_layers:
                r = list(self._layer_static_ptrs[gi])
                c, s = caches[gi]
                r[10] = c.data_ptr()
                r[11] = s.data_ptr()
                r[21] = self.sidx[layer_to_group[gi]].data_ptr()
                rows.append(r)
            if spec.trail_qsa is not None:
                rows.append(list(self._layer_static_ptrs[spec.trail_qsa]))
            elif spec.final_mix:
                rows.append(list(self._final_mix_ptrs))
            tables.append(torch.tensor(rows, dtype=torch.int64, device=dev))

        self._tables = tables
        self._cache_key = key

    def _launch_key(self, spec: _LaunchSpec, nreq: int) -> LaunchKey:
        from .mono.runner import LaunchKey

        assert self._conv_strides is not None and self.sidx is not None
        has_gdn = bool(spec.gdn_layers)
        # Full-logits LM Head fusion is Pareto-optimal at M==1 (3.75 TB/s, 4 X regs);
        # for M>=2 cuBLAS saturates HBM3 without adding register pressure to Launch 10.
        do_lm = self.fuse_lm_head and spec.final_mix and (nreq * self.L == 1)
        return LaunchKey(
            nreq=nreq if has_gdn else nreq * self.L,
            ntok=self.L if has_gdn else 1,
            lead_moe=spec.lead_qsa is not None,
            lead_combine=False,
            trail_mix=spec.trail_qsa is not None,
            final_mix=spec.final_mix,
            conv_slot_stride=self._conv_strides[0] if has_gdn else 1,
            conv_ch_stride=self._conv_strides[1] if has_gdn else 1,
            conv_win_stride=self._conv_strides[2] if has_gdn else 1,
            ssm_slot_stride=self._ssm_stride if has_gdn else 1,
            sidx_row_stride=self.sidx.stride(1) if has_gdn else 1,
            ssm_bf16=self._ssm_bf16 if has_gdn else True,
            gate_sigmoid=self.gate_sigmoid if has_gdn else False,
            tp_size=self.tp_size,
            fp8_mode=self.fp8_mode,
            w13_layout=self.w13_layout,
            lead_qsa_o=self.fuse_qsa_proj and (spec.lead_qsa is not None),
            trail_qsa_qkv=self.fuse_qsa_proj and (spec.trail_qsa is not None),
            qsa_qkv_dim=self.qsa_qkv_dim if self.fuse_qsa_proj else 0,
            has_gdn=has_gdn,
            fuse_lm_head=do_lm,
            lm_head_vocab=self.lm_head_vocab if do_lm else 0,
            lm_head_fp8_mode=self.lm_head_fp8_mode if do_lm else 0,
        )

    def on_prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        attn_metadata: dict,
        *,
        for_capture: bool = False,
    ) -> None:
        """Track whether the upcoming FULL CUDA graph replay fuses M=1..T LM Head."""
        from vllm.config import CUDAGraphMode

        self._step_fused_lm_head_n = 0
        self._last_eager_fused_lm_head_n = 0
        if for_capture or not self.fuse_lm_head:
            return
        if cudagraph_mode != CUDAGraphMode.FULL:
            return
        s_pad = int(input_batch.num_tokens_after_padding)
        n_tok = int(input_batch.num_tokens)
        n_req = int(input_batch.num_reqs)
        if (
            s_pad not in self._captured_fused_lm_head_sizes
            or not (1 <= n_tok <= s_pad)
            or input_batch.has_prefill
            or n_tok != n_req * self.L
            or int(input_batch.cu_num_logits_np[-1]) != n_tok
        ):
            return
        g0 = self.model.layers[self.first_gdn_layer].linear_attn
        m = attn_metadata.get(g0.prefix)
        if m is None or m.num_prefills != 0:
            return
        if self.L == 1:
            if (
                input_batch.num_draft_tokens == 0
                and m.num_spec_decodes == 0
                and m.num_decodes == n_req
            ):
                self._step_fused_lm_head_n = n_tok
        else:
            if (
                m.num_decodes == 0
                and m.num_spec_decodes == n_req
                and m.num_spec_decode_tokens == n_tok
            ):
                self._step_fused_lm_head_n = n_tok

    def can_bypass_sample_select(self, input_batch) -> bool:
        max_n = max(self._step_fused_lm_head_n, self._last_eager_fused_lm_head_n)
        return (
            max_n > 0
            and self.fuse_lm_head
            and self.sample_out is not None
            and not input_batch.has_prefill
            and 1 <= input_batch.num_tokens <= max_n
            and input_batch.num_tokens == input_batch.num_reqs * self.L
            and int(input_batch.cu_num_logits_np[-1]) == input_batch.num_tokens
        )

    def try_consume_fused_logits(
        self,
        hidden_states: torch.Tensor,
        logits_processor,
        lm_head,
    ) -> torch.Tensor | None:
        max_n = max(self._step_fused_lm_head_n, self._last_eager_fused_lm_head_n)
        if (
            max_n <= 0
            or not self.fuse_lm_head
            or self.logits_buf is None
            or self.sample_out is None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != C.HIDDEN
            or not (1 <= hidden_states.shape[0] <= max_n)
            or hidden_states.data_ptr() != self.sample_out.data_ptr()
        ):
            return None
        self._step_fused_lm_head_n = 0
        self._last_eager_fused_lm_head_n = 0
        return _consume_fused_logits(
            self.logits_buf, hidden_states.shape[0], logits_processor, lm_head
        )

    def try_forward(
        self,
        *,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Run the SM90 persistent monokernel if step qualifies, else None."""
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if self.runner is None or not is_forward_context_available():
            return None
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        md = ctx.attn_metadata
        if not isinstance(md, dict):
            return None

        g0 = self.model.layers[self.first_gdn_layer].linear_attn
        m = cast("GDNAttentionMetadata | None", md.get(g0.prefix))
        if m is None or m.num_prefills:
            return None
        rows = positions.shape[-1]
        if rows % self.L:
            return None
        R = rows // self.L
        if not (1 <= R <= self.max_reqs):
            return None
        if self.L > 1:
            si, acc = m.spec_state_indices_tensor, m.num_accepted_tokens
            if (
                m.num_decodes
                or not 1 <= m.num_spec_decodes <= R
                or m.num_spec_decode_tokens != m.num_spec_decodes * self.L
                or si is None
                or tuple(si.shape) != (R, self.L)
                or acc is None
                or acc.shape[0] != R
            ):
                return None
        else:
            si = m.non_spec_state_indices_tensor
            acc = None
            if (
                m.num_spec_decodes
                or not 1 <= m.num_decodes <= R
                or si is None
                or tuple(si.shape) != (R,)
            ):
                return None

        if self._caches_unbound():
            return None

        self._bind_caches(md)

        assert (
            self.h_buf is not None
            and self.blk_buf is not None
            and self.inj_buf is not None
            and self.sample_out is not None
            and self.sidx is not None
            and self.nacc is not None
        )

        S = R * self.L
        for gid, rep_layer in self._kv_group_rep.items():
            mg = cast(
                "GDNAttentionMetadata",
                md[self.model.layers[rep_layer].linear_attn.prefix],
            )
            if self.L > 1:
                assert mg.spec_state_indices_tensor is not None
                self.sidx[gid, :R].copy_(mg.spec_state_indices_tensor)
            else:
                assert mg.non_spec_state_indices_tensor is not None
                self.sidx[gid, :R, 0].copy_(mg.non_spec_state_indices_tensor)
        if self.L > 1:
            assert acc is not None
            self.nacc[:R].copy_(acc)

        # Embedding -> expand to 4 HC streams
        model = self.model
        if inputs_embeds is not None:
            emb = inputs_embeds
        else:
            assert input_ids is not None
            emb = model.embed_input_ids(input_ids)
        h_cur = self.h_buf[0, :S]
        h_cur.copy_(torch.cat([emb] * C.HC, dim=-1))
        h_ping = 0

        # Pre-start PLE prefetch on layer 0/1 if present
        if model.start_layer < model.end_layer:
            model._start_layer_ple_prefetch(
                model.layers[model.start_layer],
                input_ids,
                query_start_loc,
                ngram_context,
            )

        qsa_attn_out: torch.Tensor | None = None
        qsa_inj: torch.Tensor | None = None
        pending_blk: torch.Tensor | None = None
        pending_inj: torch.Tensor | None = None

        for li, spec in enumerate(self.specs):
            # If the next GDN layer has PLE, materialize combine + run PLE first
            if spec.gdn_layers and spec.gdn_layers[0] in self.ple_layers:
                ple_layer = model.layers[spec.gdn_layers[0]]
                model._start_layer_ple_prefetch(
                    ple_layer, input_ids, query_start_loc, ngram_context
                )
                if pending_blk is not None:
                    h_cur = ple_layer.attn_hyper_connection.combine(
                        h_cur, pending_blk, pending_inj
                    )
                    pending_blk = pending_inj = None
                h_cur = ple_layer.ple(h_cur, input_ids, query_start_loc, ngram_context)
                self.h_buf[h_ping, :S].copy_(h_cur)
                h_cur = self.h_buf[h_ping, :S]

            h_next = self.h_buf[1 - h_ping, :S]
            if spec.final_mix:
                blk_out_dst = self.sample_out[:S]
            elif spec.trail_qsa is not None and self.fuse_qsa_proj:
                assert self.qsa_qkv_buf is not None
                blk_out_dst = self.qsa_qkv_buf[:S]
            else:
                blk_out_dst = self.blk_buf[li % 2, :S]
            inj_out_dst = self.inj_buf[li % 2, :S]

            key = self._launch_key(spec, R)
            self.runner.launch(
                key,
                h_in=h_cur,
                h_out=h_next,
                ptrs=self._tables[li],
                n_gdn=len(spec.gdn_layers),
                sidx=self.sidx[0, :R],
                nacc=self.nacc[:R],
                blk_in_ext=qsa_attn_out,
                inj_in_ext=qsa_inj,
                blk_out_ext=blk_out_dst,
                inj_out_ext=inj_out_dst,
                peer_bases=self.p2p.peer_bases if self.p2p is not None else None,
                tp_rank=self.tp_rank,
            )

            h_ping = 1 - h_ping
            h_cur = h_next
            qsa_attn_out = None
            qsa_inj = None

            if spec.trail_qsa is not None:
                # Run vLLM's stock QSA core inside the same FULL CUDA graph!
                qsa_layer = model.layers[spec.trail_qsa]
                if self.fuse_qsa_proj:
                    assert self.qsa_attn_buf is not None
                    qsa_layer.self_attn.forward_core_only(
                        blk_out_dst, positions, self.qsa_attn_buf[:S]
                    )
                    qsa_attn_out = self.qsa_attn_buf[:S].view(S, -1)
                else:
                    qsa_attn_out = qsa_layer.self_attn(
                        hidden_states=blk_out_dst, positions=positions
                    ).contiguous()
                qsa_inj = inj_out_dst
                pending_blk = None
                pending_inj = None
            elif not spec.final_mix:
                pending_blk = blk_out_dst
                pending_inj = inj_out_dst

        if model._mtp_hidden_buffer is not None:
            model._mtp_hidden_buffer[:S].copy_(h_cur)

        if _is_capture_warmup():
            self._last_eager_fused_lm_head_n = 0
            return None
        if S == 1 and self.fuse_lm_head:
            if torch.cuda.is_current_stream_capturing():
                self._captured_fused_lm_head_sizes.add(S)
            else:
                self._last_eager_fused_lm_head_n = S
        else:
            self._last_eager_fused_lm_head_n = 0
        return self.sample_out[:S]


class SM90MonoMTP:
    """NVIDIA SM90 persistent monokernel executor for `Qwen4ExpMultiTokenPredictor`.

    Collapses each MTP draft step's QSA decoder layer (`attn_hc -> qsa.qkv_proj`
    + `qsa.o_proj -> mlp_hc -> MoE -> hyper_connection_mixer`, plus both TP
    NVLink P2P AllReduces) into 2 persistent SM90 launches bracketing the stock
    QSA indexer + sparse-attention core.
    """

    def __init__(self, model, vllm_config: VllmConfig) -> None:
        self.model = model
        self.vllm_config = vllm_config
        self.runner: SM90MonoRunner | None = None
        self.p2p: SM90P2PComm | None = None
        self.tp_size: int = 1
        self.tp_rank: int = 0
        self.max_dispatch_t: int = 8
        self.fp8_mode: int = 0
        self.w13_layout: int = 0
        self.fuse_qsa_proj: bool = False
        self.qsa_qkv_dim: int = 0
        self.qsa_num_heads: int = 0
        self.qsa_head_dim: int = 0
        self.fuse_lm_head: bool = False
        self.lm_head_vocab: int = 0
        self.lm_head_fp8_mode: int = 0
        spec = vllm_config.speculative_config
        self.use_argmax_head: bool = bool(
            getattr(spec, "use_local_argmax_reduction", False)
        )
        self.fuse_mtp_pre: bool = False
        self.mtp_fc_fp8_mode: int = 0
        self._parent_mtp = None
        self._lm_head_bound: bool = False
        self._aux_tensors: list[torch.Tensor] = []
        self._layer_tables: list[torch.Tensor] = []

        self.h_buf: torch.Tensor | None = None
        self.blk_buf: torch.Tensor | None = None
        self.inj_buf: torch.Tensor | None = None
        self.sample_out: torch.Tensor | None = None
        self.logits_buf: torch.Tensor | None = None
        self.argmax_buf: torch.Tensor | None = None
        self.multi_out: torch.Tensor | None = None
        self.qsa_qkv_buf: torch.Tensor | None = None
        self.qsa_attn_buf: torch.Tensor | None = None
        self._dummy_i32: torch.Tensor | None = None

    def attach_parent(self, parent_mtp) -> None:
        """Register owning `Qwen4ExpMTP` so shared `lm_head` can be bound."""
        self._parent_mtp = parent_mtp

    def _maybe_bind_lm_head(self) -> None:
        if (
            self._lm_head_bound
            or self._parent_mtp is None
            or self.runner is None
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        lm_head = getattr(self._parent_mtp, "lm_head", None)
        lp = getattr(self._parent_mtp, "logits_processor", None)
        if lm_head is None:
            return
        self._lm_head_bound = True
        lm_info = _try_extract_lm_head(self._aux_tensors, lm_head, lp)
        if lm_info is None:
            return
        vl, lm_fp8, w_lm_p, s_lm_p = lm_info
        self.fuse_lm_head = True
        self.lm_head_vocab = vl
        self.lm_head_fp8_mode = lm_fp8
        shard = getattr(lm_head, "shard_indices", None)
        vocab_start = int(shard.org_vocab_start_index) if shard is not None else 0
        num_pad = int(shard.num_org_vocab_padding) if shard is not None else 0
        org_vocab = int(getattr(lp, "org_vocab_size", vl))
        valid_local = max(0, min(vl - num_pad, org_vocab - vocab_start))
        vocab_meta = (vocab_start & 0xFFFFFFFF) | ((valid_local & 0xFFFFFFFF) << 32)
        if self.use_argmax_head:
            self.argmax_buf = torch.empty(
                C.MAX_T, dtype=torch.int64, device=self.runner.device
            )
            out_p = self.argmax_buf.data_ptr()
            self.logits_buf = None
        else:
            self.logits_buf = torch.empty(
                C.MAX_T, vl, dtype=torch.bfloat16, device=self.runner.device
            )
            out_p = self.logits_buf.data_ptr()
            self.argmax_buf = None
        for tbl in self._layer_tables:
            tbl[1, 29] = w_lm_p
            tbl[1, 30] = s_lm_p
            tbl[1, 31] = out_p
            tbl[1, 32] = vocab_meta
        logger.info(
            "Qwen4 SM90 MTP draft fused LM Head enabled (vocab_local=%d, "
            "fp8_mode=%d, in_kernel_argmax=%s).",
            vl,
            lm_fp8,
            self.use_argmax_head,
        )

    def try_consume_fused_logits(
        self,
        hidden_states: torch.Tensor,
        logits_processor,
        lm_head,
    ) -> torch.Tensor | None:
        if (
            not self.fuse_lm_head
            or self.use_argmax_head
            or self.logits_buf is None
            or self.sample_out is None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != C.HIDDEN
            or not (1 <= hidden_states.shape[0] <= self.max_dispatch_t)
            or hidden_states.data_ptr() != self.sample_out.data_ptr()
        ):
            return None
        return _consume_fused_logits(
            self.logits_buf, hidden_states.shape[0], logits_processor, lm_head
        )

    def try_consume_fused_argmax(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        if (
            not self.fuse_lm_head
            or not self.use_argmax_head
            or self.argmax_buf is None
            or self.sample_out is None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != C.HIDDEN
            or not (1 <= hidden_states.shape[0] <= self.max_dispatch_t)
            or hidden_states.data_ptr() != self.sample_out.data_ptr()
        ):
            return None
        return self.argmax_buf[: hidden_states.shape[0]]

    def build(self) -> None:
        from vllm.distributed.parallel_state import get_tp_group

        from .mono.p2p import SM90P2PComm
        from .mono.runner import SM90MonoRunner

        layers = self.model.layers
        if not layers:
            return
        dev = next(p.device for p in self.model.parameters() if p.is_cuda)
        tp_group = get_tp_group()
        self.tp_size = tp_group.world_size
        self.tp_rank = tp_group.rank_in_group
        tp = self.tp_size
        self.max_dispatch_t = C.MAX_T if tp >= 8 else min(8, C.MAX_T)

        self.runner = SM90MonoRunner(dev, ctas_per_sm=2)
        self.p2p = SM90P2PComm(tp_group.cpu_group, dev) if tp > 1 else None
        self._aux_tensors.clear()
        self._layer_tables.clear()

        moe_inter_local = C.MOE_INTER // tp
        gdn_val_local = C.GDN_VAL_DIM // tp
        self.fp8_mode = _detect_fp8_mode(layers[0])
        self.w13_layout = _detect_bf16_w13_layout(layers[0], self.fp8_mode)
        fp8_mode = self.fp8_mode
        want_w_dtype = torch.float8_e4m3fn if fp8_mode != 0 else torch.bfloat16
        n_blks_shard = max(1, moe_inter_local // 128)
        k_blks_w2 = max(1, moe_inter_local // 128)

        fm = self.model.hyper_connection_mixer
        f_row = [0] * C.PTRS_PER_LAYER
        f_row[0] = _keep_contiguous_tensor(
            self._aux_tensors, fm.hc_norm.weight
        ).data_ptr()
        f_row[1] = _keep_contiguous_tensor(
            self._aux_tensors, fm.input_mix_weight_down.weight
        ).data_ptr()
        f_row[2] = _keep_contiguous_tensor(
            self._aux_tensors, fm.input_mix_weight_up.weight
        ).data_ptr()

        # Extract MTP pre-FC norm + fc_embedding + fc_hidden weights for Launch 1 fusion
        fc_local = C.HIDDEN // tp
        pre_fc_ptrs: tuple[int, int, int, int, int, int, int] | None = None
        try:
            ew = _keep_contiguous_tensor(
                self._aux_tensors,
                self.model.pre_fc_norm_embedding.weight,
                torch.bfloat16,
            )
            hw = _keep_contiguous_tensor(
                self._aux_tensors,
                self.model.pre_fc_norm_hidden.weight,
                torch.bfloat16,
            )
            w_fe_raw = self.model.fc_embedding.weight
            w_fh_raw = self.model.fc_hidden.weight
            if (
                ew.numel() == C.HIDDEN
                and hw.numel() == C.HC_DIM
                and w_fe_raw.dtype == w_fh_raw.dtype
                and w_fe_raw.dtype in (torch.bfloat16, torch.float8_e4m3fn)
            ):
                if w_fe_raw.dtype == torch.bfloat16:
                    fc_fp8 = 0
                elif (
                    getattr(self.model.fc_embedding, "weight_scale_inv", None)
                    is not None
                ):
                    fc_fp8 = 2
                else:
                    fc_fp8 = 1
                w_fe = _row_major_weight_tensor(
                    self._aux_tensors, w_fe_raw, fc_local, C.HIDDEN
                )
                w_fh = _row_major_weight_tensor(
                    self._aux_tensors, w_fh_raw, fc_local, C.HIDDEN
                )
                s_fe_p = 0
                s_fh_p = 0
                if fc_fp8 != 0:
                    s_fe = _fp8_linear_scale_tensor(
                        self._aux_tensors,
                        self.model.fc_embedding,
                        fc_fp8,
                        fc_local,
                        C.HIDDEN,
                    )
                    s_fh = _fp8_linear_scale_tensor(
                        self._aux_tensors,
                        self.model.fc_hidden,
                        fc_fp8,
                        fc_local,
                        C.HIDDEN,
                    )
                    s_fe_p = s_fe.data_ptr()
                    s_fh_p = s_fh.data_ptr()
                pre_fc_ptrs = (
                    fc_fp8,
                    ew.data_ptr(),
                    hw.data_ptr(),
                    w_fe.data_ptr(),
                    w_fh.data_ptr(),
                    s_fe_p,
                    s_fh_p,
                )
        except AssertionError:
            pre_fc_ptrs = None

        self.fuse_mtp_pre = pre_fc_ptrs is not None
        self.mtp_fc_fp8_mode = pre_fc_ptrs[0] if pre_fc_ptrs is not None else 0

        qsa_proj_ok = True
        qsa_qkv_dim = 0
        qsa_num_heads = 0
        qsa_head_dim = 0

        for i, layer in enumerate(layers):
            row = [0] * C.PTRS_PER_LAYER
            _populate_hc_moe_row(
                self._aux_tensors,
                row,
                layer,
                i,
                fp8_mode=fp8_mode,
                want_w_dtype=want_w_dtype,
                moe_inter_local=moe_inter_local,
                n_blks_shard=n_blks_shard,
                k_blks_w2=k_blks_w2,
            )
            if pre_fc_ptrs is not None:
                _, ew_p, hw_p, wfe_p, wfh_p, sfe_p, sfh_p = pre_fc_ptrs
                row[3] = ew_p
                row[4] = hw_p
                row[5] = wfe_p
                row[6] = wfh_p
                row[22] = sfe_p
                row[23] = sfh_p
            qsa_info = _try_extract_qsa_proj(
                self._aux_tensors,
                layer.self_attn,
                fp8_mode,
                want_w_dtype,
                gdn_val_local,
            )
            if qsa_info is None:
                qsa_proj_ok = False
            else:
                qd, nh, hd, w_qkv_p, s_qkv_p, w_o_p, s_o_p = qsa_info
                if qsa_qkv_dim == 0:
                    qsa_qkv_dim, qsa_num_heads, qsa_head_dim = qd, nh, hd
                elif qd != qsa_qkv_dim or nh != qsa_num_heads or hd != qsa_head_dim:
                    qsa_proj_ok = False
                row[29] = w_qkv_p
                row[30] = s_qkv_p
                row[31] = w_o_p
                row[32] = s_o_p
            self._layer_tables.append(
                torch.tensor([row, f_row], dtype=torch.int64, device=dev)
            )

        self.fuse_qsa_proj = qsa_proj_ok and qsa_qkv_dim > 0
        self.qsa_qkv_dim = qsa_qkv_dim if self.fuse_qsa_proj else 0
        self.qsa_num_heads = qsa_num_heads if self.fuse_qsa_proj else 0
        self.qsa_head_dim = qsa_head_dim if self.fuse_qsa_proj else 0

        self.h_buf = torch.empty(2, C.MAX_T, C.HC_DIM, dtype=torch.bfloat16, device=dev)
        self.blk_buf = torch.empty(
            2, C.MAX_T, C.HIDDEN, dtype=torch.bfloat16, device=dev
        )
        self.inj_buf = torch.empty(2, C.MAX_T, C.HC, dtype=torch.bfloat16, device=dev)
        self.sample_out = torch.empty(
            C.MAX_T, C.HIDDEN, dtype=torch.bfloat16, device=dev
        )
        self.multi_out = torch.empty(
            C.MAX_T, C.HC_DIM, dtype=torch.bfloat16, device=dev
        )
        if self.fuse_qsa_proj:
            self.qsa_qkv_buf = torch.empty(
                C.MAX_T, self.qsa_qkv_dim, dtype=torch.bfloat16, device=dev
            )
            self.qsa_attn_buf = torch.empty(
                C.MAX_T,
                self.qsa_num_heads,
                self.qsa_head_dim,
                dtype=torch.bfloat16,
                device=dev,
            )
        self._dummy_i32 = torch.zeros(1, dtype=torch.int32, device=dev)

        mode_name = {0: "BF16", 1: "FP8(per-tensor)", 2: "FP8(block-128)"}[
            self.fp8_mode
        ]
        logger.info(
            "Qwen4 SM90 MTP draft monokernel ready (dtype=%s, TP=%d, rank=%d, "
            "NVLink P2P=%s, fused_qsa_proj=%s, fused_pre_fc=%s): "
            "2 persistent launches/draft step.",
            mode_name,
            self.tp_size,
            self.tp_rank,
            self.p2p is not None,
            self.fuse_qsa_proj,
            self.fuse_mtp_pre,
        )

    def _keys(
        self, num_tokens: int, *, lead_mtp_pre: bool = False
    ) -> tuple[LaunchKey, LaunchKey]:
        from .mono.runner import LaunchKey

        base = dict(
            nreq=num_tokens,
            ntok=1,
            conv_slot_stride=1,
            conv_ch_stride=1,
            conv_win_stride=1,
            ssm_slot_stride=1,
            sidx_row_stride=1,
            ssm_bf16=True,
            gate_sigmoid=False,
            tp_size=self.tp_size,
            fp8_mode=self.fp8_mode,
            w13_layout=self.w13_layout,
            has_gdn=False,
        )
        k1 = LaunchKey(
            **base,
            lead_moe=False,
            lead_combine=False,
            trail_mix=True,
            final_mix=False,
            lead_qsa_o=False,
            lead_unit_inj=True,
            trail_qsa_qkv=self.fuse_qsa_proj,
            qsa_qkv_dim=self.qsa_qkv_dim if self.fuse_qsa_proj else 0,
            lead_mtp_pre=lead_mtp_pre,
            mtp_fc_fp8_mode=self.mtp_fc_fp8_mode if lead_mtp_pre else 0,
        )
        # In-kernel LM Head + NVLink P2P Argmax beats cuBLAS+argmax+NCCL across all
        # M=1..max_dispatch_t; full-logits projection (non-argmax) stays at M==1.
        do_lm = self.fuse_lm_head and (
            (1 <= num_tokens <= self.max_dispatch_t)
            if self.use_argmax_head
            else (num_tokens == 1)
        )
        k2 = LaunchKey(
            **base,
            lead_moe=True,
            lead_combine=False,
            trail_mix=False,
            final_mix=True,
            lead_qsa_o=self.fuse_qsa_proj,
            lead_unit_inj=False,
            trail_qsa_qkv=False,
            qsa_qkv_dim=0,
            fuse_lm_head=do_lm,
            lm_head_vocab=self.lm_head_vocab if do_lm else 0,
            lm_head_fp8_mode=self.lm_head_fp8_mode if do_lm else 0,
            lm_head_argmax=do_lm and self.use_argmax_head,
        )
        return k1, k2

    def try_forward(
        self,
        *,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        positions: torch.Tensor,
        layer_idx: int,
        raw_inputs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Run the 2-launch MTP draft monokernel if step qualifies, else None."""
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if self.runner is None or self.model.use_hc_sequence_parallel:
            return None
        if not is_forward_context_available():
            return None
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        md = ctx.attn_metadata
        if not isinstance(md, dict):
            return None
        S = int(hidden_states.shape[0])
        if not (1 <= S <= self.max_dispatch_t):
            return None
        layer = self.model.layers[layer_idx]
        qsa = layer.self_attn
        if qsa.layer_name not in md:
            return None
        kv = getattr(qsa, "kv_cache", None)
        if kv is None:
            return None
        if isinstance(kv, torch.Tensor):
            if kv.numel() == 0:
                return None
        elif not kv or kv[0].numel() == 0:
            return None

        assert (
            self.h_buf is not None
            and self.blk_buf is not None
            and self.inj_buf is not None
            and self.sample_out is not None
            and self.multi_out is not None
            and self._dummy_i32 is not None
        )

        self._maybe_bind_lm_head()
        lead_pre = raw_inputs and self.fuse_mtp_pre
        if (
            lead_pre
            and hidden_states.is_contiguous()
            and prev_block_output.is_contiguous()
        ):
            h_in_l1 = hidden_states
            blk_in_l1 = prev_block_output
        else:
            self.h_buf[0, :S].copy_(hidden_states)
            self.blk_buf[0, :S].copy_(prev_block_output)
            h_in_l1 = self.h_buf[0, :S]
            blk_in_l1 = self.blk_buf[0, :S]
        k1, k2 = self._keys(S, lead_mtp_pre=lead_pre)
        ptrs = self._layer_tables[layer_idx]
        peer_bases = self.p2p.peer_bases if self.p2p is not None else None

        # Launch 1: [pre_fc_norms+fc_emb+fc_hid+P2P] -> attn_hc -> [qsa.qkv_proj]
        if self.fuse_qsa_proj:
            assert self.qsa_qkv_buf is not None
            l1_blk_out = self.qsa_qkv_buf[:S]
        else:
            l1_blk_out = self.blk_buf[1, :S]

        self.runner.launch(
            k1,
            h_in=h_in_l1,
            h_out=self.h_buf[1, :S],
            ptrs=ptrs,
            n_gdn=0,
            sidx=self._dummy_i32,
            nacc=self._dummy_i32,
            blk_in_ext=blk_in_l1,
            inj_in_ext=None,
            blk_out_ext=l1_blk_out,
            inj_out_ext=self.inj_buf[0, :S],
            peer_bases=peer_bases,
            tp_rank=self.tp_rank,
        )

        # Stock QSA indexer + sparse-attention core
        if self.fuse_qsa_proj:
            assert self.qsa_attn_buf is not None
            qsa.forward_core_only(l1_blk_out, positions, self.qsa_attn_buf[:S])
            qsa_attn_out = self.qsa_attn_buf[:S].view(S, -1)
        else:
            qsa_attn_out = qsa(
                hidden_states=l1_blk_out, positions=positions
            ).contiguous()

        # Launch 2: [qsa.o_proj + P2P] -> mlp_hc -> MoE (+ P2P) -> final HC mixer
        self.runner.launch(
            k2,
            h_in=self.h_buf[1, :S],
            h_out=self.multi_out[:S],
            ptrs=ptrs,
            n_gdn=0,
            sidx=self._dummy_i32,
            nacc=self._dummy_i32,
            blk_in_ext=qsa_attn_out,
            inj_in_ext=self.inj_buf[0, :S],
            blk_out_ext=self.sample_out[:S],
            inj_out_ext=self.inj_buf[1, :S],
            peer_bases=peer_bases,
            tp_rank=self.tp_rank,
        )

        if _is_capture_warmup():
            return None
        return self.sample_out[:S], self.multi_out[:S]


def build_specialized_decode(model, vllm_config: VllmConfig) -> SM90MonoDecode | None:
    """Build `SM90MonoDecode` when `--monokernel` is enabled, else return None."""
    if not vllm_config.kernel_config.monokernel:
        return None
    reasons = unsupported(vllm_config)
    if reasons:
        raise ValueError(
            "Qwen4 SM90 --monokernel is unsupported for this deployment: "
            + "; ".join(reasons)
        )
    return SM90MonoDecode(model, vllm_config)


def build_specialized_mtp_decode(model, vllm_config: VllmConfig) -> SM90MonoMTP | None:
    """Build `SM90MonoMTP` for the MTP draft model when `--monokernel` is enabled."""
    if not vllm_config.kernel_config.monokernel:
        return None
    reasons = unsupported(vllm_config)
    if reasons:
        logger.warning(
            "Qwen4 SM90 MTP draft --monokernel disabled (%s); using stock MTP.",
            "; ".join(reasons),
        )
        return None
    return SM90MonoMTP(model, vllm_config)
