# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`--monokernel` for Ergo on ROCm: a decode or verify step of at most
`MAX_ROWS` rows, captured in a FULL CUDA graph, runs each MoE layer's
attention with vLLM's modules up to wo's input and the rest of the layer as
one `ergo_layer` launch, from `ErgoDecoderLayer.forward` (the stock
`ErgoModel.forward` runs the step). Every other step runs the stock layers.
The launch runs the routed experts on MXFP8 activations (an unset
`quantization_config.moe.activation`, or `mxfp8`); the stock layers run them
on BF16 ones.

Built after the weights load (`ErgoMonoModelState`), collectively over the TP
group: every rank agrees on the verdict before anything collective runs, and
the launches for every width compile then, before graph capture.

gfx950 (MI355X) reads AITER's MXFP4 experts in place. gfx942 (MI300X, MI325X)
has no scaled MFMA and less LDS: there the launch takes TP8 with whole experts
at up to 16 rows and reads vLLM's `AiterW4A16Experts` in place (the
checkpoint's layout; `weights942`)."""

from __future__ import annotations

import weakref

import torch

from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

logger = init_logger(__name__)

# a wait's deadline: half of the watchdog's timeout, at most this (`common.guard`)
MAX_DEADLINE_S = 60.0
MIN_DEADLINE_S = 5.0
# the widest step the launch takes (the launch builds up to `layout.MAX_TOKENS`)
MAX_ROWS = 16
FRONT_ABI = ("w_qkv", "q_norm_w", "k_norm_w", "cos_sin", "positions", "q_out", "k_out",
             "v_out", "kv_cache", "slot_mapping", "k_scale", "v_scale")  # fmt: skip


def launch_writes_kv(config, layer_id: int) -> bool:
    """Whether the launch of layer `layer_id - 1` computes this layer's q / k /
    v and may write its k / v to the cache: both are MoE layers (a launch
    each)."""
    return (
        layer_id > 0
        and config.is_moe_layer(layer_id - 1)
        and config.is_moe_layer(layer_id)
    )


def _kv_target(attn, kvh: int, block_size: int):
    """(kv mode, cache, slot mapping, k scale, v scale) for the launch to
    insert the next layer's k / v itself: an attention layer whose backend
    takes a model-written cache (`kv_cache_update_bypass`, set in
    `ErgoAttention`) over a `[blocks, kvh, block_size, 2 D]` contiguous cache
    of the formats the launch writes (bf16: 1, fp8 e4m3: 2); (0, ...)
    otherwise, and the attention updates its cache."""
    from vllm.model_executor.layers.attention.attention import get_attention_context

    if not attn.kv_cache_update_bypass:
        return (0,)
    _, layer, cache, slots = get_attention_context(attn.layer_name)
    if (
        slots is None
        or cache.dim() != 4
        or cache.shape[1] != kvh
        # one KV head (TP8) addresses `slot * 2 D`, right for any block size
        or (kvh > 1 and cache.shape[2] != block_size)
        or cache.shape[-1] != 2 * layer.head_size
        or not cache.is_contiguous()
    ):
        return (0,)
    if layer.kv_cache_dtype in ("auto", "bfloat16") and cache.dtype == torch.bfloat16:
        mode = 1
    elif layer.kv_cache_dtype in ("fp8", "fp8_e4m3") and cache.element_size() == 1:
        mode = 2
    else:  # e.g. fp8_e5m2, float16
        return (0,)
    return (mode, cache, slots, layer._k_scale, layer._v_scale)


def deadline_s(vllm_config) -> float:
    """The launch's wait deadline: half of `--watchdog-config` `timeout`, at
    most `MAX_DEADLINE_S`, so one rank's normal delay is not a failure."""
    return min(MAX_DEADLINE_S, vllm_config.watchdog_config.timeout / 2)


def on_gfx942() -> bool:
    """A CDNA3 GPU (MI300X, MI325X): the launch's gfx942 paths."""
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 3


def _device_refusals() -> list[str]:
    """The GPU and FlyDSL. gfx950 runs the kernels as written, gfx942 their
    CDNA3 paths (`common.gfx942`). The launch keeps one CTA resident on every
    compute unit, so a partitioned GPU (fewer compute units) cannot run it."""
    from vllm.platforms import current_platform
    from vllm.platforms.rocm import get_cdna_version

    reasons = []
    if get_cdna_version() not in (3, 4):
        reasons.append("needs CDNA3 (gfx942) or CDNA4 (gfx950)")
    try:
        from .base import BLOCKS
    except ImportError as err:
        reasons.append(f"needs FlyDSL and AITER's FlyDSL helpers ({err})")
    else:
        if torch.cuda.is_available():
            cus = current_platform.num_compute_units(
                torch.accelerator.current_device_index()
            )
            if cus < BLOCKS:
                reasons.append(
                    f"needs {BLOCKS} compute units, the GPU has {cus} (partitioned?)"
                )
    return reasons


def config_refusals(vllm_config) -> list[str]:
    """Why this deployment cannot run the launch (every reason). `amd/` is
    imported on ROCm only (`vllm/models/ergo/__init__.py`)."""
    from vllm.config.quantization import user_activation_override

    from . import layout as L

    pc = vllm_config.parallel_config
    hf = vllm_config.model_config.hf_config
    reasons = _device_refusals()
    gfx942 = on_gfx942()
    # gfx942: a CTA's 64 KB of LDS hold a TP8 rank's experts' outputs only
    tps = (8,) if gfx942 else L.SUPPORTED_TPS
    if pc.tensor_parallel_size not in tps or not pc.enable_expert_parallel:
        reasons.append(f"needs TP in {tps} with expert parallelism")
    if pc.pipeline_parallel_size != 1 or pc.data_parallel_size != 1:
        reasons.append("no pipeline or data parallelism")
    if pc.enable_eplb or pc.use_sequence_parallel_moe:
        reasons.append("no EPLB or sequence-parallel MoE")
    if pc.use_ubatching and pc.dbo_decode_token_threshold <= MAX_ROWS:
        # a micro-batched step would run two launches of one width at once on
        # the same scratch and epoch; decode steps of fewer tokens than the
        # threshold are not micro-batched
        reasons.append(
            f"no micro-batched decode steps of at most {MAX_ROWS} tokens "
            f"(dbo_decode_token_threshold > {MAX_ROWS})"
        )
    if deadline_s(vllm_config) < MIN_DEADLINE_S:
        reasons.append(
            f"a watchdog timeout of at least {2 * MIN_DEADLINE_S:g} s "
            "(the launch's waits get half of it)"
        )
    got = tuple(getattr(hf, n, None) for n in L.SHAPE_NAMES)
    if got != L.SHAPES:
        reasons.append(f"built for {dict(zip(L.SHAPE_NAMES, L.SHAPES))}")
    cg_mode = vllm_config.compilation_config.cudagraph_mode
    if cg_mode.decode_mode() != CUDAGraphMode.FULL:
        reasons.append("needs FULL CUDA graphs for decode")
    elif not cg_mode.separate_routine():
        # the launch is built for the decode graphs' widths (`launch_widths`);
        # one graph routine for every batch is not tested
        reasons.append(
            "is not tested with a single graph routine (cudagraph_mode=FULL); "
            "use FULL_AND_PIECEWISE or FULL_DECODE_ONLY"
        )
    tpx = vllm_config.kernel_config.monokernel_tp_experts
    if tpx and gfx942:
        reasons.append("monokernel_tp_experts is not supported on gfx942")
    elif tpx and pc.tensor_parallel_size < 8:
        # the copy is the routed experts' size over the TP size, as large as the
        # expert-parallel weights themselves
        reasons.append(
            "monokernel_tp_experts needs TP8: at a smaller TP size the sliced "
            "copy of the routed experts does not fit next to the weights"
        )
    key, is_set = user_activation_override("moe", vllm_config)
    if is_set and key is None:
        reasons.append(
            "the monokernel's routed experts run MXFP8 activations; "
            "quantization_config.moe.activation=null (BF16) is not supported"
        )
    if vllm_config.model_config.enable_sleep_mode:
        # the peer buffer, scratch and the derived weight copies are not
        # released and restored by sleep / wake
        reasons.append("no sleep mode")
    if vllm_config.aux_output_config.enable_return_routed_experts:
        # the launch routes inside the kernel; the captured routing would miss
        # every step it serves
        reasons.append("no returned routed experts")
    if vllm_config.weight_transfer_config is not None:
        # the launch keeps weights it derives once after loading (the MXFP8
        # shared expert, TP-sharded experts); an update would leave them stale
        reasons.append("no weight transfer (weights are not updatable)")
    return reasons


def _experts_cls():
    """The routed experts' backend the launch reads: AITER's MXFP4 experts in
    their shuffled layout on gfx950, the checkpoint-layout W4A16 experts on
    gfx942."""
    if on_gfx942():
        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
            AiterW4A16Experts,
        )

        return AiterW4A16Experts
    from ..moe import ErgoAiterMxfp4Experts

    return ErgoAiterMxfp4Experts


def _experts_reason(i: int) -> str:
    return (
        f"layer {i}: routed experts are not {_experts_cls().__name__} "
        "(VLLM_ROCM_USE_AITER=1 --moe-backend aiter)"
    )


def expert_refusals(model) -> list[str]:
    """The routed experts' backend, known once the layers are built
    (`_experts_cls`)."""
    from ..moe import ErgoMoE

    for i, layer in enumerate(model.layers):
        moe = layer.feed_forward
        if not isinstance(moe, ErgoMoE):
            continue
        quant_method = moe.experts.routed_experts.quant_method
        if getattr(quant_method, "experts_cls", None) is not _experts_cls():
            return [_experts_reason(i)]
    return []


def launch_widths(vllm_config, decode_query_len: int) -> tuple[int, ...]:
    """The token counts of the FULL decode graphs vLLM captures, as the GPU
    model runner's `CudaGraphManager` picks them, up to `MAX_ROWS`. The launch
    serves graph captures only, so a width no graph takes is not built."""
    from vllm.config.compilation import (
        decode_cudagraph_capture_max_tokens,
        decode_cudagraph_capture_shapes,
    )

    cc = vllm_config.compilation_config
    spec = vllm_config.speculative_config
    if spec is not None and spec.enable_adaptive_verification:
        sizes = vllm_config.get_varlen_decode_cudagraph_token_sizes(decode_query_len)
    else:
        max_reqs = vllm_config.scheduler_config.max_num_seqs
        query_lens = vllm_config.get_decode_cudagraph_query_lens(decode_query_len)
        shapes = decode_cudagraph_capture_shapes(
            cc.decode_cudagraph_capture_request_sizes or [],
            {q: min(n, max_reqs) for q, n in query_lens.items()},
            decode_cudagraph_capture_max_tokens(cc),
        )
        sizes = [n * q for n, q in shapes]
    return tuple(sorted({s for s in sizes if 1 <= s <= MAX_ROWS}))


def _layer_tensors(layer, next_norm) -> dict:
    """The launch's weights of decoder layer `layer` (vLLM's, in place; gfx942
    reads the routed experts through `_gfx942_experts`)."""
    moe = layer.feed_forward
    routed = moe.experts.routed_experts
    experts = routed.quant_method.moe_kernel.fused_experts
    return {
        "w_o": layer.attention.wo.weight,
        "post_attn_w": layer.post_attention_norm.weight,
        "attn_bc": layer.post_attention_residual.branch_coefficient,
        "attn_rc": layer.post_attention_residual.residual_coefficient,
        "ffn_w": layer.ffn_norm.weight,
        "w_gate": moe.gate.weight,
        "router_bias": moe.router_bias,
        "w_su": moe.shared_up_proj.weight,
        "w_sd": moe.shared_down_proj.weight,
        "w13": routed.w13_weight,
        "w13s": experts.quant_config.w1_scale,
        "w2": routed.w2_weight,
        "w2s": experts.quant_config.w2_scale,
        "enorm": routed.expert_output_norm_scale,
        "shared_scale": moe.shared_expert_output_norm.scale,
        "post_ffn_w": layer.post_ffn_norm.weight,
        "ffn_bc": layer.post_ffn_residual.branch_coefficient,
        "ffn_rc": layer.post_ffn_residual.residual_coefficient,
        "next_w": next_norm.weight,
    }


def _front_tensors(attention, cos_sin) -> dict:
    """The launch's weights of the next layer's attention front."""
    rope = attention.rotary_emb
    return {
        "w_qkv": attention.wqkv.weight,
        "q_norm_w": attention.q_norm.weight,
        "k_norm_w": attention.k_norm.weight,
        "cos_sin": cos_sin if rope is None else rope.cos_sin_cache,
    }


def _packed(weight) -> bool:
    """Whether `weight` was replaced in place by `gemv.pack_weight`'s layout
    (amd_kernels' load-time GEMM layout; the packer sets `akr_packed`)."""
    return bool(getattr(weight, "akr_packed", False))


def _shared_mxfp8(model, vllm_config) -> set[tuple[bool, bool]]:
    """Every MoE layer's (shared up, shared down) online MXFP8 selection, where
    the linear runs it."""
    from vllm.model_executor.layers.quantization.online.mxfp8 import (
        Mxfp8OnlineLinearMethod,
    )

    from ..moe import ErgoMoE
    from .online_quant import shared_expert_mxfp8

    out = set()
    for layer in model.layers:
        if isinstance(moe := layer.feed_forward, ErgoMoE):
            up, down = moe.shared_up_proj, moe.shared_down_proj
            mx = shared_expert_mxfp8(
                vllm_config, {up.prefix: type(up), down.prefix: type(down)}
            )
            up_mx, down_mx = (
                lin.prefix in mx
                and isinstance(lin.quant_method, Mxfp8OnlineLinearMethod)
                for lin in (up, down)
            )
            out.add((up_mx, down_mx))
    return out


def _bf16_weight(linear) -> torch.Tensor:
    """`linear`'s `[N, K]` weight in bf16, by its own kernel on the identity
    (exact for MXFP8 weights, in whatever layout the kernel keeps them)."""
    eye = torch.eye(
        linear.input_size_per_partition,
        dtype=torch.bfloat16,
        device=linear.weight.device,
    )
    return linear.quant_method.apply(linear, eye).t().contiguous()


def _gfx942_experts(t: dict) -> None:
    """A layer's routed experts as the gfx942 launch reads them: vLLM's own
    tensors, the weights without a -0 (`weights942.fp4_in_place`)."""
    from . import layout as L
    from . import weights942 as W9

    local = t["w13"].numel() // L.w1_expert_bytes()
    w13 = t["w13"].view(torch.uint8).reshape(local, L.INTER, L.HIDDEN // 2)
    w2 = t["w2"].view(torch.uint8).reshape(local, L.HIDDEN, L.INTER // 2)
    t["w13"], t["w2"] = W9.fp4_in_place(w13), W9.fp4_in_place(w2)
    t["w13s"] = W9.codes_in_place(t["w13s"], L.INTER, L.HIDDEN)
    t["w2s"] = W9.codes_in_place(t["w2s"], L.HIDDEN, L.INTER)


def _gfx942_refusal(t: dict) -> str | None:
    """Why the gfx942 launch cannot read a layer's MXFP4 experts in place."""
    from . import layout as L
    from . import weights942 as W9

    for name in ("w13", "w2"):
        if not t[name].is_contiguous():
            return f"{name}: not contiguous"
    for name, rows, k in (("w13s", L.INTER, L.HIDDEN), ("w2s", L.HIDDEN, L.INTER)):
        try:
            same = W9.codes_in_place(t[name], rows, k)
        except (ValueError, RuntimeError) as err:
            return f"{name}: {err}"
        if same.data_ptr() != t[name].data_ptr():
            return f"{name}: not contiguous"
    return None


def _weight_refusals(model, tp_size: int, mx: tuple[bool, bool]) -> list[str]:
    from ..moe import ErgoMoE
    from . import layout as L

    reasons = []
    rank = get_tp_group().rank_in_group
    local = L.local(tp_size)
    for i, layer in enumerate(model.layers):
        moe = layer.feed_forward
        if not isinstance(moe, ErgoMoE):
            continue
        slots = moe.experts.routed_experts._expert_map
        first = rank * local
        if slots is None or slots.tolist() != (
            [-1] * first + list(range(local)) + [-1] * (len(slots) - first - local)
        ):
            reasons.append(f"layer {i}: experts not contiguous by rank")
        try:
            t = _layer_tensors(layer, model.norm)
        except AttributeError as err:
            reasons.append(f"layer {i}: {err}")
            break
        experts = moe.experts.routed_experts.quant_method.moe_kernel.fused_experts
        if (
            not isinstance(experts, _experts_cls())
            or t["w13"].numel() != local * L.w1_expert_bytes()
            or t["w2"].numel() != local * L.w2_expert_bytes()
        ):
            reasons.append(_experts_reason(i))
        elif on_gfx942() and (why := _gfx942_refusal(t)):
            reasons.append(f"layer {i}: {why}")
        if t["w_o"].dtype != torch.bfloat16 or any(
            not m and t[n].dtype != torch.bfloat16 for m, n in zip(mx, ("w_su", "w_sd"))
        ):
            reasons.append(f"layer {i}: wo and the shared expert must be bf16")
        if reasons:
            break
    return reasons


def _tpx_tensors(t: dict, tp: int) -> dict:
    """This rank's TPX slices of every expert from the ranks' EP experts (one
    all-to-all a tensor): w1 rows r I / tp .., w2 rows r H / tp .. (row slices
    of AITER's shuffled layouts are contiguous), every expert's enorm."""
    from . import layout as L

    group = get_tp_group().device_group
    local = L.local(tp)
    out = {}
    for name, rows in (("w13", L.INTER), ("w13s", L.INTER), ("w2", L.HIDDEN),
                       ("w2s", L.HIDDEN)):  # fmt: skip
        src = t[name].contiguous().view(torch.uint8).reshape(local, -1)
        chunk = src.shape[1] // tp
        assert chunk % (src.shape[1] // rows * 32) == 0, name
        send = torch.stack([src[:, d * chunk : (d + 1) * chunk] for d in range(tp)])
        recv = torch.empty_like(send)
        torch.distributed.all_to_all_single(recv, send, group=group)
        out[name] = recv.reshape(-1)
        del send
    en = t["enorm"].contiguous()
    gathered = torch.empty((tp, *en.shape), dtype=en.dtype, device=en.device)
    torch.distributed.all_gather_into_tensor(gathered, en, group=group)
    out["enorm"] = gathered.reshape(-1, en.shape[-1])
    return out


def tp_agree(ok: bool) -> bool:
    t = torch.tensor([int(ok)], dtype=torch.int32)
    torch.distributed.all_reduce(
        t, op=torch.distributed.ReduceOp.MIN, group=get_tp_group().cpu_group
    )
    return bool(t.item())


class ErgoMono:
    """One rank's launches: the peer buffer, the guard block (word 0 the step
    epoch), a scratch buffer a width and every MoE layer's tensors."""

    def __init__(self, model, vllm_config, decode_query_len: int = 1) -> None:
        from ..moe import ErgoMoE
        from . import layout as L
        from .common import guard
        from .common.peer import PeerBuffer
        from .common.precompile import compile_only
        from .layer import (
            BLOCKS,
            LayerBuild,
            arm_peer_regions,
            arm_scratch,
            build_layer,
            peer_buffer_bytes,
            scratch_bytes,
            scratch_layout,
        )

        tp = get_tp_group()
        self.tp_size = tp.world_size
        self.kvh = L.kvh(self.tp_size)
        mx = _shared_mxfp8(model, vllm_config)
        self.mx = next(iter(mx), (False, False))
        reasons = _weight_refusals(model, self.tp_size, self.mx)
        if len(mx) > 1:
            reasons.append("the shared expert's online quantization differs by layer")
        moe = [
            i
            for i, ly in enumerate(model.layers)
            if isinstance(ly.feed_forward, ErgoMoE)
        ]
        wo_pk = {_packed(model.layers[i].attention.wo.weight) for i in moe}
        qkv_pk = {_packed(model.layers[i + 1].attention.wqkv.weight) for i in moe
                  if i + 1 in moe}  # fmt: skip
        if len(wo_pk) > 1 or len(qkv_pk) > 1:
            reasons.append("the wo / wqkv weight layout differs by layer")
        self.packed = (True in wo_pk, True in qkv_pk)
        if not tp_agree(not reasons):
            raise ValueError(
                "Ergo --monokernel: "
                + ("; ".join(reasons) or "refused on another rank")
            )
        self.rank = tp.rank_in_group
        device = model.layers[0].post_attention_norm.weight.device
        self.model = model
        self.dtype = model.dtype
        self.peer = PeerBuffer(
            peer_buffer_bytes(self.tp_size),
            tp.cpu_group,
            self.rank,
            self.tp_size,
            device,
        )
        arm_peer_regions(self.peer)
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=tp.cpu_group)
        self.epoch = torch.zeros(
            guard.GUARD_WORDS + BLOCKS, dtype=torch.int32, device=device
        )
        ticks = guard.deadline_ticks(deadline_s(vllm_config))
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        self.widths = launch_widths(vllm_config, decode_query_len)
        if not self.widths:
            logger.warning(
                "Ergo monokernel: vLLM captures no FULL decode graph of at most "
                "%d tokens; every step runs the regular layers",
                MAX_ROWS,
            )
        eps = model.layers[0].post_attention_norm.variance_epsilon
        kv_bs = vllm_config.cache_config.block_size
        # TP-sharded routed experts (`KernelConfig.monokernel_tp_experts`) at
        # every width they are built for
        tpx = (
            {s for s in self.widths if s <= L.TPX_MAX_TOKENS}
            if vllm_config.kernel_config.monokernel_tp_experts
            else set()
        )
        self.keys = {
            s: LayerBuild(
                tokens=s,
                tp=self.tp_size,
                kv_block_size=kv_bs,
                eps=eps,
                tpx=s in tpx,
                shared_up_mxfp8=self.mx[0],
                shared_down_mxfp8=self.mx[1],
                wo_packed=self.packed[0],
                wqkv_packed=self.packed[1],
            )
            for s in self.widths
        }
        self.scratch = {
            s: torch.zeros(
                scratch_bytes(scratch_layout(s, self.tp_size)),
                dtype=torch.uint8,
                device=device,
            )
            for s in self.widths
        }
        for s, scratch in self.scratch.items():
            arm_scratch(scratch, s, self.tp_size)
        n = len(model.layers)
        self.tensors = {
            i: _layer_tensors(
                layer, model.layers[i + 1].attention_norm if i + 1 < n else model.norm
            )
            for i, layer in enumerate(model.layers)
            if isinstance(layer.feed_forward, ErgoMoE)
        }
        if on_gfx942():
            for t in self.tensors.values():
                _gfx942_experts(t)
        if any(self.mx):
            from .stages.shared import pack_mxfp8

            for i, t in self.tensors.items():
                moe = model.layers[i].feed_forward
                linears = (moe.shared_up_proj, moe.shared_down_proj)
                for m, name, lin in zip(self.mx, ("w_su", "w_sd"), linears):
                    if m:
                        t[name] = pack_mxfp8(_bf16_weight(lin))
        self.tpx_tensors = {
            i: _tpx_tensors(t, self.tp_size) if tpx else {}
            for i, t in self.tensors.items()
        }
        if tpx:
            logger.info(
                "Ergo monokernel: TP-sharded experts at widths %s, %.1f GiB",
                sorted(tpx),
                sum(v.nbytes for t in self.tpx_tensors.values() for v in t.values())
                / 2**30,
            )
        # the next layer's q, k, v from the launch when that layer is a launch
        # too
        cos_sin = next(
            ly.attention.rotary_emb.cos_sin_cache
            for ly in model.layers
            if ly.attention.rotary_emb is not None
        )
        self.front = {
            i: (
                _front_tensors(model.layers[i + 1].attention, cos_sin),
                model.layers[i + 1].attention.rotary_emb is not None,
            )
            for i in self.tensors
            if i + 1 in self.tensors
        }
        # every width compiles now, before the KV cache and graph capture
        for key in self.keys.values():
            compile_only(build_layer(key))
        # the KV mode of each layer a launch's front writes (`_kv_target`)
        self.kv_modes: dict[int, int] = {}
        # each MoE layer hands a step the launch serves to it (`__call__`)
        self.first = min(self.tensors, default=None)
        self.stash = None
        for i in self.tensors:
            model.layers[i].mono = self
        logger.info_once(
            "Ergo monokernel: %d MoE layers, widths %s, packed wo / wqkv %s / %s",
            len(self.tensors),
            ", ".join(map(str, self.widths)),
            *self.packed,
        )

    def serves(self, num_tokens: int) -> bool:
        """A FULL graph capture of a width with a build (replays never call
        the model); the same answer on every rank."""
        return (
            num_tokens in self.keys
            and is_forward_context_available()
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
        )

    def __call__(self, layer, positions, residual, attention_input):
        """`ErgoDecoderLayer.forward` of MoE layer `layer` on a step the launch
        serves (`serves`): the new residual and the next layer's normed input,
        as the stock layer returns them; None on every other step.

        The launch of layer i also computes layer i + 1's q / k / v when that
        layer is a launch too, and may write its k / v to the cache
        (`_kv_target`). Layer i + 1 then runs attention on them instead of
        its own front (`attention_input` is unused there)."""
        if not self.serves(positions.shape[0]):
            return None
        with torch.compiler.set_stance("force_eager"):
            return self._layer(layer, positions, residual, attention_input)

    def _layer(self, layer, positions, residual, attention_input):
        from .layer import run_layer

        i = layer.layer_id
        s = positions.shape[0]
        if i == self.first:  # a new step
            logger.info_once("Ergo monokernel: capturing %d rows", s)
            self.epoch[:1].add_(1)
            self.stash = None
        # this layer's q, k, v from the previous launch, and whether its k / v
        # are in its cache already
        stash, self.stash = self.stash, None
        if stash is None:
            core = layer.attention.core(positions, attention_input)
        else:
            to, qkv, kv_done = stash
            assert to == i, (to, i)
            if kv_done:
                # k / v are in the cache already (`kv_cache_update_bypass`)
                core = layer.attention.attn(qkv[0], None, None)
            else:
                core = layer.attention.attn(*qkv)
        out = torch.empty(
            s, residual.shape[1], dtype=self.dtype, device=residual.device
        )
        res_out = torch.empty_like(residual)
        front, rope = self.front.get(i, (None, False))
        if front is not None:
            kv_w = self.kvh * layer.attention.head_dim
            qkv = tuple(
                torch.empty(s, w, dtype=self.dtype, device=residual.device)
                for w in (layer.attention.q_size, kv_w, kv_w)
            )
            ft = {**front, "positions": positions, "q_out": qkv[0], "k_out": qkv[1],
                  "v_out": qkv[2]}  # fmt: skip
            kvt = _kv_target(
                self.model.layers[i + 1].attention.attn,
                self.kvh,
                self.keys[s].kv_block_size,
            )
            kv = kvt[0]
            self.kv_modes[i + 1] = kv
            if len(self.kv_modes) == len(self.front):
                logger.info_once(
                    "Ergo monokernel: in-launch KV insert on %d of %d layers "
                    "(bf16 %d, fp8 %d); the attention inserts on the rest",
                    sum(m != 0 for m in self.kv_modes.values()),
                    len(self.kv_modes),
                    sum(m == 1 for m in self.kv_modes.values()),
                    sum(m == 2 for m in self.kv_modes.values()),
                )
            ft |= dict(zip(("kv_cache", "slot_mapping", "k_scale", "v_scale"),
                           kvt[1:] if kv else (out,) * 4))  # fmt: skip
            self.stash = (i + 1, qkv, kv != 0)
        else:
            kv = 0
            ft = {n_: out for n_ in FRONT_ABI}  # unread
        run_layer(
            self.keys[s],
            {**self.tensors[i], **(self.tpx_tensors[i] if self.keys[s].tpx else {}),
             **ft, "core": core, "residual": residual, "out": out,
             "res_out": res_out},
            scratch=self.scratch[s], peers=self.peer.addresses, rank=self.rank,
            epoch=self.epoch, layer=i, front=front is not None, rope=rope, kv=kv,
        )  # fmt: skip
        return res_out, out

    def close(self) -> None:
        self.peer.close()


class ErgoMonoModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        backbone = model.model
        # the widest uniform decode query, as the GPU model runner takes it
        decode_query_len = (
            vllm_config.num_spec_tokens_for_verification
            + self.num_new_sampled_tokens_per_step
        )
        backbone.mono = ErgoMono(backbone, vllm_config, decode_query_len)
        self._finalizer = weakref.finalize(self, backbone.mono.close)
        self._finalizer.atexit = False

    def close(self) -> None:
        self._finalizer()

    def full_graph_returns_outputs(self) -> bool:
        # Every consumer of the hidden and aux states reads them within the
        # step, before any other graph is replayed.
        return True
