# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-group TP8 DSpark. Publish the ten- or fifteen-row O and down projections
directly to the next rank-ordered residual normalization.
"""

import hashlib
from pathlib import Path

import torch
import torch.distributed as dist

from vllm.logger import init_logger

logger = init_logger(__name__)
_H = 7168
_SENT = -2147483648
_FI_HEADER = "d8f1f0e8f8543ed75c2e6086cbec5070ed96a234f448e7e0c090654edf8a8c07"
_FI_WRAPPER = "03d6a30e050135b749ddce4e23539eb508b00eb405e941e72796b2c24f9fcb1e"


def _packed(x, shape, device):
    return (
        x is not None
        and tuple(x.shape) == shape
        and x.device == device
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 32 == 0
    )


def _sites(model):
    layers = model.layers
    for i, layer in enumerate(layers):
        yield layer.self_attn.o_proj, layer.post_attention_layernorm, 768
        norm = layers[i + 1].input_layernorm if i + 1 < len(layers) else model.norm
        yield layer.mlp.down_proj, norm, 1792


def _plain(model, device):
    from vllm.model_executor.models.qwen3_dspark import (
        _S31_GEMMS,
        _drf_attn_forward,
        _drf_mlp_forward,
        _s31_gemm_method,
    )

    from .linears import DraftLinearMethod

    if (
        len(model.layers) != 5
        or not getattr(model, "_drf_attn", False)
        or getattr(model, "_drf_norm", False)
    ):
        return False
    for layer in model.layers:
        for module, fn in (
            (layer.self_attn, _drf_attn_forward),
            (layer.mlp, _drf_mlp_forward),
        ):
            if (
                getattr(module.forward, "__func__", None) is not fn
                or module._forward_hooks
                or module._forward_pre_hooks
            ):
                return False
    # _s31_install_gemms creates a fresh local subclass on every call.
    # Compare its exact apply implementation and the registered weight.
    s31_apply = _s31_gemm_method().apply.__code__
    for op, norm, k in _sites(model):
        method = op.quant_method
        if type(method) is DraftLinearMethod:
            gemm = method.gemm
        elif (
            getattr(vars(type(method)).get("apply"), "__code__", None) is s31_apply
            and type(method.key) is int
            and 0 <= method.key < len(_S31_GEMMS)
        ):
            gemm = _S31_GEMMS[method.key]
        else:
            return False
        if (
            gemm.weight is not op.weight
            or not gemm.eligible
            or op.bias is not None
            or op.reduce_results
            or not op.input_is_parallel
            or op._forward_hooks
            or op._forward_pre_hooks
            or not _packed(op.weight, (_H, k), device)
            or not _packed(norm.weight, (_H,), device)
            or norm.variance_epsilon not in (1e-6, 1e-5)
        ):
            return False
    return True


def _build_receiver(rows):
    from flashinfer.comm.trtllm_mnnvl_ar import MNNVLAllreduceFusionStrategy as Strategy
    from flashinfer.jit.comm import current_compilation_context, gen_jit_spec, jit_env

    if Strategy.select_strategy(8, rows, _H, torch.bfloat16) != Strategy.TWOSHOT:
        return None
    for path, digest in (
        (
            jit_env.FLASHINFER_INCLUDE_DIR
            / "flashinfer/comm/trtllm_mnnvl_allreduce.cuh",
            _FI_HEADER,
        ),
        (jit_env.FLASHINFER_CSRC_DIR / "trtllm_mnnvl_allreduce.cu", _FI_WRAPPER),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return None
    src = Path(__file__).with_suffix(".cu")
    name = "k31_draft_mc_" + hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[9, 10]
    )
    return gen_jit_spec(
        name,
        [src],
        extra_cuda_cflags=flags,
        extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR],
    ).build_and_load()


def _compile(model, comm, rows):
    from cuda.bindings.driver import CUstream
    from cutlass.cute import experimental as cute_ext

    from ..cutedsl.gemm.decode import warp_tactic
    from ..cutedsl.gemm.warp_splitk import CpAsyncWarpSplitKKernel, _view

    lib = _build_receiver(rows)
    if lib is None or not hasattr(lib, "draft_mc_norm"):
        return None
    codes = {}
    for linear, _, k in _sites(model):
        if k in codes:
            continue
        tactic = warp_tactic(rows, _H, k, 152)
        if (
            tactic.output_tile,
            tactic.token_tile,
            tactic.k_tile,
            tactic.stages,
            tactic.b_loader_warps,
        ) != (32, 16, 256, 3 if k == 768 else 4, 2):
            return None
        obj = CpAsyncWarpSplitKKernel(tactic, True, False, 0, draft_publish=rows)
        x = torch.empty((rows, k), dtype=torch.bfloat16, device=comm.device)
        out = x.new_empty((rows, _H))
        ptr = x.new_empty((1,), dtype=torch.int64)
        codes[k] = cute_ext.compile(
            obj,
            _view(linear.weight),
            _view(x),
            _view(ptr),
            _view(out),
            CUstream(torch.cuda.current_stream(comm.device).cuda_stream),
        )
    return lib, codes


def _agree(ok, tp):
    status = torch.tensor([int(ok)], dtype=torch.int32, device="cpu")
    dist.all_reduce(status, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    return bool(status.item())


def prepare(model, comm, tp, rows=10):
    """Install the complete ten-site plan on all peers before graph capture."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers import fused_allreduce_gemma_rms_norm as fi

    from ..logits_shapes import standalone_arnorm_rows

    if torch.cuda.is_current_stream_capturing():
        return None
    cfg = get_current_vllm_config_or_none()
    if not _agree(
        rows in (10, 15)
        and comm is not None
        and rows in standalone_arnorm_rows(comm.tp, comm.device, comm.vocab_shard),
        tp,
    ):
        return None
    if not _agree(
        cfg is not None
        and cfg.lora_config is None
        and not cfg.parallel_config.use_ubatching,
        tp,
    ):
        return None

    # Never publish until all peers have compiled and agreed. Avoid any
    # rank-local recoverable operation between entry to a collective and its exit.
    compiled = None
    try:
        if torch.cuda.get_device_properties(
            comm.device
        ).multi_processor_count == 152 and _plain(model, comm.device):
            compiled = _compile(model, comm, rows)
    except Exception as exc:
        logger.warning_once(
            "DSpark projection multicast disabled during prepare: %s", exc
        )
    if not _agree(compiled is not None, tp):
        return None

    # The default runtime must select the exact validated FI two-shot path.
    check = torch.empty((rows, _H), dtype=torch.bfloat16, device=comm.device)
    ok, cap = fi._can_use_flashinfer(check, 8)
    if not _agree(ok, tp):
        return None
    ws = fi.get_fi_ar_workspace(
        world_size=8,
        rank=comm.rank,
        max_token_num=cap,
        hidden_dim=_H,
        dtype=check.dtype,
        group=tp.cpu_group,
    )
    if not _agree(getattr(ws, "backend", None) == "mnnvl", tp):
        return None
    import torch.distributed._symmetric_memory as symm

    from ..symm import multicast_rendezvous

    box = None
    try:
        box = symm.empty((2, rows, 8, _H), dtype=check.dtype, device=comm.device)
    except Exception as exc:
        logger.warning_once("DSpark projection mailbox unavailable: %s", exc)
    if not _agree(box is not None, tp):
        return None
    handle, mc = multicast_rendezvous(box, comm.group, "draft O/down")
    if not mc:
        return None
    box.view(torch.int32).fill_(_SENT)
    plan = None
    try:
        plan = Plan(model, comm, box, handle, mc, *compiled)
    except Exception as exc:
        logger.warning_once("DSpark projection prepare failed: %s", exc)
    if not _agree(plan is not None, tp):
        return None
    torch.cuda.current_stream(comm.device).synchronize()
    dist.barrier(group=tp.cpu_group)
    logger.info_once("Prepared DSpark TP8 multicast O/down, %d draft rows", rows)
    return plan


def active(model, hidden, residual, plan=None):
    from vllm.model_executor.models.qwen3_dspark import _drf_attn_active
    from vllm.v1.worker.ubatching import dbo_enabled

    if plan is None:
        plan = model._draft_mc
    dev = plan.box.device
    rows = plan.rows
    return (
        _drf_attn_active()
        and not dbo_enabled()
        and all(
            op.weight is weight
            for (op, _, _), weight in zip(_sites(model), plan.weights)
        )
        and _packed(hidden, (rows, _H), dev)
        and _packed(residual, (rows, _H), dev)
    )


class Plan:
    """Lifetime is that of the ignored-by-torch.compile DSpark model.
    Replays use one ordered stream. The two phases alternate over all ten
    sites. A producer can reuse a slot only after every peer has published
    the intervening site, which follows that peer's local mailbox reset.
    """

    def __init__(self, model, comm, box, handle, mc, lib, codes):
        self.box, self.handle, self.lib, self.codes = box, handle, lib, codes
        self.rows = box.shape[1]
        self.ptrs = [
            torch.tensor(
                [mc + ((p * self.rows * 8 + comm.rank) * _H * 2)],
                dtype=torch.int64,
                device=comm.device,
            )
            for p in range(2)
        ]
        self.weights = tuple(op.weight for op, _, _ in _sites(model))

    def pair(self, site, x, res, norm):
        from cuda.bindings.driver import CUstream

        from ..cutedsl.gemm.warp_splitk import _view

        phase = site % 2
        k = (768, 1792)[phase]
        if not _packed(x, (self.rows, k), self.box.device):
            raise RuntimeError("Invalid activation after draft MC plan selection")
        scratch = x.new_empty((self.rows, _H))
        out = torch.empty_like(scratch)
        self.codes[k](
            _view(self.weights[site]),
            _view(x),
            _view(self.ptrs[phase]),
            _view(scratch),
            CUstream(torch.cuda.current_stream(x.device).cuda_stream),
        )
        self.lib.draft_mc_norm(
            self.box[phase], out, scratch, res, norm.weight, norm.variance_epsilon
        )
        return out, scratch

    def run(self, model, positions, hidden, res):
        # The same QKV, SWA and fused gate/up as the guarded DSpark methods.
        for i, layer in enumerate(model.layers):
            attn = layer.self_attn
            qkv, _ = attn.qkv_proj(hidden)
            a = torch.ops.vllm.drf_swa_attn(qkv, positions, attn._drf_key)
            hidden, res = self.pair(2 * i, a, res, layer.post_attention_layernorm)
            gu = torch.ops.vllm.drf_gemm(hidden, layer.mlp._drf_gu_key, None)
            norm = model.layers[i + 1].input_layernorm if i < 4 else model.norm
            hidden, res = self.pair(2 * i + 1, gu, res, norm)
        return hidden
