# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Env-gated SM90a Lamport NVLS multicast boundary hook.

Enabled via `ERGO_SM90_LAMPORT_BOUNDARY=1`.

Replaces P2P all-reduce + dual RMSNorm (`allreduce_residual_norm`) with
zero-barrier NVLink multicast Lamport mailboxes (`specialized_decode/boundary.py`
`FusedBoundary`) plus zero-copy `Unpooler(..., mailbox)` direct `multimem.st`
publishing for `wo` (all 64 attention boundaries on BOTH Pure TP8 and EP8) and
`shared_down` (63 MoE boundaries on EP8 `partial_outputs=True`) for `M <= 16`,
and `mailbox.publish` + `FusedBoundary` for `17 <= M <= capacity` (default 64).
"""

from __future__ import annotations

import os
from typing import Any

import torch

from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.logger import init_logger

logger = init_logger(__name__)

H = 8192


def sm90_lamport_boundary_enabled() -> bool:
    return os.environ.get("ERGO_SM90_LAMPORT_BOUNDARY", "0") == "1"


def _capacity() -> int:
    return max(16, int(os.environ.get("ERGO_SM90_LAMPORT_MAX_M", "64")))


def ensure_sm90_lamport_boundaries(ergo_model, device: torch.device) -> bool:
    """Collectively build Lamport mailboxes and bind all layers during eager
    profile_run (outside CUDA graph capture, after weights are finalized)."""
    if not sm90_lamport_boundary_enabled():
        return False
    state = getattr(ergo_model, "_sm90_lamport_state", None)
    if state is not None:
        return bool(state)
    if torch.cuda.is_current_stream_capturing():
        return False

    tp = get_tensor_model_parallel_world_size()
    if tp <= 1:
        ergo_model._sm90_lamport_state = False
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 9:
        ergo_model._sm90_lamport_state = False
        return False

    cap = _capacity()
    use_warp_zc = os.environ.get("ERGO_SM90_LAMPORT_WARP_ZC", "0") == "1"
    use_unpooler = (
        not use_warp_zc and os.environ.get("ERGO_SM90_LAMPORT_WO_UNPOOLER", "0") == "1"
    )
    use_cluster8_fp8_quant = (
        os.environ.get("ERGO_SM90_LAMPORT_CLUSTER8_FP8_QUANT", "0") == "1"
    )
    fp8_use_ue8m0 = False
    if use_cluster8_fp8_quant:
        try:
            from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

            fp8_use_ue8m0 = bool(is_deep_gemm_e8m0_used())
        except Exception:
            fp8_use_ue8m0 = False
    cluster8_fp8_cls = None
    if use_cluster8_fp8_quant:
        try:
            from .cluster8_fp8_boundary import Cluster8Fp8BoundBoundary

            cluster8_fp8_cls = Cluster8Fp8BoundBoundary
        except Exception as exc:
            logger.warning_once(
                "ERGO_SM90_LAMPORT_CLUSTER8_FP8_QUANT import fallback: %s",
                repr(exc),
            )
            use_cluster8_fp8_quant = False

    try:
        from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common import (
            policy as _sd_policy,
        )
        from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.gemm import (
            unpooler as _sd_unpooler,
        )

        OPROJ = _sd_policy.OPROJ
        Unpooler = _sd_unpooler.Unpooler

        from ...moe import ErgoMLP, ErgoMoE
        from ...specialized_decode.boundary import FusedBoundary

        warp_pub_cls = None
        if use_warp_zc:
            from .warp_lamport import WarpSplitKLamportPublisher

            warp_pub_cls = WarpSplitKLamportPublisher

        group = get_tp_group()
        rank = group.rank_in_group
        layers = list(ergo_model.layers)
        if not layers or layers[0].post_attention_norm.weight.numel() != H:
            ergo_model._sm90_lamport_state = False
            return False

        has_dense = any(isinstance(layer.feed_forward, ErgoMLP) for layer in layers)
        has_ep_moe = any(
            isinstance(layer.feed_forward, ErgoMoE)
            and layer.feed_forward.partial_outputs
            for layer in layers
        )

        # Collective across TP group: every rank constructs the exact same
        # mailboxes in the exact same order.
        common = dict(tp=tp, rank=rank, capacity=cap, device=device)
        attn_fb = FusedBoundary(group.device_group, parts=1, **common)
        dense_fb = (
            FusedBoundary(group.device_group, parts=1, **common) if has_dense else None
        )
        moe_fb = (
            FusedBoundary(group.device_group, parts=2, **common) if has_ep_moe else None
        )

        wo_scratch = torch.empty((cap, H), dtype=torch.bfloat16, device=device)
        sd_scratch = torch.empty((cap, H), dtype=torch.bfloat16, device=device)
        dummy_expert_scale = torch.zeros((1, H), dtype=torch.float32, device=device)

        n_wo_unpool = 0
        n_sd_unpool = 0
        n_moe_bound = 0

        for idx, layer in enumerate(layers):
            next_norm = (
                layers[idx + 1].attention_norm
                if idx + 1 < len(layers)
                else ergo_model.norm
            )
            eps = float(layer.post_attention_norm.variance_epsilon)
            layer._sm90_lamport_cap = cap
            layer._sm90_bound_next_norm_ptr = int(next_norm.weight.data_ptr())
            attn_bound = attn_fb.bind(
                eps,
                (
                    layer.post_attention_norm.weight,
                    layer.post_attention_residual.branch_coefficient,
                    layer.post_attention_residual.residual_coefficient,
                    layer.ffn_norm.weight,
                    None,
                ),
            )
            ffn = layer.feed_forward
            if (
                use_cluster8_fp8_quant
                and cluster8_fp8_cls is not None
                and isinstance(ffn, ErgoMoE)
            ):
                layer._sm90_attn_bound = cluster8_fp8_cls(
                    attn_bound, eps=eps, fp8_use_ue8m0=fp8_use_ue8m0
                )
            else:
                layer._sm90_attn_bound = attn_bound

            wo_w = layer.attention.wo.weight
            wo_up: Any = None
            if use_warp_zc and warp_pub_cls is not None:
                try:
                    wo_up = warp_pub_cls(wo_w, attn_fb.mailboxes[0])
                    n_wo_unpool += 1
                except Exception as exc:
                    logger.warning_once(
                        "ERGO_SM90_LAMPORT_WARP_ZC wo fallback: %s", repr(exc)
                    )
            elif use_unpooler and Unpooler.unsupported(wo_w, OPROJ) is None:
                wo_up = Unpooler(wo_w, attn_fb.mailboxes[0], shape=OPROJ, rows=(1, 9))
                n_wo_unpool += 1
            layer.attention._sm90_wo_unpooler = wo_up
            layer.attention._sm90_wo_scratch = wo_scratch
            layer.attention._sm90_wo_publish = False
            layer.attention._sm90_wo_was_published = False

            layer._sm90_dense_bound = None
            layer._sm90_moe_bound = None
            layer._sm90_moe_fb = None

            if isinstance(ffn, ErgoMLP) and dense_fb is not None:
                layer._sm90_dense_bound = dense_fb.bind(
                    float(layer.post_ffn_norm.variance_epsilon),
                    (
                        layer.post_ffn_norm.weight,
                        layer.post_ffn_residual.branch_coefficient,
                        layer.post_ffn_residual.residual_coefficient,
                        next_norm.weight,
                        None,
                    ),
                )
            elif (
                isinstance(ffn, ErgoMoE) and ffn.partial_outputs and moe_fb is not None
            ):
                layer._sm90_moe_bound = moe_fb.bind(
                    float(layer.post_ffn_norm.variance_epsilon),
                    (
                        layer.post_ffn_norm.weight,
                        layer.post_ffn_residual.branch_coefficient,
                        layer.post_ffn_residual.residual_coefficient,
                        next_norm.weight,
                        ffn.shared_expert_output_norm.scale,
                    ),
                    experts=(dummy_expert_scale, 0, float(ffn.eps)),
                )
                layer._sm90_moe_fb = moe_fb
                n_moe_bound += 1

                sd_w = ffn.shared_expert.down_proj.weight
                sd_up: Any = None
                if use_warp_zc and warp_pub_cls is not None:
                    try:
                        sd_up = warp_pub_cls(sd_w, moe_fb.mailboxes[1])
                        n_sd_unpool += 1
                    except Exception as exc:
                        logger.warning_once(
                            "ERGO_SM90_LAMPORT_WARP_ZC sd fallback: %s", repr(exc)
                        )
                elif use_unpooler and Unpooler.unsupported(sd_w, OPROJ) is None:
                    sd_up = Unpooler(
                        sd_w, moe_fb.mailboxes[1], shape=OPROJ, rows=(1, 9)
                    )
                    n_sd_unpool += 1
                ffn.shared_expert._sm90_sd_unpooler = sd_up
                ffn.shared_expert._sm90_sd_scratch = sd_scratch
                ffn.shared_expert._sm90_sd_publish = False
                ffn.shared_expert._sm90_sd_was_published = False

        # Keep strong references on the model so mailboxes stay alive.
        ergo_model._sm90_lamport_refs = (
            attn_fb,
            dense_fb,
            moe_fb,
            wo_scratch,
            sd_scratch,
            dummy_expert_scale,
        )
        ergo_model._sm90_lamport_state = True
        pub_kind = "warp_zc" if use_warp_zc else ("unpool" if use_unpooler else "sep")
        consumer_desc = (
            f"cutedsl_cluster8_fp8(ue8m0={int(fp8_use_ue8m0)})"
            if use_cluster8_fp8_quant
            else "cutedsl_cluster8"
        )
        logger.info_once(
            "ERGO_SM90_LAMPORT_BOUNDARY LIVE on SM%d (tp=%d, cap=%d, pub=%s, "
            "consumer=%s, attn=%d [wo=%d], dense=%d, moe=%d [sd=%d])",
            major * 10,
            tp,
            cap,
            pub_kind,
            consumer_desc,
            len(layers),
            n_wo_unpool,
            1 if has_dense else 0,
            n_moe_bound,
            n_sd_unpool,
        )
        return True
    except Exception as exc:
        ergo_model._sm90_lamport_state = False
        logger.warning_once(
            "ERGO_SM90_LAMPORT_BOUNDARY disabled after init failure: %s",
            repr(exc),
        )
        return False
