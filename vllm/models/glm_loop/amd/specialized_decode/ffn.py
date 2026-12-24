# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FFN half of a GLM-5.4 MoE slot as one `amd_kernels` launch on gfx950.

A launch adds the ranks' summed attention output to the residual stream, norms it,
routes and runs the experts and the shared expert, and adds the ranks' summed MoE
output: the settled stream, equal on every rank. Both all-reduces run inside the
launch over peer memory, so all TP ranks must launch the same slots, with the same
rows, in the same order. A wait on a rank that does not come ends after 10 s and
marks every rank failed."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any

import torch

from vllm.logger import init_logger

from .attention import HIDDEN, exact, mx_weight
from .spec import DecodeConfig
from .tp import tp_agree, tp_barrier, tp_cpu_group, tp_rank_size

logger = init_logger(__name__)

EXPERTS, TOP_K, LOCAL_WIDTH = 256, 8, 256
ROUTE_SCALE, NORM_EPS = 2.5, 1e-5
# Kept until the process exits, as `memory.UncachedBuffer` keeps its pages: a peer
# may still write to them, and reused uncached pages gave stale reads on MI355X.
_RETIRED: list[Any] = []


def _package() -> Any:
    try:
        from amd_kernels.moe import ffn_mxfp8_h6144_i256_e256_top8 as package
    except ImportError as err:
        raise ValueError(
            "decode_ffn_launch needs an amd_kernels with "
            "moe.ffn_mxfp8_h6144_i256_e256_top8 (a separate amd-kernels change): "
            f"{err}"
        ) from err
    return package


def model_refusals(slots: dict[int, Any]) -> list[str]:
    """What the kernel builds in and this checkpoint or deployment does not have."""
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp8_moe import (
        AiterMxfp8Experts,
    )

    reasons = []
    for slot, layer in slots.items():
        mlp = layer.mlp
        experts = mlp.experts.routed_experts
        want = {
            "num_expert_group": 1,
            "topk_group": 1,
            "scoring_func": "sigmoid",
            "global_num_experts": EXPERTS,
            "top_k": TOP_K,
        }
        got = {name: getattr(experts, name, None) for name in want}
        if got != want:
            wrong = {k: v for k, v in got.items() if v != want[k]}
            reasons.append(f"slot {slot}: experts {wrong}")
        backend = getattr(experts.quant_method, "experts_cls", None)
        if backend is not AiterMxfp8Experts:
            name = getattr(backend, "__name__", backend)
            reasons.append(f"slot {slot}: expert weights in the layout of {name}")
        if mlp.shared_experts is None:
            reasons.append(f"slot {slot}: requires a separate shared expert")
        if mlp.gate.e_score_correction_bias is None:
            reasons.append(f"slot {slot}: requires a routing bias")
        if float(mlp.routed_scaling_factor) != ROUTE_SCALE:
            reasons.append(f"slot {slot}: routed scale {mlp.routed_scaling_factor}")
        eps = float(layer.post_attention_layernorm.variance_epsilon)
        if eps != NORM_EPS:
            reasons.append(f"slot {slot}: RMSNorm eps {eps}")
        if layer.zero_mlp_output:
            reasons.append(f"slot {slot}: expert parallelism")
        if len(reasons) > 4:
            break
    return reasons


def slot_weights(package: Any, layer: Any) -> Any:
    """One layer's tensors. The routed experts, gate and norm are vLLM's own; the
    shared expert is a copy in the experts' layout."""
    mlp, bf16 = layer.mlp, torch.bfloat16
    experts, shared = mlp.experts.routed_experts, mlp.shared_experts
    gate_up = mx_weight(shared.gate_up_proj, 2 * LOCAL_WIDTH, HIDDEN)
    down = mx_weight(shared.down_proj, HIDDEN, LOCAL_WIDTH)
    bias = mlp.gate.e_score_correction_bias.data
    weights = package.FfnWeights(
        w_gate=exact(mlp.gate.weight.data, bf16, (EXPERTS, HIDDEN)),
        bias=exact(bias.float(), torch.float32, (EXPERTS,)),
        w13=experts.w13_weight.data,
        w13s=experts.w13_weight_scale.data,
        w2=experts.w2_weight.data,
        w2s=experts.w2_weight_scale.data,
        shared=package.shuffle_shared(*gate_up, *down),
        post_norm=exact(layer.post_attention_layernorm.weight.data, bf16, (HIDDEN,)),
    )
    names = ("w_gate", "bias", "w13", "w13s", "w2", "w2s")
    why = package.unsupported_reason(
        weights.w_gate.device, **{name: getattr(weights, name) for name in names}
    )
    if why:
        raise ValueError(why)
    return weights


@contextmanager
def _compile_only():
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        yield
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old


class FfnLaunch:
    """Collective over the TP ranks: every rank constructs it at the same point, and
    a failure on one raises on all."""

    def __init__(self, slots: dict[int, Any], config: DecodeConfig) -> None:
        self.state: Any = None
        self.weights: dict[int, Any] = {}
        with tp_agree("FFN launch weights"):
            reasons = model_refusals(slots)
            if reasons:
                raise ValueError("; ".join(reasons))
            self.package = _package()
            # Later-cycle slots run the modules of their cycle-0 slot.
            by_layer: dict[tuple[int, int], Any] = {}
            for slot, layer in slots.items():
                key = (id(layer.mlp), id(layer.post_attention_layernorm))
                if key not in by_layer:
                    by_layer[key] = slot_weights(self.package, layer)
                self.weights[slot] = by_layer[key]

        rank, size = tp_rank_size()
        device = next(iter(self.weights.values())).w_gate.device
        with tp_agree("FFN launch peer memory"):
            self.state = self.package.FfnState(
                device, rank, tp=size, group=tp_cpu_group()
            )
        try:
            with tp_agree("FFN kernel build"), _compile_only():
                # Each rank compiles its share into FlyDSL's cache; all load the rest.
                for rows in config.widths[rank::size]:
                    self._launch_padding(rows)
            tp_barrier()
            with tp_agree("first FFN launch"):
                for rows in config.widths:
                    self.begin_step()
                    out = self._launch_padding(rows)
                    torch.accelerator.synchronize()
                    if self.state.failed():
                        raise RuntimeError(f"{rows} rows: {self.state.failures()[:3]}")
                    # A zero stream norms to zero, and its experts' output is zero.
                    if out.any():
                        raise RuntimeError(f"{rows} rows: a wrong output")
        except BaseException:
            self.close()
            raise
        logger.info(
            "GLM-5.4 specialized decode: FFN launches ready, %d slots over %d layers, "
            "launches of %s rows",
            len(self.weights),
            len(by_layer),
            config.widths,
        )

    def _launch_padding(self, rows: int) -> torch.Tensor:
        slot, weights = next(iter(self.weights.items()))
        x = torch.zeros(
            rows, HIDDEN, dtype=torch.bfloat16, device=weights.w_gate.device
        )
        out = torch.ones_like(x)
        self(slot, x, x.clone(), out)
        return out

    @property
    def fault_words(self) -> torch.Tensor:
        return self.state.health[:1]

    def begin_step(self) -> None:
        self.state.step_begin()

    def __call__(
        self,
        slot: int,
        attn_partial: torch.Tensor,
        residual: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        self.package.ffn(
            self.state,
            self.weights[slot],
            attn_partial,
            residual,
            slot=slot,
            out=out,
            route_scale=ROUTE_SCALE,
            eps=NORM_EPS,
        )

    def close(self) -> None:
        if self.state is not None:
            _RETIRED.append(self.state)
