# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse a zentorch gate/up linear (bf16, DA8W8, DA8W4) with SiluAndMul or
GeluAndMul into zentorch_linear_gated_act on AMD Zen CPUs."""

import functools
from collections.abc import Callable

import torch
import torch._inductor.pattern_matcher as pm
import torch.nn.functional as F
from torch._higher_order_ops.auto_functionalize import auto_functionalized
from torch._subclasses.fake_tensor import unset_fake_temporarily

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import GeluAndMul

from ..inductor_pass import InductorPass, enable_fake_mode
from ..vllm_inductor_pass import VllmFusionPatternMatcherPass, VllmPatternReplacement
from .matcher_utils import MatcherSiluAndMul

logger = init_logger(__name__)

GATED_ACT_OP = torch.ops.zentorch.zentorch_linear_gated_act.out
GATE_UP_OPS = (
    torch.ops.zentorch.zentorch_linear_unary.default,
    torch.ops.zentorch.zentorch_dynamic_qlinear.default,
)
# zentorch_linear_gated_act activation -> GeluAndMul approximate mode.
GELU_ACTIVATIONS = {"gelu": "none", "gelu_tanh": "tanh"}
ACTIVATIONS = ("silu", *GELU_ACTIVATIONS)
PREPACKED_KINDS = ("bf16", "da8w8", "da8w4")

# Kept alive for the process: ZenDNN caches reordered weights by data pointer,
# so a freed probe weight's address reused by a model weight would hit its entry.
_PROBE_TENSORS: list[torch.Tensor] = []


def _probe_weights(
    kind: str, n: int, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """(plain, prepacked, scales) [n, k] gate/up weight of the given kind."""
    zt = torch.ops.zentorch
    if kind == "bf16":
        w = torch.randn(n, k, dtype=torch.bfloat16) / k**0.5
        return w, zt.zentorch_weight_prepack_for_linear(w.clone()), None
    values = torch.randint(-8, 8, (n, k), dtype=torch.int8)
    if kind == "da8w8":
        s = torch.rand(n) / (8 * k**0.5)
        return values, zt.zentorch_weight_prepack_for_dynamic_qlinear(values), s
    # The int32 [n, k / 8] layout zentorch's vLLM plugin prepacks.
    w = zt.zentorch_woq_repack_weight(values).view(torch.int32)
    groups = 2
    s = (torch.rand(groups, n) / (8 * k**0.5)).to(torch.bfloat16)
    return w, zt.zentorch_weight_prepack_for_s4_linear(w.clone(), k // groups), s


@functools.cache
def prepacked_fusion_supported(kind: str) -> bool:
    """Whether zentorch_linear_gated_act runs a prepacked gate/up weight of this
    kind and matches the unfused result. Depends on the zentorch and ZenDNN
    builds and on the ZenDNN weight cache, so it is probed, not inferred."""
    zt = torch.ops.zentorch
    n, k = 64, 64
    try:
        with unset_fake_temporarily(), torch.inference_mode():
            plain, prepacked, scales = _probe_weights(kind, n, k)
            _PROBE_TENSORS.extend(
                t for t in (plain, prepacked, scales) if t is not None
            )
            x = torch.randn(8, k, dtype=torch.bfloat16)
            if scales is None:
                gate_up = zt.zentorch_linear_unary(x, plain)
            else:
                gate_up = zt.zentorch_dynamic_qlinear(x, plain, scales)
            ref = F.silu(gate_up[:, : n // 2]) * gate_up[:, n // 2 :]
            fused = zt.zentorch_linear_gated_act(
                x, prepacked, scales, activation="silu", is_weight_prepacked=True
            )
            ok = torch.allclose(fused.float(), ref.float(), atol=2e-2, rtol=2e-2)
    except Exception:  # missing op, rejected weight or a ZenDNN failure
        ok = False
    logger.info(
        "zentorch gated-act fusion: prepacked %s gate/up weights are %s",
        kind,
        "fused" if ok else "left unfused (not supported by this zentorch/ZenDNN)",
    )
    return ok


def _weight_kind(x: torch.Tensor, weight: torch.Tensor) -> str:
    if weight.dtype == torch.bfloat16:
        return "bf16"
    return "da8w8" if weight.shape[-1] == x.shape[-1] else "da8w4"


def _act_and_mul(activation: str) -> Callable[[torch.Tensor], torch.Tensor]:
    # SiluAndMul.forward_cpu and GeluAndMul.forward_cpu run forward_native on
    # x86, so the custom-op forms never reach a Zen graph, even when enabled.
    if activation == "silu":
        return MatcherSiluAndMul(enabled=False)
    return GeluAndMul(approximate=GELU_ACTIVATIONS[activation]).forward_native


def _fused_gated_act(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor | None,
    activation: str,
    is_weight_prepacked: bool,
) -> torch.Tensor:
    output = torch.empty(
        (x.shape[0], weight.shape[0] // 2), dtype=x.dtype, device=x.device
    )
    at = auto_functionalized(
        GATED_ACT_OP,
        out=output,
        input=x,
        weight=weight,
        weight_scales=weight_scales,
        activation=activation,
        is_weight_prepacked=is_weight_prepacked,
    )
    return at[1]


class ZentorchLinearGatedActPattern(VllmPatternReplacement):
    """bf16 gate/up from dispatch_cpu_unquantized_gemm + SiluAndMul/GeluAndMul."""

    def __init__(self, activation: str, is_weight_prepacked: bool) -> None:
        self.activation = activation
        self.is_weight_prepacked = is_weight_prepacked
        self.act_and_mul = _act_and_mul(activation)

    def get_inputs(self) -> list[torch.Tensor]:
        return [self.empty_bf16(5, 16), self.empty_bf16(32, 16)]

    @property
    def pattern(self) -> Callable[..., torch.Tensor]:
        def _pattern(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            gate_up = torch.ops.zentorch.zentorch_linear_unary(
                x, weight, None, is_weight_prepacked=self.is_weight_prepacked
            )
            return self.act_and_mul(gate_up)

        return _pattern

    @property
    def replacement(self) -> Callable[..., torch.Tensor]:
        def _replacement(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            return _fused_gated_act(
                x, weight, None, self.activation, self.is_weight_prepacked
            )

        return _replacement


class ZentorchQLinearGatedActPattern(VllmPatternReplacement):
    """DA8W8 / DA8W4 zentorch_dynamic_qlinear gate/up + SiluAndMul/GeluAndMul.
    Tracing drops arguments equal to their default, so the calls of both
    ZentorchInt8ScaledMMLinearKernel and ZentorchWNA16LinearKernel match, and so
    do those zentorch's vLLM plugin makes with a prepacked weight."""

    def __init__(self, activation: str, is_weight_prepacked: bool) -> None:
        self.activation = activation
        self.is_weight_prepacked = is_weight_prepacked
        self.act_and_mul = _act_and_mul(activation)

    def get_inputs(self) -> list[torch.Tensor]:
        return [
            self.empty_bf16(5, 16),
            self.empty(32, 16, dtype=torch.int8),
            self.empty_fp32(32),
        ]

    @property
    def pattern(self) -> Callable[..., torch.Tensor]:
        def _pattern(
            x: torch.Tensor, weight: torch.Tensor, weight_scales: torch.Tensor
        ) -> torch.Tensor:
            gate_up = torch.ops.zentorch.zentorch_dynamic_qlinear.default(
                x,
                weight,
                weight_scales,
                None,
                is_weight_prepacked=self.is_weight_prepacked,
            )
            return self.act_and_mul(gate_up)

        return _pattern

    @property
    def replacement(self) -> Callable[..., torch.Tensor]:
        def _replacement(
            x: torch.Tensor, weight: torch.Tensor, weight_scales: torch.Tensor
        ) -> torch.Tensor:
            return _fused_gated_act(
                x, weight, weight_scales, self.activation, self.is_weight_prepacked
            )

        return _replacement


def _is_fusable(match: pm.Match, is_weight_prepacked: bool) -> bool:
    # zentorch_linear_gated_act takes a 2-D bf16 input only.
    x = match.kwargs["x"].meta["val"]
    if x.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    # A pattern traced with the default is_weight_prepacked=False omits the
    # kwarg and so also matches a prepacked call; check the matched value.
    gate_up = next(n for n in match.nodes if n.target in GATE_UP_OPS)
    if gate_up.kwargs.get("is_weight_prepacked", False) != is_weight_prepacked:
        return False
    if is_weight_prepacked and not prepacked_fusion_supported(
        _weight_kind(x, match.kwargs["weight"].meta["val"])
    ):
        return False
    # The pattern matcher ignores slice bounds, so check that the activation
    # reads act(gate_up[:, :I]) * gate_up[:, I:].
    up = match.output_node().args[1]
    gate = next(
        n
        for n in match.nodes
        if n.target == torch.ops.aten.slice.Tensor and n is not up
    )
    width = gate_up.meta["val"].shape[-1]
    _, gate_dim, gate_start, gate_end = gate.args
    _, up_dim, up_start, _ = up.args
    return (
        gate_dim in (1, -1)
        and up_dim in (1, -1)
        and gate_start == 0
        and up_start == gate_end
        and 2 * gate.meta["val"].shape[-1] == width
        and 2 * up.meta["val"].shape[-1] == width
    )


class ZentorchGatedActFusionPass(VllmFusionPatternMatcherPass):
    """Fuses a zentorch gate/up linear with SiluAndMul or GeluAndMul into one
    zentorch_linear_gated_act, which writes only the [M, I] output."""

    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config, "zentorch_gated_act_fusion_pass")

        for activation in ACTIVATIONS:
            for is_weight_prepacked in (False, True):
                self._register(
                    ZentorchLinearGatedActPattern(activation, is_weight_prepacked)
                )
                self._register(
                    ZentorchQLinearGatedActPattern(activation, is_weight_prepacked)
                )

        self.dump_patterns(config, self.pm_pass)

    @enable_fake_mode
    def _register(
        self, pr: ZentorchLinearGatedActPattern | ZentorchQLinearGatedActPattern
    ) -> None:
        pm.register_replacement(
            pr.pattern,
            pr.replacement,
            pr.get_inputs(),
            self._trace_fn,
            self.pm_pass,
            extra_check=functools.partial(
                _is_fusable, is_weight_prepacked=pr.is_weight_prepacked
            ),
        )
        self._pattern_replacements.append(pr)


class ZenCpuPostGradPass(InductorPass):
    """Runs the Zen CPU fusion passes as Inductor's post_grad_custom_post_pass,
    since PostGradPassManager does not run in the CPU's DYNAMO_TRACE_ONCE mode."""

    def __init__(self, config: VllmConfig) -> None:
        self.config = config
        self._passes: list[VllmFusionPatternMatcherPass] | None = None

    def __getstate__(self) -> dict:
        # The registered patterns do not pickle; they are rebuilt on first use.
        return {"config": self.config, "_passes": None}

    def __call__(self, graph: torch.fx.Graph) -> None:
        if self._passes is None:
            # The CPU worker compiles outside a set_current_vllm_config context.
            with set_current_vllm_config(self.config, check_compile=False):
                self._passes = [ZentorchGatedActFusionPass(self.config)]
        for pass_ in self._passes:
            pass_(graph)
            logger.debug("%s matched %d patterns", pass_.pass_name, pass_.matched_count)

    def uuid(self) -> str:
        pass_config = self.config.compilation_config.pass_config
        return InductorPass.hash_dict(
            {
                "source": InductorPass.hash_source(
                    ZenCpuPostGradPass,
                    ZentorchGatedActFusionPass,
                    ZentorchLinearGatedActPattern,
                    ZentorchQLinearGatedActPattern,
                    _act_and_mul,
                    _is_fusable,
                    _weight_kind,
                ),
                "pass_config": pass_config.compile_factors(),
                # What this zentorch/ZenDNN setup fuses, so a compiled graph is
                # not reused on one that cannot run it.
                "prepacked": [prepacked_fusion_supported(k) for k in PREPACKED_KINDS],
            }
        )
