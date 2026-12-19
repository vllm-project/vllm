# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA backend selection for XPU.

The three functions keep the signatures and return values of the Triton
functions of the same names in
`vllm.models.kimi_k3.nvidia.ops.third_party.kda`. They run
`vllm_xpu_kernels.kda_interface`, which owns the SYCL op calls, and use Triton
only when that module or its ops are missing, or when it rejects the inputs
with `KDAUnsupportedError` before running anything. A bounded-gate prefill
never falls back: the Triton bounded-gate chunk prefill does not run on XPU.
Errors raised once a SYCL op runs propagate unchanged.
"""

import functools
import importlib
from collections.abc import Callable
from types import ModuleType
from typing import Any, NamedTuple

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

KDA_BACKENDS = ("auto", "sycl", "triton")

_INTERFACE = "vllm_xpu_kernels.kda_interface"
_NO_INTERFACE = (
    "the installed vllm-xpu-kernels has no kda_interface "
    "(vllm-project/vllm-xpu-kernels#480)"
)
_TRITON_BOUNDED_PREFILL = (
    "the Triton bounded-gate chunk prefill fallback does not run on XPU"
)


@functools.cache
def _sycl_interface() -> ModuleType | None:
    """The kernels' KDA module, or None for wheels without it."""
    try:
        return importlib.import_module(_INTERFACE)
    except ModuleNotFoundError as e:
        if e.name not in ("vllm_xpu_kernels", _INTERFACE):
            raise
        return None


@functools.cache
def _sycl(stage: str) -> tuple[ModuleType | None, str | None]:
    """The interface if the `stage` ("prefill" or "recurrent") op is usable,
    else None and the reason. Cached, like the probes it reads: neither
    changes once the kernels' extension is loaded."""
    interface = _sycl_interface()
    if interface is None:
        return None, _NO_INTERFACE
    if stage == "prefill":
        reason = interface.prefill_unavailable_reason()
    else:
        reason = interface.recurrent_unavailable_reason()
    return (interface if reason is None else None), reason


def _triton_kda() -> ModuleType:
    """The Triton implementation; imported only when it is about to run."""
    from vllm.models.kimi_k3.nvidia.ops.third_party import kda

    return kda


def xpu_kda_prefill_available() -> bool:
    return _sycl("prefill")[0] is not None


def xpu_kda_recurrent_available() -> bool:
    return _sycl("recurrent")[0] is not None


def check_bounded_gate_prefill_supported() -> None:
    """Bounded-gate KDA prefill needs the SYCL op on XPU."""
    reason = _sycl("prefill")[1]
    if reason is not None:
        raise RuntimeError(
            "KDA with gate_lower_bound needs vllm-xpu-kernels' KDA prefill on "
            f"XPU, since {_TRITON_BOUNDED_PREFILL}; unavailable: {reason}."
        )


def _describe(**tensors: Any) -> str:
    return ", ".join(
        f"{name}={list(t.shape)} {t.dtype}"
        if isinstance(t, torch.Tensor)
        else f"{name}={t!r}"
        for name, t in tensors.items()
    )


def _cannot_run(op: str, reason: str | None, why: str, **inputs: Any) -> RuntimeError:
    return RuntimeError(
        f"XPU KDA {op} cannot run on SYCL ({reason}) and {why}; inputs: "
        f"{_describe(**inputs)}."
    )


def _fall_back(op: str, reason: str | None) -> ModuleType:
    if reason is not None:
        logger.warning_once("XPU KDA %s runs on Triton: %s", op, reason)
    return _triton_kda()


# The calls below pass every argument positionally, in the shared order of
# the Triton and kernels' signatures: these run once per layer and step.


def _chunk_kda(
    backend: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    op = "chunk_kda_with_fused_gate"
    args = (
        q, k, v, raw_g, raw_beta, A_log, g_bias, scale, initial_state,
        output_final_state, lower_bound, use_qk_l2norm_in_kernel, cu_seqlens,
        out, checkpoint_state, checkpoint_offsets,
    )  # fmt: skip
    reason: str | None = None
    if backend != "triton":
        interface, reason = _sycl("prefill")
        if interface is not None:
            try:
                return interface.chunk_kda_with_fused_gate(*args, **kwargs)
            except interface.KDAUnsupportedError as e:
                reason = e.reason
        if backend == "sycl":
            raise _cannot_run(
                op, reason, "backend 'sycl' does not fall back",
                q=q, v=v, lower_bound=lower_bound,
            )  # fmt: skip
    if lower_bound is not None:
        raise _cannot_run(
            op, reason or "backend 'triton'", _TRITON_BOUNDED_PREFILL,
            q=q, v=v, lower_bound=lower_bound,
        )  # fmt: skip
    return _fall_back(op, reason).chunk_kda_with_fused_gate(*args, **kwargs)


def _fused_recurrent_kda(
    backend: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_gate: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    args = (
        q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound, initial_state,
        cu_seqlens, ssm_state_indices, num_accepted_tokens, out, fuse_gate,
    )  # fmt: skip
    reason: str | None = None
    if backend != "triton":
        interface, reason = _sycl("recurrent")
        if interface is not None:
            try:
                return interface.fused_recurrent_kda(*args)
            except interface.KDAUnsupportedError as e:
                reason = e.reason
        if backend == "sycl":
            raise _cannot_run(
                "fused_recurrent_kda", reason,
                "backend 'sycl' does not fall back",
                q=q, v=v, state=initial_state,
            )  # fmt: skip
    return _fall_back("fused_recurrent_kda", reason).fused_recurrent_kda(*args)


def _fused_recurrent_kda_packed_decode(
    backend: str,
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fused_recurrent_kda_packed_decode"
    args = (
        mixed_qkv, raw_g, raw_beta, A_log, dt_bias, lower_bound, initial_state,
        state_indices, scale, out,
    )  # fmt: skip
    reason: str | None = None
    if backend != "triton":
        interface, reason = _sycl("recurrent")
        if interface is not None:
            try:
                return interface.fused_recurrent_kda_packed_decode(*args)
            except interface.KDAUnsupportedError as e:
                reason = e.reason
        if backend == "sycl":
            raise _cannot_run(
                op, reason, "backend 'sycl' does not fall back",
                mixed_qkv=mixed_qkv, state=initial_state,
            )  # fmt: skip
    return _fall_back(op, reason).fused_recurrent_kda_packed_decode(*args)


def chunk_kda_with_fused_gate(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run chunk KDA from raw gate and beta projections ("auto" backend)."""
    return _chunk_kda(
        "auto", q, k, v, raw_g, raw_beta, A_log, g_bias, scale, initial_state,
        output_final_state, lower_bound, use_qk_l2norm_in_kernel, cu_seqlens,
        out, checkpoint_state, checkpoint_offsets, **kwargs,
    )  # fmt: skip


def fused_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_gate: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run recurrent KDA from raw gate and beta inputs, updating the state
    pool in place ("auto" backend)."""
    return _fused_recurrent_kda(
        "auto", q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound,
        initial_state, cu_seqlens, ssm_state_indices, num_accepted_tokens, out,
        fuse_gate,
    )  # fmt: skip


def fused_recurrent_kda_packed_decode(
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one-token KDA decode directly from packed post-conv QKV ("auto"
    backend)."""
    return _fused_recurrent_kda_packed_decode(
        "auto", mixed_qkv, raw_g, raw_beta, A_log, dt_bias, lower_bound,
        initial_state, state_indices, scale, out,
    )  # fmt: skip


class KDAOps(NamedTuple):
    """The three KDA functions a layer calls, with the Triton signatures."""

    chunk_kda_with_fused_gate: Callable[..., Any]
    fused_recurrent_kda: Callable[..., Any]
    fused_recurrent_kda_packed_decode: Callable[..., Any]


def _check_stage(stage: str, backend: str, bounded_gate: bool) -> None:
    """Raise if `backend` cannot serve `stage` ("prefill" or "recurrent")."""
    if backend == "triton":
        if stage == "prefill" and bounded_gate:
            raise ValueError(
                "XPU KDA prefill backend 'triton' does not support a bounded "
                f"gate: {_TRITON_BOUNDED_PREFILL}."
            )
        return
    reason = _sycl(stage)[1]
    if backend == "sycl":
        if reason is not None:
            raise RuntimeError(
                f"XPU KDA {stage} backend 'sycl' needs the vllm-xpu-kernels KDA "
                f"ops: {reason}"
            )
        return
    if stage == "prefill" and bounded_gate:
        check_bounded_gate_prefill_supported()
    if reason is not None:
        logger.info_once("XPU KDA %s runs on Triton: %s", stage, reason)


def get_kda_ops(
    backend: str = "auto",
    *,
    bounded_gate: bool = False,
    prefill_backend: str | None = None,
    recurrent_backend: str | None = None,
) -> KDAOps:
    """Select the KDA functions once, at layer construction.

    Each backend is one of `KDA_BACKENDS`: "auto" runs SYCL and falls back to
    Triton for what it does not cover, "sycl" never falls back and "triton"
    always uses Triton. `backend` applies to both stages; `prefill_backend`
    (chunk prefill) and `recurrent_backend` (decode, speculative verify and
    packed decode) override it for one stage. Unknown backends, "sycl" without
    the stage's SYCL op, a "triton" prefill with a bounded gate and an "auto"
    bounded-gate prefill without the SYCL prefill raise here rather than at
    the first forward.
    """
    prefill = backend if prefill_backend is None else prefill_backend
    recurrent = backend if recurrent_backend is None else recurrent_backend
    for value in (prefill, recurrent):
        if value not in KDA_BACKENDS:
            raise ValueError(
                f"Unknown XPU KDA backend {value!r}; expected one of {KDA_BACKENDS}."
            )
    _check_stage("prefill", prefill, bounded_gate)
    _check_stage("recurrent", recurrent, bounded_gate)
    if prefill == "auto":
        chunk = chunk_kda_with_fused_gate
    else:
        chunk = functools.partial(_chunk_kda, prefill)
    if recurrent == "auto":
        recurrent_fns = (fused_recurrent_kda, fused_recurrent_kda_packed_decode)
    else:
        recurrent_fns = (
            functools.partial(_fused_recurrent_kda, recurrent),
            functools.partial(_fused_recurrent_kda_packed_decode, recurrent),
        )
    return KDAOps(chunk, *recurrent_fns)
