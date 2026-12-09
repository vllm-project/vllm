# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill replay: FlashInfer's cuDNN GDP
prefill without its per-call wrapper layers.

`flashinfer.gdp_prefill.chunk_gated_delta_product` on a graph-cache hit goes
through FlashInfer's wrapper (checks, graph key, buffer tuple, handle), cuDNN's
`graph.execute` (variant pack), the FROST plan (operand views, workspace
carve, keyword buffers) and finally one call into the compiled CuTe DSL host
function that launches the kernels. Only the last step does GPU work.

A mixed step calls the prefill 40-70 times with a handful of layouts (one per
call site and step). This module records, on the second call of a layout, the
positional arguments of that final DSL call (scalars, workspace regions,
stream) and, from the third call on, replays it with the call's own tensors in
the operand slots. Same compiled function, same arguments, same workspace
regions: the launches are those of the FlashInfer call (bit-identical). Any
layout the recording cannot map (an argument it does not recognize, q/k
normalization in the kernel, a stream capture) stays on the FlashInfer call.

cuDNN assembles that call's arguments inside its compiled plan, so the
recording wraps cuDNN's plan functions for the length of one FlashInfer call:
one recording at a time, only the recording thread's call is recorded (other
threads' calls pass straight through), and each wrapped function is put back
unless something else replaced it meanwhile.

The contract is `chunk_gated_delta_product(q, k, v, g, beta,
num_householder, initial_state=..., output_final_state=True, cu_seqlens=...,
use_qk_l2norm_in_kernel=False, output=...)` with a linear-space `g` and a
post-sigmoid `beta`, as the GDP prefill calls it.
"""

from __future__ import annotations

import threading

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# One recording at a time: each wraps cuDNN's shared plan functions.
_RECORD_LOCK = threading.Lock()
# Layout key -> _Replay, or None for a layout that stays on the FlashInfer call.
_REPLAYS: dict = {}
# Layouts seen once (the first call builds the cuDNN graph and plan).
_SEEN: set = set()
_MAX_LAYOUTS = 512
STATS = {"fast": 0, "slow": 0, "recorded": 0, "unmapped": 0}
_LOG_EVERY = 50000

# Operand roles, in the order gdp_prefill passes them to the replay.
_ROLES = (
    "index_q",
    "index_k",
    "index_v",
    "index_g",
    "index_beta",
    "index_cu_seqlens",
    "index_o",
    "index_initial_state",
    "index_final_state",
)


class _Replay:
    __slots__ = ("fn", "template", "slots")

    def __init__(self, fn, template, slots):
        self.fn = fn
        self.template = template
        self.slots = slots


def _layout(t):
    return None if t is None else (t.shape, t.stride(), t.dtype)


def _flashinfer_call(
    q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output
):
    from flashinfer.gdp_prefill import chunk_gated_delta_product

    return chunk_gated_delta_product(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        num_householder=num_householder,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        output=output,
    )


def _record(q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output):
    """Run the FlashInfer call while recording its final DSL call; return the
    call's result and the replay (None when the call cannot be mapped). Only
    this thread's call is recorded; every function the recording wraps is put
    back afterwards if it is still the recording's."""
    from cudnn.linear_attention.frost.engine import FrostLaPlan

    rec: dict = {}
    thread = threading.get_ident()
    # Cleared when the call ends: a wrapper that something else kept installed
    # then passes every call straight through, this thread's too.
    window = {"open": True}

    def recording() -> bool:
        return window["open"] and threading.get_ident() == thread

    def record_launch(launch, args) -> None:
        if recording():
            rec["fn"], rec["args"] = launch, args
            rec["launches"] = rec.get("launches", 0) + 1

    with _RECORD_LOCK:
        plan_execute = FrostLaPlan.execute

        def execute(plan, graph, variant_pack, ctx):
            c = plan.compiled
            if not recording():
                return plan_execute(plan, graph, variant_pack, ctx)
            rec["executes"] = rec.get("executes", 0) + 1
            if "plan" in rec or not hasattr(c, "warmup_launch"):
                return plan_execute(plan, graph, variant_pack, ctx)
            rec["plan"] = c
            run = type(c).run

            def recording_run(views, workspace, stream, *context):
                if context or not recording():
                    return run(c, views, workspace, stream, *context)
                rec["views"] = views
                if getattr(c, "use_qk_l2norm", True):
                    return run(c, views, workspace, stream)
                if c.chain:
                    launch = c.chain_launch
                    if launch is None:
                        return run(c, views, workspace, stream)

                    def chain(*args):
                        record_launch(launch, args)
                        return launch(*args)

                    c.chain_launch = chain
                    try:
                        return run(c, views, workspace, stream)
                    finally:
                        if c.chain_launch is chain:
                            c.chain_launch = launch
                if c.warmup_launch is None:
                    return run(c, views, workspace, stream)
                launch, facts = c.warmup_launch

                def warmup(*args):
                    record_launch(launch, args)
                    return launch(*args)

                c.warmup_launch = (warmup, facts)
                try:
                    return run(c, views, workspace, stream)
                finally:
                    if c.warmup_launch is not None and c.warmup_launch[0] is warmup:
                        c.warmup_launch = (launch, facts)

            c.run = recording_run
            try:
                return plan_execute(plan, graph, variant_pack, ctx)
            finally:
                if vars(c).get("run") is recording_run:
                    del c.run

        # Needed: only cuDNN's compiled plan sees the final launch's arguments.
        FrostLaPlan.execute = execute
        try:
            result = _flashinfer_call(
                q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output
            )
        finally:
            window["open"] = False
            if FrostLaPlan.__dict__.get("execute") is execute:
                FrostLaPlan.execute = plan_execute
    return result, _map(rec)


def _map(rec: dict) -> _Replay | None:
    # Only a call that ran exactly one plan with exactly one launch replays.
    if "args" not in rec or rec.get("executes") != 1 or rec.get("launches") != 1:
        return None
    c, views, args = rec["plan"], rec["views"], list(rec["args"])
    role_of_view = {}
    for role, attr in enumerate(_ROLES):
        index = getattr(c, attr, None)
        if index is not None:
            role_of_view[id(views[index])] = role
    view_ids = {id(view) for view in views}
    slots = []
    found = set()
    for pos, arg in enumerate(args):
        if id(arg) in view_ids:
            role = role_of_view.get(id(arg))  # type: ignore[assignment]
            if role is None:
                # An operand this module does not pass (a_log, state indices).
                return None
            slots.append((pos, role))
            found.add(role)
            args[pos] = None
    if found != set(role_of_view.values()):
        return None
    return _Replay(rec["fn"], args, tuple(slots))


def gdp_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    num_householder: int,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = q.device
    stream = torch._C._cuda_getCurrentRawStream(device.index)
    # The device as well as the stream: every device's default stream is 0.
    key = (
        device.index,
        stream,
        num_householder,
        _layout(q),
        _layout(k),
        _layout(v),
        _layout(g),
        _layout(beta),
        _layout(cu_seqlens),
        _layout(initial_state),
        _layout(output),
    )
    replay = _REPLAYS.get(key)
    if replay is not None:
        STATS["fast"] += 1
        total, num_q_heads, head_dim = q.shape
        num_heads = max(num_q_heads, v.shape[1])
        v_dim = v.shape[2]
        if output is None:
            output = torch.empty(total, num_heads, v_dim, dtype=q.dtype, device=device)
        final_state = torch.empty(
            cu_seqlens.shape[0] - 1,
            num_heads,
            v_dim,
            head_dim,
            dtype=initial_state.dtype,
            device=device,
        )
        operands = (
            q,
            k,
            v,
            g,
            beta,
            cu_seqlens,
            output,
            initial_state,
            final_state,
        )
        args = replay.template.copy()
        for pos, role in replay.slots:
            args[pos] = operands[role]
        replay.fn(*args)
        if STATS["fast"] % _LOG_EVERY == 1:
            logger.info("GDP prefill replay: %s, %d layouts", STATS, len(_REPLAYS))
        return output, final_state
    STATS["slow"] += 1
    if (
        key not in _REPLAYS
        and key in _SEEN
        and not torch.cuda.is_current_stream_capturing()
    ):
        try:
            result, replay = _record(
                q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output
            )
        except Exception as e:
            # cudnn-frontend internals other than the ones recorded here:
            # this layout keeps the plain call (a rerun is exact: the call
            # writes output and final_state and only reads initial_state).
            logger.warning_once("GDP prefill replay unavailable: %r", e)
            replay = None
            result = _flashinfer_call(
                q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output
            )
        STATS["recorded" if replay is not None else "unmapped"] += 1
        if len(_REPLAYS) >= _MAX_LAYOUTS:
            _REPLAYS.clear()
            _SEEN.clear()
        _REPLAYS[key] = replay
        return result
    if len(_SEEN) >= _MAX_LAYOUTS:
        _SEEN.clear()
    _SEEN.add(key)
    return _flashinfer_call(
        q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output
    )
