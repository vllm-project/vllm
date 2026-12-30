# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill replay: reuse the compiled cuDNN launch for dense and indexed state.

The indexed path builds cuDNN's graph directly (gdp_series.py). Its pool
is both initial and final state. Rebind the slot vector and pool on every
launch, just like the dense path's inputs and outputs.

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
regions: the launches are those of the FlashInfer call (bit-identical).

Which calls are recorded is decided before the recording: none under a stream
capture (those keep the FlashInfer call), and none that runs its cuDNN plan
for the first time (cuDNN builds the plan's launch in that run, so a layout
whose graph FlashInfer has just built again is recorded on its next call).
The recording reads cudnn-frontend's FROST plan internals (1.33:
`FrostLaPlan.execute`, `CompiledGdn.run` and its chain or warmup launch). A
call it cannot map (not one plan with one launch, a plan of another kind, q/k
normalization in the kernel, an operand the replay does not pass) raises.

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
# Layout key -> _Replay.
_REPLAYS: dict = {}
# Layouts seen once (the first call builds the cuDNN graph and plan).
_SEEN: set = set()
_MAX_LAYOUTS = 512
STATS = {"fast": 0, "slow": 0, "recorded": 0, "fresh_plan": 0}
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
    "index_state_indices",
    "index_initial_state",
    "index_final_state",
)


class _Replay:
    __slots__ = ("fn", "template", "slots")

    def __init__(self, fn, template, slots):
        self.fn = fn
        self.template = template
        self.slots = slots


def invalidate_workspace(stream_key: tuple[int, int]) -> None:
    """Recorded indexed launches borrow raw addresses from the stream workspace."""
    for key in tuple(_REPLAYS):
        if key[:2] == stream_key and key[-1] is not None:
            _REPLAYS.pop(key, None)


def _layout(t):
    return None if t is None else (t.shape, t.stride(), t.dtype)


def _run_prefill(
    q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output, slots
):
    if slots is not None:
        from .gdp_series import gdp_prefill_indexed

        gdp_prefill_indexed(
            q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output, slots
        )
        return output, initial_state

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


def _record(
    q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output, slots
):
    """Run the prefill call while recording its final DSL call; return the
    call's result and the replay, or None for a call that ran its cuDNN plan
    for the first time (the layout is recorded on its next call). A call the
    replay cannot map raises. Only this thread's call is recorded; every
    function the recording wraps is put back afterwards if it is still the
    recording's."""
    from cudnn.linear_attention.frost.engine import FrostLaPlan
    from cudnn.linear_attention.frost.gdn_engine import CompiledGdn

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
            if "plan" in rec:
                # A second plan in one call: _map raises.
                return plan_execute(plan, graph, variant_pack, ctx)
            if not isinstance(c, CompiledGdn):
                raise RuntimeError(
                    "GDP prefill replay: FlashInfer's call runs a "
                    f"{type(c).__qualname__} plan; the replay records cuDNN's "
                    "FROST GDN / GDP plan (CompiledGdn)"
                )
            if c.use_qk_l2norm:
                raise RuntimeError(
                    "GDP prefill replay: the cuDNN plan normalizes q/k in the "
                    "kernel; the GDP prefill passes them normalized"
                )
            rec["plan"] = c
            if (c.chain_launch if c.chain else c.warmup_launch) is None:
                # The plan's first run: cuDNN builds its launch in it.
                rec["fresh"] = True
                return plan_execute(plan, graph, variant_pack, ctx)
            run = type(c).run

            def recording_run(views, workspace, stream, *context):
                if not recording():
                    return run(c, views, workspace, stream, *context)
                if context:
                    raise RuntimeError(
                        "GDP prefill replay: the cuDNN plan takes a context; "
                        "the replay records plans without one"
                    )
                rec["views"] = views
                if c.chain:
                    launch = c.chain_launch

                    def chain(*args):
                        record_launch(launch, args)
                        return launch(*args)

                    c.chain_launch = chain
                    try:
                        return run(c, views, workspace, stream)
                    finally:
                        if c.chain_launch is chain:
                            c.chain_launch = launch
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
            result = _run_prefill(
                q,
                k,
                v,
                g,
                beta,
                num_householder,
                initial_state,
                cu_seqlens,
                output,
                slots,
            )
        finally:
            window["open"] = False
            if FrostLaPlan.__dict__.get("execute") is execute:
                FrostLaPlan.execute = plan_execute
    return result, _map(rec)


def _map(rec: dict) -> _Replay | None:
    """The replay of a recorded call: its launch's arguments with the call's
    operands taken out. None for a call that ran its plan for the first time;
    a call the replay cannot reproduce from the operands it passes raises."""
    executes, launches = rec.get("executes", 0), rec.get("launches", 0)
    if executes == 1 and rec.get("fresh"):
        return None
    if executes != 1 or launches != 1:
        raise RuntimeError(
            f"GDP prefill replay: FlashInfer's call ran {executes} cuDNN FROST "
            f"plan(s) and {launches} recorded launch(es); the replay needs "
            "exactly one of each"
        )
    c, views, args = rec["plan"], rec["views"], list(rec["args"])
    role_of_view = {}
    for role, attr in enumerate(_ROLES):
        index = getattr(c, attr)
        if index is not None:
            role_of_view[id(views[index])] = role
    view_ids = {id(view) for view in views}
    slots = []
    found = set()
    for pos, arg in enumerate(args):
        if id(arg) in view_ids:
            role = role_of_view.get(id(arg))  # type: ignore[assignment]
            if role is None:
                raise RuntimeError(
                    "GDP prefill replay: the cuDNN launch reads an operand the "
                    "replay does not pass (such as a_log, dt_bias, or "
                    "checkpoints)"
                )
            slots.append((pos, role))
            found.add(role)
            args[pos] = None
    if found != set(role_of_view.values()):
        missing = [_ROLES[r] for r in sorted(set(role_of_view.values()) - found)]
        raise RuntimeError(
            "GDP prefill replay: the cuDNN launch does not take the call's "
            f"{', '.join(missing)} as passed"
        )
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
    *,
    slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if slots is not None and output is None:
        raise ValueError("Indexed prefill requires an output buffer")
    # Capture must allocate its own scratch. A later eager call may grow
    # and replace the stream workspace while the graph is still live.
    if slots is not None and torch.cuda.is_current_stream_capturing():
        return _run_prefill(
            q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output, slots
        )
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
        _layout(slots),
    )
    replay = _REPLAYS.get(key)
    if replay is not None:
        STATS["fast"] += 1
        total, num_q_heads, head_dim = q.shape
        num_heads = max(num_q_heads, v.shape[1])
        v_dim = v.shape[2]
        if output is None:
            output = torch.empty(total, num_heads, v_dim, dtype=q.dtype, device=device)
        final_state = (
            initial_state
            if slots is not None
            else torch.empty(
                cu_seqlens.shape[0] - 1,
                num_heads,
                v_dim,
                head_dim,
                dtype=initial_state.dtype,
                device=device,
            )
        )
        operands = (
            q,
            k,
            v,
            g,
            beta,
            cu_seqlens,
            output,
            slots,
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
    if key in _SEEN and not torch.cuda.is_current_stream_capturing():
        # The layout's second call (its first built cuDNN's graph and plan).
        result, replay = _record(
            q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output, slots
        )
        if replay is None:
            STATS["fresh_plan"] += 1
            return result
        STATS["recorded"] += 1
        if len(_REPLAYS) >= _MAX_LAYOUTS:
            _REPLAYS.clear()
            _SEEN.clear()
        _REPLAYS[key] = replay
        return result
    if len(_SEEN) >= _MAX_LAYOUTS:
        _SEEN.clear()
    _SEEN.add(key)
    return _run_prefill(
        q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output, slots
    )
