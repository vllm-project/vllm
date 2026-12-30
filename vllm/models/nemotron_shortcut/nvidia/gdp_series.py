# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""cuDNN GDP prefill with either an indexed state pool or after-block checkpoints.

Replay uses the indexed mode. The FROST frontend supports FP16 state pools
and overwriting the selected slots. FlashInfer's pool validator only accepts
FP32 and BF16, so use the same cuDNN graph builder as the series path.


A prefill whose rows cross a prefix-cache checkpoint otherwise runs as two
FROST calls (gdp.py `_split_prefill`): phase 1 up to each row's checkpoint,
phase 2 the tails. Both calls are short, so cuDNN FROST (cudnn-frontend 1.33)
plans them below its chain threshold (split-K warm-up or uncut plan), about 3x
the GPU time of one chain-plan call over the same tokens.

This module runs ONE FROST call over the whole rows with cuDNN's after-block
state checkpoints (`checkpoint_every_n_tokens` on the GDP sub-token timeline,
`checkpoint_after_block`): the FP32 state after every `CADENCE_TOKENS`
tokens of each row, sequence after sequence. A 64-token cadence (192 sub-tokens
at n = 3) keeps FROST's piece unit (lcm(n, 3) chunks), so the call keeps the
plan of the whole rows. Same kernels' precision recipe (BF16 MMA operands, FP32
state, FP32 checkpoints); another plan than the two calls (reorder class).

The series is taken only when every checkpoint is on the cadence and the
whole call chains (`chains`, cuDNN's own planner on the call's shapes);
otherwise the two calls stay. A graph cuDNN does not build for a call that
qualifies raises.
"""

import functools

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


CADENCE_TOKENS = 64
# FROST's kernel chunk (b_t) on the sub-token timeline; checkpoint_every_n_tokens
# must be a multiple of it (cudnn-frontend 1.33, gated_delta_product).
_CHUNK = 64
_GRAPHS: dict = {}
_WS: dict = {}
# Take-rate of the series among checkpoint-split calls, per process.
_COUNTS = {"series": 0, "off_cadence": 0, "no_chain": 0}
_LOG_EVERY = 8192


def series_rows(
    offsets: list[int], query_lens: list[int]
) -> tuple[list[int], int] | None:
    """Each row's checkpoint row in the series (0 for a row without one) and
    the series capacity; None when an offset is off the cadence.

    The layout is cuDNN's (cudnn-frontend 1.33, `gated_delta_product`,
    `checkpoint_after_block`): row `j` of a sequence holds the state after
    `(j + 1) * n` sub-tokens, `floor(L / n)` rows per sequence packed
    sequence after sequence, `T // n` rows in all (n = the cadence, L and T
    on the sub-token timeline). With n = 64 tokens x num_householder that is
    row `base + off // 64 - 1` for a checkpoint `off` tokens into a row,
    `base` the rows of the sequences before it. The capacity can exceed the
    rows written by up to one per sequence (the floors): those trailing rows
    are never written and never read. A row without a checkpoint points at
    row 0, which the exporter masks (offset 0).
    """
    rows: list[int] = []
    base = 0
    for off, n in zip(offsets, query_lens):
        if off % CADENCE_TOKENS:
            return None
        rows.append(base + off // CADENCE_TOKENS - 1 if off > 0 else 0)
        base += n // CADENCE_TOKENS
    return rows, max(sum(query_lens) // CADENCE_TOKENS, 1)


@functools.cache
def _num_sm(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=512)
def _chains(
    num_seqs: int, num_tokens: int, heads: int, num_householder: int, dev: int
) -> bool:
    # cudnn-frontend's own planner (1.33): a cudnn-frontend without it raises.
    from cudnn.linear_attention.frost.common.piece_chain import choose_pieces

    pieces, _ = choose_pieces(
        num_seqs=num_seqs,
        heads_out=heads,
        num_sm=_num_sm(dev),
        total_tokens=num_tokens,
        b_t=_CHUNK,
        cadence_tokens=CADENCE_TOKENS * num_householder,
        batch_invariant=False,
        expand_num=num_householder,
    )
    return pieces > 0


def chains(
    num_seqs: int, num_tokens: int, heads: int, num_householder: int, device
) -> bool:
    """True when FROST plans the whole-row call with the series as a chain
    (the engine's own `choose_pieces` on the call's shapes)."""
    return _chains(num_seqs, num_tokens, heads, num_householder, device.index or 0)


def count(kind: str) -> None:
    """Count one checkpoint-split call by the path it took; log the take-rate
    at every power of two up to `_LOG_EVERY` calls, then every
    `_LOG_EVERY` (host ints only)."""
    _COUNTS[kind] += 1
    total = sum(_COUNTS.values())
    if total % _LOG_EVERY == 0 or (total < _LOG_EVERY and total & (total - 1) == 0):
        logger.info(
            "GDP split series take-rate over %d split calls: %s", total, _COUNTS
        )


def _build(handle, q, k, v, g, beta, cu, init, out, final, aux, nh, indexed):
    import cudnn

    dt = cudnn.datatypes._torch_to_cudnn_data_type
    with cudnn.graph(handle) as (graph, _):

        def dec(t, name, uid):
            return graph.tensor(
                name=name,
                dim=list(t.shape),
                stride=list(t.stride()),
                data_type=dt(t.dtype),
            ).set_uid(uid)

        if indexed:
            options = dict(
                state_indices=dec(aux, "state_indices", 201),
                overwrite_initial_state=True,
            )
        else:
            options = dict(
                checkpoint_every_n_tokens=CADENCE_TOKENS * nh,
                checkpoint_after_block=True,
            )
        res = graph.gdp(
            q=dec(q, "q", 1),
            k=dec(k, "k", 2),
            v=dec(v, "v", 3),
            g=dec(g, "g", 10),
            beta=dec(beta, "beta", 11),
            cu_seqlens=dec(cu, "cu_seqlens", 100),
            initial_state=dec(init, "initial_state", 200),
            scale=1.0 / q.shape[-1] ** 0.5,
            output_final_state=True,
            use_qk_l2norm=False,
            use_beta_sigmoid=False,
            safe_gate=False,
            batch_invariant=False,
            name="gdp",
            num_householder=nh,
            gate_domain="linear",
            **options,
        )
        outputs = [(res[0], 1000, out), (res[1], 1001, final)]
        if not indexed:
            outputs.append((res[2], 1002, aux))
        for t, uid, ref in outputs:
            t.set_uid(uid).set_output(True).set_dim(list(ref.shape)).set_stride(
                list(ref.stride())
            ).set_data_type(dt(ref.dtype))
    graph.build([cudnn.heur_mode.A])  # as FlashInfer's @cudnn.jit(heur_modes=[A])
    return graph


def gdp_prefill_series(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    num_householder: int,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor,
    checkpoints: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """chunk_gated_delta_product (cuDNN backend) as gdp.py calls it, plus the
    after-block checkpoint series into `checkpoints` [cap, H, V, K]. The graph
    is built once per layout; a build error raises."""
    final = torch.empty(
        (cu_seqlens.shape[0] - 1,) + tuple(checkpoints.shape[1:]),
        dtype=initial_state.dtype,
        device=q.device,
    )
    _execute(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        initial_state,
        output,
        final,
        checkpoints,
        num_householder,
        indexed=False,
    )
    return output, final


def gdp_prefill_indexed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    num_householder: int,
    pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Read and replace each sequence's replay checkpoint in its own slot.

    The caller provides distinct active slots and zeros fresh checkpoints.
    The block stride may include other replay states and cache padding.
    """
    _execute(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        pool,
        output,
        pool,
        slots,
        num_householder,
        indexed=True,
    )


def _execute(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    initial_state,
    output,
    final,
    aux,
    num_householder,
    *,
    indexed,
):
    import cudnn
    from flashinfer.cudnn.linear_attention import _create_cudnn_handle

    stream = torch.cuda.current_stream(q.device)
    handle = _create_cudnn_handle(stream)
    cudnn.set_stream(handle, stream.cuda_stream)
    ops = (q, k, v, g, beta, cu_seqlens, initial_state, output, final, aux)
    key = tuple((t.shape, t.stride(), t.dtype) for t in ops) + (
        num_householder,
        indexed,
        q.device.index,
    )
    graph = _GRAPHS.get(key)
    if graph is None:
        graph = _build(handle, *ops, num_householder, indexed)
        if len(_GRAPHS) >= 512:
            _GRAPHS.pop(next(iter(_GRAPHS)))
        _GRAPHS[key] = graph
    size = max(graph.get_workspace_size(), 1)
    if torch.cuda.is_current_stream_capturing():
        ws = torch.empty(size, dtype=torch.uint8, device=q.device)
    else:
        stream_key = (q.device.index, stream.cuda_stream)
        ws = _WS.get(stream_key)
        if ws is None or ws.numel() < size:
            if ws is not None:
                from vllm.models.nemotron_shortcut.nvidia import gdp_prefill_fast

                gdp_prefill_fast.invalidate_workspace(stream_key)
            ws = _WS[stream_key] = torch.empty(size, dtype=torch.uint8, device=q.device)
    graph.execute(
        {
            1: q,
            2: k,
            3: v,
            10: g,
            11: beta,
            100: cu_seqlens,
            200: initial_state,
            1000: output,
            1001: final,
            (201 if indexed else 1002): aux,
        },
        workspace=ws,
        handle=handle,
    )
