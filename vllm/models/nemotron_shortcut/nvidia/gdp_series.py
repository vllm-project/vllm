# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill with after-block state checkpoints.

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

The series is taken only when the whole call chains (`chains`); otherwise,
and for a graph that cuDNN does not build, the two calls stay.
"""

import functools

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


# FROST's chain threshold for this process, in tokens per row.
CHAIN_MIN_MEAN_TOKENS = 1024


@functools.cache
def set_chain_min() -> None:
    """Lower FROST's chain threshold (`piece_chain.CHAIN_MIN_MEAN_TOKENS`,
    2,048 tokens per row in cudnn-frontend 1.33) for this process. GDP plans
    its calls on a 3x sub-token timeline, so rows of 1-2K tokens would run
    split-K plans at about twice the GPU time of the chain, and checkpoint
    splits would stay two calls. The same kernels and precision recipe;
    another plan, so another accumulation order. Called before any FROST plan
    is built."""
    try:
        from cudnn.linear_attention.frost.common import piece_chain
    except ImportError:
        return
    old = piece_chain.CHAIN_MIN_MEAN_TOKENS
    piece_chain.CHAIN_MIN_MEAN_TOKENS = CHAIN_MIN_MEAN_TOKENS
    logger.info(
        "GDP prefill: FROST chain threshold %d -> %d tokens per row",
        old,
        CHAIN_MIN_MEAN_TOKENS,
    )


CADENCE_TOKENS = 64
# FROST's kernel chunk (b_t) on the sub-token timeline; checkpoint_every_n_tokens
# must be a multiple of it (cudnn-frontend 1.33, gated_delta_product).
_CHUNK = 64
_GRAPHS: dict = {}
_WS: dict = {}
# Take-rate of the series among checkpoint-split calls, per process.
_COUNTS = {"series": 0, "off_cadence": 0, "no_chain": 0, "build_failed": 0}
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
    try:
        from cudnn.linear_attention.frost.common.piece_chain import choose_pieces
    except ImportError:
        return False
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


def _build(handle, q, k, v, g, beta, cu, init, out, final, ckpt, nh):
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
            checkpoint_every_n_tokens=CADENCE_TOKENS * nh,
            checkpoint_after_block=True,
        )
        for t, uid, ref in (
            (res[0], 1000, out),
            (res[1], 1001, final),
            (res[2], 1002, ckpt),
        ):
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
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """chunk_gated_delta_product (cuDNN backend) as gdp.py calls it, plus the
    after-block checkpoint series into `checkpoints` [cap, H, V, K].

    Returns None, before writing anything, when cuDNN does not build the graph
    for these shapes (remembered per shape); the caller keeps the two calls.
    """
    import cudnn
    from flashinfer.cudnn.linear_attention import _create_cudnn_handle

    stream = torch.cuda.current_stream(q.device)
    handle = _create_cudnn_handle(stream)
    cudnn.set_stream(handle, stream.cuda_stream)
    final = torch.empty(
        (cu_seqlens.shape[0] - 1,) + tuple(checkpoints.shape[1:]),
        dtype=initial_state.dtype,
        device=q.device,
    )
    ops = (q, k, v, g, beta, cu_seqlens, initial_state, output, final, checkpoints)
    key = tuple((t.shape, t.stride(), t.dtype) for t in ops) + (
        num_householder,
        q.device.index,
    )
    graph = _GRAPHS.get(key)
    if graph is None:
        try:
            graph = _build(handle, *ops, num_householder)
        except Exception as e:  # noqa: BLE001 - any build failure keeps the split
            logger.warning_once(
                "GDP split series: cuDNN graph build failed, keeping the split: %r", e
            )
            graph = False
        _GRAPHS[key] = graph
    if graph is False:
        return None
    size = max(graph.get_workspace_size(), 1)  # type: ignore[union-attr]
    if torch.cuda.is_current_stream_capturing():
        ws = torch.empty(size, dtype=torch.uint8, device=q.device)
    else:
        ws = _WS.get(q.device.index)
        if ws is None or ws.numel() < size:
            ws = _WS[q.device.index] = torch.empty(
                size, dtype=torch.uint8, device=q.device
            )
    graph.execute(  # type: ignore[union-attr]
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
            1002: checkpoints,
        },
        workspace=ws,
        handle=handle,
    )
    return output, final
