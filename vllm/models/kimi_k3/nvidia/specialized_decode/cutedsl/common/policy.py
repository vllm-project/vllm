# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-batch policy tables."""

import os


def low_latency(name, on="1", off="0"):
    """The value of the lever variable `name`: as set, else `on` with
    VLLM_KIMI_K3_LOW_LATENCY_DECODE (TP8 x DCP8 decode of a few requests per
    engine), else `off`."""
    import vllm.envs as envs

    return os.environ.get(name, on if envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE else off)


def tp16_low_latency(name):
    """Whether the TP16 decode lever `name` is on. vllm/k31_served_defaults.py sets
    the K31_TP16_* levers for TP16 engines with VLLM_KIMI_K3_LOW_LATENCY_DECODE before
    the engine and worker processes import these modules."""
    return os.environ.get(name, "0") not in ("", "0")


def low_latency_on(name):
    """The vllm.envs switch `name`: as set, else whether
    VLLM_KIMI_K3_LOW_LATENCY_DECODE is on."""
    import vllm.envs as envs

    value = getattr(envs, name)
    return envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE if value is None else value


def _remap_rows():
    """VLLM_KIMI_K3_VERIFY_ROWS=6 (K31_S30K overrides it; verify rows per request at
    k = 5): the rows of 6-token verify batches up to 64 that no k = 4 batch has
    (multiples of 6, not of 5). Every batch table gives such a row the entry of the
    nearest multiple of 5 (its k = 4 neighbour), or none when that row has none.
    Rows that are multiples of 5 keep their entries, as do 24 rows with
    VLLM_KIMI_K3_TP16_WIDE_VERIFY (tuned for three requests at k = 7, and four at
    k = 5). Default off (no remapped rows).
    Other values remap nothing: at 7 or 8 rows per request the last row (63, 64)
    maps to 65 rows, past the tables that index every batch, and the 8- and 16-row
    entries tuned for k = 7 would be replaced."""
    try:
        import vllm.envs as envs

        q = int(os.environ.get("K31_S30K") or envs.VLLM_KIMI_K3_VERIFY_ROWS or 0)
    except ValueError:
        return ()
    if q <= 1 or q == 5:
        return ()
    if q != 6:
        from vllm.logger import init_logger

        init_logger(__name__).warning(
            "Kimi K3 verify rows %d: only 6 (k = 5) remaps the per-batch tables; "
            "using the tables as they are",
            q,
        )
        return ()
    own = (24,) if envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY else ()
    return tuple(r for r in range(q, 65, q) if r % 5 and r not in own)


REMAP_ROWS = _remap_rows()

def _full_step_rows():
    """VLLM_KIMI_K3_FULL_STEP_MAX_ROWS, checked. At most 128: the tokens-on-N kernels
    read TMEM in one pass of 128 columns and the MoE tail sums 16 groups of 8 tokens."""
    import vllm.envs as envs

    rows = envs.VLLM_KIMI_K3_FULL_STEP_MAX_ROWS
    if not 112 <= rows <= 128:
        raise ValueError(f"VLLM_KIMI_K3_FULL_STEP_MAX_ROWS must be 112 to 128: {rows}")
    return rows


# W112 (VLLM_KIMI_K3_FULL_STEP_112_ROWS): TP8 verify steps of 65 to W112_ROWS rows run
# the whole specialized step (o-projection with its all-reduce and AttnRes, MoE front,
# the wide experts engine publishing into the MoE tail, the shared expert, the tail)
# instead of the wide step. STEP_CAP: the rows of the step-sized mailboxes and scratch
# (the most rows such a step takes); every kernel that indexes them is compiled for it.
# Default on with VLLM_KIMI_K3_LOW_LATENCY_DECODE for TP8 engines without expert
# parallelism (vllm/k31_served_defaults.py sets 0 for the others); 0 keeps STEP_CAP
# 64, every table and buffer as before. VLLM_KIMI_K3_FULL_STEP_MAX_ROWS sets
# W112_ROWS.
W112 = low_latency_on("VLLM_KIMI_K3_FULL_STEP_112_ROWS")
W112_ROWS = _full_step_rows()
STEP_CAP = W112_ROWS if W112 else 64


def batch_table(spec):
    """Per-batch table of integers ("1-2:96,3-8:120"), tuples ("16:64.16.4.8") or names
    ("16-64:trtllm"); later entries override earlier ones."""
    table = {}
    for item in filter(None, spec.split(",")):
        span, value = item.split(":")
        lo, _, hi = span.partition("-")
        if "." in value:
            value = tuple(map(int, value.split(".")))
        elif value.lstrip("-").isdigit():
            value = int(value)
        table.update({b: value for b in range(int(lo), int(hi or lo) + 1)})
    for row in REMAP_ROWS:
        near = 5 * ((row + 2) // 5)
        if near in table:
            table[row] = table[near]
        else:
            table.pop(row, None)
    return table
