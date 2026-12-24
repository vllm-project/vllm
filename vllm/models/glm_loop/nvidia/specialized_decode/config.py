# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whether a deployment runs GLM-5.4's specialized decode.

`additional_config["decode_backend"]`, as in GLM-5.3: `auto` (default) where
the deployment supports it, else the stock decode; `stock`; or
`latency_specialized`, which raises where it is unsupported.

The decode optimizations (`DECODE_OPTS`) are on wherever the specialized
decode runs: each is dispatched only at the shapes it was measured to win and
falls back to the stock call elsewhere. `additional_config[<key>] = false`
turns one off; `decode_backend: stock` (or a deployment the specialized decode
does not support) turns all of them off (`decode_opt`).
`glm_loop_pdl_audit` is the PDL-chain change of the decode step: the small-M
MoE takes the router gate that loads its weights before its PDL wait. (The
boundaries' norm kernels let their dependents launch at entry with or without
it: it also reaches `AllReduceNorm`'s `mx_trigger_at_entry`, which only the
one-CTA norm kernel reads, and the boundaries build the cluster one.)

`additional_config["glm_loop_two_shot_rows"]` (default `TWO_SHOT_ROWS`;
ignored below TP8) reduces the fused boundaries of that many rows and more
with the two-shot protocol (`all_reduce_norm`; each rank receives about two
rows per row instead of one per rank), bit-identical to the one-shot; 0 keeps
every boundary one-shot. `additional_config["glm_loop_o_proj_publish_rows"]` (default
`O_PROJ_PUBLISH_ROWS`) caps the rows at which the attention's o_proj GEMM
multicasts its output into the boundary's mailbox itself (None: at every
one-shot boundary; 0: never).
`additional_config["glm_loop_boundary_max_tokens"]` (default and maximum
128) is the most rows a step takes the fused boundaries at; above them the
stock all-reduce + RMSNorm runs.
"""

from dataclasses import dataclass

import vllm.envs as envs
from vllm.platforms import current_platform

BACKENDS = ("auto", "stock", "latency_specialized")


@dataclass(frozen=True)
class DecodeConfig:
    # Steps of up to this many tokens take the fused boundaries.
    boundary_max_tokens: int = 128
    # Raise instead of falling back when a rank cannot build the boundary.
    required: bool = False
    # `glm_loop_pdl_audit`, for the boundary's `mx_trigger_at_entry` (no effect
    # with its cluster norm kernels; the option's effect is the small-M MoE's
    # early router gate, `small_m_moe.EARLY_GATE`).
    pdl_audit: bool = False
    # Boundaries of this many rows and more are two-shot (`glm_loop_two_shot_rows`).
    two_shot_rows: int | None = None
    # The attention's o_proj publishes its rows into the boundary's mailbox up
    # to this many rows (`glm_loop_o_proj_publish_rows`; None: wherever the
    # boundary is one-shot).
    o_proj_publish_rows: int | None = None


# The fewest rows a fused boundary reduces two-shot at TP8. Measured on GB300
# across two trays (MNNVL), us per boundary, one-shot vs two-shot (plain
# partials): 16 rows 6.29 vs 6.37, 24 rows 7.57 vs 6.55, 32 rows 8.71 vs 6.67,
# 64 rows 13.42 vs 7.38, 128 rows 22.87 vs 10.74 (fits: one-shot 3.98 us +
# 147.5 ns/row, two-shot 5.42 us + 38.5 ns/row); the two-shot is faster at
# every row count from 24 on, for plain partials and MoE outputs alike.
TWO_SHOT_ROWS = 24


def two_shot_rows(vllm_config) -> int | None:
    extra = vllm_config.additional_config
    extra = extra if isinstance(extra, dict) else {}
    rows = int(extra.get("glm_loop_two_shot_rows", TWO_SHOT_ROWS))
    # Measured at TP8; at fewer ranks the one-shot's ingress is smaller.
    tp = vllm_config.parallel_config.tensor_parallel_size
    return rows if rows > 0 and tp >= 8 else None


# The most rows `glm_loop_boundary_max_tokens` may give the fused boundaries.
BOUNDARY_MAX_TOKENS = 128


def boundary_max_tokens(vllm_config) -> int:
    extra = vllm_config.additional_config
    extra = extra if isinstance(extra, dict) else {}
    rows = int(
        extra.get("glm_loop_boundary_max_tokens", DecodeConfig.boundary_max_tokens)
    )
    if not 1 <= rows <= BOUNDARY_MAX_TOKENS:
        raise ValueError(
            f"glm_loop_boundary_max_tokens must be in [1, {BOUNDARY_MAX_TOKENS}], "
            f"got {rows}"
        )
    return rows


# The most rows the attention's o_proj GEMM publishes its output into the
# boundary's mailbox itself (`ll_mxfp8.PUBLISH_TACTICS` at up to 8 rows), else
# the GEMM writes it and the publish kernel multicasts it. Cross-tray TP8
# (GB300), us per o_proj + boundary, publishing GEMM / GEMM + publish kernel:
# 4 rows 6.74 / 7.47, 8 rows 7.76 / 8.01; with `TACTICS` (split-K 4) 1 row
# 6.13 / 7.16, 2 rows 6.69 / 7.22, 16 rows 10.53 / 9.61.
O_PROJ_PUBLISH_ROWS = 8


def o_proj_publish_rows(vllm_config) -> int | None:
    extra = vllm_config.additional_config
    extra = extra if isinstance(extra, dict) else {}
    rows = extra.get("glm_loop_o_proj_publish_rows", O_PROJ_PUBLISH_ROWS)
    return None if rows is None else int(rows)


# The decode optimizations `decode_opt` switches; each defaults to on.
DECODE_OPTS = (
    "glm_loop_small_m_moe",
    "glm_loop_moe_ll_nvfp4",
    "glm_loop_mega_moe_nv",
    "glm_loop_sparse_mla",
    "glm_loop_fused_banks",
    "glm_loop_prologue_later_cycle",
    "glm_loop_prologue_fp8w",
    "glm_loop_ll_mxfp8",
    "glm_loop_indexer_chain",
    "glm_loop_pdl_audit",
    "glm_loop_decode_topk",
)


def decode_opt(vllm_config, name: str) -> bool:
    """Whether the decode optimization `name` (one of `DECODE_OPTS`) is on: by
    default wherever the specialized decode runs (`specialized_decode_config`);
    `additional_config[name] = false` turns it off."""
    assert name in DECODE_OPTS, name
    if vllm_config is None or specialized_decode_config(vllm_config) is None:
        return False
    extra = vllm_config.additional_config
    return bool((extra if isinstance(extra, dict) else {}).get(name, True))


def pdl_audit_enabled(vllm_config) -> bool:
    return bool(decode_opt(vllm_config, "glm_loop_pdl_audit"))


def unsupported(vllm_config) -> list[str]:
    """Why this deployment cannot run the specialized decode."""
    parallel = vllm_config.parallel_config
    reasons = []
    if not current_platform.is_device_capability_family(100):
        reasons.append("it needs an SM100-family GPU")
    if parallel.tensor_parallel_size < 2:
        reasons.append("it fuses the TP all-reduce (needs TP >= 2)")
    if parallel.data_parallel_size > 1 or parallel.enable_expert_parallel:
        reasons.append("it runs without data or expert parallelism")
    if getattr(parallel, "pipeline_parallel_size", 1) > 1:
        reasons.append("its fused boundaries span the whole slot schedule (PP 1)")
    if envs.VLLM_BATCH_INVARIANT:
        reasons.append("it picks kernels by the step's token count")
    return reasons


def specialized_decode_config(vllm_config) -> DecodeConfig | None:
    """The deployment's specialized decode settings, None for the stock decode."""
    extra = vllm_config.additional_config
    backend = (extra if isinstance(extra, dict) else {}).get("decode_backend", "auto")
    if backend not in BACKENDS:
        raise ValueError(
            f"decode_backend must be one of {', '.join(BACKENDS)}, got {backend!r}"
        )
    if backend == "stock":
        return None
    reasons = unsupported(vllm_config)
    if reasons:
        if backend == "auto":
            return None
        raise ValueError(
            "GLM Loop specialized decode is unsupported: " + "; ".join(reasons)
        )
    extra = extra if isinstance(extra, dict) else {}
    return DecodeConfig(
        boundary_max_tokens=boundary_max_tokens(vllm_config),
        required=backend == "latency_specialized",
        pdl_audit=bool(extra.get("glm_loop_pdl_audit", True)),
        two_shot_rows=two_shot_rows(vllm_config),
        o_proj_publish_rows=o_proj_publish_rows(vllm_config),
    )


def max_rows(vllm_config, name: str, default: int) -> int:
    """Rows (M) up to which `name`'s decode kernel is dispatched:
    `additional_config["glm_loop_max_rows"][name]`, never above `default`
    (the kernel's own limit). Above it the stock path runs. Names: `ll_mxfp8`,
    `moe_ll_nvfp4`, `moe_ll_mxfp8`, `mega_moe_nv`, `moe_front`, `small_m_moe`,
    `sparse_mla`, `prologue`, `fused_banks`, `uk_mqa` and `uk_mqa_absorb`."""
    extra = vllm_config.additional_config
    caps = (extra if isinstance(extra, dict) else {}).get("glm_loop_max_rows") or {}
    return min(default, int(caps.get(name, default)))
