# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's `amd_kernels` routes for the layer boundaries and the step glue
(`kernel_config.amd_kernels`).

- `ergo_boundary_attn`: the TP all-reduce of the attention's `wo` partial and
  the post-attention boundary (`residual_norm`) in one launch
  (`norm.ergo_boundary_comm` / `comm.allreduce_residual_norm`).
- `ergo_boundary_ffn`: the same after the FFN: the all-reduces of the routed
  and the shared expert's partials (or the dense FFN's) plus the post-FFN
  boundary and the next layer's input norm.
- `ergo_vocab_embed`: the fp32 vocabulary lookup, the layer-0 input RMSNorm and
  no all-reduce, from a replicated fp32 table (+7.5 GiB per GPU). Only with
  `kernel_config.amd_kernels.ergo_replicated_vocab_table`.
- `ergo_aux_staging`: the DSpark/EAGLE aux hidden states are stored as column
  slices of one `[tokens, n_aux * hidden]` buffer at the micro-batch's token
  offset, and the last layer's output into one `[tokens, hidden]` buffer under
  DBO, so merging the micro-batches (and concatenating the aux states) needs
  no copy.

Every route serves the rows its entry's blocker accepts; anything else runs
the stock path. Under `--monokernel` the mono decode kernel takes the target
layers of the steps it serves before any route is reached. With a boundary
route on, the layer's row-parallel projections return their partials and the
stock fallback all-reduces them itself.
"""

import importlib
from typing import Any

from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes

logger = init_logger(__name__)

ROUTES = AmdKernelsRoutes(
    "ergo_glue",
    (
        "ergo_boundary_attn",
        "ergo_boundary_ffn",
        "ergo_vocab_embed",
        "ergo_aux_staging",
    ),
)

# The largest step the boundary routes serve: the fused kernel takes up to
# 32768 rows; its measured row tables (the entry's blockers) end at 16384.
MAX_ROWS = 16384


# Rows where the fused call without a shared expert term (post-attention,
# dense FFN) beats AITER's custom all-reduce + the Triton boundary, measured in
# vLLM on 8 x MI355X (graph replay, max over ranks): 1.03-1.18x up to 112
# rows, 0.91-0.97x from 144 to 2048 rows, 1.02-1.15x from 4096 rows. Narrower
# than `allreduce_residual_norm_blocker`'s table (4-144, 2048-16384 rows).
BRANCH_ONLY_ROWS = ((4, 112), (4096, MAX_ROWS))


def step_rows(m: int, shared: bool = True) -> bool:
    if not shared:
        return any(lo <= m <= hi for lo, hi in BRANCH_ONLY_ROWS)
    return 0 < m <= MAX_ROWS


def boundary_blocker(tp: Any, pcie_only: bool) -> str | None:
    """Why the boundary routes stay on the stock path at every size for TP group
    `tp`, or None: over PCIe (`pcie_only`, from `pcie_only_gfx950`) AITER's
    FlyDSL one-shot all-reduce (`AITER_FLY_AR=1`) and `residual_norm` beat the
    fused kernel at TP8. At TP4 the one-shot ends at 55 rows, where AITER's next
    kernel is slower than the fused one. AITER agrees across ranks on whether
    the one-shot is on."""
    if not pcie_only or tp.world_size != 8:
        return None
    comm = tp.device_communicator
    aiter = comm.aiter_ar_comm if comm.use_aiter_allreduce else None
    if aiter is None or getattr(aiter.aiter_ca, "_fly_oneshot", None) is None:
        return None
    return "AITER's one-shot all-reduce is faster on gfx950 without xGMI"


def prepared(route: str, handle: Any) -> Any:
    """A `prepare_<op>` result: the handle, or None after logging the reason
    the entry gave."""
    if isinstance(handle, str):
        logger.info_once("amd_kernels %s: stock path (%s)", route, handle)
        return None
    return handle


def replicated_vocab_table_enabled() -> bool:
    """`kernel_config.amd_kernels.ergo_replicated_vocab_table` of the current
    vLLM config (off without one)."""
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    akr = None if cfg is None else cfg.kernel_config.amd_kernels
    return akr is not None and akr.ergo_replicated_vocab_table


def pcie_only_gfx950(tp: Any) -> bool:
    """Whether TP group `tp` runs on one host whose GPUs are gfx950 without xGMI
    links between them (MI350P: PCIe only). The same on every rank, and False
    when the link query fails on any of them. Collective over `tp.cpu_group` on
    gfx950."""
    import torch
    import torch.distributed as dist

    from vllm.distributed.parallel_state import in_the_same_node_as
    from vllm.platforms import current_platform
    from vllm.platforms.rocm import on_gfx950, pcie_links_only

    if not on_gfx950():
        return False
    # Physical ids identify GPUs only within a host.
    if not all(in_the_same_node_as(tp.cpu_group)):
        return False
    physical_id = current_platform.visible_device_id_to_physical_device_id(
        torch.accelerator.current_device_index()
    )
    physical_ids: list = [None] * tp.world_size
    dist.all_gather_object(physical_ids, physical_id, group=tp.cpu_group)
    # The query can fail on some ranks only; ranks that then took different
    # all-reduces would hang.
    links_ok: list = [None] * tp.world_size
    dist.all_gather_object(links_ok, pcie_links_only(physical_ids), group=tp.cpu_group)
    return all(links_ok)


# The `amd_kernels` entries each Ergo route calls, to tell an `amd_kernels` that
# predates a route (e.g. the release `docker/Dockerfile.rocm` pins) from one with it.
_ATT, _SKINNY, _MLP = (
    "attention",
    "gemm.bf16_skinny_common",
    "decoder.bf16_relu2_mlp_h8192",
)
_DRAFT = "attention.swa_draft_block_bf16kv_gqa8_d128_w32k"
_EMBED = "embedding.vocab_embed_rmsnorm_f32_h8192"
_ENTRIES: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "attn_qkv_fused": (
        (_ATT, ("bf16_qkv_norm_rope_insert_shapes", "pack_bf16_qkv_weight")),
        (_ATT, ("bf16_qkv_norm_rope_insert", "bf16_qkv_norm_rope_insert_blocker")),
        (_SKINNY, ("unpack_weight",)),
    ),
    "attn_wo_skinny": (
        (_SKINNY, ("pack_weight", "supports", "prefers_stock", "bf16_linear")),
        (_SKINNY, ("unpack_weight",)),
    ),
    "attn_verify_fp8kv": ((_ATT, ("verify_fp8kv", "verify_fp8kv_blocker")),),
    "attn_swa_verify": (
        (_ATT, ("swa_decode_bf16kv", "swa_decode_bf16kv_blocker")),
        (_ATT, ("swa_decode_bf16kv_layer_blocker",)),
    ),
    "attn_prefill_fp8kv": (
        (_ATT, ("fp8kv_prefill", "fp8kv_prefill_blocker", "fp8kv_prefill_warm_up")),
    ),
    "moe_experts": (
        ("moe", ("prepare_relu2_norm_expert_weights", "relu2_norm_experts")),
        ("moe", ("relu2_norm_experts_blocker",)),
    ),
    "moe_router": (("moe", ("prepare_expert_routing",)),),
    "moe_fused_ep": (("moe", ("prepare_relu2_norm_expert_parallel",)),),
    "shared_ffn": (
        (_MLP, ("Relu2MlpWorkspace", "pack_mxfp8_weight", "pack_weight")),
        (_MLP, ("relu2_mlp",)),
    ),
    "ergo_boundary_attn": (
        ("norm", ("prepare_ergo_boundary_comm", "allreduce_residual_norm_blocker")),
    ),
    "ergo_vocab_embed": (
        (_EMBED, ("VocabTable", "warmup_vocab_embed_rmsnorm", "vocab_embed_rmsnorm")),
    ),
    "ergo_aux_staging": (
        ("decoder.aux_hidden_store_bf16_h8192", ("aux_hidden_store",)),
    ),
    "ergo_lm_head": (
        (
            "gemm",
            ("bf16_gemm_shuffle_weight_", "prepare_bf16_gemm", "warmup_bf16_gemm"),
        ),
        ("gemm", ("bf16_gemm", "bf16_gemm_blocker", "bf16_gemm_weight_blocker")),
        ("gemm.bf16_n32768_k8192.host", ("unshuffle_weight",)),
    ),
    "ergo_draft_markov": (
        ("sampling", ("markov_chain_shapes", "warmup_markov_chain")),
        ("sampling", ("markov_chain", "markov_chain_blocker")),
    ),
    "ergo_draft_markov_sharded": (("common.rank8_comm", ("Rank8Comm",)),),
    "ergo_draft_attention": (
        (_DRAFT, ("warmup_swa_draft_block_bf16kv", "swa_draft_block_bf16kv")),
    ),
    "ergo_draft_context_store": (
        (_ATT, ("kv_norm_rope_insert_multilayer",)),
        (_ATT, ("kv_norm_rope_insert_multilayer_blocker",)),
    ),
}
_ENTRIES["dense_ffn"] = _ENTRIES["shared_ffn"]
_ENTRIES["ergo_boundary_ffn"] = _ENTRIES["ergo_boundary_attn"]


def check_package() -> None:
    """Take out (with the reason) every Ergo route whose entry the installed
    `amd_kernels` lacks, before any layer binds one: the stock path runs there
    instead of an ImportError at load."""
    from . import akr_attention, akr_spec
    from .ops import moe

    for routes in (ROUTES, akr_attention.ROUTES, moe.ROUTES, akr_spec.ROUTES):
        for route in routes.names:
            if not routes.on(route):
                continue
            if missing := _missing(_ENTRIES.get(route, ())):
                version = getattr(
                    importlib.import_module("amd_kernels"), "__version__", "?"
                )
                routes.fail(route, f"amd_kernels {version} has no {missing}")


def _missing(entries) -> str | None:
    """The first `module.name` of `entries` the installed amd_kernels lacks."""
    for module, names in entries:
        try:
            mod = importlib.import_module(f"amd_kernels.{module}")
        except ImportError:
            return f"amd_kernels.{module}"
        for name in names:
            if not hasattr(mod, name):
                return f"{module}.{name}"
    return None
