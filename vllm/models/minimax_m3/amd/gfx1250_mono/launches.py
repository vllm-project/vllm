# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selection and per-model state of the gfx1250 TP4 decode launches.

`--monokernel` selects them on gfx1250 (`MiniMaxM3Model._init_monokernel`):
`config_refusal` decides once for the deployment, then `Gfx1250Launches`
decides per launch from the AITER symbols it can import, per layer from the
layer's structure and per call from row counts only, so every TP rank decides
alike. Whatever does not fit keeps the stock path; each reason is logged once.
"""

from __future__ import annotations

import importlib
import weakref
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

TP = 4
ROWS = 8  # one request with 7 draft tokens: the row count every launch here serves

# What each launch imports beyond AITER main (see README.md for the PRs).
FRONT_MODULES = (
    # this package's MoE-front kernel imports oproj_ar_gfx1250 and
    # mxfp8_decode_gemm_gfx1250 (ROCm/aiter#8690, #8273)
    "vllm.models.minimax_m3.amd.gfx1250_mono.kernels.mf",
)
TAIL_MODULES = (
    # ROCm/aiter branch xiaobingsuper/m31-c4-gfx1250-opt's grouped MXFP4 GEMM
    # (with tp_gather) and its TDM GEMM builder, under their _c4 names
    "aiter.ops.flydsl.grouped_gemm_mxfp4_c4",
    "vllm.models.minimax_m3.amd.gfx1250_mono.kernels.moe_tail_ar",
)
QKV_MODULES = ("aiter.ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250",)  # ROCm/aiter#8432


def config_refusal(vllm_config: VllmConfig) -> str | None:
    """Why the deployment cannot run any of the launches, or None."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx1250

    if not on_gfx1250():
        return "not gfx1250"
    pc = vllm_config.parallel_config
    if pc.tensor_parallel_size != TP:
        return (
            f"tensor parallel size {pc.tensor_parallel_size}, the launches are TP{TP}"
        )
    if pc.pipeline_parallel_size != 1:
        return "pipeline parallelism"
    if pc.data_parallel_size != 1 or pc.enable_expert_parallel:
        return "data or expert parallelism"
    if not rocm_aiter_ops.is_enabled():
        return "AITER is off"
    return None


def import_refusal(modules: tuple[str, ...]) -> str | None:
    """None when every module imports, else which one does not and why."""
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as err:  # noqa: BLE001 - an ImportError or a FlyDSL/AITER version mismatch
            return f"cannot import {name} ({type(err).__name__}: {err})"
    return None


class Gfx1250Launches:
    """The launches of one backbone (`MiniMaxM3Model`) and their per-layer state.

    Set on the backbone's decoder layers and sparse-attention layers as
    `_gfx1250_launches`; a decoder layer outside the backbone (a drafter's)
    has none and keeps the stock path.
    """

    def __init__(self, model: Any):
        self._model = weakref.ref(model)
        self._logged: set[str] = set()
        self.front_why = import_refusal(FRONT_MODULES)
        self.tail_why = self.front_why or import_refusal(TAIL_MODULES)
        self.qkv_why = import_refusal(QKV_MODULES)
        for name, why in (
            ("MoE front", self.front_why),
            ("MoE tail", self.tail_why),
            ("fused QKV chain", self.qkv_why),
        ):
            if why is not None:
                logger.info("MiniMax-M3 gfx1250 %s: stock path (%s)", name, why)
        # id(layer) -> the layer's launch state, or None (stock path)
        self.front_layers: dict[int, Any] = {}
        self.tail_plans: dict[int, Any] = {}
        self.qkv_layers: dict[int, str | None] = {}
        self.k5: dict | None = None  # AITER's k5 all-reduce context (front.k5_context)
        for layer in model.layers[model.start_layer : model.end_layer]:
            layer._gfx1250_launches = self
            if hasattr(layer.self_attn, "indexer"):
                layer.self_attn._gfx1250_launches = self

    @property
    def model(self) -> Any:
        return self._model()

    def log_once(self, key: str, msg: str, *args) -> None:
        if key not in self._logged:
            self._logged.add(key)
            logger.info(msg, *args)

    # The decoder / attention layers' entry points.
    def front_takes(self, layer, residual) -> bool:
        from . import front

        return self.front_why is None and front.takes(self, layer, residual)

    def front_run(self, layer, attn_out, residual):
        from . import front

        return front.run(self, layer, attn_out, residual)

    def qkv_chain(self, attn, positions, hidden_states):
        """(q, index_q) with the K / V / index-K rows inserted, or None."""
        if self.qkv_why is not None:
            return None
        from . import qkv

        if not qkv.takes(self, attn, hidden_states):
            return None
        return qkv.run(self, attn, positions, hidden_states)
