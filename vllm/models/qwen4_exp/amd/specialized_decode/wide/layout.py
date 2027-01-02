# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shapes the wide kernels are compiled for: a model's sizes (`Model`) and
one rank's share of them (`shard`). `Model.SHAPES` is what the runtime checks
the checkpoint's text config against; every other size follows from it."""

import functools
from typing import NamedTuple

TPS = (1, 2)  # the tensor parallel sizes the kernels are built for

# the text config's sizes that every model shares
HC = 4  # hyper-connection streams
GDN_NK, GDN_DK, GDN_DV, CONV_TAPS = 16, 128, 128, 4
QSA_KV_HEADS, QSA_DIM = 2, 256
MAX_LAYERS = 48

SHAPE_NAMES = (
    "hidden_size",
    "hc_count",
    "hc_lowrank",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
)

# the execution model: one CTA per CU, all co-resident; the grids the kernels
# are planned for: 256 CUs (MI355X, TP1 or TP2), 128 (MI350P, TP1)
GRIDS = (128, 256)


def device_cus() -> int | None:
    """The current GPU's CU count; None without a visible GPU."""
    import torch

    if not torch.cuda.is_available():
        return None
    from vllm.platforms import current_platform

    return current_platform.num_compute_units(torch.accelerator.current_device_index())


@functools.cache
def _blocks() -> int:
    cus = device_cus()
    return cus if cus in GRIDS else 256


def __getattr__(name: str) -> int:
    """`BLOCKS`, the grid of this process's GPU (256 for a CU count outside
    `GRIDS`, which the runtime refuses), and `MAX_TOKENS`, the widest step of any
    model and TP. Both read the GPU, so they are resolved on first use: every start
    of the model imports this module, with or without `--monokernel`."""
    if name == "BLOCKS":
        return _blocks()
    if name == "MAX_TOKENS":
        grids = [g for m in MODELS.values() for g in m.MAX_TOKENS.values()]
        return max(g[_blocks()] for g in grids)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


THREADS = 256
WAVES = THREADS // 64

# rows a step: the CUDA graph capture sizes in `MIN_TOKENS .. Shard.MAX_TOKENS`
# get a build
MIN_TOKENS = 1
# Qwen4-35B-A3B's steps run `layer`'s launches below it and `one` from it: at 8
# requests `layer` gave 23 % more output tokens a second than vLLM with the launches of
# `specialized_decode.runtime`, at 16 `one` gave 16 % more than `layer`
ONE_MIN_TOKENS = 9
# TP1 stops at 64 on 256 CUs: the gain over vLLM's TP1 decode falls with the
# width, and an earlier TP1 build was slower than it above 64 rows; on 128 CUs
# it stays ahead or level up to 128 rows
_MAX_TOKENS = {1: {128: 128, 256: 64}, 2: {128: 192, 256: 192}}  # by TP and grid


class Model(NamedTuple):
    """The sizes in which the models differ, TP-independent, and by TP and grid
    the widest step the kernels run."""

    HIDDEN: int
    LOWRANK: int  # the gated residual's low-rank width
    GDN_NV: int  # value heads
    QSA_HEADS: int
    EXPERTS: int
    TOPK: int
    MOE_INTER: int  # the shared expert's too: it runs as routed expert EXPERTS
    BF16_GDN: bool  # the format of in_proj_qkvz and out_proj: bf16, else MXFP4
    MAX_TOKENS: dict[int, dict[int, int]]

    @property
    def SHAPES(self) -> tuple[int, ...]:
        """The text config's `SHAPE_NAMES`."""
        return (
            self.HIDDEN,
            HC,
            self.LOWRANK,
            GDN_NK,
            self.GDN_NV,
            GDN_DK,
            GDN_DV,
            CONV_TAPS,
            self.QSA_HEADS,
            QSA_KV_HEADS,
            QSA_DIM,
            self.EXPERTS,
            self.TOPK,
            self.MOE_INTER,
            self.MOE_INTER,
        )


FLASH_NEXT = "Qwen3.8-Flash-Next"
QWEN4_35B = "Qwen4-35B-A3B"  # served by `layer` and `one` (`ONE_MIN_TOKENS`)
MODELS = {
    FLASH_NEXT: Model(
        HIDDEN=2560,
        LOWRANK=320,
        GDN_NV=48,
        QSA_HEADS=24,
        EXPERTS=512,
        TOPK=10,
        MOE_INTER=640,
        BF16_GDN=False,
        MAX_TOKENS=_MAX_TOKENS,
    ),
    QWEN4_35B: Model(
        HIDDEN=2048,
        LOWRANK=256,
        GDN_NV=32,
        QSA_HEADS=16,
        EXPERTS=256,
        TOPK=8,
        MOE_INTER=512,
        BF16_GDN=True,
        MAX_TOKENS={1: {128: 128, 256: 128}},
    ),
}


class Shard(NamedTuple):
    """A rank's share of a model at tensor parallel size `TP` (`shard`), and
    the widest step the kernels run at it."""

    TP: int
    NK: int  # key heads
    NV: int  # value heads
    KEY_DIM: int
    VALUE_DIM: int
    QKVZ: int  # in_proj_qkvz's rows: [q | k | v | z]
    CONV_DIM: int  # [q | k | v] go through the causal conv
    BA: int  # in_proj_ba's rows: [b | a]
    QKV: int  # the QSA qkv projection's rows
    QSA_CORE: int  # o_proj's input width
    RI: int  # an expert's intermediate rows
    MAX_TOKENS: int  # rows a step: capture sizes up to it get a build
    # the same on every rank
    HIDDEN: int
    HC_HIDDEN: int  # the multi-stream state's width
    LOWRANK: int
    DOWN_ROWS: int  # [down | inject | pad]: vLLM pads the merged rows to 16
    HEADS_PER_K: int  # value heads a key head serves
    EXPERTS: int
    E_ALL: int  # routed experts + the fused shared expert
    TOPK: int
    SLOTS: int  # a row's routed experts, then the shared one
    BF16_GDN: bool


@functools.cache
def shard(tp: int, model: str = FLASH_NEXT) -> Shard:
    """The rank's share of `MODELS[model]` at `tp`; ValueError for a TP the
    kernels are not built for."""
    m = MODELS[model]
    if tp not in m.MAX_TOKENS:
        tps = tuple(m.MAX_TOKENS)
        raise ValueError(f"TP {tp}: the kernels are built for TP in {tps}")
    nk, nv = GDN_NK // tp, m.GDN_NV // tp
    key_dim, value_dim = nk * GDN_DK, nv * GDN_DV
    return Shard(
        TP=tp,
        NK=nk,
        NV=nv,
        KEY_DIM=key_dim,
        VALUE_DIM=value_dim,
        QKVZ=2 * key_dim + 2 * value_dim,
        CONV_DIM=2 * key_dim + value_dim,
        BA=2 * nv,
        QKV=(2 * m.QSA_HEADS + 2 * QSA_KV_HEADS) // tp * QSA_DIM,
        QSA_CORE=m.QSA_HEADS // tp * QSA_DIM,
        RI=m.MOE_INTER // tp,
        MAX_TOKENS=m.MAX_TOKENS[tp][_blocks()],
        HIDDEN=m.HIDDEN,
        HC_HIDDEN=HC * m.HIDDEN,
        LOWRANK=m.LOWRANK,
        DOWN_ROWS=(m.LOWRANK + HC + 15) // 16 * 16,
        HEADS_PER_K=m.GDN_NV // GDN_NK,
        EXPERTS=m.EXPERTS,
        E_ALL=m.EXPERTS + 1,
        TOPK=m.TOPK,
        SLOTS=m.TOPK + 1,
        BF16_GDN=m.BF16_GDN,
    )
