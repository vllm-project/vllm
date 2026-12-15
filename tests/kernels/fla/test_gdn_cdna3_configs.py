# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CDNA3 GDN prefill configs change only launch parameters, so output
and final state must stay bit-identical to the stock autotune space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import pytest
import torch
import torch.nn.functional as F

from vllm.third_party.flash_linear_attention.ops import (
    cdna3,
    chunk_delta_h,
    chunk_o,
    chunk_scaled_dot_kkt,
    solve_tril,
    wy_fast,
)
from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.kda import chunk_kda
from vllm.third_party.flash_linear_attention.ops.utils import use_cdna3_launchers
from vllm.triton_utils import triton
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import set_random_seed

pytestmark = pytest.mark.skipif(
    not use_cdna3_launchers, reason="CDNA3-specific configs"
)


def autotuner_of(jit_fn: Any) -> Any:
    seen = jit_fn
    while not hasattr(jit_fn, "configs"):
        jit_fn = getattr(jit_fn, "fn", None)
        if jit_fn is None:
            raise AssertionError(f"no triton.Autotuner under {seen!r}")
    return jit_fn


@dataclass(frozen=True)
class TunedKernel:
    name: str
    jit_fn: Any
    cdna3_configs: tuple[triton.Config, ...]
    stock_configs: tuple[triton.Config, ...]
    # Function in ops.cdna3 that picks the config per launch; None if autotuned.
    picker: str | None = None


CHUNK_O = TunedKernel(
    name="chunk_o",
    jit_fn=chunk_o.chunk_fwd_kernel_o,
    cdna3_configs=tuple(cdna3._FWD_O_CDNA3),
    stock_configs=tuple(autotuner_of(chunk_o.chunk_fwd_kernel_o).configs),
    picker="_fwd_o_cdna3_config",
)
FWD_H = TunedKernel(
    name="chunk_delta_h",
    jit_fn=chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
    cdna3_configs=(cdna3._FWD_H_CDNA3,),
    stock_configs=tuple(
        autotuner_of(
            chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64
        ).configs
    ),
    picker="_fwd_h_cdna3_config",
)
KKT = TunedKernel(
    name="chunk_scaled_dot_kkt",
    jit_fn=chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel,
    cdna3_configs=tuple(cdna3._KKT_CDNA3),
    stock_configs=tuple(
        autotuner_of(chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel).configs
    ),
    picker="_kkt_cdna3_config",
)
WU = TunedKernel(
    name="wy_fast",
    jit_fn=wy_fast.recompute_w_u_fwd_kernel,
    cdna3_configs=tuple(cdna3._WU_CDNA3),
    stock_configs=tuple(autotuner_of(wy_fast.recompute_w_u_fwd_kernel).configs),
    picker="_wu_cdna3_config",
)
MERGE64 = TunedKernel(
    name="solve_tril_merge64",
    jit_fn=solve_tril.merge_16x16_to_64x64_inverse_kernel,
    cdna3_configs=tuple(solve_tril._MERGE_64_CONFIGS),
    stock_configs=tuple(solve_tril._MERGE_64_STOCK),
)
GDN_KERNELS = (CHUNK_O, FWD_H, KKT, WU, MERGE64)
KDA_KERNELS = (FWD_H, MERGE64)


def config_id(cfg: triton.Config) -> str:
    tiles = [f"{k}{v}" for k, v in cfg.kwargs.items() if k.isupper()]
    return "_".join([*tiles, f"w{cfg.num_warps}s{cfg.num_stages}"])


def each_cdna3_config(kernels):
    return [
        pytest.param(kernel, cfg, id=f"{kernel.name}-{config_id(cfg)}")
        for kernel in kernels
        for cfg in kernel.cdna3_configs
    ]


def force_config(monkeypatch, kernel: TunedKernel, cfg: triton.Config) -> None:
    """Make every launch of `kernel` use `cfg`."""
    if kernel.picker is not None:
        monkeypatch.setattr(cdna3, kernel.picker, lambda *_: cfg)
    else:
        monkeypatch.setattr(autotuner_of(kernel.jit_fn), "configs", [cfg])


def force_stock(monkeypatch, kernels) -> None:
    """Run each kernel on the first config of its stock autotune list."""
    for kernel in kernels:
        force_config(monkeypatch, kernel, kernel.stock_configs[0])


@pytest.fixture(autouse=True)
def nan_filled_empty():
    """NaN-fill torch.empty so an unwritten tile cannot pass on stale memory."""
    was_on = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(was_on, warn_only=warn_only)


DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}

# Ragged and not a multiple of the 64-token chunk, so masked tails run.
SEQ_LENS = [137, 64, 391, 432]


class GdnShape(NamedTuple):
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int


GDN_SHAPES = {
    "16x48": GdnShape(16, 48, 128, 128),
    "2x8": GdnShape(2, 8, 128, 128),
    "30x30_k96_v192": GdnShape(30, 30, 96, 192),
}
KDA_HEADS = [8, 32]
KDA_HEAD_DIM = 128


def cu_seqlens(device: str) -> torch.Tensor:
    cu = torch.zeros(len(SEQ_LENS) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(SEQ_LENS, dtype=torch.int32).cumsum(0)
    return cu.to(device)


def gdn_inputs(shape: GdnShape, dtype: torch.dtype, device: str = "cuda") -> dict:
    set_random_seed(0)
    tokens = sum(SEQ_LENS)
    hk, hv, dk, dv = shape
    return dict(
        q=torch.randn(1, tokens, hk, dk, dtype=dtype, device=device),
        k=F.normalize(
            torch.randn(1, tokens, hk, dk, dtype=dtype, device=device), p=2, dim=-1
        ),
        v=torch.randn(1, tokens, hv, dv, dtype=dtype, device=device),
        g=F.logsigmoid(torch.rand(1, tokens, hv, dtype=torch.float32, device=device)),
        beta=torch.rand(1, tokens, hv, dtype=dtype, device=device).sigmoid(),
        initial_state=torch.randn(
            len(SEQ_LENS), hv, dv, dk, dtype=torch.float32, device=device
        )
        * 0.05,
        output_final_state=True,
        cu_seqlens=cu_seqlens(device),
        use_qk_l2norm_in_kernel=True,
    )


def kda_inputs(num_heads: int, dtype: torch.dtype, device: str = "cuda") -> dict:
    """Fresh inputs for every call: chunk_kda overwrites v in place."""
    set_random_seed(0)
    tokens, d = sum(SEQ_LENS), KDA_HEAD_DIM
    return dict(
        q=torch.randn(1, tokens, num_heads, d, dtype=dtype, device=device),
        k=torch.randn(1, tokens, num_heads, d, dtype=dtype, device=device),
        v=torch.randn(1, tokens, num_heads, d, dtype=dtype, device=device),
        # Per-key-dim gate; this is what drives the kernel's USE_GK branch.
        g=F.logsigmoid(
            torch.rand(1, tokens, num_heads, d, dtype=torch.float32, device=device)
        ),
        beta=torch.rand(1, tokens, num_heads, dtype=dtype, device=device).sigmoid(),
        initial_state=torch.randn(
            len(SEQ_LENS), num_heads, d, d, dtype=torch.float32, device=device
        )
        * 0.05,
        output_final_state=True,
        cu_seqlens=cu_seqlens(device),
        use_qk_l2norm_in_kernel=True,
    )


def run(op, inputs: dict) -> tuple[torch.Tensor, torch.Tensor]:
    out, final_state = op(**inputs)
    return out.clone(), final_state.clone()


def assert_same(actual, expected) -> None:
    assert torch.equal(actual[0], expected[0]), "output changed"
    assert torch.equal(actual[1], expected[1]), "final state changed"


@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("shape", list(GDN_SHAPES.values()), ids=list(GDN_SHAPES))
@pytest.mark.parametrize("kernel,cfg", each_cdna3_config(GDN_KERNELS))
@torch.inference_mode()
def test_each_cdna3_config_matches_stock(kernel, cfg, shape, dtype, monkeypatch):
    """One CDNA3 config forced on one kernel leaves the GDN output bit-identical."""
    inputs = gdn_inputs(shape, dtype)
    force_stock(monkeypatch, GDN_KERNELS)
    expected = run(chunk_gated_delta_rule, inputs)
    force_config(monkeypatch, kernel, cfg)
    assert_same(run(chunk_gated_delta_rule, inputs), expected)


@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("shape", list(GDN_SHAPES.values()), ids=list(GDN_SHAPES))
@torch.inference_mode()
def test_launch_time_choices_match_stock(shape, dtype, monkeypatch):
    """The configs the launchers pick by input size keep GDN bit-identical."""
    inputs = gdn_inputs(shape, dtype)
    with monkeypatch.context() as stock:
        force_stock(stock, GDN_KERNELS)
        expected = run(chunk_gated_delta_rule, inputs)
    # chunk_delta_h's first call per key would run the timed stock autotuner.
    force_config(monkeypatch, FWD_H, cdna3._FWD_H_CDNA3)
    assert_same(run(chunk_gated_delta_rule, inputs), expected)


@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("num_heads", KDA_HEADS)
@pytest.mark.parametrize("kernel,cfg", each_cdna3_config(KDA_KERNELS))
@torch.inference_mode()
def test_each_cdna3_config_matches_stock_on_kda(
    kernel, cfg, num_heads, dtype, monkeypatch
):
    """CDNA3 configs of the two kernels KDA shares with GDN keep KDA bit-identical."""
    force_stock(monkeypatch, KDA_KERNELS)
    expected = run(chunk_kda, kda_inputs(num_heads, dtype))
    force_config(monkeypatch, kernel, cfg)
    assert_same(run(chunk_kda, kda_inputs(num_heads, dtype)), expected)


TUNED_FWD_H = cdna3._FWD_H_CDNA3
TUNED_BV = TUNED_FWD_H.kwargs["BV"]
# The gate reads only BV, so one stock config per BV stands for all of them.
STOCK_BV32_PICK = next(c for c in FWD_H.stock_configs if c.kwargs["BV"] == TUNED_BV)
STOCK_BV64_PICK = next(c for c in FWD_H.stock_configs if c.kwargs["BV"] == 64)
V_DIMS = [32, 64, 96, 128, 192]


def fwd_h_choice(monkeypatch, stock_pick, V: int, num_seq_heads: int):
    """Config chunk_delta_h launches once the stock autotuner picked `stock_pick`."""
    key = ("test",)
    picks = {} if stock_pick is None else {key: stock_pick}
    monkeypatch.setattr(cdna3, "_FWD_H_PICK", picks)
    return cdna3._fwd_h_cdna3_config(V, num_seq_heads, 0, key)


def max_seq_heads_on_tuned(V: int) -> int:
    """Most sequences x heads whose tuned BV=32 grid still fits on the CUs."""
    return num_compute_units(0) // triton.cdiv(V, TUNED_BV)


@pytest.mark.parametrize("V", V_DIMS)
def test_fwd_h_first_call_defers_to_stock_autotuner(V, monkeypatch):
    """Until the stock autotuner has picked for a key, the gate returns None."""
    cu = num_compute_units(0)
    for num_seq_heads in (1, 8, cu, 4 * cu):
        assert fwd_h_choice(monkeypatch, None, V, num_seq_heads) is None


@pytest.mark.parametrize("V", V_DIMS)
def test_fwd_h_bv32_pick_always_takes_tuned(V, monkeypatch):
    """A stock BV=32 pick is replaced by the tuned config at every grid size."""
    cu = num_compute_units(0)
    for num_seq_heads in (1, 8, cu - 1, cu, cu + 1, 4 * cu):
        cfg = fwd_h_choice(monkeypatch, STOCK_BV32_PICK, V, num_seq_heads)
        assert cfg is TUNED_FWD_H


@pytest.mark.parametrize("V", V_DIMS)
def test_fwd_h_bv64_pick_switches_at_the_cu_limit(V, monkeypatch):
    """A stock BV=64 pick is kept once the tuned grid would exceed the CUs."""
    limit = max_seq_heads_on_tuned(V)
    for num_seq_heads in (1, limit - 1, limit):
        cfg = fwd_h_choice(monkeypatch, STOCK_BV64_PICK, V, num_seq_heads)
        assert cfg is TUNED_FWD_H
    for num_seq_heads in (limit + 1, 4 * num_compute_units(0)):
        cfg = fwd_h_choice(monkeypatch, STOCK_BV64_PICK, V, num_seq_heads)
        assert cfg is STOCK_BV64_PICK


@pytest.mark.parametrize("V", [33, 65, 97, 129])
def test_fwd_h_counts_a_partial_v_tile(V, monkeypatch):
    """V=129 needs five BV=32 tiles, so the switch comes earlier than at V=128."""
    limit = max_seq_heads_on_tuned(V)
    assert fwd_h_choice(monkeypatch, STOCK_BV64_PICK, V, limit) is TUNED_FWD_H
    assert fwd_h_choice(monkeypatch, STOCK_BV64_PICK, V, limit + 1) is STOCK_BV64_PICK
