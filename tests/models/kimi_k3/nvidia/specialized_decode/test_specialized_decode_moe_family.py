# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 specialized decode, MoE family on the TP experts path (CPU): the Rubin
experts seam (`moe.rubin_experts`: the Rubin routed-experts kernels, landed with the
MegaMoE backend; without them every Rubin dispatch predicate is False), the
per-device workspace slots and grids, the merged MoE tail tables (upstream's
TAIL_GATE / POLL_NS off Rubin, the Rubin tables on SM107), the SiTU arithmetic every
MoE kernel shares (the Rubin kernels included), dense w2 rows where the Rubin
kernels run, and the folded env knobs. No kernel compiles."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass")

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import (  # noqa: E402
    splitk_situ,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import (  # noqa: E402
    experts,
    experts_runtime,
    prepared,
    rubin_experts,
    shared,
    tail_runtime,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.shapes import (  # noqa: E402
    Unsupported,
)

MOE_DIR = Path(experts.__file__).parent
RUBIN, GB300 = (10, 7), (10, 3)


def _device(monkeypatch, capability, sms):
    props = SimpleNamespace(multi_processor_count=sms)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: props)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)


def test_rubin_experts_present():
    """The Rubin experts modules are in this tree: the seam loads every one of them
    with the names its consumers read."""
    rubin_experts.kernels.cache_clear()
    found = rubin_experts.kernels()
    assert found is not None and rubin_experts.available()
    for name in rubin_experts.MODULES:
        assert (MOE_DIR / f"{name}.py").exists()
    rubin16, rubin64 = found.experts_rubin, found.experts_rubin64
    for attr in ("RubinExpertsKernel", "ImagePlanKernel", "image_chunk",
                 "count_image", "ROUTE_IDS", "ROUTE_WORDS", "HOME_RUN",
                 "HOME_SHIFT", "W2_PITCH", "generation_bytes", "peers_bytes",
                 "peers_offset"):  # fmt: skip
        assert hasattr(rubin16, attr), attr
    for attr in ("RubinGroupedExpertsKernel", "IDS_WORDS", "CENSUS_BYTES"):
        assert hasattr(rubin64, attr), attr
    assert hasattr(found.experts_wide, "RubinWideExpertsKernel")
    assert hasattr(found.experts_wide, "WidePlanKernel")
    assert hasattr(found.experts_wide, "WIDE_MAX")
    assert hasattr(found.experts_vw, "RubinVWExpertsKernel")
    assert rubin16.W2_PITCH == 96  # dense w2 rows (`experts_runtime.DENSE_W2`)


def test_rubin_experts_seam_refuses_by_name_when_absent(monkeypatch):
    """Without the modules the seam reports them absent and refuses by name, without
    importing anything that is missing."""
    rubin_experts.kernels.cache_clear()
    monkeypatch.setattr(rubin_experts, "MODULES", ("experts_not_in_this_tree",))
    try:
        assert rubin_experts.kernels() is None
        assert not rubin_experts.available()
        with pytest.raises(Unsupported, match="Rubin experts"):
            rubin_experts.require("a test")
    finally:
        rubin_experts.kernels.cache_clear()


def test_rubin_kernels_share_the_generic_situ_and_fc2_walk():
    """The Rubin kernels take the three SiTU scalars of every experts kernel (the
    dev branch's five-operand `primitives.situ`: bitwise the generic
    `ExpertsKernel`'s hidden activations) and keep the development branch's FC2 walk (no static walk);
    the runtime passes the same scalars to every launch."""
    found = rubin_experts.kernels()
    for name in rubin_experts.MODULES:
        source = (MOE_DIR / f"{name}.py").read_text()
        assert "scalars[:4]" not in source and "scalars[4:" not in source, name
        assert "hstamps" not in source, name
    assert "static=False" in inspect.getsource(found.experts_rubin.RubinExpertsKernel)
    assert "static=False" in inspect.getsource(
        found.experts_rubin64.RubinGroupedExpertsKernel
    )
    assert "rubin_scalars" not in inspect.getsource(experts_runtime)


def test_dense_w2_where_the_rubin_kernels_run(monkeypatch):
    """Dense w2 rows (`DENSE_W2`, formerly K31EX_W2_DENSE=1) on cc 10.7 TP16 with the
    Rubin experts kernels only."""
    monkeypatch.setattr(rubin_experts, "available", lambda: True)
    _device(monkeypatch, RUBIN, 212)
    assert experts_runtime.dense_w2_wanted(16, 0)
    assert not experts_runtime.dense_w2_wanted(8, 0)
    _device(monkeypatch, GB300, 152)
    assert not experts_runtime.dense_w2_wanted(16, 0)
    _device(monkeypatch, RUBIN, 212)
    monkeypatch.setattr(rubin_experts, "available", lambda: False)
    assert not experts_runtime.dense_w2_wanted(16, 0)


def test_rubin_predicates_off_without_the_kernels(monkeypatch):
    """On a Rubin part (cc 10.7, 212 SMs) without the Rubin experts kernels, every
    batch runs the generic `ExpertsKernel` (and wide rows the stock experts)."""
    _device(monkeypatch, RUBIN, 212)
    monkeypatch.setattr(rubin_experts, "available", lambda: False)
    for batch in (1, 8, 16, 64):
        assert not experts_runtime.rubin(16, batch, 0)
        assert not experts_runtime.rubin64(16, batch, 0)
        assert not experts_runtime.polled(16, batch, 0)
    assert not prepared.wide_experts_batch(128, 16)


def test_rubin_predicates_follow_the_tables_with_the_kernels(monkeypatch):
    """With the kernels present, the Rubin tables select their batches on SM107 only
    (the seam is the only switch)."""
    monkeypatch.setattr(rubin_experts, "available", lambda: True)
    _device(monkeypatch, RUBIN, 212)
    assert experts_runtime.rubin(16, 8, 0) and experts_runtime.polled(16, 8, 0)
    assert experts_runtime.rubin64(16, 64, 0)
    assert not experts_runtime.rubin(8, 8, 0)
    assert prepared.wide_experts_batch(128, 16)
    assert not prepared.wide_experts_batch(128, 8)  # no TP8 wide engine
    _device(monkeypatch, GB300, 152)
    assert not experts_runtime.rubin(16, 8, 0)
    assert not experts_runtime.rubin64(16, 64, 0)


@pytest.mark.parametrize("sms,slots", [(148, 160), (152, 160), (212, 224)])
def test_workspace_slots(monkeypatch, sms, slots):
    """160 per-CTA workspace entries up to 160 SMs (the upstream layout, unchanged on
    GB300); larger parts round their SM count up to a multiple of 32."""
    _device(monkeypatch, GB300, sms)
    assert experts_runtime.workspace_slots(0) == slots
    geometry = experts.ExpertsGeometry(16, slots=160)
    assert geometry.workspace_bytes == experts.ExpertsGeometry(16).workspace_bytes
    wider = experts.ExpertsGeometry(16, slots=224)
    assert wider.workspace_bytes > geometry.workspace_bytes


def test_experts_grid_fits_its_slots():
    """`ExpertsKernel` CTAs past the grid advance the remaining slots' counters, at
    most one each: the slots cover the grid and at most twice it."""
    with pytest.raises(AssertionError):
        experts.ExpertsKernel(16, 8, 896, 212, slots=160)


def test_grids(monkeypatch):
    """152-SM parts keep upstream's grids (TP16 B8 on 144 CTAs beside the shared
    expert); 212-SM parts span every SM from B5 (TP16) and B2-4 run on 192 CTAs; wide
    rows run one CTA per SM up to WIDE_GRID."""
    _device(monkeypatch, GB300, 152)
    grid, table = experts_runtime.grids(16, 0)
    assert grid == 152 and table[8] == 144 and table[65] == 152
    grid, table = experts_runtime.grids(8, 0)
    assert grid == 136 and table[5] == 128 and table[16] == 152
    assert not experts_runtime.every_sm(16, 8, 0)
    _device(monkeypatch, RUBIN, 212)
    grid, table = experts_runtime.grids(16, 0)
    assert grid == 212 and table[2] == 192 and table[65] == experts_runtime.WIDE_GRID
    assert experts_runtime.every_sm(16, 8, 0)
    assert not experts_runtime.every_sm(16, 3, 0)


def test_wide_chunks():
    """Rubin wide rows above WIDE_MAX run equal launches of whole 64-row blocks."""
    assert experts_runtime.wide_chunks(700) == ((0, 700),)
    chunks = experts_runtime.wide_chunks(1536)
    assert [n for _, n in chunks] == [768, 768]
    assert all(start % 64 == 0 for start, _ in experts_runtime.wide_chunks(1000))
    assert sum(n for _, n in experts_runtime.wide_chunks(1000)) == 1000


def test_tail_tables_off_rubin(monkeypatch):
    """Off Rubin the MoE tail keeps upstream's thresholds and its (TP, DCP)-keyed
    front gate and poll backoff."""
    _device(monkeypatch, GB300, 152)
    assert not tail_runtime.published(16, 8, 0) and tail_runtime.published(16, 9, 0)
    assert tail_runtime.published(8, 5, 0)
    assert tail_runtime.front_gate(16, 16, 6, 0)
    assert not tail_runtime.front_gate(16, 1, 6, 0)
    assert tail_runtime.front_poll_ns(16, 16, 6, 0) == 0
    assert not tail_runtime.experts_push(16, 8, 0)
    assert 64 in tail_runtime.twoshot_batches(16, 0)


def test_tail_tables_on_rubin(monkeypatch):
    """On Rubin the experts publish from TP16 B5 (RUBIN_PUBLISH) and push the shared
    rows where their grid spans every SM."""
    _device(monkeypatch, RUBIN, 212)
    assert tail_runtime.published(16, 5, 0)
    assert tail_runtime.experts_push(16, 8, 0)
    assert not tail_runtime.front_gate(16, 16, 6, 0)  # published: no front tail


def test_shared_situ_is_the_dev_branch_arithmetic():
    """Every MoE SiTU (routing's SiTU role, the fused shared expert, the dense MLP,
    the split-K gate/up epilogue) is the dev branch's `shared.situ`
    arithmetic, so batches that switch kernels keep bitwise-identical h, equal to
    the dev branch's."""
    assert splitk_situ.situ is shared.situ
    for name in ("dense.py", "front.py", "front_tmem.py", "shared.py"):
        text = (MOE_DIR / name).read_text()
        assert "situ_and_mul" not in text, name
    for name in ("dense.py", "front_tmem.py"):
        assert "from .shared import situ" in (MOE_DIR / name).read_text(), name


def _called_names(path):
    tree = ast.parse(path.read_text())
    return {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


def test_small_batch_is_the_dev_branch_arithmetic():
    """The small-batch chains (TP16 B1/B2 front, TP8 B1 front, shared SiTU tables
    and cluster experts) keep the dev branch's arithmetic: the TP16
    front's exact sigmoid, plain bias add, IEEE-divide renorm then scale, and its
    `shared_situ` (exact exp, FP64 reciprocal, precise tanh) with the four SiTU
    scalars (beta, 1 / beta, linear_beta, FP64 1 / linear_beta); the TP8 tables'
    IEEE divides, exact sigmoid and precise tanh; the TP8 experts' floored E8M0
    scale. Not upstream's approximate routing / SiTU forms."""
    small = MOE_DIR / "small_batch"
    front16 = _called_names(small / "front_tp16.py")
    assert {"sigmoid", "div_rn", "shared_situ"} <= front16
    approximate = {"routing_sigmoid", "routing_weight", "routing_add", "situ_and_mul"}
    assert not front16 & approximate
    front8 = _called_names(small / "front_tp8.py")
    assert {"sigmoid", "div_rn"} <= front8
    assert not front8 & {"situ_gate", "situ_up", "mul_rn", "situ_and_mul"}
    chain = (small / "chain.py").read_text()
    assert "(Float32,) * 4 + (Float64,)" in chain
    assert "Float64(1 / lb)" in chain
    floored = (small / "experts.py").read_text().count("), True)")
    assert floored == 3  # ClusterExpertsTP8 (D small_batch/experts.py:519-530)
    persistent = (MOE_DIR / "experts.py").read_text()
    assert "floor=self.tp == 8" in persistent


def test_no_env_reads_in_moe_family():
    """No MoE decode kernel or table reads an environment variable: the bench knobs
    (K31CH_*, K31E2_*, K31PL_SHARED_EARLY, K31EX_W2_DENSE) are folded into tables
    with their served defaults. (The stock router's own vLLM flags are read through
    `vllm.envs` in `prepared.stock_router`.)"""
    for path in sorted(MOE_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
                pytest.fail(f"{path.name}:{node.lineno} reads the environment")


def test_folded_env_defaults():
    """The folded switches' served Rubin values (`tuning.FOLDS`, `tuning.VERSION`):
    each is reached only on Rubin (Rubin-only kernels, SM-count or capability-gated
    tables); the switches no served render set keep their defaults."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import (
        batch_table,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import (
        front,
        front_rows,
    )

    wide = batch_table(front.FRONT_TMEM_WIDE[288])
    assert all(wide.get(b) == 1 for b in range(16, 65))  # + K31CH_FRONT_TMEM 33-63
    assert dict(batch_table(front.WS_XPOLL_WIDE[288])) == {8: 1}
    assert front.ROUTE_LANDED_WIDE[288] == ""  # not served
    assert dict(batch_table(experts_runtime.POLLED64[16])) == {
        b: 1 for b in range(9, 64)
    }
    assert experts_runtime.EX8_GRAIN == 4 and experts_runtime.EX8_EARLY_IDS is True
    assert dict(batch_table(tail_runtime.RUBIN_TAIL_REARM[16])) == {
        b: 2 for b in range(9, 17)
    }
    poll = batch_table(tail_runtime.RUBIN_WAVE_POLL[16])
    assert all(poll.get(b) == 1 for b in range(5, 129))  # + K31CH_WAVE_POLL 9-32
    release = dict(prepared.POLL64_RELEASE)
    assert release == {
        **{b: 2 for b in range(9, 17)},
        **{b: 1 for b in range(17, 33)},
        **{b: 2 for b in range(33, 64)},
    }
    rubin = batch_table(front_rows.RUBIN_SHARED_EARLY_ROWS["*"])
    assert all(rubin.get(b) == 3 for b in range(97, 257))  # + K31PL_SHARED_EARLY
    stock = batch_table(front_rows.SHARED_EARLY_ROWS["*"])
    assert stock.get(97) == 1 and stock.get(129) == 3


def test_shared_early_rows_by_device(monkeypatch):
    """The served 97-128 rows value 3 applies on Rubin only."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import front_rows
    from vllm.models.kimi_k3.nvidia.specialized_decode.shapes import Shape

    _device(monkeypatch, RUBIN, 212)
    assert front_rows.shared_early(Shape(100, 4), "cuda:0") == 3
    _device(monkeypatch, GB300, 152)
    assert front_rows.shared_early(Shape(100, 4), "cuda:0") == 1
    assert front_rows.shared_early(Shape(200, 4), "cuda:0") == 3
    assert front_rows.shared_early(Shape(64, 4), "cuda:0") == 0
