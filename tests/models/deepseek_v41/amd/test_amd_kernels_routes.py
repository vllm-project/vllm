# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route selection and per-call dispatch of DeepSeek-V4.1's amd_kernels routes.

CPU only: these guard the decisions that must agree across ranks or across
the target and draft models, not the kernels."""

import sys
import types

import pytest
import torch

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.config.kernel import AmdKernelsConfig
from vllm.model_executor import amd_kernels_routes
from vllm.models.deepseek_v41.amd import (
    akr_experts,
    akr_indexer,
    akr_mhc,
    akr_moe,
    akr_routes,
    akr_sample,
    akr_warmup,
)
from vllm.models.deepseek_v41.amd.akr_routes import ROUTES
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

ALL = frozenset(ROUTES.names)


@pytest.fixture
def routes(monkeypatch):
    """Resolve the process's routes from a config, as model build does."""
    monkeypatch.setattr(amd_kernels_routes, "available", lambda: True)

    def set_routes(disabled=()):
        ROUTES.reset()
        cfg = VllmConfig(
            kernel_config=KernelConfig(
                amd_kernels=AmdKernelsConfig(disabled_routes=list(disabled))
            )
        )
        with set_current_vllm_config(cfg):
            ROUTES.routes()

    set_routes()
    yield set_routes
    ROUTES.reset()


def test_warmup_switch_stays_out_of_compile_hash():
    on, off = AmdKernelsConfig(), AmdKernelsConfig(prefill_warmup=False)
    assert on.compile_factors() == off.compile_factors()
    assert on.compile_factors() != AmdKernelsConfig(indexer_max_ctx=4).compile_factors()


def test_off_routes_need_no_amd_kernels(monkeypatch):
    """Without the package every route is off, and the per-step entry points
    the model always calls return before importing it."""
    monkeypatch.setitem(sys.modules, "amd_kernels", None)
    amd_kernels_routes.available.cache_clear()
    ROUTES.reset()
    with set_current_vllm_config(VllmConfig()):
        assert ROUTES.routes() == frozenset()
    logits = torch.zeros(1, 6, 8)
    assert (
        akr_sample.markov_chain(None, None, logits, None, None, None, None, logits)
        is None
    )
    ROUTES.reset()
    amd_kernels_routes.available.cache_clear()


def test_prerequisites():
    on = ROUTES.resolve(True, ("wo_a",), True)
    assert "mhc_wo_b" not in on and "wo_b" not in on and "mhc_ffn" in on
    assert "wq_b" not in ROUTES.resolve(True, ("norm_dual",), True)
    assert "mhc_ffn" not in ROUTES.resolve(True, ("shared_expert",), True)
    on = ROUTES.resolve(True, ("mhc_seam",), True)
    assert not {"mhc_wo_b", "mhc_ffn"} & on and "mhc_tail" in on


def test_fused_ep8_branch_follows_the_dp_max(monkeypatch):
    """Every rank must take the same branch: a rank with 3 rows falls back to
    MegaMoE when another rank of its DP group has more than 1024."""
    dp_max = {"rows": 700}
    monkeypatch.setattr(akr_experts, "dp_max_tokens", lambda m: max(m, dp_max["rows"]))
    experts = types.SimpleNamespace(akr=object())
    assert akr_experts.serves(experts, 3)
    dp_max["rows"] = akr_routes.MAX_ROWS + 1
    assert not akr_experts.serves(experts, 3)
    assert not akr_experts.serves(types.SimpleNamespace(akr=None), 3)


def test_shared_expert_plan():
    assert akr_moe.shared_plan(193) is None
    kinds = {m: akr_moe.shared_plan(m) for m in (1, 16, 17, 192)}
    assert kinds == {1: "swiglu", 16: "swiglu", 17: "stock", 192: "stock"}
    codes = {m for m in range(1, 1025) if akr_moe.shared_takes_codes(m)}
    assert codes == set(range(1, 193))


def test_draft_post_load_keeps_the_target_routes(routes):
    """The DSpark draft (128 experts) has no 384-expert layer; its post_load
    must not take the target's routes out (the failure is process-wide)."""
    model = types.SimpleNamespace(modules=lambda: [])
    akr_moe.post_load(model, draft=True)
    akr_experts.post_load(model, draft=True)
    assert ROUTES.failed() == {}
    akr_moe.post_load(model, draft=False)
    assert {"router", "shared_expert"} <= set(ROUTES.failed())
    assert not ROUTES.on("mhc_ffn")


def _model(end=40, replay=None):
    layers = [
        types.SimpleNamespace(
            akr_mhc=types.SimpleNamespace(ready=True), engram=None, mono=None
        )
        for _ in range(end)
    ]
    layers[1].engram = object()
    return types.SimpleNamespace(
        layers=layers,
        end_layer=end,
        use_sequence_parallel=False,
        decoder_replay_layers=replay,
        decoder_replay_start=end if replay is None else 20,
        akr_tail_ready=True,
    )


def test_aux_hidden_state_deferral(routes, monkeypatch):
    monkeypatch.setattr(akr_mhc, "seam_rows_ok", lambda m, with_aux=False: True)
    layer_ids = range(40)
    model = _model()
    assert akr_mhc.defer_aux(model, 37, layer_ids, 192)
    # Engram injects between the post-mix and the seam
    assert not akr_mhc.defer_aux(model, 1, layer_ids, 192)
    # the model tail emits the last one, on decode rows only
    assert akr_mhc.defer_aux(model, 40, layer_ids, 192)
    assert not akr_mhc.defer_aux(model, 40, layer_ids, 2048)
    assert not akr_mhc.defer_aux(_model(replay=object()), 40, layer_ids, 192)
    model.use_sequence_parallel = True
    assert not akr_mhc.defer_aux(model, 37, layer_ids, 192)
    routes(disabled=("mhc_seam",))
    assert not akr_mhc.defer_aux(_model(), 37, layer_ids, 192)


def test_mhc_step_plan_is_consumed_once():
    mhc = akr_mhc.AkrMhc.__new__(akr_mhc.AkrMhc)
    mhc._step = akr_mhc.Step(False, None, False)
    nxt = object()
    mhc.plan_step(want_aux=True, next_layer=nxt, chain_aux=True)
    assert mhc.begin_step() == akr_mhc.Step(True, nxt, True)
    assert mhc.begin_step() == akr_mhc.Step(False, None, False)


def test_prefill_warmup_sizes():
    # one size per AITER GEMM bucket above the captured sizes
    sizes = akr_warmup.gemm_sizes(32768, 1024)
    assert sizes[0] > 1024 and sizes[-1] == 32768
    assert len(sizes) == len(set(sizes)) == 272
    assert akr_warmup.model_sizes(32768, 1024)[0] == 1536
    assert akr_warmup.model_sizes(8192, 1024)[-1] == 8192
    assert akr_warmup.model_sizes(1024, 1024) == []


def test_indexer_route_skip_decode_ends_with_its_call(monkeypatch):
    cls = DeepseekV41ROCMAiterMLAAttention
    op = types.SimpleNamespace(skip_decode=False)
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.akr = object()
    layer.indexer = types.SimpleNamespace(indexer_op=op)
    seen = []

    def dispatch(*args):
        op.skip_decode = True
        return True

    monkeypatch.setattr(akr_indexer, "dispatch", dispatch)
    monkeypatch.setattr(
        cls.__mro__[1],
        "_sparse_indexer_and_attn",
        lambda *args: seen.append(op.skip_decode),
    )
    cls._sparse_indexer_and_attn(layer, None, 0, *[None] * 6)
    assert seen == [True] and not op.skip_decode
