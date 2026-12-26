# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP-SPILL (VLLM_K31_PP_MOE_SPILL), CPU only.

1. The spill plan parser / validator (stage ends, destination stage, errors).
2. The decoder layer's "attn" / "mlp" parts build exactly the stock layer's parameters, split by half, and never
   build the other half's modules (an "mlp" part builds no attention module, so it registers no KV spec), with the
   heavy modules replaced by light fakes.
3. The real KimiDecoderLayer / KimiLinearModel forward code on a toy multi-stage pipeline (fake attention / MLP, a
   torch reference AttnRes with the kernels' BF16 prefix-update semantics) gives bitwise-identical final hidden
   states and PP tensors with and without spills, including block-write owner layers and a stage that both receives
   and sends a spill. The GPU kernels' delta / no-delta equivalence is the GPU gate's job (pp_spill.md s2).
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vllm.models.kimi_k3.nvidia.model as km
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    _model_to_pp_missing_layer_names,
    get_pp_missing_layer_names,
    is_pp_missing_parameter,
)
from vllm.sequence import IntermediateTensors

pytestmark = pytest.mark.cpu_test


def _indices(partition):
    starts = [sum(partition[:r]) for r in range(len(partition))]
    return lambda r: (starts[r], starts[r] + partition[r])


# ---------------------------------------------------------------------------------------------------------- 1. plan
def test_plan_unset_and_empty():
    assert km.k31_pp_moe_spill_plan(None, 93, 4, 12) == {}
    assert km.k31_pp_moe_spill_plan("", 93, 4, 12) == {}
    assert km.k31_pp_moe_spill_plan(" , ", 93, 4, 12, _indices([24, 24, 24, 21])) == {}


def test_plan_served_pp4():
    ix = _indices([24, 24, 24, 21])
    assert km.k31_pp_moe_spill_plan("71:3", 93, 4, 12, ix) == {71: 2}
    assert km.k31_pp_moe_spill_plan("71:3,23:1", 93, 4, 12, ix) == {71: 2, 23: 0}
    assert km.k31_pp_moe_spill_plan("23, 47 ,71", 93, 4, 12, ix) == {23: 0, 47: 1, 71: 2}


@pytest.mark.parametrize(
    "spec,err",
    [
        ("70", ValueError),       # not a stage end
        ("92", ValueError),       # last layer of the final stage
        ("71:2", ValueError),     # destination must be home + 1
        ("71:4", ValueError),
        ("71,71", ValueError),    # duplicate
        ("x", ValueError),
        ("71:y", ValueError),
    ],
)
def test_plan_errors(spec, err):
    with pytest.raises(err):
        km.k31_pp_moe_spill_plan(spec, 93, 4, 12, _indices([24, 24, 24, 21]))


def test_plan_needs_pp_and_attn_res():
    with pytest.raises(ValueError):
        km.k31_pp_moe_spill_plan("23", 93, 1, 12, _indices([93]))
    with pytest.raises(NotImplementedError):
        km.k31_pp_moe_spill_plan("23", 93, 4, None, _indices([24, 24, 24, 21]))


def test_plan_default_partition(monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "24,24,24,21")
    assert km.k31_pp_moe_spill_plan("71:3,23:1", 93, 4, 12) == {71: 2, 23: 0}


# ------------------------------------------------------------------------------------- 2. parameter partition
H = 16


class _FakeLinear(nn.Module):
    def __init__(self, *a, prefix="", **k):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, H))


class _FakeNorm(nn.Module):
    def __init__(self, *a, eps=1e-6, **k):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(H))
        self.variance_epsilon = eps


_BUILT = []


def _fake_mod(kind):
    class _M(nn.Module):
        def __init__(self, *a, prefix="", **k):
            super().__init__()
            _BUILT.append((kind, prefix))
            self.w = nn.Parameter(torch.zeros(2))
            self.o_proj = SimpleNamespace(reduce_results=True)

    _M.__name__ = f"Fake{kind}"
    return _M


def _toy_config(num_layers=12, block=4):
    def is_kda(i):
        return (i + 1) % 4 != 0

    return SimpleNamespace(
        hidden_size=H, is_moe=True, num_experts=8, first_k_dense_replace=1, moe_layer_freq=1,
        is_kda_layer=is_kda, is_dsa_layer=lambda i: not is_kda(i), linear_attn_config={"use_full_rank_gate": True},
        qk_nope_head_dim=8, qk_rope_head_dim=0, v_head_dim=8, kv_lora_rank=8, mla_use_nope=True,
        num_attention_heads=2, q_lora_rank=8, mla_use_output_gate=False, rms_norm_eps=1e-6,
        attn_res_block_size=block, intermediate_size=32, hidden_act="situ", activation_situ_beta=1.0,
        activation_situ_linear_beta=0.0, num_hidden_layers=num_layers,
    )


def _toy_vllm_config():
    return SimpleNamespace(
        cache_config=None, quant_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=2, enable_expert_parallel=True,
                                        tensor_parallel_size=1, data_parallel_size=2),
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
    )


@pytest.fixture
def fake_modules(monkeypatch):
    _BUILT.clear()
    monkeypatch.setattr(km, "KimiK3DeltaAttention", _fake_mod("kda"))
    monkeypatch.setattr(km, "KimiLinearGatedDeltaNetAttention", _fake_mod("gdn"))
    monkeypatch.setattr(km, "KimiK3DSAAttention", _fake_mod("dsa"))
    monkeypatch.setattr(km, "MultiHeadLatentAttention", _fake_mod("mla"))
    monkeypatch.setattr(km, "KimiMoE", _fake_mod("moe"))
    monkeypatch.setattr(km, "KimiMLP", _fake_mod("mlp"))
    monkeypatch.setattr(km, "RMSNorm", _FakeNorm)
    monkeypatch.setattr(km, "ReplicatedLinear", _FakeLinear)
    return _BUILT


ATTN_SIDE = ("self_attn.", "input_layernorm.", "self_attention_res_norm.", "self_attention_res_proj.")
MLP_SIDE = ("block_sparse_moe.", "mlp.", "post_attention_layernorm.", "mlp_res_norm.", "mlp_res_proj.")


@pytest.mark.parametrize("idx", [3, 4, 7])   # DSA owner (stage end of 24,24,..), block-write KDA, DSA
def test_layer_parts_partition_params(fake_modules, idx):
    cfg, vc = _toy_config(), _toy_vllm_config()
    p = f"model.layers.{idx}"
    full = km.KimiDecoderLayer(cfg, vc, p)
    built_full = list(fake_modules)
    fake_modules.clear()
    attn = km.KimiDecoderLayer(cfg, vc, p, k31_part="attn")
    built_attn = list(fake_modules)
    fake_modules.clear()
    mlp = km.KimiDecoderLayer(cfg, vc, p, k31_part="mlp")
    built_mlp = list(fake_modules)

    names = lambda m: {n for n, _ in m.named_parameters()}  # noqa: E731
    nf, na, nm = names(full), names(attn), names(mlp)
    assert na | nm == nf and not (na & nm)
    assert all(n.startswith(ATTN_SIDE) for n in na), na
    assert all(n.startswith(MLP_SIDE) for n in nm), nm
    # module construction: the "mlp" part never builds an attention module (no KV spec); "attn" builds no MoE
    assert [k for k, _ in built_full] == [built_attn[0][0], "moe"]
    assert [k for k, _ in built_attn] == [built_full[0][0]]
    assert [k for k, _ in built_mlp] == ["moe"]

    # checkpoint names of the missing half skip through is_pp_missing_parameter (named relative to the model)
    class _Model(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layers = nn.ModuleList([PPMissingLayer() for _ in range(idx)] + [layer])

    for layer, missing in ((attn, MLP_SIDE), (mlp, ATTN_SIDE)):
        m = _Model(layer)
        _model_to_pp_missing_layer_names.clear()  # keyed by id(), which a dead model's successor reuses
        miss = set(get_pp_missing_layer_names(m))
        assert {f"layers.{idx}.{side}" for side in missing} <= miss, miss
        assert is_pp_missing_parameter(f"layers.{idx}.block_sparse_moe.experts.w13_weight", m) == (layer is attn)
        assert is_pp_missing_parameter(f"layers.{idx}.mlp.shared_experts.gate_up_proj.weight", m) == (layer is attn)
        assert is_pp_missing_parameter(f"layers.{idx}.mlp_res_proj.weight", m) == (layer is attn)
        assert is_pp_missing_parameter(f"layers.{idx}.post_attention_layernorm.weight", m) == (layer is attn)
        assert is_pp_missing_parameter(f"layers.{idx}.self_attn.fused_qkv_a_proj.weight", m) == (layer is mlp)
        assert is_pp_missing_parameter(f"layers.{idx}.input_layernorm.weight", m) == (layer is mlp)
        assert is_pp_missing_parameter(f"layers.{idx}.self_attention_res_proj.weight", m) == (layer is mlp)


# -------------------------------------------------------------------------------------- 3. pipeline bitwise
def _ref_attn_res(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx,
                  eps, output_norm_eps):
    """Torch reference of ops/attn_res.py (kernel semantics: the delta add is rounded to BF16, stored in place, and
    the rounded prefix is what the AttnRes reads)."""
    p = prefix.float()
    if delta is not None:
        p = (p + delta.float()).to(prefix.dtype)
        prefix.copy_(p)
        p = p.float()
    if block_write_idx >= 0:
        blocks[:, block_write_idx].copy_(p.to(blocks.dtype))
    if num_blocks == 0:
        mixed = p
    else:
        src = torch.cat([blocks[:, :num_blocks].float(), p[:, None]], 1)
        w = norm_weight.float() * qk_weight.float()
        rstd = torch.rsqrt((src * src).mean(-1) + eps)
        a = torch.softmax((src * w).sum(-1) * rstd, -1)
        mixed = (a[..., None] * src).sum(1)
    out = mixed
    if output_norm_weight is not None:
        out = mixed * torch.rsqrt((mixed * mixed).mean(-1, keepdim=True) + output_norm_eps) * output_norm_weight.float()
    return out.to(prefix.dtype)


class _Lin(nn.Module):
    def __init__(self, g, scale=0.3):
        super().__init__()
        self.weight = torch.randn(H, H, generator=g) * scale / H ** 0.5

    def forward(self, hidden_states, positions=None):
        return (hidden_states.float() @ self.weight).to(torch.bfloat16)


class _W(nn.Module):
    def __init__(self, g, n=H, row=False):
        super().__init__()
        self.weight = (torch.rand(1, n, generator=g) + 0.5) if row else (torch.rand(n, generator=g) + 0.5)
        self.weight = self.weight.to(torch.bfloat16)
        self.variance_epsilon = 1e-6


def _toy_layer(idx, part, block, g):
    lay = km.KimiDecoderLayer.__new__(km.KimiDecoderLayer)
    nn.Module.__init__(lay)
    lay.hidden_size = H
    lay.layer_idx = idx
    lay.k31_part = part
    lay.use_sequence_parallel = False
    lay.use_attn_res = True
    lay.attn_res_block_size = block
    lay.is_block_write_layer = idx % block == 0
    lay.block_write_idx = idx // block
    lay.prev_valid_blocks = -(-idx // block)
    lay.__dict__["_k31_ar"] = {"pre": False, "post": False}
    # identical weights for every part of a layer: draw them all, keep the half this part owns
    sa, ln, arn, arp = _Lin(g), _W(g), _W(g), _W(g, row=True)
    ml, pln, mrn, mrp = _Lin(g, 0.5), _W(g), _W(g), _W(g, row=True)
    if part != "mlp":
        lay.self_attn, lay.input_layernorm, lay.self_attention_res_norm, lay.self_attention_res_proj = sa, ln, arn, arp
    if part != "attn":
        lay.mlp, lay.post_attention_layernorm, lay.mlp_res_norm, lay.mlp_res_proj = ml, pln, mrn, mrp
    return lay


class _PP:
    def __init__(self, r, n):
        self.rank_in_group, self.world_size = r, n
        self.is_first_rank, self.is_last_rank = r == 0, r == n - 1


def _toy_stage(r, partition, plan, block, seed):
    num_layers = sum(partition)
    start = sum(partition[:r])
    end = start + partition[r]
    spill_out = next((L for L, h in plan.items() if h == r), None)
    spill_in = next((L for L, h in plan.items() if h + 1 == r), None)
    m = km.KimiLinearModel.__new__(km.KimiLinearModel)
    nn.Module.__init__(m)
    m.config = SimpleNamespace(hidden_size=H)
    m.attn_res_block_size, m.use_attn_res, m.use_sequence_parallel = block, True, False
    m.start_layer, m.end_layer = start, end
    m.num_attn_res_blocks = -(-end // block)
    m._k31_spill_plan, m._k31_spill_out, m._k31_spill_in = dict(plan), spill_out, spill_in
    layers = []
    for i in range(num_layers):
        g = torch.Generator().manual_seed(seed * 1000 + i)   # the same weights for layer i on any stage / part
        if start <= i < end:
            layers.append(_toy_layer(i, "attn" if i == spill_out else "full", block, g))
        elif i == spill_in:
            layers.append(_toy_layer(i, "mlp", block, g))
        else:
            layers.append(PPMissingLayer())
    m.layers = nn.ModuleList(layers)
    g = torch.Generator().manual_seed(seed * 1000 + 999)
    m.output_attn_res_norm, m.output_attn_res_proj = _W(g), _W(g, row=True)
    return m


def _run_pipeline(monkeypatch, partition, plan, block=4, T=5, seed=1):
    monkeypatch.setattr(km, "attn_res", _ref_attn_res)
    n = len(partition)
    stages = [_toy_stage(r, partition, plan, block, seed) for r in range(n)]
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(T, H, generator=g) * 2).to(torch.bfloat16)
    pos = torch.arange(T)
    sent = []
    it = None
    for r, st in enumerate(stages):
        monkeypatch.setattr(km, "get_pp_group", lambda r=r: _PP(r, n))
        out = st.forward(None, pos, it, inputs_embeds=x.clone() if r == 0 else None)
        if r < n - 1:
            assert isinstance(out, IntermediateTensors)
            sent.append({k: v.clone() for k, v in out.tensors.items()})
            it = IntermediateTensors({k: v.clone() for k, v in out.tensors.items()})
    return out, sent


CASES = [
    ([4, 4, 4], {3: 0}),            # production shape: DSA owner, block-write receiver layer (4 % 4 == 0)
    ([4, 4, 4], {7: 1}),
    ([4, 4, 4], {3: 0, 7: 1}),      # stage 1 receives and sends
    ([5, 4, 3], {4: 0}),            # block-write OWNER (4 % 4 == 0): the prefix restarts at the attention output
    ([5, 4, 3], {4: 0, 8: 1}),      # both owners block-write
    ([3, 5, 4], {2: 0, 7: 1}),      # non-block-write owner and receiver
    ([4, 1, 7], {3: 0, 4: 1}),      # a one-layer middle stage that receives and sends
    ([6, 6], {5: 0}),
]


@pytest.mark.parametrize("partition,plan", CASES)
def test_pipeline_bitwise(monkeypatch, partition, plan):
    ref, ref_sent = _run_pipeline(monkeypatch, partition, {})
    out, sent = _run_pipeline(monkeypatch, partition, plan)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    for a, b in zip(sent, ref_sent):
        assert a.keys() == b.keys()
        for k in a:   # same PP tensor set and shapes; the values differ only by the pending MoE half
            assert a[k].shape == b[k].shape and a[k].dtype == b[k].dtype
    # stages with no spill crossing their boundary send identical tensors
    for r, (a, b) in enumerate(zip(sent, ref_sent)):
        if r not in plan.values():
            for k in a:
                assert torch.equal(a[k].view(torch.int16), b[k].view(torch.int16)), (r, k)


def test_pipeline_spill_changes_boundary(monkeypatch):
    """Sanity: the spill does move work (the stage-0 -> 1 hidden tensor differs) and an unfolded handoff (skipping
    the boundary add) would NOT be bitwise, so the bitwise result above is not vacuous."""
    _, ref_sent = _run_pipeline(monkeypatch, [4, 4, 4], {})
    _, sent = _run_pipeline(monkeypatch, [4, 4, 4], {3: 0})
    assert not torch.equal(sent[0]["hidden_states"], ref_sent[0]["hidden_states"])
    assert torch.equal(sent[0]["residual"], ref_sent[0]["residual"])


# ------------------------------------------------------------------------------- 4. PP-BAL: re-partition + spills
# PP-BAL: a layer re-partition (VLLM_PP_LAYER_PARTITION) plus MoE spills at any set of
# boundaries is a work placement change only. The final hidden states must equal the stock pipeline's bit for bit at
# a DIFFERENT reference partition (the served 24,24,24,21 with no spill). Toy shapes mirror production at block 3:
# 23 layers, ref 6,6,6,5; target 6,6,5,6 with spills at 5 / 11 / 16 (the 23:1 / 47:2 / 70:3 pattern: the first two
# receivers start on a block-write layer, the third does not).
REPART_CASES = [
    ([6, 6, 6, 5], [6, 6, 5, 6], {5: 0, 11: 1, 16: 2}, 3),   # the PP-BAL target shape
    ([6, 6, 6, 5], [6, 6, 5, 6], {}, 3),                      # whole-layer move only
    ([6, 6, 6, 5], [6, 6, 5, 6], {16: 2}, 3),
    ([6, 6, 6, 5], [6, 6, 6, 5], {5: 0, 11: 1, 17: 2}, 3),    # every boundary of the served partition
    ([6, 6, 6, 5], [5, 7, 5, 6], {4: 0, 11: 1, 16: 2}, 3),    # block-write-free owners, uneven stages
    ([6, 6, 6, 5], [7, 5, 6, 5], {6: 0, 11: 1}, 3),           # a block-write OWNER (6 % 3 == 0)
    ([4, 4, 4], [4, 3, 5], {3: 0, 6: 1}, 4),
    ([4, 4, 4], [3, 5, 4], {2: 0, 7: 1}, 4),
]


@pytest.mark.parametrize("ref_part,part,plan,block", REPART_CASES)
def test_repartition_bitwise(monkeypatch, ref_part, part, plan, block):
    ref, _ = _run_pipeline(monkeypatch, ref_part, {}, block=block, T=7)
    out, _ = _run_pipeline(monkeypatch, part, plan, block=block, T=7)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), (part, plan)


def test_repartition_plan_target():
    """The PP-BAL env pair parses: 24,24,23,22 + 23:1,47:2,70:3 (stage ends 23 / 47 / 70)."""
    ix = _indices([24, 24, 23, 22])
    assert km.k31_pp_moe_spill_plan("23:1,47:2,70:3", 93, 4, 12, ix) == {23: 0, 47: 1, 70: 2}
    with pytest.raises(ValueError):   # 71 is not a stage end at 24,24,23,22
        km.k31_pp_moe_spill_plan("71:3", 93, 4, 12, ix)
