# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM Loop weight updates keep the tensors captured CUDA graphs read.

A weight update (direct reload) writes the checkpoint tensors in place and
reruns post-load processing (PWAL); captured graphs keep reading the addresses
they captured. Every tensor PWAL derives from the weights must therefore be
rewritten in place, never replaced.
"""

import pytest
import torch
import torch.nn as nn

HEADS, NOPE, V, RANK = 2, 192, 128, 512
N = HEADS * (NOPE + V)


def _scales(gen: torch.Generator, fmt: str) -> torch.Tensor:
    """Power-of-two 128 x 128 block scales (exact in BF16): FP32 blocks, or
    DeepGEMM's packed UE8M0 rows (int32 [N, RANK / 512], byte g % 4 of column
    g // 4 holds K group g, the same over the 128 rows of a block)."""
    exp = torch.randint(118, 124, (N // 128, RANK // 128), generator=gen)
    if fmt == "f32":
        return (exp.to(torch.int32) << 23).view(torch.float32)
    rows = exp.repeat_interleave(128, 0)
    packed = torch.zeros(N, RANK // 512, dtype=torch.int64)
    for g in range(RANK // 128):
        packed[:, g // 4] |= rows[:, g] << (g % 4 * 8)
    return packed.to(torch.int32)


def _fp8_weights(seed: int, fmt: str, device: str):
    gen = torch.Generator().manual_seed(seed)
    w = (torch.randn(N, RANK, generator=gen) * 4).to(torch.float8_e4m3fn)
    return w.to(device), _scales(gen, fmt).to(device)


def _attention(monkeypatch, fmt: str, device: str):
    """A GlmLoopAttention with an FP8 `kv_b_proj`; the stock MLA processing
    is reduced to its weight steps (dequantize `kv_b_proj`, then
    `replace_parameter` the `W_UV`/`W_UK_T` views of it)."""
    from vllm.model_executor.utils import replace_parameter
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.glm_loop.nvidia import attention
    from vllm.models.glm_loop.nvidia.ops import gemv

    def stock(self):
        w, s = self.kv_b_proj.weight, self.kv_b_proj.weight_scale
        blocks = gemv.block_scales(s, N, RANK)
        dq = w.float() * blocks.repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)
        kv_b = dq.bfloat16().T.view(RANK, HEADS, NOPE + V)
        replace_parameter(self, "W_UV", kv_b[..., NOPE:].transpose(0, 1))
        replace_parameter(self, "W_UK_T", kv_b[..., :NOPE].permute(1, 2, 0))

    monkeypatch.setattr(DeepseekV32Attention, "process_weights_after_loading", stock)
    monkeypatch.setattr(
        gemv, "_deep_gemm_weight", lambda linear: (linear.weight, linear.weight_scale)
    )
    layer = attention.GlmLoopAttention.__new__(attention.GlmLoopAttention)
    nn.Module.__init__(layer)
    kv_b_proj = nn.Module()
    w, s = _fp8_weights(0, fmt, device)
    kv_b_proj.weight = nn.Parameter(w, requires_grad=False)
    kv_b_proj.weight_scale = nn.Parameter(s, requires_grad=False)
    layer.kv_b_proj = kv_b_proj
    layer.num_local_heads, layer.qk_nope_head_dim, layer.v_head_dim = HEADS, NOPE, V
    layer.kv_lora_rank = RANK
    return layer


def _derived(layer) -> dict[str, torch.Tensor]:
    """The tensors PWAL derives from `kv_b_proj` that captured graphs read."""
    out = {"W_UK_T": layer.W_UK_T, "W_UV": layer.W_UV}
    heads = layer.kv_b_proj.__dict__["_glm_loop_fp8_heads"]
    for name in ("uk", "uv", "uk_scale", "uv_scale"):
        out[f"fp8_heads.{name}"] = getattr(heads, name)
    return out


def _fresh(monkeypatch, seed: int, fmt: str, device: str) -> dict[str, torch.Tensor]:
    """What a cold start with the updated weights derives."""
    layer = _attention(monkeypatch, fmt, device)
    w, s = _fp8_weights(seed, fmt, device)
    layer.kv_b_proj.weight.data.copy_(w)
    layer.kv_b_proj.weight_scale.data.copy_(s)
    layer.process_weights_after_loading()
    return {k: t.clone() for k, t in _derived(layer).items()}


@pytest.mark.parametrize("fmt", ["f32", "ue8m0"])
@pytest.mark.parametrize("shared", [False, True], ids=["one-layer", "shared-kv-b"])
def test_update_rewrites_head_weights_in_place(monkeypatch, fmt, shared):
    """Two updates keep every storage captured graphs read and match a cold
    start. `shared-kv-b`: a later-cycle layer shares the source layer's
    `kv_b_proj` (and its FP8 head weights) but derives its own `W_UK_T`/`W_UV`."""
    layers = [_attention(monkeypatch, fmt, "cpu")]
    if shared:
        layers.append(_attention(monkeypatch, fmt, "cpu"))
        layers[1].kv_b_proj = layers[0].kv_b_proj
    for layer in layers:
        layer.process_weights_after_loading()
    before = [_derived(layer) for layer in layers]
    ptrs = [{k: (t.data_ptr(), t.stride()) for k, t in d.items()} for d in before]
    # the storages a captured graph still reads (not the Parameter objects,
    # whose rebinding would free them for the allocator to hand back)
    held = [t.data for d in before for t in d.values()]
    for seed in (1, 2):
        w, s = _fp8_weights(seed, fmt, "cpu")
        layers[0].kv_b_proj.weight.data.copy_(w)
        layers[0].kv_b_proj.weight_scale.data.copy_(s)
        for layer in layers:
            layer.process_weights_after_loading()
    want = _fresh(monkeypatch, 2, fmt, "cpu")
    for layer, ptr in zip(layers, ptrs, strict=True):
        after = _derived(layer)
        moved = [k for k, t in after.items() if (t.data_ptr(), t.stride()) != ptr[k]]
        assert not moved, f"replaced instead of rewritten: {moved}"
        stale = [k for k in want if not torch.equal(after[k], want[k])]
        assert not stale, f"differ from a cold start with the same weights: {stale}"
    del held


K = 1024


def _ue8m0(seed: int) -> torch.Tensor:
    """DeepGEMM's packed UE8M0 scales of a [K, K] weight (int32 [K, K / 512])."""
    gen = torch.Generator().manual_seed(seed)
    exponents = torch.randint(100, 127, (K // 128, K // 128), generator=gen)
    groups = exponents.repeat_interleave(128, 0).to(torch.int32).view(K, K // 512, 4)
    shifts = torch.arange(4, dtype=torch.int32) * 8
    return (groups << shifts).sum(-1, dtype=torch.int32)


class _Mega:
    """Stands in for a MegaExperts or MegaMx plan; counts its reruns."""

    def __init__(self):
        self.processed = 0

    def process_weights_after_loading(self):
        self.processed += 1


def _lm_with_plans():
    """A GLM Loop LM whose linears and MoE hold plan slots, as `gemv.use` and
    `gemv.add_plan` leave them at construction."""
    from vllm.models.glm_loop.nvidia.model import GlmLoopForCausalLM
    from vllm.models.glm_loop.nvidia.ops import gemv

    lm = GlmLoopForCausalLM.__new__(GlmLoopForCausalLM)
    nn.Module.__init__(lm)
    lm.model = nn.Module()
    linears = []
    weight = torch.zeros(K, K, dtype=torch.float8_e4m3fn)
    for _ in range(3):
        linear = nn.Module()
        linear.weight_scale_inv = nn.Parameter(_ue8m0(0), requires_grad=False)
        scale = linear.weight_scale_inv.data
        linear.__dict__["_glm_loop_gemv"] = gemv.PlanSlot(
            lambda scale=scale: gemv.Fp8Gemv(weight, scale)
        )
        linears.append(linear)
    moe, other = nn.Module(), nn.Module()
    mega = _Mega()
    # The MoE plan is built after the linears' (it reuses their GEMVs).
    gemv.add_plan(moe, lambda: (linears[0].__dict__["_glm_loop_gemv"].plan, mega)[1])
    gemv.add_plan(other, lambda: None)  # a layer the kernels do not support
    lm.model.layers = nn.ModuleList([moe, *linears, other])
    return lm, linears, mega


def test_update_rederives_plan_scales_in_place():
    """The hook builds every plan on the first load and, on each update,
    rewrites their FP32 scales where captured graphs read them."""
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.models.glm_loop.nvidia.ops.gemv import block_scales

    lm, linears, mega = _lm_with_plans()
    finalize_model_weights(lm)  # cold start
    plans = [linear.__dict__["_glm_loop_gemv"].plan for linear in linears]
    assert all(plan is not None for plan in plans) and mega.processed == 0
    ptrs = [plan.scale.data_ptr() for plan in plans]
    for seed in (1, 2):
        for linear in linears:
            linear.weight_scale_inv.data.copy_(_ue8m0(seed))
        finalize_model_weights(lm)  # the post-load hooks of every update
    for plan, linear in zip(plans, linears, strict=True):
        assert torch.equal(plan.scale, block_scales(linear.weight_scale_inv, K, K))
    assert [linear.__dict__["_glm_loop_gemv"].plan for linear in linears] == plans
    assert [plan.scale.data_ptr() for plan in plans] == ptrs
    assert mega.processed == 2


def test_forward_does_not_build_plans(monkeypatch):
    """Plans are built only in post-load processing: a forward before it
    takes the stock path."""
    from vllm.models.glm_loop.nvidia.ops import gemv

    def build(layer):
        raise AssertionError("a plan was built in the forward")

    monkeypatch.setattr(gemv, "_deep_gemm_weight", build)
    layer = nn.Module()
    layer.forward = lambda x: (x * 2,)
    gemv.use(layer, "linear", "prequant")
    x = torch.ones(1, 8)
    assert torch.equal(gemv.linear(layer, x), x * 2)


def test_mega_experts_rederive_keeps_addresses(monkeypatch):
    """Through the real constructor (its kernels and tensor maps stubbed): a
    contiguous scale is used as is, a strided one is copied; post-load
    processing rewrites the copy in place and refuses moved weights (the maps
    address them)."""
    from vllm.models.glm_loop.nvidia.ops import mega_moe

    monkeypatch.setattr(mega_moe, "_weight_map", lambda w, rows: torch.zeros(1))
    monkeypatch.setattr(mega_moe, "_logical_rows", lambda n, d: torch.zeros(n))
    monkeypatch.setattr(mega_moe, "_MegaKernel", lambda **kwargs: None)
    experts, nk1, n1 = 2, 1, 256
    w13 = torch.zeros(experts, nk1, n1, 8, dtype=torch.uint8)
    w2 = torch.zeros(experts, 1, 128, 8, dtype=torch.uint8)
    s13 = torch.ones(experts, 3, 4).transpose(1, 2)  # strided: copied
    s2 = torch.ones(experts, 4)  # contiguous: used as is
    mega = mega_moe.MegaExperts(w13, s13, w2, s2, 2, float("inf"), 1.0, True)
    assert mega.w13_scale is not s13 and mega.w2_scale is s2
    held = mega.w13_scale
    s13.fill_(3)
    s2.fill_(5)
    mega.process_weights_after_loading()
    assert mega.w13_scale is held and torch.equal(held, s13)
    assert mega.w2_scale is s2
    mega.w13 = torch.zeros_like(mega.w13)
    with pytest.raises(RuntimeError, match="moved"):
        mega.process_weights_after_loading()


def _mega_mx(monkeypatch, w13_sf, w2_sf, bias):
    """A specialized-decode MegaMx through its real constructor, its kernel
    checks and tensor maps stubbed (CPU)."""
    from vllm.models.glm_loop.nvidia.ops import mega_moe_mx

    monkeypatch.setattr(mega_moe_mx, "supported", lambda *args: True)
    monkeypatch.setattr(mega_moe_mx, "_layout_matches", lambda: True)
    monkeypatch.setattr(
        mega_moe_mx, "_shuffled_rows", lambda n: torch.zeros(mega_moe_mx.TILE)
    )
    monkeypatch.setattr(mega_moe_mx, "_weight_map", lambda w: torch.zeros(1))
    monkeypatch.setattr(
        mega_moe_mx, "_token_maps", lambda w, counts: torch.zeros(len(counts), 128)
    )
    w13 = torch.zeros(2, 8, dtype=torch.uint8)
    w2 = torch.zeros(2, 8, dtype=torch.uint8)
    return mega_moe_mx.MegaMx(w13, w13_sf, w2, w2_sf, bias, scale=1.0)


def test_mega_mx_rederive_keeps_addresses(monkeypatch):
    """The specialized decode's one-kernel MoE keeps an FP32 copy of the
    router's correction bias and flattened scale views; an update must
    rewrite the copies in place and refuse moved weights (tensor maps)."""
    from vllm.models.glm_loop.nvidia.ops import mega_moe_mx

    experts = mega_moe_mx.EXPERTS
    w13_sf = torch.zeros(4, 3, dtype=torch.uint8).t()  # strided: copied
    w2_sf = torch.zeros(4, 3, dtype=torch.uint8)  # contiguous: a view
    bias = torch.zeros(experts, dtype=torch.bfloat16)  # copied to FP32
    mega = _mega_mx(monkeypatch, w13_sf, w2_sf, bias)
    held = (mega.w13_sf, mega.w2_sf, mega.bias)
    ptrs = [t.data_ptr() for t in held]
    assert mega.w2_sf.data_ptr() == w2_sf.data_ptr()
    w13_sf.fill_(3)
    w2_sf.fill_(5)
    bias.fill_(0.25)
    mega.process_weights_after_loading()
    assert [t.data_ptr() for t in (mega.w13_sf, mega.w2_sf, mega.bias)] == ptrs
    assert torch.equal(mega.w13_sf, w13_sf.reshape(-1))
    assert torch.equal(mega.w2_sf, w2_sf.reshape(-1))
    assert torch.equal(mega.bias, bias.float())
    mega.w13 = torch.zeros_like(mega.w13)
    with pytest.raises(RuntimeError, match="moved"):
        mega.process_weights_after_loading()


def test_mega_mx_warmup_under_the_loaders_default_dtype(monkeypatch):
    """The model loader runs the post-load hooks, which build and warm up
    MegaMx, under the model's default dtype (BF16). The warmup must still
    hand `__call__` FP32 logits at every token count (its input checks run;
    the kernels are stubbed)."""
    from vllm.models.glm_loop.nvidia.ops import mega_moe_mx
    from vllm.utils.torch_utils import set_default_torch_dtype

    experts = mega_moe_mx.EXPERTS
    mega = _mega_mx(
        monkeypatch,
        torch.zeros(4, 3, dtype=torch.uint8),
        torch.zeros(4, 3, dtype=torch.uint8),
        torch.zeros(experts, dtype=torch.bfloat16),
    )
    launched = []

    class _Compiled(dict):
        def __contains__(self, key):
            return True

        def __getitem__(self, key):
            return lambda *args: launched.append((key, args[-7].dtype))

    monkeypatch.setattr(mega_moe_mx, "_compiled", _Compiled())
    monkeypatch.setattr(mega_moe_mx, "to_cute", lambda t, align: t)
    monkeypatch.setattr(mega_moe_mx, "stream", lambda device: None)
    with set_default_torch_dtype(torch.bfloat16):
        mega.warmup()
    assert [key for key, _ in launched] == [
        mega._key(t) for t in range(1, mega.MAX_TOKENS + 1)
    ]
    assert {dtype for _, dtype in launched} == {torch.float32}


def _moe():
    moe, gate = nn.Module(), nn.Module()
    gate.LL_BF16_MAX_TOKENS = 0
    moe.gate = gate
    moe.shared_experts = nn.Module()
    moe.shared_experts.gate_up_proj = nn.Module()
    moe.shared_experts.down_proj = nn.Module()
    return moe


@pytest.mark.parametrize(
    "installer,kinds",
    [
        ("moe.install_mega_moe", ({"linear", "prequant"}, {"silu_down"})),
        ("moe.shared_expert_gemv", ({"linear"}, {"linear"})),
        ("specialized_decode.boundary.install_moe", ({"prequant"}, set())),
    ],
    ids=["mega", "shared-expert", "specialized-decode"],
)
def test_installers_register_the_gemvs_their_forward_calls(
    installer, kinds, default_vllm_config
):
    """Each installer registers the GEMV kinds its forward calls on the shared
    expert, so the post-load hook builds them (else: the stock path forever)."""
    import importlib

    module, name = installer.rsplit(".", 1)
    install = getattr(
        importlib.import_module(f"vllm.models.glm_loop.nvidia.{module}"), name
    )
    moe = _moe()
    install(moe)
    shared = moe.shared_experts
    for layer, want in zip((shared.gate_up_proj, shared.down_proj), kinds, strict=True):
        slot = layer.__dict__.get("_glm_loop_gemv")
        assert (slot.kinds if slot is not None else set()) == want


GATES = [f"loop_region_gate_1_{c}.{p}" for c in range(2) for p in ("weight", "bias")]
OTHERS = ["model.norm.weight", "model.layers.0.self_attn.kv_b_proj.weight"]


def _lm(monkeypatch):
    """A GLM Loop LM whose stock DSA loader accepts every tensor."""
    from types import SimpleNamespace

    from vllm.models.glm_loop.nvidia.model import GlmLoopForCausalLM

    monkeypatch.setattr(
        GlmLoopForCausalLM.__mro__[1],
        "load_weights",
        lambda self, weights: {name for name, _ in weights},
    )
    lm = GlmLoopForCausalLM.__new__(GlmLoopForCausalLM)
    nn.Module.__init__(lm)
    lm.quant_config = None
    lm.model = nn.Module()
    lm.model.loop_layout = SimpleNamespace(
        cycles=2, physical_layers=4, first_loop_end=4, coda_shift=0
    )
    lm.model.remote_sources = {}
    return lm


def _load(lm, chunks: list[list[str]]) -> None:
    """One load or weight update in several `load_weights` calls (a bucketed
    transfer), then the post-load hooks."""
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    for chunk in chunks:
        lm.load_weights([(name, torch.zeros(1)) for name in chunk])
    finalize_model_weights(lm)


@pytest.mark.parametrize(
    "chunks,missing",
    [
        ([GATES + OTHERS], False),
        ([GATES[:2] + OTHERS[:1], GATES[2:] + OTHERS[1:]], False),
        ([OTHERS, GATES], False),
        ([OTHERS + GATES[1:]], True),
        ([OTHERS, GATES[:3]], True),
    ],
    ids=[
        "one-call",
        "gates-split",
        "gates-last",
        "missing-one-call",
        "missing-chunked",
    ],
)
def test_damp_gates_checked_once_per_update(monkeypatch, chunks, missing):
    """The check spans every `load_weights` call of one update (a bucketed
    transfer); each update is checked on its own."""
    lm = _lm(monkeypatch)
    _load(lm, [GATES + OTHERS])
    if missing:
        with pytest.raises(RuntimeError, match="missing damp gates"):
            _load(lm, chunks)
    else:
        _load(lm, chunks)
    _load(lm, [GATES + OTHERS])


def test_direct_reload_lifecycle(monkeypatch):
    """Cold start and a chunked weight update through the direct reload
    lifecycle (record, begin, load, finish): the attention head weights and a
    few-token plan keep their storages and take the new values."""
    from types import SimpleNamespace

    import vllm.envs as envs
    from vllm.model_executor.model_loader.reload import finish_reload, start_reload
    from vllm.model_executor.model_loader.reload.direct import track_loaded_params
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.glm_loop.nvidia.ops.gemv import Fp8Gemv, PlanSlot, block_scales

    monkeypatch.setattr(envs, "VLLM_RELOAD_MODE", "direct")
    lm = _lm(monkeypatch)
    slot, linear = nn.Module(), nn.Module()
    slot.self_attn = _attention(monkeypatch, "ue8m0", "cpu")
    linear.weight_scale_inv = nn.Parameter(_ue8m0(0), requires_grad=False)
    lm.model.layers = nn.ModuleList([slot, linear])
    config = SimpleNamespace(
        dtype=torch.bfloat16,
        quantization=None,
        word_embeddings_untied_by_checkpoint=False,
        sleep_preserve_parameter_names=(),
    )
    names = GATES + OTHERS
    weight = torch.zeros(K, K, dtype=torch.float8_e4m3fn)
    linear.__dict__["_glm_loop_gemv"] = PlanSlot(
        lambda: Fp8Gemv(weight, linear.weight_scale_inv.data)
    )
    track_loaded_params(lm)
    lm.load_weights([(name, torch.zeros(1)) for name in names])
    process_weights_after_loading(lm, config, torch.device("cpu"))
    plan = linear.__dict__["_glm_loop_gemv"].plan
    attn = slot.self_attn
    before = _derived(attn)
    ptrs = {k: t.data_ptr() for k, t in before.items()}
    held = [t.data for t in before.values()]
    scale_ptr = plan.scale.data_ptr()

    start_reload(lm)
    lm.load_weights([(name, torch.zeros(1)) for name in GATES[:2] + OTHERS[:1]])
    w, s = _fp8_weights(1, "ue8m0", "cpu")
    attn.kv_b_proj.weight.data.copy_(w)
    attn.kv_b_proj.weight_scale.data.copy_(s)
    linear.weight_scale_inv.data.copy_(_ue8m0(1))
    lm.load_weights([(name, torch.zeros(1)) for name in GATES[2:] + OTHERS[1:]])
    finish_reload(lm, config, torch.device("cpu"))

    after = _derived(attn)
    assert {k: t.data_ptr() for k, t in after.items()} == ptrs
    want = _fresh(monkeypatch, 1, "ue8m0", "cpu")
    assert all(torch.equal(after[k], want[k]) for k in want)
    assert plan.scale.data_ptr() == scale_ptr
    assert torch.equal(plan.scale, block_scales(linear.weight_scale_inv, K, K))
    del held
