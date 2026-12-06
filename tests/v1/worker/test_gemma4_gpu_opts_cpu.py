# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the Gemma 4 drafter shortcuts and the GELU-tanh NVFP4 kernel.

The changed methods are loaded from their source files with light stubs, so the
checks run with only torch, numpy and pytest installed. The Triton kernel body
runs line by line on torch tensors through a small `tl` emulator: this checks
its indexing, BF16 rounding, scale arithmetic and swizzled layout, not the
Triton compiler, the PTX approximate reciprocal or the CUDA graph paths.
"""

import ast
import py_compile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
MTP_PATH = ROOT / "vllm/model_executor/models/gemma4_mtp.py"
AR_PATH = ROOT / "vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py"
GEMMA4_SPEC_PATH = ROOT / "vllm/v1/worker/gpu/spec_decode/gemma4/speculator.py"
TDAR_PATH = ROOT / "vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py"
KERNEL_PATH = ROOT / "vllm/model_executor/layers/fusion/gelu_tanh_nvfp4_quant.py"

TOUCHED_FILES = [
    "vllm/envs.py",
    "vllm/config/compilation.py",
    "vllm/v1/worker/gpu/warmup.py",
    "vllm/v1/attention/backends/flashinfer.py",
    "vllm/model_executor/kernels/linear/nvfp4/flashinfer.py",
    "vllm/model_executor/layers/attention/attention.py",
    "vllm/model_executor/models/gemma4.py",
    "vllm/model_executor/models/gemma4_mtp.py",
    "vllm/model_executor/layers/fusion/fused_act_quant.py",
    "vllm/model_executor/layers/fusion/gelu_tanh_nvfp4_quant.py",
    "vllm/model_executor/layers/fusion/gemma4_qkv_fusion.py",
    "vllm/model_executor/layers/fusion/gelu_nvfp4_gemm_cute_dsl.py",
    "vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py",
    "vllm/v1/worker/gpu/spec_decode/gemma4/speculator.py",
]


def _class_node(path: Path, name: str) -> ast.ClassDef:
    return next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == name
    )


def _function_node(path: Path, name: str) -> ast.FunctionDef:
    return next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


def _methods(path: Path, class_name: str, names: list[str], namespace: dict):
    """Compile the named methods of a class, decorators dropped."""
    found = {}
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    for node in _class_node(path, class_name).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            module = ast.Module(body=[future, node], type_ignores=[])
            ast.fix_missing_locations(module)
            exec(compile(module, str(path), "exec"), namespace)
            found[node.name] = namespace[node.name]
    assert set(found) == set(names), set(names) - set(found)
    return found


@pytest.mark.parametrize("path", TOUCHED_FILES)
def test_touched_files_compile(path):
    py_compile.compile(str(ROOT / path), doraise=True)


# --- (a) Greedy drafts without the final logit softcap ----------------------


def _softcap_bf16(logits: torch.Tensor, cap: float) -> torch.Tensor:
    # LogitsProcessor.forward's op sequence, in the head dtype.
    return torch.tanh(logits / cap) * cap


@pytest.mark.parametrize("scale", [1.0, 8.0, 40.0])
def test_argmax_without_softcap_picks_a_softcapped_maximum(scale):
    torch.manual_seed(0)
    logits = (torch.randn(512, 4096) * scale).to(torch.bfloat16)
    capped = _softcap_bf16(logits, 30.0)
    raw_pick = logits.argmax(-1)
    capped_max = capped.max(-1).values
    # Monotonic: the raw argmax is always among the softcapped maxima.
    assert torch.equal(capped.gather(-1, raw_pick[:, None])[:, 0], capped_max)
    # In fp32 there are no rounding ties, so the picks are identical.
    capped32 = torch.tanh(logits.float() / 30.0) * 30.0
    assert torch.equal(capped32.argmax(-1), raw_pick)


def test_drop_final_logit_softcap_only_clears_the_cap():
    ns: dict = {}
    method = _methods(MTP_PATH, "Gemma4MTP", ["drop_final_logit_softcap"], ns)
    model = SimpleNamespace(logits_processor=SimpleNamespace(soft_cap=30.0, scale=1.0))
    method["drop_final_logit_softcap"](model)
    assert model.logits_processor.soft_cap is None
    assert model.logits_processor.scale == 1.0


def _load_draft_model_flags(use_draft_logits, use_estimator):
    calls = []

    namespace = {
        "set_model_tag": lambda tag: __import__("contextlib").nullcontext(),
        "get_model": lambda **kwargs: draft,
        "get_draft_load_config": lambda cfg: None,
        "quantized_lm_head_copy": lambda head, q: (
            "quantized",
            head,
            q,
        ),
        "nn": torch.nn,
        "torch": torch,
    }
    draft = SimpleNamespace(
        lm_head="head",
        drop_final_logit_softcap=lambda: calls.append("drop_softcap"),
        quantize_body=lambda q: calls.append(f"quantize_body:{q}"),
    )
    method = _methods(
        GEMMA4_SPEC_PATH, "Gemma4Speculator", ["load_draft_model"], namespace
    )
    spec = SimpleNamespace(
        _create_draft_vllm_config=lambda: None,
        _setup_gemma4_kv_sharing=lambda *a: None,
        _share_embeddings=lambda *a: None,
        speculative_config=SimpleNamespace(
            draft_lm_head_quantization="nvfp4",
            draft_body_quantization="nvfp4",
            draft_model_config=None,
        ),
        use_draft_logits=use_draft_logits,
        use_acceptance_estimator=use_estimator,
    )
    out = method["load_draft_model"](spec, None, set())
    assert out is draft and draft.lm_head == ("quantized", "head", "nvfp4")
    return calls


@pytest.mark.parametrize(
    ("use_draft_logits", "use_estimator", "expected"),
    [
        (False, False, ["quantize_body:nvfp4", "drop_softcap"]),
        # Probabilistic drafts and the acceptance estimator read probabilities.
        (True, False, ["quantize_body:nvfp4"]),
        (False, True, ["quantize_body:nvfp4"]),
    ],
)
def test_softcap_dropped_only_for_argmax_drafts(
    use_draft_logits, use_estimator, expected
):
    assert _load_draft_model_flags(use_draft_logits, use_estimator) == expected


# --- (b) Final draft step skips the backbone projection --------------------


class _LoopSpeculator:
    """Runs the real decode loops; _decode records the final-step flag."""

    def __init__(self):
        self.is_final_draft_step = False
        self.first_draft_step = 0
        self.advance_draft_positions = False
        self.current_draft_step = torch.tensor(0)
        self.input_buffers = SimpleNamespace(
            positions=torch.zeros(4, dtype=torch.long),
            query_start_loc=torch.arange(5),
        )
        self.idx_mapping = torch.arange(4)
        self.flags = []
        self.graph_replays = 0
        self.decode_cudagraph_manager = SimpleNamespace(run_fullgraph=self._replay)

    def _replay(self, batch_desc):
        self.graph_replays += 1

    def _decode(self, *args):
        self.flags.append(self.is_final_draft_step)


@pytest.fixture
def loops():
    namespace = {
        "CUDAGraphMode": SimpleNamespace(FULL=object(), NONE=object()),
        "build_slot_mappings_by_layer": lambda *a: None,
    }
    fns = _methods(
        AR_PATH,
        "AutoRegressiveSpeculator",
        ["_multi_step_decode", "_fused_multi_step_decode"],
        namespace,
    )
    return fns, namespace["CUDAGraphMode"]


def test_fused_loop_flags_only_the_final_step(loops):
    fns, _ = loops
    spec = _LoopSpeculator()
    fns["_fused_multi_step_decode"](spec, 4, 4, None, None, None, None, 9)
    assert spec.flags == [False] * 8 + [True]
    assert spec.is_final_draft_step is False


def test_eager_loop_flags_final_step_but_graph_replay_never(loops):
    fns, mode = loops
    spec = _LoopSpeculator()
    eager = SimpleNamespace(cg_mode=mode.NONE, num_tokens=4)
    fns["_multi_step_decode"](spec, 4, True, eager, None, None, 9)
    assert spec.flags == [False] * 8 + [True]

    spec = _LoopSpeculator()
    graph = SimpleNamespace(cg_mode=mode.FULL, num_tokens=4)
    fns["_multi_step_decode"](spec, 4, True, graph, None, None, 9)
    # One captured graph serves every step, so it always projects.
    assert spec.flags == [] and spec.graph_replays == 9
    assert spec.is_final_draft_step is False


def _gemma4_run_model(parent_run_model):
    class Parent:
        _run_model = staticmethod(parent_run_model)

    node = _class_node(GEMMA4_SPEC_PATH, "Gemma4Speculator")
    method = next(
        n
        for n in node.body
        if isinstance(n, ast.FunctionDef) and n.name == "_run_model"
    )
    method.decorator_list = []
    cls = ast.ClassDef(
        name="G",
        bases=[ast.Name("Parent", ast.Load())],
        keywords=[],
        body=[method],
        decorator_list=[],
        type_params=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    namespace = {"Parent": Parent, "torch": torch}
    exec(compile(module, str(GEMMA4_SPEC_PATH), "exec"), namespace)
    return namespace["G"]


def test_run_model_skips_projection_on_final_step():
    draft = torch.randn(4, 8)
    proj = torch.nn.Linear(8, 16, bias=False)
    calls = []

    G = _gemma4_run_model(lambda self, *a, **k: (draft, draft))
    spec = G()
    spec.hidden_states = torch.zeros(6, 16)
    spec.model = SimpleNamespace(
        project_to_backbone=lambda h: (calls.append(1), proj(h))[1]
    )
    spec.is_final_draft_step = False
    last, hidden = spec._run_model(4)
    assert last is draft and torch.equal(hidden, proj(draft)) and calls == [1]

    spec.is_final_draft_step = True
    last, hidden = spec._run_model(4)
    assert last is draft and calls == [1]
    # The feedback buffer itself, same shape and dtype as a real projection.
    assert hidden.data_ptr() == spec.hidden_states.data_ptr()
    assert hidden.shape == (4, 16)


def test_update_kernel_returns_before_reading_final_step_hidden_states():
    src = ast.get_source_segment(
        TDAR_PATH.read_text(), _function_node(TDAR_PATH, "_update_draft_inputs_kernel")
    )
    early_return = src.index("if step >= num_speculative_steps - 1:")
    assert src.index("return", early_return) < src.index("hidden_states_ptr +")


def test_draft_tokens_unchanged_without_final_projection():
    """Toy drafter driven through the real _run_model and fused loop."""
    torch.manual_seed(0)
    hidden, backbone, vocab, steps, reqs = 8, 16, 50, 9, 4
    embed = torch.nn.Embedding(vocab, backbone)
    pre = torch.nn.Linear(2 * backbone, hidden, bias=False)
    post = torch.nn.Linear(hidden, backbone, bias=False)
    head = torch.nn.Linear(hidden, vocab, bias=False)

    def draft(project_final):
        buffers = SimpleNamespace(
            ids=torch.randint(
                0, vocab, (reqs,), generator=torch.Generator().manual_seed(1)
            ),
            hidden=torch.randn(
                reqs, backbone, generator=torch.Generator().manual_seed(2)
            ),
        )
        tokens = []

        def parent_run_model(self, *a, **k):
            h = torch.tanh(pre(torch.cat([embed(buffers.ids), buffers.hidden], -1)))
            return h, h

        G = _gemma4_run_model(parent_run_model)
        spec = G()
        spec.hidden_states = buffers.hidden
        spec.model = SimpleNamespace(project_to_backbone=post)
        for step in range(steps):
            spec.is_final_draft_step = step == steps - 1 and not project_final
            last, feedback = spec._run_model(reqs)
            token = head(last).argmax(-1)
            tokens.append(token)
            if step < steps - 1:  # _update_draft_inputs_kernel
                buffers.ids = token
                buffers.hidden = feedback.detach().clone()
                spec.hidden_states = buffers.hidden
        return torch.stack(tokens)

    with torch.no_grad():
        assert torch.equal(draft(project_final=True), draft(project_final=False))


# --- (d) GELU-tanh * up -> NVFP4, kernel body on CPU -------------------------

E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _e2m1_codes_reference(x: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 magnitude, ties to the even code, saturating; sign bit kept."""
    x = x.float()
    mag = x.abs().clamp(max=6.0).double()
    dist = (mag[..., None] - E2M1_GRID.double()).abs()
    best = dist.min(-1, keepdim=True).values
    ties = dist == best
    codes = torch.arange(8)
    # Among equally near candidates, prefer the even code.
    rank = torch.where(ties, (codes % 2) * 16 + codes, 1000)
    code = rank.argmin(-1)
    sign = (x.view(torch.int32) < 0).long()
    return (code | (sign << 3)).to(torch.uint8)


def _cvt_e2m1x2(even: torch.Tensor, odd: torch.Tensor) -> torch.Tensor:
    """cvt.rn.satfinite.e2m1x2.f32 t, odd, even -> byte {high: odd, low: even}."""
    return _e2m1_codes_reference(even).to(torch.int32) | (
        _e2m1_codes_reference(odd).to(torch.int32) << 4
    )


def test_e2m1_reference_matches_round_to_nearest_even():
    # Every representable midpoint, its neighbours, and saturation.
    mids = (E2M1_GRID[1:] + E2M1_GRID[:-1]) / 2
    eps = torch.tensor(1e-6)
    x = torch.cat([E2M1_GRID, mids, mids - eps, mids + eps, torch.tensor([7.0, 1e9])])
    x = torch.cat([x, -x])
    got = E2M1_GRID[(_e2m1_codes_reference(x) & 7).long()]
    expected = {
        0.25: 0.0,
        0.75: 1.0,
        1.25: 1.0,
        1.75: 2.0,
        2.5: 2.0,
        3.5: 4.0,
        5.0: 4.0,
    }
    for v, g in zip(x.tolist(), got.tolist()):
        a = abs(v)
        if a in expected:
            assert g == expected[a], (v, g)
        elif a > 6:
            assert g == 6.0
        else:
            assert g == E2M1_GRID[(E2M1_GRID - a).abs().argmin()].item(), (v, g)
    # Sign bit, negative zero included, as the hardware conversion keeps it.
    assert _e2m1_codes_reference(torch.tensor([-0.0, -0.1, 0.0]))[0].item() == 8
    assert _e2m1_codes_reference(torch.tensor([-0.0, -0.1, 0.0]))[1].item() == 8
    assert _e2m1_codes_reference(torch.tensor([-0.0, -0.1, 0.0]))[2].item() == 0


class _Ptr:
    def __init__(self, buf: torch.Tensor, offset=0):
        self.buf, self.offset = buf.view(-1), offset

    def __add__(self, other):
        return _Ptr(self.buf, self.offset + other)


def _load(ptr, mask=None, other=0.0, eviction_policy=None):
    offs = torch.as_tensor(ptr.offset)
    if mask is None:
        return ptr.buf[offs]
    offs, mask = torch.broadcast_tensors(offs, mask)
    vals = ptr.buf[torch.where(mask, offs, 0)]
    return torch.where(mask, vals, torch.tensor(other, dtype=vals.dtype))


def _store(ptr, value, mask=None):
    offs = torch.as_tensor(ptr.offset)
    value = torch.as_tensor(value).to(ptr.buf.dtype)
    if mask is None:
        mask = torch.ones((), dtype=torch.bool)
    offs, value, mask = torch.broadcast_tensors(offs, value, mask)
    ptr.buf[offs[mask]] = value[mask]


def _inline_asm(asm, constraints, args, dtype, is_pure, pack):
    if "rcp.approx" in asm:
        # Exact reciprocal; the PTX approximation is checked on GPU.
        return 1.0 / torch.as_tensor(args[0], dtype=torch.float32)
    assert "cvt.rn.satfinite.e2m1x2.f32" in asm
    return _cvt_e2m1x2(*args)


def _fake_tl(program_ids):
    tl = SimpleNamespace(
        constexpr=object,
        int64=torch.int64,
        int32=torch.int32,
        uint8=torch.uint8,
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        float8e4nv=torch.float8_e4m3fn,
        program_id=lambda axis: torch.tensor(program_ids[axis]),
        arange=lambda a, b: torch.arange(a, b),
        zeros=lambda shape, dtype: torch.zeros(shape, dtype=dtype),
        load=_load,
        store=_store,
        max=lambda x, axis: x.amax(dim=axis),
        abs=torch.abs,
        where=lambda c, a, b: torch.where(c, torch.as_tensor(a), torch.as_tensor(b)),
        split=lambda x: x.unbind(-1),
        reshape=lambda x, shape: x.reshape(shape),
        inline_asm_elementwise=_inline_asm,
    )
    return tl


def _kernel_source() -> str:
    tree = ast.parse(KERNEL_PATH.read_text())
    parts = []
    for name in ("_rcp_approx", "_gelu_tanh_and_mul_nvfp4_quant_kernel"):
        node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
        )
        node.decorator_list = []
        parts.append(ast.unparse(node))
    # torch spells a bitcast as a view.
    return "\n\n".join(parts).replace(".to(tl.uint8, bitcast=True)", ".view(tl.uint8)")


def _run_kernel_on_cpu(x, global_scale, groups_per_program=64, interleaved=False):
    num_rows, two_d = x.shape
    d = two_d // 2
    num_k_tiles = -(-(d // 16) // 4)
    padded_rows = -(-num_rows // 128) * 128
    packed = torch.full((num_rows, d // 2), 0xAB, dtype=torch.uint8)
    # Dirty scale bytes, as from torch.empty.
    sf = torch.full((padded_rows * num_k_tiles * 4,), 0x7F, dtype=torch.uint8)
    ns = {"tldevice": SimpleNamespace(tanh=torch.tanh), "tl": _fake_tl((0, 0))}
    exec(_kernel_source(), ns)
    for row in range(padded_rows):
        for block in range(-(-(num_k_tiles * 4) // groups_per_program)):
            ns["tl"] = _fake_tl((row, block))
            ns["_gelu_tanh_and_mul_nvfp4_quant_kernel"](
                _Ptr(x),
                _Ptr(packed),
                _Ptr(sf),
                _Ptr(global_scale),
                num_rows,
                d,
                num_k_tiles,
                GROUPS=groups_per_program,
                INTERLEAVED=interleaved,
            )
    return packed, sf, padded_rows, num_k_tiles


def _swizzle_reference(scales: torch.Tensor, padded_rows: int, k_padded: int):
    """swizzle_blockscale's permute (nvfp4_utils.py), on uint8 bytes."""
    m, k = scales.shape
    padded = torch.zeros((padded_rows, k_padded), dtype=torch.uint8)
    padded[:m, :k] = scales
    padded = padded.reshape(padded_rows // 128, 4, 32, k_padded // 4, 4)
    return padded.permute(0, 3, 2, 1, 4).contiguous().reshape(-1)


def _gelu_tanh_mul(x: torch.Tensor) -> torch.Tensor:
    """GELU-tanh(gate) * up in fp32, PyTorch's operation order, BF16-rounded."""
    d = x.shape[1] // 2
    gate, up = x[:, :d].float(), x[:, d:].float()
    inner = 0.7978845608028654 * (gate + 0.044715 * (gate * gate * gate))
    return (0.5 * gate * (1.0 + torch.tanh(inner)) * up).to(torch.bfloat16).float()


def _global_scale_for(x: torch.Tensor) -> torch.Tensor:
    # The consumer's input_global_scale_inv: amax maps to 448 * 6.
    return (448.0 * 6.0 / _gelu_tanh_mul(x).abs().max()).reshape(1)


def test_gelu_tanh_formula_matches_torch():
    torch.manual_seed(0)
    x = (torch.randn(64, 512) * 4).to(torch.bfloat16)
    d = 256
    ref = F.gelu(x[:, :d].float(), approximate="tanh") * x[:, d:].float()
    torch.testing.assert_close(_gelu_tanh_mul(x), ref, rtol=8e-3, atol=1e-5)


def _quant_reference(x: torch.Tensor, global_scale: torch.Tensor):
    act = _gelu_tanh_mul(x)
    groups = act.reshape(act.shape[0], -1, 16)
    gs = global_scale.float().reshape(())
    sf = (gs * (groups.abs().amax(-1) * (1.0 / 6.0))).to(torch.float8_e4m3fn)
    sf_f32 = sf.float()
    out_scale = torch.where(sf_f32 != 0, 1.0 / (sf_f32 * (1.0 / gs)), 0.0)
    codes = _e2m1_codes_reference(groups * out_scale[..., None]).reshape(
        act.shape[0], -1, 2
    )
    packed = codes[..., 0] | (codes[..., 1] << 4)
    return act, packed, sf.view(torch.uint8)


SHAPES = [(1, 64), (5, 96), (3, 160), (130, 64), (2, 512), (1, 2080)]


@pytest.mark.parametrize("shape", SHAPES)
def test_gelu_tanh_nvfp4_kernel_body_matches_reference(shape):
    torch.manual_seed(0)
    x = (torch.randn(shape) * 3).to(torch.bfloat16)
    x[0, :16] = 0.0  # an all-zero group: zero scale, zero values
    global_scale = _global_scale_for(x)
    _, ref_packed, ref_sf = _quant_reference(x, global_scale)

    packed, sf, padded_rows, num_k_tiles = _run_kernel_on_cpu(x, global_scale)

    assert torch.equal(packed, ref_packed)
    assert torch.equal(sf, _swizzle_reference(ref_sf, padded_rows, num_k_tiles * 4))
    # Padding rows and scale columns are zeroed, not left as 0x7F.
    sf_rows = sf.reshape(padded_rows // 128, num_k_tiles, 32, 4, 4)
    linear = sf_rows.permute(0, 3, 2, 1, 4).reshape(padded_rows, num_k_tiles * 4)
    assert not linear[shape[0] :].any()
    assert not linear[:, shape[1] // 32 :].any()


def _interleave_gate_up_columns(x: torch.Tensor) -> torch.Tensor:
    """The output columns of a gate_up_proj whose weight rows went through
    interleave_gate_up_nvfp4_weights."""
    c2_path = ROOT / "vllm/model_executor/layers/fusion/gelu_nvfp4_gemm_cute_dsl.py"
    fn = _exec_functions(
        c2_path, ["interleave_gate_up_nvfp4_weights"], {"torch": torch}
    )["interleave_gate_up_nvfp4_weights"]
    rows = x.t().contiguous()
    return fn(rows, rows)[0].t().contiguous()


@pytest.mark.parametrize("shape", [(1, 64), (5, 96), (130, 64), (1, 2080)])
def test_gelu_tanh_nvfp4_kernel_body_reads_interleaved_gate_up(shape):
    torch.manual_seed(2)
    x = (torch.randn(shape) * 3).to(torch.bfloat16)
    global_scale = _global_scale_for(x)
    stacked = _run_kernel_on_cpu(x, global_scale)
    interleaved = _run_kernel_on_cpu(
        _interleave_gate_up_columns(x), global_scale, interleaved=True
    )
    assert torch.equal(interleaved[0], stacked[0])
    assert torch.equal(interleaved[1], stacked[1])


def test_gelu_tanh_nvfp4_dequantizes_within_one_block_scale():
    torch.manual_seed(1)
    x = (torch.randn(7, 256) * 2).to(torch.bfloat16)
    global_scale = _global_scale_for(x)
    act, _, _ = _quant_reference(x, global_scale)
    packed, sf, padded_rows, num_k_tiles = _run_kernel_on_cpu(x, global_scale)
    codes = torch.stack([packed & 0xF, packed >> 4], -1).reshape(7, -1)
    values = E2M1_GRID[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0)
    linear = (
        sf.reshape(padded_rows // 128, num_k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(padded_rows, num_k_tiles * 4)[:7, : 128 // 16]
        .view(torch.float8_e4m3fn)
        .float()
    )
    scale = linear.repeat_interleave(16, -1) / global_scale
    deq = values * scale
    # Largest E2M1 step is 2 (4 -> 6), one block scale wide; plus E4M3 rounding.
    assert ((deq - act).abs() <= scale * 1.0 + 1e-6).all()
    assert torch.corrcoef(torch.stack([deq.flatten(), act.flatten()]))[0, 1] > 0.99


def test_kernel_swizzle_offsets_match_swizzle_blockscale():
    """The kernel's offset expression over every (row, group) of a padded tile."""
    tree = _function_node(KERNEL_PATH, "_gelu_tanh_and_mul_nvfp4_quant_kernel")
    assign = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "sf_offsets"
    )
    expr = compile(ast.Expression(assign.value), "sf_offsets", "eval")
    rows, k_tiles = 384, 7
    row = torch.arange(rows)[:, None]
    groups = torch.arange(k_tiles * 4)[None, :]
    offsets = eval(expr, {"row": row, "groups": groups, "num_k_tiles": k_tiles})
    ids = torch.arange(rows * k_tiles * 4).reshape(rows, k_tiles * 4)
    swizzled = _swizzle_reference_ids(ids, rows, k_tiles * 4)
    placed = torch.empty_like(swizzled)
    placed[offsets.reshape(-1)] = ids.reshape(-1)
    assert torch.equal(placed, swizzled)


def _swizzle_reference_ids(ids: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    return (
        ids.reshape(rows // 128, 4, 32, cols // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )


def test_cuda_gelu_nvfp4_source_packaged():
    cu_path = KERNEL_PATH.with_name("gelu_tanh_nvfp4_quant.cu")
    assert cu_path.is_file()
    assert "launch_gelu_tanh_mul_nvfp4_quant" in cu_path.read_text()
    assert '"model_executor/layers/fusion/*.cu"' in (ROOT / "setup.py").read_text()


def test_prompt_lookup_propose_uses_nonblocking_index_fill():
    """Avoid tensor-index assignment on lookup_extended, which syncs CUDA."""
    pl_path = ROOT / "vllm/v1/worker/gpu/spec_decode/gemma4/prompt_lookup.py"
    cls = _class_node(pl_path, "Gemma4PromptLookupSpeculator")
    propose = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "propose"
    )
    for node in ast.walk(propose):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Attribute)
                    and target.value.attr == "lookup_extended"
                ):
                    pytest.fail(
                        f"Blocking subscript assign to lookup_extended "
                        f"at line {node.lineno}"
                    )


def _exec_functions(path: Path, names: list[str], namespace: dict):
    tree = ast.parse(path.read_text())
    wanted = set(names)
    body = [
        ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        )
    ]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
            body.append(node)
    mod = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(mod, str(path), "exec"), namespace)
    return {k: namespace[k] for k in names}


def test_phase2_cuda_sources_packaged():
    cu_path = KERNEL_PATH.with_name("gemma4_qkv_norm_rope_kv_scatter.cu")
    assert cu_path.is_file(), f"Missing {cu_path}"
    assert "launch_gemma4_qkv_norm_rope_kv_scatter" in cu_path.read_text()


def test_gemma4_k_eq_v_weights_mapper_drops_duplicate_k_proj():
    gemma4_path = ROOT / "vllm/model_executor/models/gemma4.py"
    recorded = {}

    class _FakeWeightsMapper:
        def __init__(self, orig_to_new_substr, orig_to_new_stacked):
            recorded["substr"] = orig_to_new_substr
            recorded["stacked"] = orig_to_new_stacked

    for tp_size, expected_k_shard in [(1, 1), (4, 1), (8, ["k", "v"])]:
        recorded.clear()
        ns = {
            "get_tensor_model_parallel_world_size": lambda tp=tp_size: tp,
            "WeightsMapper": _FakeWeightsMapper,
            "ShardIds": object,
        }
        fns = _exec_functions(gemma4_path, ["_gemma4_layer_weights_mapper"], ns)
        cfg = SimpleNamespace(
            num_hidden_layers=6,
            num_kv_shared_layers=0,
            attention_k_eq_v=True,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            per_layer_config=[SimpleNamespace(num_key_value_heads=8) for _ in range(5)]
            + [SimpleNamespace(num_key_value_heads=4)],
        )
        fns["_gemma4_layer_weights_mapper"](cfg)
        assert recorded["stacked"]["layers.5.self_attn.k_proj."] == (
            "layers.5.self_attn.qkv_proj.",
            expected_k_shard,
        )
        assert recorded["stacked"]["layers.0.self_attn.v_proj."] == (
            "layers.0.self_attn.qkv_proj.",
            "v",
        )


def test_interleave_gate_up_nvfp4_weights():
    c2_path = ROOT / "vllm/model_executor/layers/fusion/gelu_nvfp4_gemm_cute_dsl.py"
    loaded = _exec_functions(
        c2_path, ["interleave_gate_up_nvfp4_weights"], {"torch": torch}
    )
    fn = loaded["interleave_gate_up_nvfp4_weights"]
    d = 64
    w_gate = torch.arange(d * 8, dtype=torch.uint8).reshape(d, 8)
    w_up = (torch.arange(d * 8, dtype=torch.uint8) + 100).reshape(d, 8)
    s_gate = torch.arange(d * 2, dtype=torch.uint8).reshape(d, 2)
    s_up = (torch.arange(d * 2, dtype=torch.uint8) + 50).reshape(d, 2)
    wi, si = fn(torch.cat([w_gate, w_up], dim=0), torch.cat([s_gate, s_up], dim=0))
    for blk in range(d // 16):
        assert torch.equal(
            wi[blk * 32 : blk * 32 + 16], w_gate[blk * 16 : (blk + 1) * 16]
        )
        assert torch.equal(
            wi[blk * 32 + 16 : blk * 32 + 32], w_up[blk * 16 : (blk + 1) * 16]
        )
        assert torch.equal(
            si[blk * 32 : blk * 32 + 16], s_gate[blk * 16 : (blk + 1) * 16]
        )
        assert torch.equal(
            si[blk * 32 + 16 : blk * 32 + 32], s_up[blk * 16 : (blk + 1) * 16]
        )


def test_hybrid_nvfp4_kv_cache_resolution():
    """H=512 NVFP4 layers fall back to FP8 and FlashInfer honors per-layer dtype."""
    attn_path = ROOT / "vllm/model_executor/layers/attention/attention.py"
    init_fn = next(
        n
        for n in _class_node(attn_path, "Attention").body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    override_idx = None
    dtype_assign_idx = None
    for idx, stmt in enumerate(init_fn.body):
        seg = ast.unparse(stmt)
        if "kv_cache_dtype == 'nvfp4'" in seg and "head_size == 512" in seg:
            override_idx = idx
        if seg.startswith("self.kv_cache_torch_dtype ="):
            dtype_assign_idx = idx
    assert override_idx is not None and dtype_assign_idx is not None
    assert override_idx < dtype_assign_idx

    # Execute the actual override branch from Attention.__init__
    override_mod = ast.fix_missing_locations(
        ast.Module(body=[init_fn.body[override_idx]], type_ignores=[])
    )
    for kv_in, head_size, expected in [
        ("nvfp4", 512, "fp8"),
        ("nvfp4", 256, "nvfp4"),
        ("fp8", 512, "fp8"),
        ("auto", 512, "auto"),
    ]:
        env = {"kv_cache_dtype": kv_in, "head_size": head_size}
        exec(compile(override_mod, str(attn_path), "exec"), env)
        assert env["kv_cache_dtype"] == expected

    # Verify FlashInferMetadataBuilder._resolve_cache_dtype prefers per-layer dtype
    fi_path = ROOT / "vllm/v1/attention/backends/flashinfer.py"
    for layer_dtype, global_dtype, expected in [
        ("fp8", "nvfp4", "fp8"),
        ("nvfp4", "nvfp4", "nvfp4"),
        ("auto", "fp8", "fp8"),
        (None, "nvfp4", "nvfp4"),
    ]:
        ns = {
            "get_kv_cache_dtype_from_layers": lambda cfg, names, d=layer_dtype: d,
        }
        fn = _methods(
            fi_path, "FlashInferMetadataBuilder", ["_resolve_cache_dtype"], ns
        )["_resolve_cache_dtype"]
        builder = SimpleNamespace(
            vllm_config=None,
            layer_names=["model.layers.5.self_attn.attn"],
            cache_config=SimpleNamespace(cache_dtype=global_dtype),
        )
        assert fn(builder) == expected

    ns_none = {"get_kv_cache_dtype_from_layers": lambda cfg, names: "auto"}
    fn_none = _methods(
        fi_path, "FlashInferMetadataBuilder", ["_resolve_cache_dtype"], ns_none
    )["_resolve_cache_dtype"]
    builder_auto = SimpleNamespace(
        vllm_config=None,
        layer_names=["model.layers.5.self_attn.attn"],
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )
    with pytest.raises(
        ValueError, match="FlashInfer requires a resolved KV cache dtype"
    ):
        fn_none(builder_auto)


def test_gate_up_gelu_op_routes_small_row_counts_to_the_unfused_pair():
    c2_path = ROOT / "vllm/model_executor/layers/fusion/gelu_nvfp4_gemm_cute_dsl.py"
    limit = next(
        ast.literal_eval(n.value)
        for n in ast.parse(c2_path.read_text()).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") == "_UNFUSED_MAX_ROWS"
    )
    calls = []
    ns = {
        "_UNFUSED_MAX_ROWS": limit,
        "_launch_gate_up_then_gelu_nvfp4_into": lambda *a: calls.append("unfused"),
        "_launch_gelu_nvfp4_gemm_into": lambda *a: calls.append("fused"),
    }
    op = _exec_functions(c2_path, ["_gemma4_gate_up_gelu_nvfp4_op"], ns)[
        "_gemma4_gate_up_gelu_nvfp4_op"
    ]
    for rows, path in [
        (0, "fused"),
        (1, "unfused"),
        (limit, "unfused"),
        (limit + 1, "fused"),
        (8192, "fused"),
    ]:
        calls.clear()
        x_fp4 = torch.empty(rows, 8, dtype=torch.uint8)
        op(None, None, x_fp4, None, None, None, None, None)
        assert calls == [path], rows


def test_stale_prebuilt_cuda_so_falls_through_to_versioned_symbol(tmp_path):
    cu_path = ROOT / "vllm/model_executor/layers/fusion/gelu_tanh_nvfp4_quant.cu"
    cu_text = cu_path.read_text()
    symbol = next(
        ast.literal_eval(n.value)
        for n in ast.parse(KERNEL_PATH.read_text()).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") == "_CUDA_LAUNCHER_SYMBOL"
    )
    assert symbol == "launch_gelu_tanh_mul_nvfp4_quant_v2"
    assert f"void {symbol}(" in cu_text

    prebuilt = tmp_path / "_gelu_tanh_nvfp4_cuda.so"
    rebuilt = tmp_path / "rebuilt.so"
    prebuilt.write_bytes(b"")
    rebuilt.write_bytes(b"")

    rebuilt_fn = SimpleNamespace()
    libs = {
        str(prebuilt): SimpleNamespace(launch_gelu_tanh_mul_nvfp4_quant=object()),
        str(rebuilt): SimpleNamespace(**{symbol: rebuilt_fn}),
    }
    ns = {
        "functools": __import__("functools"),
        "Path": lambda _: tmp_path / "gelu_tanh_nvfp4_quant.py",
        "__file__": str(tmp_path / "gelu_tanh_nvfp4_quant.py"),
        "_CUDA_LAUNCHER_SYMBOL": symbol,
        "ctypes": SimpleNamespace(
            CDLL=lambda p: libs[p], c_void_p=object, c_int64=object, c_int=object
        ),
        "current_platform": SimpleNamespace(
            get_device_capability=lambda: SimpleNamespace(major=10, minor=0)
        ),
        "logger": SimpleNamespace(warning=lambda *a: None, info=lambda *a: None),
        "_compile_cuda_so": lambda maj, min_: rebuilt,
    }
    fns = _exec_functions(KERNEL_PATH, ["_load_symbol", "_load_cuda_launcher"], ns)
    ns["_load_symbol"] = fns["_load_symbol"]
    loaded = fns["_load_cuda_launcher"]()
    assert loaded is rebuilt_fn
    assert len(loaded.argtypes) == 10


def test_gemma4_post_attn_nvfp4_fusion_packaged_and_not_splitting_op():
    cu_path = KERNEL_PATH.with_name("gemma4_post_attn_nvfp4_fusion.cu")
    py_path = KERNEL_PATH.with_name("gemma4_post_attn_nvfp4_fusion.py")
    assert cu_path.is_file(), f"Missing {cu_path}"
    assert py_path.is_file(), f"Missing {py_path}"
    symbol = next(
        ast.literal_eval(n.value)
        for n in ast.parse(py_path.read_text()).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") == "_CUDA_LAUNCHER_SYMBOL"
    )
    assert symbol == "launch_gemma4_post_attn_pre_ff_nvfp4_v1"
    assert f"int {symbol}(" in cu_path.read_text()
    # Must never split PIECEWISE CUDA graphs.
    comp_text = (ROOT / "vllm/config/compilation.py").read_text()
    assert "gemma4_post_attn_pre_ff_nvfp4" not in comp_text
