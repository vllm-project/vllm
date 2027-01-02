# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which deployments, models, KV caches and steps of Qwen4-35B-A3B run on the wide
kernels (`wide.runtime.one`), on which of the two, and what a step launches. The
launches are recorded, not run: `test_one.py` and `test_layers.py` run them."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

import vllm.forward_context as fc
from vllm.config import CompilationConfig, CUDAGraphMode, VllmConfig
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.mamba import mamba_utils
from vllm.models.qwen4_exp.amd.model import (
    Qwen4ExpForCausalLM,
    Qwen4ExpModel,
    Qwen4ExpSparseMoeBlock,
)
from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention
from vllm.models.qwen4_exp.amd.specialized_decode.runtime import (
    MonoDecode,
    request_range,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layer as K
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
from vllm.models.qwen4_exp.amd.specialized_decode.wide import one, runtime, squares
from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import (
    RECORD_WORDS,
    SITE_GRID,
    UNKNOWN_LAYER,
    decode_records,
    describe_records,
    launch_id,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.plan import KernelAbi
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import decode as D
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import one as R
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import qsa

pytestmark = pytest.mark.skipif(
    bool(runtime.platform_reasons(1)) or L.BLOCKS != 256,
    reason="the launch needs gfx950 with 256 CUs",
)

BF = torch.bfloat16
SH = L.shard(1, L.QWEN4_35B)
SIZES = [1, 2, 4, 8, 16, 17, 32, 64, 128, 192]
WIDTHS = (1, 2, 4, 8, 16, 17, 32, 64, 128)


# --------------------------------------------------------------------------
# a deployment, and a loaded model of three layers
# --------------------------------------------------------------------------


def _config(sizes=SIZES, mode=CUDAGraphMode.FULL_AND_PIECEWISE):
    config = VllmConfig(
        compilation_config=CompilationConfig(
            decode_cudagraph_capture_request_sizes=sizes, cudagraph_mode=mode
        )
    )
    config.kernel_config.monokernel = True
    config.cache_config.mamba_ssm_cache_dtype = "float32"
    config.model_config = SimpleNamespace(
        enable_sleep_mode=False,
        dtype=BF,
        hf_text_config=SimpleNamespace(
            num_hidden_layers=40,
            **dict(zip(L.SHAPE_NAMES, L.MODELS[L.QWEN4_35B].SHAPES)),
        ),
    )
    config.compilation_config.decode_cudagraph_capture_request_sizes = sizes
    config.compilation_config.cudagraph_mode = mode
    return config


def _instance(cls, **attributes):
    """A module of `cls` that has only `attributes`."""
    module = object.__new__(cls)
    module.__dict__.update(attributes)
    return module


def _w(*shape, dtype=BF):
    return SimpleNamespace(weight=torch.empty(shape, dtype=dtype), quant_method=None)


def _hc():
    return SimpleNamespace(
        config=SimpleNamespace(rms_norm_eps=1e-6),
        use_combine=True,
        pad_size=SH.DOWN_ROWS - SH.LOWRANK - L.HC,
        hc_norm=_w(SH.HC_HIDDEN),
        input_mix_weight_down_block_inject=_w(SH.DOWN_ROWS, SH.HC_HIDDEN),
        input_mix_weight_up=_w(SH.HC_HIDDEN, SH.LOWRANK),
    )


def _mlp():
    ri, hidden = SH.RI, SH.HIDDEN
    experts = SimpleNamespace(
        quant_method=SimpleNamespace(mxfp4_backend=Mxfp4MoeBackend.AITER_MXFP4_MXFP4)
    )
    for name, *shape in (
        ("w13_weight", 2 * ri, hidden // 2),
        ("w13_weight_scale", 2 * ri, hidden // 32),
        ("w2_weight", hidden, ri // 2),
        ("w2_weight_scale", hidden, ri // 32),
    ):
        setattr(experts, name, torch.empty(SH.EXPERTS, *shape, dtype=torch.uint8))
    experts.w13_weight.is_shuffled = True
    return _instance(
        Qwen4ExpSparseMoeBlock,
        gate=SimpleNamespace(weight=torch.zeros(SH.EXPERTS, hidden, dtype=BF)),
        shared_expert_gate=SimpleNamespace(weight=torch.ones(1, hidden, dtype=BF)),
        shared_expert=SimpleNamespace(
            gate_up_proj=_w(2 * ri, hidden), down_proj=_w(hidden, ri)
        ),
        experts=SimpleNamespace(routed_experts=experts, _combined_gate_weight=None),
    )


def _gdn(i: int):
    conv = _w(SH.CONV_DIM, 1, L.CONV_TAPS)
    conv.bias = None
    norm = _w(L.GDN_DV)
    norm.eps, norm.activation = 1e-6, "sigmoid"
    norm.group_size, norm.norm_before_gate = None, True
    return SimpleNamespace(
        prefix=f"layers.{i}.linear_attn",
        disable_tp_for_ba_proj=False,
        qkvz_layout="flat",
        activation="silu",
        in_proj_qkvz=_w(SH.QKVZ, SH.HIDDEN),
        in_proj_ba=_w(SH.BA, SH.HIDDEN),
        out_proj=_w(SH.HIDDEN, SH.VALUE_DIM),
        conv1d=conv,
        norm=norm,
        A_log=torch.empty(SH.NV),
        dt_bias=torch.empty(SH.NV, dtype=BF),
        kv_cache=[],
    )


def _attention(calls: list):
    def run_qsa(x, positions, q, k, v, out, *, qkv, gate, index_qk):
        calls.append(("qsa", x, qkv, index_qk, out, gate))

    return _instance(
        Qwen4ExpQSAAttention,
        num_heads=SH.QSA_CORE // L.QSA_DIM,
        head_dim=L.QSA_DIM,
        attn_output_gate=True,
        use_fused_qsa_prepare=True,
        qkv_proj=_w(SH.QKV, SH.HIDDEN),
        o_proj=_w(SH.HIDDEN, SH.QSA_CORE),
        indexer=SimpleNamespace(index_qk_proj=_w(qsa.IX, SH.HIDDEN)),
        _run_qsa=run_qsa,
    )


class _Model(SimpleNamespace):
    """`Qwen4ExpModel` of a GDN layer, a GDN layer behind a PLE block and a QSA
    layer; its own forward gives "stock"."""

    mono_forward = Qwen4ExpModel.mono_forward

    def __init__(self):
        self.calls: list = []  # the launches of a step and vLLM's parts, in order
        layers = []
        for i, kind in enumerate(("linear_attention",) * 2 + ("indexed_attention",)):
            layer = SimpleNamespace(
                layer_type=kind,
                layer_idx=i,
                ple=None,
                mlp=_mlp(),
                attn_hyper_connection=_hc(),
                mlp_hyper_connection=_hc(),
            )
            if kind == "linear_attention":
                layer.linear_attn = _gdn(i)
            else:
                layer.self_attn = _attention(self.calls)
            layers.append(layer)
        layers[1].ple = lambda state, *args: self._call("ple", state + 1)
        super().__init__(
            layers=layers,
            start_layer=0,
            end_layer=3,
            aux_hidden_state_layers=(),
            embed_tokens=_w(8, SH.HIDDEN),
            embed_input_ids=lambda ids: torch.ones(len(ids), SH.HIDDEN, dtype=BF),
            hyper_connection_mixer=SimpleNamespace(
                use_combine=False, mix=lambda state: (state, "wide", None)
            ),
        )
        # the requests that `MonoDecode.build` sets with MXFP4 experts, without MTP
        fewest, most = request_range(1, "mxfp4")
        self.mono = _instance(
            MonoDecode,
            model=self,
            L=1,
            min_reqs=fewest,
            max_reqs=most,
            full=False,
            runner=object(),
            groups=[[0, 1]],
            forward=lambda *args: "mono",
        )

    def _call(self, name, out):
        self.calls.append((name,))
        return out

    def __call__(self, *args, **kwargs):
        return "stock"

    def bind(self, slots=5, ssm_dtype=torch.float32):
        """What vLLM does at a KV cache."""
        for layer in self.layers[:2]:
            layer.linear_attn.kv_cache = [
                torch.zeros(slots, L.CONV_TAPS - 1, SH.CONV_DIM, dtype=BF),
                torch.zeros(slots, SH.NV, L.GDN_DV, L.GDN_DK, dtype=ssm_dtype),
            ]


def one_rank(monkeypatch):
    group = SimpleNamespace(rank_in_group=0, world_size=1, cpu_group=None)
    for module in (D, R):
        monkeypatch.setattr(module, "get_tp_group", lambda: group)


@pytest.fixture
def model(monkeypatch):
    """The model, with every launch and its arguments in `model.calls`."""
    model = _Model()

    kinds = {id(one.ABI): "one", id(squares.ABI): "squares", id(K.ABI): "layer"}

    def run(abi, launch, values):
        model.calls.append((kinds[id(abi)], launch, values))

    monkeypatch.setattr(KernelAbi, "run", run)
    monkeypatch.setattr(KernelAbi, "compile_only", lambda abi, launch: None)
    for module in (one, squares, K):
        monkeypatch.setattr(module, "build", lambda key: key)
    model.appended = []
    monkeypatch.setattr(R, "append_shared_expert", model.appended.append)
    one_rank(monkeypatch)
    return model


CONFIG = runtime.DecodeConfig(WIDTHS, L.QWEN4_35B)


@pytest.fixture
def lm(model, request):
    """`Qwen4ExpForCausalLM` over the model, with a KV cache bound; a test's own widths
    through `indirect`."""
    widths = getattr(request, "param", WIDTHS)
    config = runtime.DecodeConfig(widths, L.QWEN4_35B)
    lm = _instance(Qwen4ExpForCausalLM, model=model)
    lm.__dict__.update(specialized_decode_config=config, specialized_decode=None)
    model.bind()
    lm.build_specialized_decode()
    lm.specialized_decode.bind_caches()
    return lm


STATES = torch.arange(1, 193, dtype=torch.int32)


@pytest.fixture
def step(monkeypatch, lm):
    """Runs a step's forward: `step(rows, **metadata fields)`."""

    def run(rows, mode=CUDAGraphMode.FULL, is_padding=None, **fields):
        md = dict(
            num_prefills=0,
            num_decodes=rows,
            num_spec_decodes=0,
            spec_sequence_masks=None,
            non_spec_state_indices_tensor=STATES[:rows],
        )
        md = SimpleNamespace(**(md | fields))
        ctx = SimpleNamespace(
            attn_metadata={f"layers.{i}.linear_attn": md for i in range(2)},
            cudagraph_runtime_mode=mode,
            is_padding=is_padding,
        )
        monkeypatch.setattr(fc, "_forward_context", ctx)
        lm.model.calls.clear()
        ids = torch.zeros(rows, dtype=torch.int64)
        out = lm.forward(ids, ids.expand(3, -1))
        if out != "wide":
            return out
        (kernel,) = {c[0] for c in lm.model.calls} & {"one", "layer"}
        return kernel

    return run


# --------------------------------------------------------------------------
# deployments, models and KV caches
# --------------------------------------------------------------------------


def _log(monkeypatch, level):
    lines: list[str] = []
    for module in (runtime, R):
        monkeypatch.setattr(
            module.logger, level, lambda text, *args: lines.append(text % args)
        )
    return lines


def test_config_takes_the_wide_decode_graphs(monkeypatch):
    """The widths are the FULL decode graphs of 1 to 128 rows; a 192-row one stays
    vLLM's. Another model is refused elsewhere, so nothing is logged."""
    lines = _log(monkeypatch, "info")
    config = _config()
    assert runtime.specialized_decode_config(config) == CONFIG
    config.model_config.hf_text_config.num_experts = 128
    assert runtime.specialized_decode_config(config) is None
    assert not lines


@pytest.mark.parametrize(
    "change, reason",
    [
        ("mtp", "speculative decoding"),
        ("bf16 state", "GDN cache dtypes"),
        ("sleep", "sleep mode"),
        ("too wide", "no decode CUDA graph size in 1-128"),
        ("piecewise", "decode without FULL CUDA graphs"),
        ("no warm-up", "without a warm-up"),
        ("conv layout", "conv states stored dim-first"),
        ("tp2", "TP 2 (TP1"),
    ],
)
def test_config_falls_back(monkeypatch, change, reason):
    """A deployment that `MonoDecode` may serve but the wide steps do not is logged,
    not refused."""
    config = _config(SIZES[-1:] if change == "too wide" else SIZES)
    if change == "mtp":
        config.speculative_config = SimpleNamespace(method="mtp")
    elif change == "bf16 state":
        config.cache_config.mamba_ssm_cache_dtype = "bfloat16"
    elif change == "sleep":
        config.model_config.enable_sleep_mode = True
    elif change == "piecewise":
        config.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    elif change == "no warm-up":
        monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "1")
    elif change == "conv layout":
        monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: True)
    elif change == "tp2":
        config.parallel_config.tensor_parallel_size = 2
    lines = _log(monkeypatch, "info")
    assert runtime.specialized_decode_config(config) is None
    (line,) = lines
    assert reason in line and "steps do not run the wide kernels" in line
    assert ("no decode CUDA graph size" in line) == (change == "too wide")


@pytest.mark.parametrize(
    "change, reason",
    [
        ("bf16 experts", "routed experts on None"),
        ("fused", "the shared expert fused (layers 1)"),
        ("fp4 projection", "in_proj_qkvz"),
        ("odd", "3 launches a step"),
    ],
)
def test_model_falls_back(monkeypatch, model, change, reason):
    """A loaded model the launches cannot read leaves every step as it was."""
    layer = model.layers[1]
    if change == "bf16 experts":
        layer.mlp.experts.routed_experts.quant_method.mxfp4_backend = None
    elif change == "fused":
        layer.mlp.shared_expert = None
    elif change == "fp4 projection":
        layer.linear_attn.in_proj_qkvz = _w(SH.QKVZ, SH.HIDDEN // 2, dtype=torch.uint8)
    else:
        del model.layers[0]
        model.end_layer = 2
    lines = _log(monkeypatch, "warning")
    assert R.build(model, CONFIG) is None
    assert reason in lines[0]
    assert not model.appended and model.mono  # as they were


def test_the_older_launches_are_dropped(lm):
    """They hold the experts' tensors that `append_shared_expert` replaces, 16 GB."""
    assert lm.model.mono is None


def test_the_shared_expert_joins_the_routed_ones(monkeypatch):
    """VLLM's parameters keep the routed experts' values and views, and the copy is
    where the launches look for expert `EXPERTS`."""
    names = "w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"
    sizes = (8, 6), (8, 2), (4, 10), (4, 3)
    own = [torch.randint(0, 256, size, dtype=torch.uint8) for size in sizes]
    monkeypatch.setattr(R, "shared_expert_mxfp4", lambda expert: own)
    routed = SimpleNamespace(
        **{
            name: torch.nn.Parameter(
                torch.randint(0, 256, (3, *size), dtype=torch.uint8), False
            )
            for name, size in zip(names, sizes)
        }
    )
    routed.w13_weight.is_shuffled = True
    before = {name: getattr(routed, name).clone() for name in names}
    experts = SimpleNamespace(routed_experts=routed)
    R.append_shared_expert(SimpleNamespace(experts=experts, shared_expert=None))
    for name, copy in zip(names, own):
        weight = getattr(routed, name)
        assert torch.equal(weight, before[name])
        at = R._shared(weight) - weight.untyped_storage().data_ptr()
        stored = torch.empty(0, dtype=torch.uint8).set_(weight.untyped_storage())
        assert torch.equal(stored[at:].view_as(copy), copy)
    assert routed.w13_weight.is_shuffled


def test_cache_falls_back(monkeypatch, lm, step):
    """A GDN state the launches cannot update does too, and the next cache is
    looked at again."""
    lines = _log(monkeypatch, "warning")
    lm.model.bind(ssm_dtype=BF)
    lm.specialized_decode.bind_caches()
    assert "recurrent state torch.bfloat16" in lines[0]
    assert step(32) == "stock"
    lm.model.bind()
    lm.specialized_decode.bind_caches()
    assert step(32) == "one"


# --------------------------------------------------------------------------
# steps
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows, fields, taker",
    [
        (1, {}, "layer"),
        (2, {}, "layer"),
        (4, dict(num_decodes=3), "layer"),
        (8, {}, "layer"),
        (5, {}, "stock"),  # no graph of this width, so no build
        (16, {}, "one"),
        (16, dict(num_decodes=9), "one"),
        (17, {}, "one"),
        (128, {}, "one"),
        (128, dict(num_decodes=100), "one"),  # a graph's padding rows
        (24, {}, "stock"),  # no graph of this width
        (129, {}, "stock"),
        (192, {}, "stock"),
        (32, dict(num_prefills=1, num_decodes=31), "stock"),
        (32, dict(mode=CUDAGraphMode.PIECEWISE), "stock"),
        (32, dict(num_decodes=0, num_spec_decodes=8), "stock"),
        (32, dict(non_spec_state_indices_tensor=STATES[:64:2]), "stock"),
    ],
)
def test_which_steps(step, rows, fields, taker):
    assert step(rows, **fields) == taker


@pytest.mark.parametrize(
    "verify, moe_fmt, requests",
    [
        (1, "mxfp4", (2, 8)),
        (1, "bf16", (1, 8)),
        (4, "mxfp4", (1, 4)),
        (4, "bf16", (1, 4)),
    ],
)
def test_requests_of_a_narrow_step(verify, moe_fmt, requests):
    """Without MTP `MonoDecode` leaves 9 to 16 requests to vLLM's decode, and one
    request with MXFP4 experts too."""
    assert request_range(verify, moe_fmt) == requests


@pytest.mark.parametrize(
    "lm, rows, taker",
    [
        ((1, 2, 4, 8), 8, "layer"),
        ((1, 2, 4, 8), 16, "stock"),
        ((16, 32), 32, "one"),
        ((16, 32), 8, "stock"),
    ],
    indirect=["lm"],
)
def test_graphs_of_one_kernel_only(lm, step, rows, taker):
    """A deployment of at most 8 requests, or without decode graphs that small, has
    only the launcher its graphs need."""
    decode = lm.specialized_decode
    assert (decode.few is None) == (min(decode.config.widths) > 8)
    assert (decode.many is None) == (max(decode.config.widths) <= 8)
    assert step(rows) == taker


def _entries(table) -> dict:
    return dict(zip(one.TABLE, table.tolist()))


def test_launches_of_a_step(lm, step):
    """The launches around vLLM's parts, their layers and barrier slots, and the
    layers' pointers."""
    step(32)
    la, layers, calls = lm.specialized_decode.launch, lm.model.layers, lm.model.calls
    names = ["squares", "one", "ple", "squares", "one", "one", "qsa", "one"]
    assert [c[0] for c in calls] == names
    assert [c[2]["starts"] for c in calls if c[0] == "squares"] == [True, False]
    launches = [c for c in calls if c[0] == "one"]
    assert {c[1] for c in launches} == {one.Build(L.QWEN4_35B, 32, SH.RI)}
    args = [c[2] for c in launches]
    assert [(a["layer"], a["which"]) for a in args] == [
        (0, one.GDN),
        (1, one.GDN),
        (2, one.FRONT),
        (2, one.BACK),
    ]
    assert [a["sync"] for a in args] == [*la.slots] * 2
    assert all({a["sync"], a["sync_next"]} == {*la.slots} for a in args)
    _, x, qkv, index_qk, out, gate = calls[6]
    for i, a in enumerate(args):
        layer, at = layers[a["layer"]], _entries(a["table"])
        ex = layer.mlp.experts.routed_experts
        want = {
            "state": la.state,
            "x": x,
            "a_norm": layer.attn_hyper_connection.hc_norm.weight,
            "m_up": layer.mlp_hyper_connection.input_mix_weight_up.weight,
            "w13": ex.w13_weight,
            "w2s": ex.w2_weight_scale,
        }
        if i < 2:
            gdn = layer.linear_attn
            conv, ssm = gdn.kv_cache
            want |= {
                "w_qkvz": gdn.in_proj_qkvz.weight,
                "w_out": gdn.out_proj.weight,
                "st_idx": STATES,
                "conv_state": conv,
                "ssm": ssm,
            }
            strides = conv.stride(0), ssm.stride(0)
            assert (at["conv_stride"], at["ssm_stride"]) == strides
        else:
            want |= {
                "w_ix": layer.self_attn.indexer.index_qk_proj.weight,
                "w_out": layer.self_attn.o_proj.weight,
                "qkv_out": qkv,
                "ix_out": index_qk,
                "attn": out,
                "gate": gate,
            }
        assert {n: at[n] for n in want} == {n: v.data_ptr() for n, v in want.items()}


def test_launches_of_a_step_of_few_rows(lm, step):
    """The launches around vLLM's parts, their builds, layers and barrier slots, and
    what they read. The state after vLLM's embedding or PLE block is a new one, so its
    launch computes the rows' statistics."""
    assert step(4) == "layer"
    decode, layers, calls = lm.specialized_decode, lm.model.layers, lm.model.calls
    assert [c[0] for c in calls] == ["layer", "ple", "layer", "layer", "qsa", "layer"]
    launches = [c for c in calls if c[0] == "layer"]
    common = dict(tokens=4, tp=1, rip=SH.RI, model=L.QWEN4_35B)
    assert [c[1] for c in launches] == [
        K.LayerBuild(kind="gdn", stats=True, **common),
        K.LayerBuild(kind="gdn", stats=True, **common),
        K.LayerBuild(kind="qsa_front", **common),
        K.LayerBuild(kind="qsa_back", **common),
    ]
    args = [c[2] for c in launches]
    assert [a["layer"] for a in args] == [0, 1, 2, 2]
    assert [a["sync"] for a in args] == [*decode.few.slots] * 2
    for a in args:
        layer = layers[a["layer"]]
        assert a["w13"] is layer.mlp.experts.routed_experts.w13_weight
        gates = layer.mlp.gate.weight, layer.mlp.shared_expert_gate.weight
        assert torch.equal(a["w_gate"], torch.cat(gates))
    gdn = layers[1].linear_attn
    assert args[1]["w_qkvz"] is gdn.in_proj_qkvz.weight
    assert args[1]["w_out"] is gdn.out_proj.weight
    assert args[1]["ssm"] == gdn.kv_cache[1].data_ptr()
    assert args[1]["st_idx"].data_ptr() == STATES.data_ptr()
    # a step of either kernel counts, and its fail-stop sees both kernels' waits
    assert decode.few.epoch is decode.many.epoch is decode.launch.epoch
    assert decode.few.health is decode.many.health is decode.failstop.health


def test_a_wait_that_gave_up_is_named():
    """A launch's pieces share their code, so its records do not say the layer."""
    words = [0] * RECORD_WORDS + [
        *(1, SITE_GRID, 1, 2, 3, 950, UNKNOWN_LAYER, launch_id("one", 64)),
        *[0] * (RECORD_WORDS - 8),
    ]
    text = describe_records(decode_records(words))
    assert (
        "CTA 3 at grid barrier, layer unknown (one s64): seen 1, waited for 2" in text
    )


def test_a_graph_s_warmup_runs_both(lm, step):
    """The PIECEWISE graph of the size captures vLLM's forward, which has to have
    run in the warm-up as well."""
    padding = torch.ones(32, dtype=torch.bool)
    assert step(32, mode=CUDAGraphMode.NONE, is_padding=padding) == "stock"
    assert any(c[0] == "one" for c in lm.model.calls)
    padding[0] = False
    assert step(32, mode=CUDAGraphMode.NONE, is_padding=padding) == "one"


def test_a_capture_needs_its_warmup(monkeypatch, lm, step):
    """The tables of pointers are written in the warm-up, for every width."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="captured without its warm-up"):
        step(32)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    step(64)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert step(32) == "one"


def test_a_grown_cache_keeps_its_tables(lm, step):
    """An extensible KV cache re-binds its views at the same addresses with the
    final block count; the graphs captured before that go on. Another cache gets
    tables of its own."""

    def tables():
        step(32)
        return [c[2]["table"] for c in lm.model.calls if c[0] == "one"]

    old = tables()
    for layer in lm.model.layers[:2]:
        gdn = layer.linear_attn
        gdn.kv_cache = [state[:3] for state in gdn.kv_cache]
    assert all(a is b for a, b in zip(tables(), old))
    lm.model.bind()
    lm.specialized_decode.bind_caches()
    new = tables()
    ssm = lm.model.layers[1].linear_attn.kv_cache[1]
    assert _entries(new[1])["ssm"] == ssm.data_ptr() != _entries(old[1])["ssm"]


def test_weights_are_not_reloaded(lm):
    with pytest.raises(RuntimeError, match="Qwen4-35B-A3B.*does not support reloading"):
        lm.load_weights([])
