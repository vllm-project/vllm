# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused projections of a sparse MQA layer against float64 products and the stock
kernels that quantize them and write the caches."""

from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F

from tests.models.mistral.mistral5.nvidia.specialized_decode import (
    test_mistral5_specialized_decode as executors,
)
from tests.utils import multi_gpu_marks
from vllm.benchmarks.forward.capture import ForwardBench
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
    swizzle_mxfp8_scale,
)
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.models.mistral.mistral5.nvidia.indexer import (
    _fused_indexer_k_norm_cache_kernel,
    _mistral5_indexer_q_quant_scale,
)
from vllm.models.mistral.mistral5.nvidia.sparse_mqa import MistralSparseMQAAttention
from vllm.models.mistral.mistral5.nvidia.sparse_mqa_fp8_cache import write_fp8_rows
from vllm.models.mistral.mistral5.nvidia.specialized_decode import (
    attention_front as front,
)
from vllm.models.mistral.mistral5.nvidia.specialized_decode.attention import (
    FusedAttention,
)
from vllm.models.mistral.mistral5.nvidia.specialized_decode.stages import Read, Step
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100 GPU",
)
PADDED, WEIGHT_SCALE = 32, 512**-0.5
BLOCKS, PAGE, TOP_K = 4, 64, 2048
SENTINEL = 0xAB
KV_FLOOR = 1e-4  # above the scales of "tiny" inputs


class Outputs(NamedTuple):
    q: torch.Tensor
    kv: torch.Tensor
    index_q: torch.Tensor
    index_weights: torch.Tensor
    index_k: torch.Tensor
    topk: torch.Tensor


class Layer:
    """`mx`: MXFP8 weights at Nano's shape, else BF16 at that of a Flash TP4 rank."""

    def __init__(self, mx: bool):
        self.k, self.q_heads, self.index_heads = (3072, 16, 4) if mx else (5632, 8, 8)
        self.mx, self.q_size = mx, self.q_heads * 256
        K = self.k
        g = torch.Generator("cuda").manual_seed(0)
        randn = lambda *s: torch.randn(*s, device="cuda", generator=g)

        def weight(rows):
            blocks = torch.exp(randn(rows, K // 32, 1)).expand(-1, -1, 32)
            w = (0.02 * randn(rows, K) * blocks.reshape(rows, K)).bfloat16()
            if not mx:
                return w.double(), front.Weight(w)
            fp8, scale = mxfp8_e4m3_quantize(w)
            scale = scale.view(rows, -1).contiguous()
            stock_scale = swizzle_mxfp8_scale(scale, rows, K)
            return dequantize(fp8, scale), front.Weight(fp8.contiguous(), stock_scale)

        norm = lambda n: (
            (1 + 0.1 * randn(n)).bfloat16(),
            (0.05 * randn(n)).bfloat16(),
            1e-6,
        )
        self.qkv, qkv = weight(self.q_size + 512)
        self.wq, wq = weight(self.index_heads * 128)
        self.wk = (0.02 * randn(128 + self.index_heads, K)).bfloat16()
        self.q_norm, self.k_norm = norm(K), norm(128)
        self.front = front.AttentionFront(
            qkv, wq, self.wk, self.q_norm, self.k_norm, padded_heads=PADDED,
            weight_scale=WEIGHT_SCALE, q_floor=1e-10, k_floor=1e-10, kv_floor=KV_FLOOR,
        )  # fmt: skip
        self.front.prepare()
        self.randn = randn

    def outputs(self) -> Outputs:
        full = lambda *s: torch.full(s, SENTINEL, dtype=torch.uint8, device="cuda")
        rows = front.MAX_ROWS
        return Outputs(
            torch.zeros(rows, self.q_heads, 256, dtype=torch.bfloat16, device="cuda"),
            full(BLOCKS, PAGE, 528),
            torch.zeros(rows, PADDED, 128, dtype=torch.float8_e4m3fn, device="cuda"),
            torch.zeros(rows, PADDED, dtype=torch.bfloat16, device="cuda"),
            full(BLOCKS, PAGE, 132),
            torch.full((rows, TOP_K), 7, dtype=torch.int32, device="cuda"),
        )

    def run(self, x, slots, index_slots, out: Outputs) -> None:
        r = x.shape[0]
        self.front(
            x, slots, out.q[:r], out.kv, index_slots, out.index_q[:r],
            out.index_weights[:r], out.index_k, out.topk[:r],
        )  # fmt: skip

    def inputs(self, rows: int, kind: str):
        x = self.randn(rows, self.k) * torch.exp(0.5 * self.randn(self.k))
        if kind == "outliers":
            x = torch.where(self.randn(rows, self.k) > 3, x * 1000, x)
        elif kind == "zeros":
            x[::2] = 0
        elif kind == "tiny":
            x = x * 1e-20
        slots = torch.randperm(BLOCKS * PAGE, device="cuda")[: 2 * rows]
        slots, index_slots = slots.chunk(2)
        if rows > 2:  # padding rows write no cache
            slots, index_slots = slots.clone(), index_slots.clone()
            slots[1] = index_slots[1] = -1
        return x.bfloat16(), slots, index_slots

    def linear_input(self, x):
        return dequantize(*mxfp8_e4m3_quantize(x)) if self.mx else x.double()


def dequantize(fp8, scale):
    scale = torch.exp2(scale.view(*fp8.shape[:-1], -1).double() - 127)
    return fp8.double() * scale.repeat_interleave(32, -1)


@pytest.fixture(scope="module", params=[True, False], ids=["mxfp8", "bf16"])
def layer(request):
    return Layer(request.param)


def assert_product(got, x, w):
    """BF16 `got` is `x @ w.T` rounded, up to FP32 summation error."""
    exact, magnitude = x @ w.T, x.abs() @ w.abs().T
    rounding = exact.abs() * 2.0**-8
    summation = magnitude * (x.shape[1] * 2.0**-24)
    assert ((got.double() - exact).abs() <= rounding + summation + 1e-38).all()


def assert_fp8(got, ref, scale, slack=0.0):
    """Values that differ are one FP8 step apart (plus `slack` of the row's RMS)."""
    step = torch.maximum(ref.abs() / 8, scale * 2.0**-9)
    slack = slack * ref.square().mean(-1, keepdim=True).sqrt()
    assert ((got - ref).abs() <= step + slack).all()


def cache_rows(cache, slots):
    return cache[slots // PAGE, slots % PAGE]


def kv_values(rows):
    fp8 = rows[:, :512].contiguous().view(torch.float8_e4m3fn).double()
    scale = rows[:, 512:].contiguous().view(torch.float32).double()
    return fp8.view(-1, 4, 128), scale.unsqueeze(-1)


def index_k_values(cache, slots):
    flat = cache.view(BLOCKS, -1)
    keys = flat[:, : PAGE * 128].reshape(-1, 128)[slots]
    scales = flat[:, PAGE * 128 :].reshape(-1, 4)[slots]
    assert (scales == scales[:, :1]).all()
    return (
        keys.view(torch.float8_e4m3fn).double(),
        torch.exp2(scales[:, :1].double() - 127),
    )


@pytest.mark.parametrize("kind", ["normal", "outliers", "zeros", "tiny"])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 7, 8, 16, 25, 32])
def test_front_matches_reference(layer, rows, kind):
    x, slots, index_slots = layer.inputs(rows, kind)
    out = layer.outputs()
    heads = layer.index_heads
    layer.run(x, slots, index_slots, out)

    xq = layer.linear_input(x)
    assert_product(out.q[:rows].flatten(1), xq, layer.qkv[: layer.q_size])

    written = slots >= 0
    ref = layer.outputs()
    kv = (xq @ layer.qkv[layer.q_size :].T).bfloat16()
    write_fp8_rows(kv[:, :256], kv[:, 256:], ref.kv, slots, scale_floor=KV_FLOOR)
    (got, scale), (want, want_scale) = (
        kv_values(cache_rows(c, slots[written])) for c in (out.kv, ref.kv)
    )
    assert_fp8(got * scale, want * want_scale, torch.maximum(scale, want_scale))
    assert ((scale / want_scale).log2().abs() <= 1).all()

    # The stock LayerNorm rounds differently, which can flip an FP8 input value.
    normed = layer.linear_input(F.layer_norm(x, (layer.k,), *layer.q_norm))
    index_q = (normed @ layer.wq.T).bfloat16().view(rows, heads, 128)
    kw = (x.double() @ layer.wk.double().T).bfloat16()
    want, weights = _mistral5_indexer_q_quant_scale(
        index_q, kw[:, 128:].contiguous(), PADDED, WEIGHT_SCALE, 1e-10
    )
    # The query's scale is folded into the head weight: compare their product.
    values = lambda q, w: q.double() * w.double().unsqueeze(-1)
    got = values(out.index_q[:rows], out.index_weights[:rows])
    want = values(want, weights)
    assert (got[:, heads:] == 0).all()
    got, want = got[:, :heads], want[:, :heads]
    amax = want.abs().amax(-1, keepdim=True)
    summation = (
        x.double().abs() @ layer.wk[128:].double().abs().T * (layer.k * 2.0**-24)
    )
    summation = summation * index_q.double().abs().amax(-1) * WEIGHT_SCALE
    bound = want.abs() / 8 + amax * (0.02 + 2.0**-6) + 2 * summation.unsqueeze(-1)
    assert ((got - want).abs() <= bound + 1e-38).all()

    _fused_indexer_k_norm_cache_kernel[(rows,)](
        kw, kw.stride(0), *layer.k_norm, index_slots, rows,
        ref.index_k.view(torch.float8_e4m3fn), ref.index_k.view(torch.int32),
        PAGE, ref.index_k.stride(0), 1e-10, INDEX_K_DIM=128, INDEX_K_BLOCK_SIZE=128,
        INDEXER_CACHE_MX_SCALE=True, FP8_MAX=448.0, USE_FNUZ=False, num_warps=1,
    )  # fmt: skip
    (got, scale), (want, want_scale) = (
        index_k_values(c, index_slots[written]) for c in (out.index_k, ref.index_k)
    )
    assert_fp8(
        got * scale, want * want_scale, torch.maximum(scale, want_scale), slack=0.02
    )

    assert (out.topk[:rows] == -1).all() and (out.topk[rows:] == 7).all()
    # Nothing else is written.
    others = torch.ones(BLOCKS * PAGE, dtype=torch.bool, device="cuda")
    others[slots[written]] = False
    assert (out.kv.view(-1, 528)[others] == SENTINEL).all()
    others[:] = True
    others[index_slots[written]] = False
    flat = out.index_k.view(BLOCKS, -1)
    assert (flat[:, : PAGE * 128].reshape(-1, 128)[others] == SENTINEL).all()
    assert (flat[:, PAGE * 128 :].reshape(-1, 4)[others] == SENTINEL).all()


def test_nan_padding_row_stays_in_its_row(layer):
    """Padding rows of a served batch hold NaN after the first GDP layer."""
    for rows in (3, 8, front.MAX_ROWS):
        x, slots, index_slots = layer.inputs(rows, "normal")
        clean, padded = layer.outputs(), layer.outputs()
        layer.run(x, slots, index_slots, clean)
        x[1] = torch.nan
        layer.run(x, slots, index_slots, padded)
        for out in (clean, padded):
            out.q[1], out.index_q[1], out.index_weights[1] = 0, 0, 0
        for a, b in zip(clean, padded):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_graph_replay_is_bitwise_eager(layer):
    """Back-to-back launches with PDL, each reading what the previous one wrote."""
    for rows in (1, 4, 16, front.MAX_ROWS):
        x, slots, index_slots = layer.inputs(rows, "normal")
        source, eager, graphed = x.clone(), layer.outputs(), layer.outputs()

        def chain(out, x=x, slots=slots, index_slots=index_slots, rows=rows):
            y = x
            for _ in range(8):
                layer.run(y, slots, index_slots, out)
                y = out.q[:rows].flatten(1).repeat(1, 3)[:, : layer.k].clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            chain(graphed)
        for _ in range(50):
            x.copy_(source * layer.randn(1).bfloat16())
            chain(eager)
            graph.replay()
            for a, b in zip(eager, graphed):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _randomize(module: torch.nn.Module, g: torch.Generator) -> None:
    """Dummy loading gives parameters of one shape the same values."""
    for name, p in module.named_parameters():
        if name.endswith("scale"):
            p.view(torch.uint8).random_(120, 124, generator=g)
        else:
            p.copy_(torch.randn(p.shape, device=p.device, generator=g))


class _StageBench(ForwardBench):
    """In a stock step, every sparse MQA layer also runs as the fused stage, with the
    last request as NaN padding if there are others."""

    def _capture_and_time(self) -> torch.Tensor:
        stages = self.runner.model.specialized_decode.stages
        stock = MistralSparseMQAAttention.forward
        g = torch.Generator("cuda").manual_seed(0)
        # A reload writes views of the weights, outside inference mode.
        assert not any(p.is_inference() for p in self.runner.model.parameters())
        stages.prepare({"gdp": (), "attention": range(1, front.MAX_ROWS + 1)})
        for attn in stages._modules["attention"]:  # new weights, as by a reload
            _randomize(attn, g)
            finalize_model_weights(attn)
        checked, scored = [], []

        def compare(attn, hidden_states, normed_hidden_states=None):
            x = hidden_states if normed_hidden_states is None else normed_hidden_states
            stage = stages.select("attention", len(x))
            if not isinstance(stage, FusedAttention):
                return stock(attn, hidden_states, normed_hidden_states)
            metadata = get_forward_context().attn_metadata
            layer, index = attn.attn, attn.indexer.k_cache
            kv, index_k = layer.kv_cache, index.kv_cache
            slots = metadata[layer.layer_name].slot_mapping
            index_slots = metadata[index.prefix].slot_mapping
            assert not torch.equal(slots, index_slots)
            blocks = torch.unique(slots[slots >= 0] // kv.shape[2])
            index_blocks = torch.unique(
                index_slots[index_slots >= 0] // index_k.shape[1]
            )
            saved = slots.clone(), index_slots.clone()
            live = max(len(x) - 4, min(len(x), 4))
            padded = x.clone()
            padded[live:] = torch.nan
            slots[live:], index_slots[live:] = -1, -1

            def run(forward):
                kv[blocks], index_k[index_blocks] = 0, 0
                output, (q, weights) = forward(), scored.pop()
                query = q[:live].double() * weights[:live, :, None].double()
                return output, query, kv[blocks], index_k[index_blocks]

            step, read = Step(len(x), metadata), Read(padded, padded)
            hook = attn.indexer.indexer_op.register_forward_pre_hook(
                lambda op, args: scored.append((args[1].clone(), args[3].clone()))
            )
            got, query, *caches = run(lambda: stage(step, attn, read))
            want, stock_query, *stock_caches = run(lambda: stock(attn, padded, padded))
            hook.remove()
            if attn.o_proj.reduce_results:
                got = tensor_model_parallel_all_reduce(got)
            for a, b in (
                (got[:live].double(), want[:live].double()),
                (query, stock_query),
            ):
                assert (a - b).norm() < 0.02 * b.norm()
            for a, b in zip(caches, stock_caches, strict=True):
                assert (a != b).sum() < 0.25 * (b != 0).sum()
            checked.append(len(x))
            slots.copy_(saved[0]), index_slots.copy_(saved[1])
            return stock(attn, hidden_states, normed_hidden_states)

        MistralSparseMQAAttention.forward = compare
        try:
            output = self._run_model()
        finally:
            MistralSparseMQAAttention.forward = stock
        assert len(checked) > 1
        self.result["equal"] = []
        return output


@pytest.mark.parametrize(
    ("model", "tp_size"),
    [("nano", 1), pytest.param("flash", 4, marks=multi_gpu_marks(num_gpus=4))],
)
def test_stage_matches_stock_layer(tmp_path, model: str, tp_size: int):
    """The output and both caches, whose slot mappings differ."""
    torch.multiprocessing.spawn(
        executors.run_bench,
        args=(
            tp_size,
            get_open_port(),
            executors.config_checkpoint(tmp_path, model),
            _StageBench,
            {"gdp": "4-64:fused", "attention": "1-64:fused"},
            1024,  # below the top-k, where ties in the zeroed index cache don't matter
        ),
        nprocs=tp_size,
    )
