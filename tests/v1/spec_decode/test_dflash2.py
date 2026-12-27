# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import MethodType, SimpleNamespace
from unittest import mock

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from vllm.config import CacheConfig, CompilationConfig, CompilationMode
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen3_dflash2 import (
    _grouped_conv,
    _score_edges,
    _score_edges_reference,
)
from vllm.platforms import current_platform
from vllm.v1.watermarking.gumbel import GumbelWatermarker
from vllm.v1.watermarking.spec_decode import DraftWatermarker
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator


@pytest.mark.parametrize("block_size", [5, 8])
def test_grouped_conv_matches_reference(block_size: int):
    torch.manual_seed(0)
    batch, taps, num_groups, group_size = 3, 3, 4, 2
    hidden = torch.randn(batch * block_size, num_groups * group_size)
    delta = torch.randn(batch * block_size, taps, num_groups)
    base = torch.randn(taps, num_groups * group_size)

    actual = _grouped_conv(
        hidden, delta, base, block_size, num_groups, group_size, taps
    )
    hidden_blocks = hidden.view(batch, block_size, num_groups, group_size)
    expected = torch.zeros_like(hidden_blocks)
    base = base.view(taps, num_groups, group_size)
    delta = delta.view(batch, block_size, taps, num_groups)
    for position in range(block_size):
        for tap in range(min(taps, position + 1)):
            expected[:, position] += (
                base[tap] + delta[:, position, tap, :, None]
            ) * hidden_blocks[:, position - tap]

    torch.testing.assert_close(actual, expected.flatten(0, 1).flatten(-2))


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
@pytest.mark.parametrize(
    "rows,width,query,group,taps",
    [
        (8, 5120, 8, 16, 2),
        (64, 5120, 8, 16, 2),
        (256, 5120, 8, 16, 2),
        (15, 143, 5, 11, 3),
    ],
)
@pytest.mark.parametrize("warps", [None, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_beam_conv_residual_norm(rows, width, query, group, taps, warps, dtype):
    """Dtype rounding and request boundaries survive residual/norm fusion."""
    from vllm import _custom_ops as ops
    from vllm.models.beam import conv_residual_norm

    torch.manual_seed(42)
    hidden = torch.randn(rows, width, device="cuda", dtype=dtype)
    residual = torch.randn_like(hidden)
    weight = torch.randn(width, device="cuda", dtype=hidden.dtype)
    base = torch.randn(taps, width, device="cuda", dtype=hidden.dtype)
    delta = torch.randn(
        rows, 2, taps, width // group, device="cuda", dtype=hidden.dtype
    )[:, 1]
    expected = _grouped_conv(hidden, delta, base, query, width // group, group, taps)
    expected_residual = residual.clone()
    ops.fused_add_rms_norm(expected, expected_residual, weight, 1e-6)
    actual, actual_residual = conv_residual_norm(
        hidden, delta, base, residual, weight, 1e-6, query, group, num_warps=warps
    )
    tolerance = {torch.bfloat16: 0.015625, torch.float16: 0.002, torch.float32: 3e-6}[
        dtype
    ]
    residual_tolerance = 0 if dtype == torch.bfloat16 else tolerance
    torch.testing.assert_close(
        actual_residual,
        expected_residual,
        rtol=residual_tolerance,
        atol=residual_tolerance,
    )
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "batch,num_groups,group_size,block_size,taps",
    [
        (7, 13, 11, 5, 1),
        (7, 13, 11, 5, 3),
        (7, 13, 11, 8, 2),
        (16, 64, 16, 8, 2),
        (16, 160, 16, 8, 2),
    ],
)
def test_grouped_conv_triton_matches_reference(
    dtype: torch.dtype,
    batch: int,
    num_groups: int,
    group_size: int,
    block_size: int,
    taps: int,
):
    torch.manual_seed(0)
    device = current_platform.device_type
    rows = batch * block_size
    hidden = torch.randn(rows, num_groups * group_size, device=device, dtype=dtype)
    base = torch.randn(taps, num_groups * group_size, device=device, dtype=dtype)
    projected = torch.randn(rows, 2, taps, num_groups, device=device, dtype=dtype)
    delta = projected[:, 1]

    actual = _grouped_conv(
        hidden, delta, base, block_size, num_groups, group_size, taps
    )

    hidden_blocks = hidden.float().view(batch, block_size, num_groups, group_size)
    expected = torch.zeros_like(hidden_blocks)
    base_blocks = base.float().view(taps, num_groups, group_size)
    delta_blocks = delta.float().view(batch, block_size, taps, num_groups)
    for position in range(block_size):
        for tap in range(min(taps, position + 1)):
            expected[:, position] += (
                base_blocks[tap] + delta_blocks[:, position, tap, :, None]
            ) * hidden_blocks[:, position - tap]

    torch.testing.assert_close(
        actual,
        expected.flatten(0, 1).flatten(-2).to(dtype),
        rtol=1e-2 if dtype is torch.bfloat16 else 1e-5,
        atol=1e-2 if dtype is torch.bfloat16 else 1e-5,
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("rows,heads", [(8, 1), (64, 2), (256, 1)])
def test_beam_fused_context_kv(rows, heads):
    """All layer pointers and strided cache pages match the staged context path."""
    from vllm import _custom_ops as ops
    from vllm.models.common.ops.draft_context_kv import store_context_kv

    torch.manual_seed(42)
    layers, dim, page = 5, 128, 16
    kv = torch.randn(rows, layers, 2, heads, dim, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(layers, dim, device="cuda", dtype=kv.dtype)
    positions = torch.arange(rows, device="cuda", dtype=torch.int64)
    angles = torch.randn(rows, dim // 2, device="cuda")
    rope = torch.cat((angles.cos(), angles.sin()), -1).to(kv.dtype)
    staged = kv.permute(2, 1, 0, 3, 4).contiguous()
    keys = torch.empty_like(staged[0])
    ops.rms_norm(keys, staged[0], weight, 1e-6)
    ops.rotary_embedding(
        positions.repeat(layers), keys.view(layers * rows, -1), None, dim, rope, True
    )
    values = staged[1]
    storage = torch.randn(
        (rows + page - 1) // page,
        layers,
        heads,
        page,
        2 * dim,
        device="cuda",
        dtype=kv.dtype,
    )
    expected = storage.clone()
    slots = positions.flip(0)[:-1].contiguous()
    slots[::3] = -1
    valid = slots >= 0
    ids = slots[valid]
    for layer in range(layers):
        expected[ids // page, layer, :, ids % page, :dim] = keys[layer, :-1][valid]
        expected[ids // page, layer, :, ids % page, dim:] = values[layer, :-1][valid]
    caches = storage.unbind(1)
    pointers = torch.tensor(
        [c.data_ptr() for c in caches], device="cuda", dtype=torch.int64
    )
    store_context_kv(kv, weight, positions, rope, pointers, slots, caches[0], 1e-6)
    torch.testing.assert_close(storage, expected, rtol=0.01, atol=0.015625)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("rows", [1, 8, 65, 2048])
@pytest.mark.parametrize("cache_dtype", ["fp8_e4m3", "fp8_e5m2"])
def test_beam_fp8_context_cache_matches_backend_and_replays(rows, cache_dtype):
    """Quantize rounded context K/V with each layer's live scales and slot mask."""
    from vllm import _custom_ops as ops
    from vllm.models.common.ops.draft_context_kv import store_context_kv

    torch.manual_seed(42)
    layers, heads, dim, page = 3, 2, 128, 16
    kv = torch.randn(rows, layers, 2, heads, dim, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(layers, dim, device="cuda", dtype=kv.dtype)
    positions = torch.arange(rows, device="cuda")
    angles = torch.randn(rows, dim // 2, device="cuda")
    rope = torch.cat((angles.cos(), angles.sin()), -1).to(kv.dtype)
    shape = ((rows + page - 1) // page, layers, heads, page, 2 * dim)
    bf16 = torch.zeros(shape, device="cuda", dtype=kv.dtype)
    actual = torch.zeros(shape, device="cuda", dtype=torch.uint8)
    expected = torch.zeros_like(actual)
    dtype = torch.float8_e4m3fn if cache_dtype == "fp8_e4m3" else torch.float8_e5m2
    scales = torch.tensor([[0.01, 0.02], [0.5, 1.5], [2.0, 3.0]], device="cuda")
    scale_ptrs = torch.tensor(
        [s.data_ptr() for pair in scales.unbind() for s in pair.unbind()],
        device="cuda",
    )

    def pointers(storage):
        return torch.tensor([c.data_ptr() for c in storage.unbind(1)], device="cuda")

    slots = positions.flip(0).contiguous()
    slots[1::3] = -1
    args = (kv, weight, positions, rope)
    bf16_ptrs, fp8_ptrs = pointers(bf16), pointers(actual)

    def run():
        store_context_kv(
            *args,
            fp8_ptrs,
            slots,
            actual[:, 0].view(dtype),
            1e-6,
            scale_ptrs,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for factor in (1.0, 0.5):
        scales.mul_(factor)
        kv.mul_(factor)
        store_context_kv(*args, bf16_ptrs, positions, bf16[:, 0], 1e-6)
        for layer in range(layers):
            source = bf16[:, layer].transpose(1, 2).reshape(-1, heads, 2 * dim)
            cache = expected[:, layer].transpose(1, 2)
            ops.reshape_and_cache_flash(
                source[:rows, :, :dim].contiguous(),
                source[:rows, :, dim:].contiguous(),
                cache[..., :dim],
                cache[..., dim:],
                slots,
                cache_dtype,
                scales[layer, 0],
                scales[layer, 1],
            )
        graph.replay()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_selector_edges_match_sequential_reference():
    torch.manual_seed(1)
    batch, steps, top_k, rank = 2, 4, 3, 5
    vocab = 17
    predecessors = torch.randn(vocab, rank)
    successors = torch.randn(vocab, rank)
    candidate_ids = torch.randint(vocab, (batch, steps, top_k))
    unary = torch.randn(batch, steps, top_k)
    hidden = torch.randn(batch, steps, rank)
    anchors = torch.randint(vocab, (batch,))

    actual = _score_edges(
        predecessors,
        successors,
        candidate_ids,
        unary,
        hidden,
        anchors,
        top_k,
    )
    expected = torch.empty_like(actual)
    for step in range(steps):
        pred = (
            anchors[:, None].expand(-1, top_k)
            if step == 0
            else candidate_ids[:, step - 1]
        )
        expected[:, step] = unary[:, step, None] + torch.einsum(
            "bpr,bcr->bpc",
            predecessors[pred] * hidden[:, step, None],
            successors[candidate_ids[:, step]],
        )

    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
@pytest.mark.parametrize(
    "batch,steps,top_k,rank",
    [(1, 1, 3, 5), (1, 15, 8, 128), (32, 15, 16, 256), (3, 5, 17, 65)],
)
@pytest.mark.parametrize("unary_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("anchor_dtype", [torch.int32, torch.int64])
def test_fused_score_edges_match_reference(
    batch, steps, top_k, rank, unary_dtype, anchor_dtype
):
    """The GPU edge kernel keeps the reference's anchors and predecessor
    mapping, and returns FP32 scores whatever the unary dtype."""
    torch.manual_seed(1)
    device = current_platform.device_type
    vocab = 257
    predecessors = torch.randn(vocab, rank, device=device, dtype=torch.bfloat16)
    successors = torch.randn_like(predecessors)
    candidates = torch.randint(vocab, (batch, steps, top_k), device=device)
    unary = torch.randn(batch, steps, top_k, device=device, dtype=unary_dtype)
    hidden = torch.randn(batch, steps, rank, device=device, dtype=torch.bfloat16)
    # Production anchors are a strided view of the query token buffer, and can
    # lie past the draft vocabulary.
    anchors = torch.randint(2 * vocab, (batch * 8,), device=device, dtype=anchor_dtype)[
        ::8
    ]
    args = (predecessors, successors, candidates, unary, hidden, anchors, top_k)
    expected = _score_edges_reference(*args)
    actual = _score_edges(*args)
    assert actual.dtype == expected.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.015625)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
@pytest.mark.parametrize("rows", [8, 64, 256])
def test_beam_draft_qk_norm_rope_cache(rows):
    """Fused query preparation preserves BF16 rounding and ignores padded slots."""
    from vllm import _custom_ops as ops
    from vllm.models.beam import beam_qk_norm_rope

    torch.manual_seed(42)
    qkv = torch.randn(rows, 896, device="cuda", dtype=torch.bfloat16)
    q, k, v = qkv.split((640, 128, 128), -1)
    qw, kw = torch.randn(2, 128, device="cuda", dtype=q.dtype)
    positions = torch.arange(rows, device="cuda", dtype=torch.int64)
    angles = torch.randn(rows, 64, device="cuda")
    rope = torch.cat((angles.cos(), angles.sin()), -1).to(q.dtype)
    oq, ok = torch.empty_like(q), torch.empty_like(k)
    ops.rms_norm(oq.view(-1, 5, 128), q.view(-1, 5, 128), qw, 1e-6)
    ops.rms_norm(ok.view(-1, 1, 128), k.view(-1, 1, 128), kw, 1e-6)
    ops.rotary_embedding(positions, oq, ok, 128, rope, True)
    cache = torch.randn((rows + 15) // 16, 1, 16, 256, device="cuda", dtype=q.dtype)
    expected_cache = cache.clone()
    slots = positions.flip(0).contiguous()
    slots[::3] = -1
    valid = slots >= 0
    slot_ids = slots[valid]
    expected_cache[slot_ids // 16, 0, slot_ids % 16, :128] = ok[valid]
    expected_cache[slot_ids // 16, 0, slot_ids % 16, 128:] = v[valid]
    actual = beam_qk_norm_rope(
        q,
        k,
        qw,
        kw,
        1e-6,
        positions,
        rope,
        128,
        128,
        value=v,
        kv_cache=cache,
        slot_mapping=slots,
    )
    torch.testing.assert_close(actual, (oq, ok), rtol=0.01, atol=0.015625)
    torch.testing.assert_close(cache, expected_cache, rtol=0.01, atol=0.015625)


def _stub_base(monkeypatch, draft_logits):
    """A DFlashSpeculator.__init__ that allocates only what the base class would.

    The real base class fills draft_logits from draft_logits_spec, so callers
    pass a tensor already in that state.
    """

    def init_base(self, _vllm_config, device):
        self.draft_model_config = SimpleNamespace(
            hf_config=SimpleNamespace(dflash_config={"selector_top_k": 3})
        )
        self.max_num_reqs = 2
        self.num_query_per_req = 5
        self.num_speculative_steps = 4
        self.vocab_size = 17
        self.draft_tokens = torch.empty((2, 4), dtype=torch.int64, device=device)
        self.draft_logits = draft_logits

    monkeypatch.setattr(DFlashSpeculator, "__init__", init_base)


def test_selector_leaves_greedy_drafting_without_proposal_logits(monkeypatch):
    """Greedy is the default, and it caches no proposal distribution.

    The base class allocates draft_logits only for "probabilistic"; verification
    reads `draft_logits is None` to decide whether a distribution is on offer, so
    allocating one here would claim a proposal the walk never sampled from.
    """
    _stub_base(monkeypatch, None)
    speculator = DFlash2Speculator(None, torch.device("cpu"))

    assert speculator.draft_logits is None


def test_selector_asks_for_fp32_proposal_logits():
    """The spec the base class allocates from: fp32, filled -inf.

    Not the head dtype -- rounding selector scores to bf16 moves the argmax of a
    candidate row often enough that the walk and the rejection sampler checking it
    would no longer read the same distribution.
    """
    dtype, fill = DFlash2Speculator.draft_logits_spec(None, None)

    assert dtype is torch.float32
    assert fill == float("-inf")


def _draft_vllm_config(monkeypatch, hf_config, dtype=torch.float32):
    """Build a real VllmConfig for instantiating a draft model on CPU."""
    monkeypatch.setattr(
        current_platform,
        "get_attn_backend_cls",
        lambda *args, **kwargs: (
            "vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend"
        ),
    )

    class MockGroup:
        rank_in_group = 0
        world_size = 1

    monkeypatch.setattr(
        "vllm.distributed.parallel_state._TP",
        MockGroup(),
    )

    target_hidden_size = getattr(hf_config, "target_hidden_size", hf_config.hidden_size)
    target_hf_config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": hf_config.vocab_size,
        "hidden_size": target_hidden_size,
        "intermediate_size": hf_config.intermediate_size,
        "num_hidden_layers": 2,
        "num_attention_heads": hf_config.num_attention_heads,
        "num_key_value_heads": hf_config.num_key_value_heads,
        "max_position_embeddings": hf_config.max_position_embeddings,
    }
    vllm_config = create_test_vllm_config(
        target_hf_config,
        model_config_kwargs={"dtype": dtype},
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        compilation_config=CompilationConfig(mode=CompilationMode.NONE),
    )
    speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(
            hf_config=hf_config,
            quantization=None,
        ),
        num_speculative_tokens=4,
        enable_adaptive_verification=False,
        prefill_context_kv_only=False,
    )
    speculative_config.speculator_config = DFlash2SpeculatorConfig(speculative_config)
    vllm_config.speculative_config = speculative_config
    return vllm_config


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("variant", ["dflash2", "lilicorr", "lilicorr_plain"])
def test_candidate_model_decoder_layer_cls(monkeypatch, variant):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.lilicorr import LiLiCorr
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3DecoderLayer
    from vllm.model_executor.models.qwen3_dflash2 import (
        DFlash2Qwen3DecoderLayer,
        DFlash2Qwen3Model,
    )

    hf_config = SimpleNamespace(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        rope_parameters={},
        intermediate_size=512,
        hidden_act="silu",
        dflash_config={
            "selector_rank": 4,
            "selector_top_k": 3,
            "conv_kernel_size": 0 if variant == "lilicorr_plain" else 3,
            "conv_group_size": 0 if variant == "lilicorr_plain" else 2,
            "block_size": 5,
            "lilicorr_candidate_topk": 4,
            "lilicorr_hidden_size": 8,
            "lilicorr_num_layers": 2,
            "lilicorr_num_heads": 2,
            "lilicorr_mlp_ratio": 2.0,
            "lilicorr_factor_dim": 4,
            "lilicorr_vector_eps": 1e-6,
            "lilicorr_logit_scale": 3.0,
            "use_aux_hidden_state": False,
        },
    )
    vllm_config = _draft_vllm_config(monkeypatch, hf_config)

    # Instantiate the model under meta device to avoid parameter allocation issues
    with set_current_vllm_config(vllm_config), torch.device("meta"):
        model_cls = DFlash2Qwen3Model if variant == "dflash2" else LiLiCorr
        model = model_cls(vllm_config=vllm_config)

    assert len(model.layers) == 2
    expected = (
        DFlashQwen3DecoderLayer
        if variant == "lilicorr_plain"
        else DFlash2Qwen3DecoderLayer
    )
    assert type(model.layers[0]) is expected


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("dflash_flag", "top_level_flag", "expected_block_size"),
    [
        (False, None, 5),
        (True, None, 4),
        (None, True, 4),
        (None, False, 5),
        (True, True, 4),
    ],
)
def test_dflash2_conv_block_matches_query_layout(
    monkeypatch, dflash_flag, top_level_flag, expected_block_size
):
    """The grouped conv resets per draft block, so its block must be the number
    of query tokens per request: `1 + K` for fill-in, `K` for anchor-first.
    `sample_from_anchor` may be set in `dflash_config` or at the top level."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3Model

    hf_config = _dflash2_hf_config(dflash_flag, top_level_flag, expected_block_size)
    vllm_config = _draft_vllm_config(monkeypatch, hf_config)
    with set_current_vllm_config(vllm_config), torch.device("meta"):
        model = DFlash2Qwen3Model(vllm_config=vllm_config)

    assert model.layers[0].attention_conv.block_size == expected_block_size


@pytest.mark.skip_global_cleanup
def test_dflash2_layers_replicate_at_draft_tp1(monkeypatch):
    """At `draft_tensor_parallel_size=1` under a TP target every rank holds the
    whole draft layer, also where its KV heads do not split over the TP ranks
    (the GLM-5.4 DFlash2 draft has 12 KV heads, for a TP8 target)."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3Model

    hf_config = _dflash2_hf_config(None, None, 5)
    hf_config.hidden_size, hf_config.head_dim = 384, 16
    hf_config.num_attention_heads, hf_config.num_key_value_heads = 24, 12
    vllm_config = _draft_vllm_config(monkeypatch, hf_config)

    class EightRanks:
        rank_in_group = 3
        world_size = 8

    monkeypatch.setattr("vllm.distributed.parallel_state._TP", EightRanks())
    with set_current_vllm_config(vllm_config), torch.device("meta"):
        model = DFlash2Qwen3Model(vllm_config=vllm_config)

    attn, mlp = model.layers[0].self_attn, model.layers[0].mlp
    assert (attn.num_heads, attn.num_kv_heads) == (24, 12)
    assert tuple(attn.qkv_proj.weight.shape) == ((24 + 2 * 12) * 16, 384)
    assert tuple(attn.o_proj.weight.shape) == (384, 24 * 16)
    assert tuple(mlp.gate_up_proj.weight.shape) == (2 * 512, 384)
    assert tuple(mlp.down_proj.weight.shape) == (384, 512)


@pytest.mark.skip_global_cleanup
def test_dflash2_rejects_conflicting_sample_from_anchor(monkeypatch):
    """A checkpoint that sets `sample_from_anchor` both in `dflash_config` and at
    the top level with different values is ambiguous, so it must not load."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3Model

    hf_config = _dflash2_hf_config(True, False, 4)
    vllm_config = _draft_vllm_config(monkeypatch, hf_config)
    with (
        set_current_vllm_config(vllm_config),
        torch.device("meta"),
        pytest.raises(ValueError, match="Conflicting sample_from_anchor"),
    ):
        DFlash2Qwen3Model(vllm_config=vllm_config)


def _dflash2_hf_config(dflash_flag, top_level_flag, block_size):
    hf_config = SimpleNamespace(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        rope_parameters={},
        intermediate_size=512,
        hidden_act="silu",
        dflash_config={
            "selector_rank": 4,
            "selector_top_k": 3,
            "conv_kernel_size": 3,
            "conv_group_size": 2,
            "block_size": block_size,
            "use_aux_hidden_state": False,
        },
    )
    if dflash_flag is not None:
        hf_config.dflash_config["sample_from_anchor"] = dflash_flag
    if top_level_flag is not None:
        hf_config.sample_from_anchor = top_level_flag
    return hf_config


@pytest.mark.skip_global_cleanup
def test_beam_dflash2_loads_every_checkpoint_tensor(monkeypatch):
    """The exported checkpoint's names load into every parameter but the
    embedding and LM head, which alias the target's."""
    from vllm.config import set_current_vllm_config
    from vllm.models.beam import DFlash2BeamForCausalLM

    hidden, heads, kv_heads, head_dim, ffn, vocab, rank = 64, 4, 2, 16, 128, 100, 8
    taps, groups = 2, 4
    hf_config = SimpleNamespace(
        vocab_size=vocab,
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        intermediate_size=ffn,
        hidden_act="silu",
        is_causal=False,
        layer_types=["sliding_attention"] * 2,
        sliding_window=64,
        dflash_config={
            "block_size": 16,
            "conv_group_size": hidden // groups,
            "conv_kernel_size": taps,
            "final_logit_softcapping": 30,
            "mask_token_id": 99,
            "selector_rank": rank,
            "selector_top_k": 3,
            "target_layer_ids": [0, 1],
        },
    )
    vllm_config = _draft_vllm_config(monkeypatch, hf_config)
    with set_current_vllm_config(vllm_config):
        model = DFlash2BeamForCausalLM(vllm_config=vllm_config)

    target_hidden = vllm_config.model_config.get_hidden_size()
    num_target_layers = len(hf_config.dflash_config["target_layer_ids"])
    shapes = {
        "fc.weight": (hidden, num_target_layers * target_hidden),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
        "candidate_selector.hidden_projection.weight": (rank, hidden),
        "candidate_selector.predecessor_codebook": (vocab, rank),
        "candidate_selector.successor_codebook": (vocab, rank),
    }
    for layer in range(2):
        for conv in ("attention_conv", "mlp_conv"):
            shapes[f"layers.{layer}.{conv}.base_kernel"] = (2, taps, hidden)
            shapes[f"layers.{layer}.{conv}.kernel_projection.weight"] = (
                2 * taps * groups,
                hidden,
            )
        shapes |= {
            f"layers.{layer}.input_layernorm.weight": (hidden,),
            f"layers.{layer}.post_attention_layernorm.weight": (hidden,),
            f"layers.{layer}.self_attn.q_proj.weight": (heads * head_dim, hidden),
            f"layers.{layer}.self_attn.k_proj.weight": (kv_heads * head_dim, hidden),
            f"layers.{layer}.self_attn.v_proj.weight": (kv_heads * head_dim, hidden),
            f"layers.{layer}.self_attn.o_proj.weight": (hidden, heads * head_dim),
            f"layers.{layer}.self_attn.q_norm.weight": (head_dim,),
            f"layers.{layer}.self_attn.k_norm.weight": (head_dim,),
            f"layers.{layer}.mlp.gate_proj.weight": (ffn, hidden),
            f"layers.{layer}.mlp.up_proj.weight": (ffn, hidden),
            f"layers.{layer}.mlp.down_proj.weight": (hidden, ffn),
        }
    torch.manual_seed(0)
    checkpoint = {name: torch.randn(shape) for name, shape in shapes.items()}

    loaded = model.load_weights(iter(checkpoint.items()))
    model.process_weights_after_loading()  # builds the context K/V weights

    assert loaded == {name for name, _ in model.named_parameters()}
    context_kv = [
        checkpoint[f"layers.{layer}.self_attn.{proj}_proj.weight"]
        for layer in range(2)
        for proj in ("k", "v")
    ]
    torch.testing.assert_close(model.model._context_kv_weight, torch.cat(context_kv))
    # Numbered after the target's two layers, so the KV cache keys stay distinct.
    assert model.get_draft_kv_cache_layer_names() == [
        "model.layers.2.self_attn.attn",
        "model.layers.3.self_attn.attn",
    ]
    assert model.get_draft_attn_causal() == [False, False]


@pytest.mark.skip_global_cleanup
def test_dflash_fc_runs_fp32_target_hidden_states_in_draft_dtype(monkeypatch):
    """A target with an FP32 residual stream (e.g. Muse Spark) hands FP32 aux
    hidden states to a bf16 drafter."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM

    hidden = 64
    hf_config = SimpleNamespace(
        vocab_size=100,
        hidden_size=hidden,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        intermediate_size=128,
        hidden_act="silu",
        dflash_config={"mask_token_id": 99, "target_layer_ids": [0, 1]},
    )
    vllm_config = _draft_vllm_config(monkeypatch, hf_config, dtype=torch.bfloat16)
    with set_current_vllm_config(vllm_config):
        model = DFlashQwen3ForCausalLM(vllm_config=vllm_config)
    fc = model.model.fc
    torch.manual_seed(0)
    torch.nn.init.normal_(fc.weight)
    fc.quant_method.process_weights_after_loading(fc)
    target_hidden = vllm_config.model_config.get_hidden_size()
    num_target_layers = len(hf_config.dflash_config["target_layer_ids"])
    aux_hidden_states = torch.randn(
        3, num_target_layers * target_hidden, dtype=torch.float32
    )

    combined = model.combine_hidden_states(aux_hidden_states)

    assert combined.dtype == torch.bfloat16
    torch.testing.assert_close(combined, fc(aux_hidden_states.to(torch.bfloat16)))


def test_conv_projections_use_draft_quant_config(monkeypatch):
    from torch import nn

    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.quantization import modelopt
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3DecoderLayer
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer
    from vllm.model_executor.models.utils import AutoWeightsLoader

    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1)
    )
    monkeypatch.setattr(
        DFlashQwen3DecoderLayer,
        "__init__",
        lambda self, *a, **kw: nn.Module.__init__(self),
    )
    # Exercise the real quantized parameter allocation without selecting a GPU kernel.
    monkeypatch.setattr(
        modelopt,
        "select_linear_kernel",
        lambda *a, **kw: SimpleNamespace(input_quant_key=lambda: None),
    )
    quant_config = modelopt.ModelOptNvFp4Config(
        quant_method="W4A16_NVFP4", is_checkpoint_nvfp4_serialized=True
    )
    speculative_config = SimpleNamespace(
        num_speculative_tokens=7,
        prefill_context_kv_only=False,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace()),
    )
    speculative_config.speculator_config = DFlash2SpeculatorConfig(speculative_config)
    layer = DFlash2Qwen3DecoderLayer(
        SimpleNamespace(
            speculative_config=speculative_config,
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
        config=SimpleNamespace(
            hidden_size=16,
            dflash_config={"conv_kernel_size": 2, "conv_group_size": 2},
        ),
        layer_idx=0,
        prefix="model.layers.0",
        quant_config=quant_config,
    )
    for name in ("attention_conv", "mlp_conv"):
        module = getattr(layer, name)
        projection = module.kernel_projection
        assert projection.weight.dtype == torch.uint8
        assert projection.weight.shape == (32, 8)
        weight = torch.ones_like(projection.weight)
        AutoWeightsLoader(module).load_weights([("kernel_projection.weight", weight)])
        torch.testing.assert_close(projection.weight, weight)
        assert module.base_kernel.dtype == torch.bfloat16


def test_context_kv_uses_quantized_projection_fallback(monkeypatch):
    from torch import nn

    from vllm.model_executor.models import qwen3_dflash

    class Projection(nn.Module):
        def __init__(self, packed_weight):
            super().__init__()
            self.register_buffer("packed_weight", packed_weight)
            self.quant_method = object()
            self.calls = 0

        def forward(self, hidden_states):
            self.calls += 1
            return torch.nn.functional.linear(hidden_states, self.packed_weight), None

    monkeypatch.setattr(
        qwen3_dflash.ops,
        "rms_norm",
        lambda output, hidden_states, weight, eps: output.copy_(hidden_states),
    )
    context_states = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    projections = [
        Projection(
            torch.tensor(
                [
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 1.0],
                    [1.0, -1.0],
                ]
            )
        ),
        Projection(
            torch.tensor(
                [
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [2.0, 0.0],
                    [0.0, 2.0],
                    [-1.0, 0.0],
                    [0.0, -1.0],
                ]
            )
        ),
    ]
    model = SimpleNamespace(
        hidden_norm=SimpleNamespace(weight=nn.Parameter(torch.ones(2))),
        _rms_norm_eps=1e-6,
        _context_kv_proj=None,  # no MXFP8 context projection
    )
    model._normalize_context_states = MethodType(
        qwen3_dflash.DFlashQwen3Model._normalize_context_states, model
    )
    model._project_context_kv_token_major = MethodType(
        qwen3_dflash.DFlashQwen3Model._project_context_kv_token_major, model
    )
    layers_attn = [
        SimpleNamespace(
            qkv_proj=projection,
            q_size=2,
            k_norm=SimpleNamespace(weight=nn.Parameter(torch.ones(2))),
        )
        for projection in projections
    ]
    qwen3_dflash.DFlashQwen3Model._build_context_kv_buffers(
        model,
        layers_attn,
        has_bias=False,
    )
    assert model._fused_kv_weight is None
    assert all(not hasattr(projection, "weight") for projection in projections)

    actual_k, actual_v = qwen3_dflash.DFlashQwen3Model._project_context_kv(
        model,
        context_states,
        num_ctx=2,
        num_layers=2,
        num_kv_heads=1,
        head_dim=2,
    )

    expected_k = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0]], [[2.0, 4.0], [6.0, 8.0]]]
    ).unsqueeze(2)
    expected_v = torch.tensor(
        [[[3.0, -1.0], [7.0, -1.0]], [[-1.0, -2.0], [-3.0, -4.0]]]
    ).unsqueeze(2)
    torch.testing.assert_close(actual_k, expected_k)
    torch.testing.assert_close(actual_v, expected_v)
    assert [projection.calls for projection in projections] == [1, 1]


def test_ripple_draft_skips_context_rope_on_nope_layers(monkeypatch):
    """The Ripple drafter routes to its own class, whose context keys carry RoPE
    exactly where the layer's queries do."""
    from torch import nn

    from vllm.config.speculative import SpeculativeConfig
    from vllm.model_executor.models import qwen3_dflash
    from vllm.model_executor.models.ricursive_dflash2 import RicursiveDFlash2Model

    def draft_config(**kwargs):
        config = SimpleNamespace(
            architectures=["DFlash2DraftModel"], model_type="qwen3", **kwargs
        )
        config.update = lambda d: config.__dict__.update(d)
        return config

    routed = SpeculativeConfig.hf_config_override(draft_config(no_rope_layers=[1]))
    assert routed.architectures == ["DFlash2RicursiveDraftModel"]
    plain = SpeculativeConfig.hf_config_override(draft_config())
    assert plain.architectures == ["DFlash2DraftModel"]

    def fake_rope(positions, query, key, head_size, cache, is_neox):
        # Marks rotated keys with 100 + position.
        query.add_(positions[:, None].to(query.dtype) + 100)

    monkeypatch.setattr(qwen3_dflash.ops, "rotary_embedding", fake_rope)
    model = RicursiveDFlash2Model.__new__(RicursiveDFlash2Model)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(no_rope_layers=[1])
    model._rope_cos_sin_cache = torch.zeros(1)
    model._rope_head_size = 4
    model._rope_is_neox = True

    num_layers, num_ctx, head_dim = 3, 2, 4
    keys = torch.arange(num_layers * num_ctx * head_dim, dtype=torch.float32)
    keys = keys.view(num_layers, num_ctx, 1, head_dim)
    all_k = keys.clone()
    positions = torch.tensor([5, 6])
    model._apply_context_rope(all_k, positions)

    rotated = keys + (positions.float() + 100).view(1, num_ctx, 1, 1)
    torch.testing.assert_close(all_k[0], rotated[0])
    torch.testing.assert_close(all_k[1], keys[1])
    torch.testing.assert_close(all_k[2], rotated[2])


def test_score_edges_keeps_out_of_vocabulary_anchors_in_range():
    """A request in chunked prefill anchors on its next prompt token, which can
    lie past the draft vocabulary (a multimodal placeholder)."""
    generator = torch.Generator().manual_seed(0)
    vocab_size, rank, top_k = 8, 4, 3
    predecessor_table = torch.randn(vocab_size, rank, generator=generator)
    successor_table = torch.randn(vocab_size, rank, generator=generator)
    candidate_ids = torch.randint(0, vocab_size, (2, 5, top_k), generator=generator)
    unary_logits = torch.randn(2, 5, top_k, generator=generator)
    hidden = torch.randn(2, 5, rank, generator=generator)

    def score(anchor_token_ids: list[int]) -> torch.Tensor:
        return _score_edges(
            predecessor_table,
            successor_table,
            candidate_ids,
            unary_logits,
            hidden,
            torch.tensor(anchor_token_ids),
            top_k,
        )

    torch.testing.assert_close(score([vocab_size, 2]), score([vocab_size - 1, 2]))


_EMBEDDING = "vllm.model_executor.layers.vocab_parallel_embedding"


def test_top_k_tokens_stay_in_the_processor_vocabulary(default_vllm_config):
    """A DFlash2 drafter takes candidates from the target's head, which can have
    rows past the draft vocabulary (a padded multimodal vocabulary). The
    candidates index the draft's codebooks, so top-k must not return those rows.
    """
    head_rows, vocab_size, hidden_size = 140, 128, 16
    # One vocabulary shard, so the reductions need no process group.
    with (
        mock.patch(f"{_EMBEDDING}.get_tensor_model_parallel_rank", return_value=0),
        mock.patch(
            f"{_EMBEDDING}.get_tensor_model_parallel_world_size", return_value=1
        ),
    ):
        head = ParallelLMHead(head_rows, hidden_size)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[vocab_size:head_rows] = 1.0
    head.quant_method.process_weights_after_loading(head)
    hidden_states = torch.ones(4, hidden_size, dtype=head.weight.dtype)
    processor = LogitsProcessor(vocab_size)

    _, ids = processor.get_top_k_tokens(head, hidden_states, 4)
    assert (ids < vocab_size).all()
    assert (processor.get_top_tokens(head, hidden_states) < vocab_size).all()


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
@pytest.mark.parametrize("deduplicate_contexts", ["none", "single_turn", "all"])
def test_dflash2_candidate_walk_matches_dense_step_loop_on_cuda(deduplicate_contexts):
    """Fused candidate walk vs `DraftWatermarker.sample` on dense -inf-padded rows."""
    num_reqs, num_steps, top_k, vocab_size, max_num_reqs = 4, 4, 5, 8, 6
    generator = torch.Generator().manual_seed(0)
    candidate_ids = torch.stack(
        [
            torch.randperm(vocab_size, generator=generator)[:top_k]
            for _ in range(num_reqs * num_steps)
        ]
    ).view(num_reqs, num_steps, top_k)
    scores = torch.randn(num_reqs, num_steps, top_k, top_k, generator=generator) * 3
    idx_mapping = torch.tensor([4, 2, 0, -1]).repeat_interleave(num_steps)
    valid = torch.tensor([True, True, True, False])
    temperature = torch.tensor([0.7, 1.0, 0.0, 1.3, 0.6, 0.9])
    seeds = torch.arange(max_num_reqs) * 1000
    sample_pos = torch.arange(num_steps).repeat(num_reqs) + 21
    contexts = torch.randint(0, 3, (num_reqs, 2), generator=generator)
    contexts[0, 0] = -1
    all_token_ids = torch.randint(0, 3, (max_num_reqs, 32), generator=generator)
    cuda = [
        t.cuda()
        for t in (candidate_ids, scores, idx_mapping, temperature, seeds, sample_pos)
    ]
    candidate_ids, scores, idx_mapping, temperature, seeds, sample_pos = cuda

    def draft_watermarker():
        watermarker = DraftWatermarker(
            GumbelWatermarker(key=42, context_width=2),
            max_num_reqs=max_num_reqs,
            device=torch.device("cuda"),
            num_speculative_steps=num_steps,
            deduplicate_contexts=deduplicate_contexts,
            deduplicate_contexts_max_history=None,
        )
        watermarker.prepare(
            contexts=contexts.cuda(),
            enabled=torch.tensor([True, True, False, True]).cuda(),
            all_token_ids=all_token_ids.cuda(),
            prompt_lens=torch.full((max_num_reqs,), 4).cuda(),
            total_lens=torch.full((max_num_reqs,), 24).cuda(),
        )
        return watermarker

    fused = draft_watermarker()
    draft_tokens = torch.zeros(max_num_reqs, num_steps, dtype=torch.int64).cuda()
    realized = torch.zeros(max_num_reqs, num_steps, top_k).cuda()
    fused.sample_candidates(
        candidate_ids,
        scores,
        idx_mapping,
        temperature,
        seeds,
        sample_pos,
        draft_tokens,
        realized,
    )

    reference = draft_watermarker()
    logits_cache = torch.zeros(max_num_reqs, num_steps, vocab_size).cuda()
    rows = torch.arange(num_reqs).cuda()
    previous = torch.zeros(num_reqs, dtype=torch.int64).cuda()
    by_step = [t.view(num_reqs, num_steps) for t in (idx_mapping, sample_pos)]
    reference_tokens, reference_realized = [], []
    for step in range(num_steps):
        row_scores = scores[rows, step, previous]
        dense = torch.full((num_reqs, vocab_size), float("-inf")).cuda()
        dense.scatter_(1, candidate_ids[:, step], row_scores)
        sampled = reference.sample(
            dense,
            by_step[0][:, step],
            temperature,
            seeds,
            by_step[1][:, step] - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=logits_cache,
            logits_cache_col=torch.full((num_reqs,), step).cuda(),
        )
        previous = (candidate_ids[:, step] == sampled.unsqueeze(-1)).int().argmax(-1)
        reference_tokens.append(sampled)
        reference_realized.append(row_scores)

    valid = valid.cuda()
    for actual, expected in (
        (draft_tokens[:num_reqs], torch.stack(reference_tokens, dim=1)),
        (realized[:num_reqs], torch.stack(reference_realized, dim=1)),
        (fused.state.contexts[:num_reqs], reference.state.contexts[:num_reqs]),
        (
            fused.state.prior_contexts[:num_reqs],
            reference.state.prior_contexts[:num_reqs],
        ),
    ):
        torch.testing.assert_close(actual[valid], expected[valid], rtol=0, atol=0)


def test_glm54_dflash2_checkpoint_config():
    """The public GLM-5.4 DFlash2 draft's speculators config (as published,
    minus the HF bookkeeping and with a generic verifier path): method
    `dflash` with 7 tokens, the DFlash2 architecture with its conv and
    selector, non-causal sliding windows, and the target's aux hidden states
    at effective slots 82-106 of the 106-slot unrolled loop schedule (the coda
    and the final norm's input)."""
    from vllm.transformers_utils.configs.speculators.base import SpeculatorsConfig
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
        get_eagle3_aux_layers_from_config,
    )

    config = {
        "architectures": ["DFlash2DraftModel"],
        "auto_map": {"": "config.DFlash2SpeculatorConfig"},
        "aux_hidden_state_layer_ids": [82, 88, 94, 100, 106],
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "draft_vocab_size": 154880,
        "dtype": "bfloat16",
        "mask_token_id": 154856,
        "sample_from_anchor": False,
        "selector_rank": 256,
        "selector_top_k": 16,
        "sliding_window_non_causal": True,
        "speculators_config": {
            "algorithm": "dflash2",
            "default_proposal_method": "greedy",
            "proposal_methods": [
                {
                    "accept_tolerance": 0.0,
                    "proposal_type": "greedy",
                    "speculative_tokens": 7,
                    "verifier_accept_k": 1,
                }
            ],
            "verifier": {
                "architectures": ["GlmLoopForConditionalGeneration"],
                "name_or_path": "zai-org/GLM-5.4",
            },
        },
        "speculators_model_type": "dflash2",
        "target_hidden_size": None,
        "tie_word_embeddings": False,
        "transformer_layer_config": {
            "architectures": ["Qwen3ForCausalLM"],
            "head_dim": 64,
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "layer_types": ["sliding_attention"] * 5,
            "model_type": "qwen3",
            "num_attention_heads": 96,
            "num_hidden_layers": 5,
            "num_key_value_heads": 12,
            "rms_norm_eps": 1e-05,
            "rope_parameters": {"rope_theta": 8000000.0, "rope_type": "default"},
            "sliding_window": 2048,
            "use_sliding_window": True,
            "vocab_size": 154880,
        },
    }

    assert SpeculatorsConfig.extract_vllm_speculative_config(config) == {
        "method": "dflash",
        "num_speculative_tokens": 7,
    }
    hf_config = SpeculatorsConfig(
        **SpeculatorsConfig.extract_transformers_pre_trained_config(config)
    )
    assert hf_config.architectures == ["DFlash2DraftModel"]
    assert hf_config.dflash_config == {
        "mask_token_id": 154856,
        "target_layer_ids": [81, 87, 93, 99, 105],
        "sample_from_anchor": False,
        "causal": False,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
    }
    spec_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=hf_config)
    )
    assert get_eagle3_aux_layers_from_config(spec_config) == (82, 88, 94, 100, 106)


def _context_rows_speculator(context_kv_only, rows=None, groups=None):
    """A DFlashSpeculator holding only what a no-draft step's context K/V
    store reads, with a drafter stub that records what it is given."""
    num_tokens, hidden_size = 6, 4
    speculator = DFlashSpeculator.__new__(DFlashSpeculator)
    calls = []

    def store(hidden_states, positions, slots):
        calls.append(
            (
                hidden_states.clone(),
                positions.clone(),
                [s.clone() for s in slots]
                if isinstance(slots, list)
                else slots.clone(),
            )
        )

    speculator.model = SimpleNamespace(
        combine_hidden_states=lambda h: h * 2,
        precompute_and_store_context_kv=store,
    )
    speculator.dtype = torch.float32
    speculator.hidden_states = torch.zeros(num_tokens, hidden_size)
    speculator.context_positions = torch.arange(num_tokens) + 100
    speculator._layer_group_idx = groups
    speculator._context_slot_mappings = [
        torch.arange(num_tokens) + 1000 * (group + 1) for group in range(2)
    ]
    speculator._aux_staging = None
    speculator.context_kv_only = context_kv_only
    speculator.model_state = SimpleNamespace(draft_context_rows=lambda: rows)
    return speculator, calls


@pytest.mark.parametrize("aux", [False, True])
@pytest.mark.parametrize("groups", [None, [1, 0]])
def test_context_rows_path_matches_all_rows_on_kept_rows(aux, groups):
    """`_store_context_rows` passes the drafter the same hidden states,
    positions and slot mappings for the kept rows as the all-rows path."""
    num_tokens = 6
    last_hidden_states = torch.randn(num_tokens, 4)
    aux_hidden_states = (
        [torch.randn(num_tokens, 2), torch.randn(num_tokens, 2)] if aux else None
    )
    rows = torch.tensor([1, 4, 5])

    every, every_calls = _context_rows_speculator(True, groups=groups)
    every._store_hidden_states(num_tokens, last_hidden_states, aux_hidden_states)
    every._precompute_context_kv(0, num_tokens)
    kept, kept_calls = _context_rows_speculator(True, rows, groups=groups)
    kept._store_context_rows(rows, last_hidden_states, aux_hidden_states)

    ((all_hidden, all_positions, all_slots),) = every_calls
    ((hidden, positions, slots),) = kept_calls
    torch.testing.assert_close(hidden, all_hidden[rows])
    assert torch.equal(positions, all_positions[rows])
    if groups is None:
        assert torch.equal(slots, all_slots[rows])
    else:
        assert len(slots) == len(all_slots) == len(groups)
        for group_slots, all_group_slots in zip(slots, all_slots):
            assert torch.equal(group_slots, all_group_slots[rows])


@pytest.mark.parametrize("context_kv_only", [False, True])
def test_colocated_skip_drafts_keeps_storing_every_row(context_kv_only):
    """Only a P/D prefill instance (`prefill_context_kv_only`) stores just the
    model's kept rows; a co-located step that skips drafts stores every row."""
    rows = torch.tensor([2])
    speculator, _ = _context_rows_speculator(context_kv_only, rows)
    assert speculator._kept_context_rows(dummy_run=True) is None
    kept = speculator._kept_context_rows(dummy_run=False)
    assert kept is (rows if context_kv_only else None)


def test_dflash2_tree_config_specialization_and_refusals():
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import (
        DFlash2TreeSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        get_speculator_config_class,
    )

    spec_chain = SimpleNamespace(
        custom_method=None,
        method="dflash",
        dflash2_selector=None,
        dflash2_tau=None,
        dflash2_gamma=None,
        num_speculative_tokens=15,
        draft_model_config=SimpleNamespace(
            speculator_config_class=(
                "vllm.v1.worker.gpu.spec_decode.dflash2.config.DFlash2SpeculatorConfig"
            )
        ),
        target_model_config=None,
    )
    assert get_speculator_config_class(spec_chain) is DFlash2SpeculatorConfig
    assert not DFlash2SpeculatorConfig.drafts_trees

    spec_tree = SimpleNamespace(**{**spec_chain.__dict__, "dflash2_selector": "tree"})
    assert get_speculator_config_class(spec_tree) is DFlash2TreeSpeculatorConfig
    assert DFlash2TreeSpeculatorConfig.drafts_trees

    bad_tau = SimpleNamespace(**{**spec_chain.__dict__, "dflash2_tau": 1.5})
    with pytest.raises(ValueError, match="dflash2_selector='tree'"):
        DFlash2SpeculatorConfig.apply_options(bad_tau)

    bad_k = SimpleNamespace(**{**spec_tree.__dict__, "num_speculative_tokens": 63})
    with pytest.raises(ValueError, match=r"\[1, 62\]"):
        DFlash2TreeSpeculatorConfig.apply_options(bad_k)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
def test_score_edges_calibrated_beta0_and_beta_deep():
    torch.manual_seed(11)
    vocab_size, batch, steps, top_k, rank = 64, 2, 15, 16, 256
    pred_cb = torch.randn(vocab_size, rank, device="cuda", dtype=torch.bfloat16)
    succ_cb = torch.randn(vocab_size, rank, device="cuda", dtype=torch.bfloat16)
    cand_ids = torch.randint(0, vocab_size, (batch, steps, top_k), device="cuda")
    unary = torch.randn(batch, steps, top_k, device="cuda", dtype=torch.float32)
    hidden = torch.randn(batch, steps, rank, device="cuda", dtype=torch.bfloat16)
    anchors = torch.randint(0, vocab_size, (batch,), device="cuda")

    expected = _score_edges_reference(
        pred_cb,
        succ_cb,
        cand_ids,
        unary,
        hidden,
        anchors,
        top_k,
        beta0=0.5,
        beta_deep=0.25,
    )
    actual = _score_edges(
        pred_cb,
        succ_cb,
        cand_ids,
        unary,
        hidden,
        anchors,
        top_k,
        beta0=0.5,
        beta_deep=0.25,
    )
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
def test_calibrated_tree_builder_matches_cpu_and_cudagraph():
    import itertools
    import math

    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_builder import (
        UNUSED_TREE_PARENT,
        CalibratedTreeBuilder,
        build_calibrated_tree_cpu,
    )

    device = torch.device("cuda")
    # 1. Brute-force optimality on small lattice (rows=3, top_k=3, tree_size=4).
    torch.manual_seed(123)
    vocab, rows, top_k = 100, 3, 3
    cands_sm = torch.tensor(
        [[[10, 20, 30], [40, 50, 60], [70, 80, 90]]], device=device, dtype=torch.int64
    )
    scores_sm = torch.randn(1, rows, top_k, top_k, device=device, dtype=torch.float32)
    scores_sm[0, 0, 1:] = scores_sm[0, 0, 0:1]
    anchors_sm = torch.tensor([5], device=device, dtype=torch.int64)
    mapping_sm = torch.zeros(rows, device=device, dtype=torch.int64)
    draft_sm = torch.zeros(1, rows, device=device, dtype=torch.int64)
    parents_sm = torch.zeros(1, rows + 1, device=device, dtype=torch.int32)
    builder_sm = CalibratedTreeBuilder(1, rows, top_k, vocab, device)
    builder_sm.build(
        cands_sm,
        scores_sm,
        anchors_sm,
        mapping_sm,
        draft_sm,
        parents_sm,
        num_reqs=1,
        tau=1.5,
        gamma=1.0,
    )
    ref_toks, ref_pars, _, _ = build_calibrated_tree_cpu(
        cands_sm[0].tolist(), scores_sm[0].tolist(), 5, vocab, tau=1.5, gamma=1.0
    )
    assert draft_sm[0].tolist() == ref_toks[1:]
    assert parents_sm[0].tolist() == ref_pars

    # Brute-force check top-3 non-root paths match exact probability sum.
    def _sm(vals):
        mx = max(vals)
        e = [math.exp(v / 1.5 - mx / 1.5) for v in vals]
        s = sum(e)
        return [x / s for x in e]

    p0 = _sm(scores_sm[0, 0, 0].tolist())
    all_paths = []
    for depth in range(1, rows + 1):
        for path in itertools.product(range(top_k), repeat=depth):
            pr = p0[path[0]]
            for r in range(1, depth):
                pr *= _sm(scores_sm[0, r, path[r - 1]].tolist())[path[r]]
            all_paths.append(
                (pr, tuple(cands_sm[0, r, path[r]].item() for r in range(depth)))
            )
    all_paths.sort(key=lambda item: -item[0])
    expected_toks = {t[-1] for _, t in all_paths[:rows]}
    assert set(ref_toks[1:]) == expected_toks

    # 2. Full Tree-16 parity with sparse -2 padding, inert req_state=-1, CUDA graph.
    steps, k16, vocab16, max_reqs = 15, 16, 2000, 3
    cands = torch.randint(0, vocab16, (max_reqs, steps, k16), device=device)
    scores = torch.randn(max_reqs, steps, k16, k16, device=device, dtype=torch.float32)
    # Force req 1 sparse (only 2 valid candidates at step 0, rest invalid).
    cands[1, 0, 2:] = -1
    cands[1, 1:] = -1
    anchors = torch.tensor([7, 8, 9], device=device, dtype=torch.int64)
    # Req 2 is inert padding (-1): its target slot must remain untouched.
    mapping = torch.tensor(
        [2] * steps + [0] * steps + [-1] * steps, device=device, dtype=torch.int64
    )
    draft_out = torch.zeros(max_reqs, steps, device=device, dtype=torch.int64)
    parents_out = torch.full(
        (max_reqs, steps + 1), -9, device=device, dtype=torch.int32
    )
    builder = CalibratedTreeBuilder(max_reqs, steps, k16, vocab16, device)
    builder.build(
        cands,
        scores,
        anchors,
        mapping,
        draft_out,
        parents_out,
        num_reqs=max_reqs,
        tau=1.5,
        gamma=1.0,
    )
    for req_idx, slot in ((0, 2), (1, 0)):
        rt, rp, _, _ = build_calibrated_tree_cpu(
            cands[req_idx].tolist(),
            scores[req_idx].tolist(),
            int(anchors[req_idx].item()),
            vocab16,
            tau=1.5,
            gamma=1.0,
        )
        assert draft_out[req_idx].tolist() == rt[1:]
        assert parents_out[slot].tolist() == rp
    # Req 1 must pad unused tail slots with -2.
    assert parents_out[0, 3:].tolist() == [UNUSED_TREE_PARENT] * (steps - 2)
    # Slot 1 was never targeted (req 2 was inert -1).
    assert parents_out[1].tolist() == [-9] * (steps + 1)

    # CUDA graph capture and replay with updated inputs.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        builder.build(
            cands,
            scores,
            anchors,
            mapping,
            draft_out,
            parents_out,
            num_reqs=max_reqs,
            tau=1.5,
            gamma=1.0,
        )
    scores.mul_(-1.0)
    graph.replay()
    rt_flip, rp_flip, _, _ = build_calibrated_tree_cpu(
        cands[0].tolist(),
        scores[0].tolist(),
        int(anchors[0].item()),
        vocab16,
        tau=1.5,
        gamma=1.0,
    )
    assert draft_out[0].tolist() == rt_flip[1:]
    assert parents_out[2].tolist() == rp_flip


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
def test_paged_kv_commit_and_tap_compaction():
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_commit import (
        PagedKVCommit,
        compact_tree_taps_and_positions,
    )

    device = torch.device("cuda")
    torch.manual_seed(99)
    num_blocks, nkv, block_size, dim = 8, 2, 16, 256
    # Test both bf16 (elem=2) and int8_per_token_head-shaped (elem=1) caches.
    for dtype in (torch.bfloat16, torch.int8):
        if dtype == torch.bfloat16:
            cache = torch.randn(
                num_blocks, nkv, block_size, dim, device=device, dtype=dtype
            )
        else:
            cache = torch.randint(
                -127,
                127,
                (num_blocks, nkv, block_size, dim + 8),
                device=device,
                dtype=dtype,
            )
        orig = cache.clone()
        slots = torch.randperm(
            num_blocks * block_size, device=device, dtype=torch.int64
        )[:32]
        commit = PagedKVCommit([cache], [slots], max_rows=16)
        # Req 0: non-identity branching path [0, 2, 5, 11]; req 1: identity [0, 1, 2].
        path = torch.zeros(2, 16, device=device, dtype=torch.int32)
        path[0, :4] = torch.tensor([0, 2, 5, 11], device=device)
        path[1, :3] = torch.tensor([0, 1, 2], device=device)
        path_len = torch.tensor([4, 3], device=device, dtype=torch.int32)
        qsl = torch.tensor([0, 16, 32], device=device, dtype=torch.int32)
        commit(path, path_len, qsl, num_reqs=2)
        for d, src_row in enumerate([0, 2, 5, 11]):
            dst_s = int(slots[d].item())
            src_s = int(slots[src_row].item())
            torch.testing.assert_close(
                cache[dst_s // block_size, :, dst_s % block_size],
                orig[src_s // block_size, :, src_s % block_size],
                rtol=0,
                atol=0,
            )

    # Adjacent column-sliced aux_hidden_states compacted in one launch.
    backing = torch.randn(32, 3 * 64, device=device, dtype=torch.bfloat16)
    orig_backing = backing.clone()
    aux = [backing[:, i * 64 : (i + 1) * 64] for i in range(3)]
    positions = torch.cat(
        [
            torch.tensor([10, 11, 11, 12, 12, 13] + [14] * 10, device=device),
            torch.arange(20, 36, device=device),
        ]
    )
    cu_logits = torch.tensor([0, 16, 32], device=device, dtype=torch.int32)
    qsl = torch.tensor([0, 16, 32], device=device, dtype=torch.int32)
    path = torch.zeros(2, 16, device=device, dtype=torch.int32)
    path[0, :4] = torch.tensor([0, 2, 5, 11], device=device)
    path[1, :3] = torch.tensor([0, 1, 2], device=device)
    path_len = torch.tensor([4, 3], device=device, dtype=torch.int32)
    compact_tree_taps_and_positions(
        aux, positions, path, path_len, qsl, cu_logits, num_reqs=2
    )
    assert positions[:16].tolist() == list(range(10, 26))
    for d, src_row in enumerate([0, 2, 5, 11]):
        torch.testing.assert_close(backing[d], orig_backing[src_row], rtol=0, atol=0)
