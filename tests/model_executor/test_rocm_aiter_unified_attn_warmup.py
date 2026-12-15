# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the AITER `unified_attention` warmup.

They run on CPU: the attention call is a stub and Triton is faked.
"""

import gc
import inspect
import sys
import threading
import types
import weakref
from types import SimpleNamespace

import pytest
import torch

# Imported before `fake_triton` replaces Triton in `sys.modules`.
from vllm.model_executor.warmup import jit_warmup_triton_helper  # noqa: F401
from vllm.model_executor.warmup import rocm_aiter_unified_attn_warmup as warmup
from vllm.model_executor.warmup.rocm_aiter_unified_attn_warmup import (
    AiterUnifiedAttentionKernel,
    warmup_batches,
)

MAX_NUM_SEQS = 4
MAX_MODEL_LEN = 64
BLOCK_TABLE_WIDTH = 256  # Wider than cdiv(MAX_MODEL_LEN, any page size).


class FakeJITFunction:
    """Stands in for `triton.runtime.jit.JITFunction`."""

    launches: list[bool] = []

    def run(self, *args, warmup=False, **kwargs):
        type(self).launches.append(warmup)


@pytest.fixture
def fake_triton(monkeypatch):
    modules = {
        "triton": types.ModuleType("triton"),
        "triton.runtime": types.ModuleType("triton.runtime"),
        "triton.runtime.jit": types.ModuleType("triton.runtime.jit"),
    }
    modules["triton.runtime.jit"].JITFunction = FakeJITFunction
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    FakeJITFunction.launches = []
    original = FakeJITFunction.run
    yield FakeJITFunction
    assert FakeJITFunction.run is original


class FakeImpl:
    def __init__(self, head_size: int, head_size_v: int):
        self.num_heads = 4
        self.num_kv_heads = 2
        self.head_size = head_size
        self.head_size_v = head_size_v
        self.kv_cache_dtype = "auto"
        self.sliding_window = (-1, -1)
        self.sinks = None
        self.alibi_slopes = None
        self.logits_soft_cap = 0.0
        self.calls: list[tuple[int, int, int, int]] = []
        self.cache_ptrs: set[int] = set()
        self.launch_warmup: set[bool] = set()
        self.fail = False

    def attention_kv_views(self, kv_cache):
        return kv_cache[0], kv_cache[1]

    def causal_attention(
        self,
        layer,
        query,
        key_cache,
        value_cache,
        output,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
        max_seqlen_k,
        block_table,
    ):
        # What AITER checks in Python before it launches anything.
        assert query.shape[-1] == self.head_size
        assert output.shape[-1] == self.head_size_v
        assert output.shape[0] == query.shape[0]
        assert cu_seqlens_q.shape[0] == seqused_k.shape[0] + 1
        assert block_table.shape == (seqused_k.shape[0], BLOCK_TABLE_WIDTH)
        if self.fail:
            raise RuntimeError("launch failed")
        self.cache_ptrs.add(key_cache.data_ptr())
        # Stands in for the Triton launch inside AITER.
        FakeJITFunction().run(warmup=False)
        self.launch_warmup.add(FakeJITFunction.launches[-1])
        self.calls.append(
            (seqused_k.shape[0], query.shape[0], max_seqlen_q, max_seqlen_k)
        )


class FakeLayer:
    def __init__(self, head_size: int = 128, head_size_v: int | None = None):
        head_size_v = head_size if head_size_v is None else head_size_v
        self.head_size_v = head_size_v
        self.impl = FakeImpl(head_size, head_size_v)
        self.kv_cache = torch.zeros(2, 8, 16, 2, 4)


def make_config(max_num_batched_tokens: int = 32):
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, max_model_len=MAX_MODEL_LEN),
        scheduler_config=SimpleNamespace(
            max_num_seqs=MAX_NUM_SEQS, max_num_batched_tokens=max_num_batched_tokens
        ),
        speculative_config=None,
    )


def get_keys(kernel, layer, config=None, *, prefills=False):
    return kernel.get_warmup_keys(
        layer=layer,
        vllm_config=config or make_config(),
        prefills=prefills,
        block_table_width=BLOCK_TABLE_WIDTH,
    )


# Batch grid ---------------------------------------------------------------


@pytest.mark.parametrize("prefills", [False, True])
@pytest.mark.parametrize(
    ("max_num_seqs", "budget", "query_lens"),
    [
        (256, 1024, (1, 8, 9)),
        (256, 1024, (1,)),
        (8, 4096, (1, 2, 3)),
        (16, 8, (1, 8, 9)),
        (16, 3, (1, 8, 9)),
    ],
)
def test_batches_stay_within_the_token_budget(
    max_num_seqs, budget, query_lens, prefills
):
    batches = list(warmup_batches(query_lens, max_num_seqs, 4096, budget, prefills))
    assert batches
    for num_seqs, first, rest, context in batches:
        assert 1 <= num_seqs <= max_num_seqs
        assert first + (num_seqs - 1) * rest <= budget
        assert context >= first


def test_decode_requests_are_capped_by_the_budget():
    batches = list(warmup_batches((1, 8, 9), 256, 4096, 1024, prefills=False))
    most = {
        query_len: max(n for n, first, _, _ in batches if first == query_len)
        for query_len in (1, 8, 9)
    }
    assert most == {1: 256, 8: 128, 9: 113}
    # Every decode batch is uniform.
    assert all(first == rest for _, first, rest, _ in batches)


def test_query_lengths_over_the_budget_have_no_batches():
    assert list(warmup_batches((9,), 16, 4096, 8, prefills=True)) == []


def test_prefill_chunks_are_a_separate_flag():
    kwargs = dict(
        decode_query_lens=(1, 9),
        max_num_seqs=8,
        max_model_len=256,
        max_num_batched_tokens=64,
    )
    decodes = list(warmup_batches(**kwargs, prefills=False))
    both = list(warmup_batches(**kwargs, prefills=True))
    assert both[: len(decodes)] == decodes
    chunks = both[len(decodes) :]
    assert chunks
    # One chunk of more than a decode's tokens, the rest decoding.
    assert all(first > 9 and rest == 9 for _, first, rest, _ in chunks)


# Key and compile ----------------------------------------------------------


def test_head_size_v_sizes_the_output(fake_triton):
    """128/64 (`supports_head_size_v`) must not allocate a 128-wide output."""
    kernel = AiterUnifiedAttentionKernel()
    layer = FakeLayer(head_size=128, head_size_v=64)
    (key,) = get_keys(kernel, layer)
    assert (key.head_size, key.head_size_v) == (128, 64)

    kernel.compile(key)  # FakeImpl asserts the shapes AITER checks.
    assert layer.impl.calls

    # The key tells the two apart.
    (same_v,) = get_keys(kernel, FakeLayer(head_size=128, head_size_v=128))
    assert same_v != key


def test_block_table_width_is_the_served_width(fake_triton):
    kernel = AiterUnifiedAttentionKernel()
    layer = FakeLayer()
    (key,) = get_keys(kernel, layer)
    assert key.block_table_width == BLOCK_TABLE_WIDTH
    kernel.compile(key)  # FakeImpl asserts the block table's shape.
    assert layer.impl.calls


def test_compile_covers_the_grid_and_only_compiles(fake_triton):
    kernel = AiterUnifiedAttentionKernel()
    layer = FakeLayer()
    config = make_config(max_num_batched_tokens=32)
    (key,) = get_keys(kernel, layer, config, prefills=True)
    kernel.compile(key)

    expected = list(
        warmup_batches(
            key.decode_query_lens,
            MAX_NUM_SEQS,
            MAX_MODEL_LEN,
            32,
            prefills=True,
        )
    )
    assert [(n, first, ctx) for n, _, first, ctx in layer.impl.calls] == [
        (n, first, ctx) for n, first, _, ctx in expected
    ]
    assert all(tokens <= 32 for _, tokens, _, _ in layer.impl.calls)
    assert layer.impl.launch_warmup == {True}
    # Outside the sweep, launches run.
    assert fake_triton.launches
    fake_triton().run(warmup=False)
    assert fake_triton.launches[-1] is False


def test_prefills_flag_is_in_the_key():
    kernel = AiterUnifiedAttentionKernel()
    layer = FakeLayer()
    (decodes,) = get_keys(kernel, layer, prefills=False)
    (both,) = get_keys(kernel, layer, prefills=True)
    assert decodes != both
    assert decodes.max_num_batched_tokens == both.max_num_batched_tokens == 32


# Lifetime -----------------------------------------------------------------


def test_equal_keys_use_their_own_layer(fake_triton):
    """A second warmup with an equal key compiles against its own cache."""
    kernel = AiterUnifiedAttentionKernel()
    first, second = FakeLayer(), FakeLayer()
    (first_key,) = get_keys(kernel, first)
    (second_key,) = get_keys(kernel, second)
    # The layers are separate, but the two keys describe the same launches.
    assert first.kv_cache.data_ptr() != second.kv_cache.data_ptr()
    assert first_key == second_key
    assert first_key.k_shape == second_key.k_shape
    assert first_key.k_strides == second_key.k_strides

    kernel.compile(first_key)
    kernel.compile(second_key)
    assert first.impl.cache_ptrs == {first.kv_cache[0].data_ptr()}
    assert second.impl.cache_ptrs == {second.kv_cache[0].data_ptr()}


def test_keys_do_not_keep_layers_alive(fake_triton):
    kernel = AiterUnifiedAttentionKernel()
    layer = FakeLayer()
    (key,) = get_keys(kernel, layer)
    kernel.compile(key)
    cache = weakref_to(layer.kv_cache)
    layer_ref = key.layer_ref

    del layer
    gc.collect()

    assert layer_ref() is None
    assert cache() is None
    # The kernel keeps the key, and the key no longer has a layer to compile.
    assert key in kernel._compiled_cache
    kernel.compile(key)


def test_failed_compile_keeps_nothing_alive(fake_triton):
    kernel = AiterUnifiedAttentionKernel()
    layer = FakeLayer()
    layer.impl.fail = True
    (key,) = get_keys(kernel, layer)
    original = fake_triton.run
    with pytest.raises(RuntimeError, match="launch failed"):
        kernel.compile(key)
    assert fake_triton.run is original
    assert key not in kernel._compiled_cache
    cache = weakref_to(layer.kv_cache)

    del layer
    gc.collect()

    assert key.layer_ref() is None
    assert cache() is None


def weakref_to(tensor: torch.Tensor):
    """Weak reference to a tensor."""
    return weakref.ref(tensor)


# Compile-only mode --------------------------------------------------------


def test_compile_only_leaves_other_threads_launching(fake_triton):
    seen: dict[str, list[bool]] = {"other": [], "warmup": []}
    started = threading.Event()
    proceed = threading.Event()

    def other_thread():
        started.set()
        proceed.wait(timeout=10)
        fake_triton().run(warmup=False)
        seen["other"].append(fake_triton.launches[-1])

    thread = threading.Thread(target=other_thread)
    with warmup._compile_only():
        thread.start()
        started.wait(timeout=10)
        fake_triton().run(warmup=False)
        seen["warmup"].append(fake_triton.launches[-1])
        proceed.set()
        thread.join(timeout=10)

    assert seen == {"warmup": [True], "other": [False]}


def test_compile_only_restores_launches_after_an_error(fake_triton):
    original = fake_triton.run
    with pytest.raises(ValueError, match="boom"), warmup._compile_only():
        assert fake_triton.run is not original
        raise ValueError("boom")
    assert fake_triton.run is original
    fake_triton().run(warmup=False)
    assert fake_triton.launches[-1] is False
    assert warmup._COMPILE_ONLY.get() is False


# Backends -----------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs the ROCm backends.")
def test_builders_take_the_served_block_table_width():
    from vllm.v1.attention.backends.rocm_aiter_fa import (
        AiterFlashAttentionMetadataBuilder,
    )
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionMetadataBuilder,
    )

    for builder in (
        AiterFlashAttentionMetadataBuilder,
        RocmAiterUnifiedAttentionMetadataBuilder,
    ):
        assert builder.requires_block_table_width
        assert "block_table_width" in inspect.signature(builder).parameters
