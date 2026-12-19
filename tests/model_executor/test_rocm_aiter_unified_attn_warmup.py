# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the AITER `unified_attention` warmup.

They run on CPU: the attention call is a stub and Triton is faked.
"""

import gc
import sys
import threading
import types
import weakref
from types import SimpleNamespace
from typing import Any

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
    jit_module: Any = types.ModuleType("triton.runtime.jit")
    jit_module.JITFunction = FakeJITFunction
    modules = {
        "triton": types.ModuleType("triton"),
        "triton.runtime": types.ModuleType("triton.runtime"),
        "triton.runtime.jit": jit_module,
    }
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
    ("max_num_seqs", "budget"),
    [
        (256, 1024),  # Fewer requests fit than max_num_seqs.
        (16, 8),  # Verification (9 tokens) does not fit at all.
    ],
)
def test_batches_stay_within_the_token_budget(max_num_seqs, budget, prefills):
    batches = list(warmup_batches((1, 8, 9), max_num_seqs, 4096, budget, prefills))
    assert batches
    for num_seqs, first, rest, context in batches:
        assert 1 <= num_seqs <= max_num_seqs
        assert first + (num_seqs - 1) * rest <= budget
        assert context >= first
        # A decode batch, or a prefill chunk longer than any decode.
        assert first == rest or (prefills and first > 9)


# Key and compile ----------------------------------------------------------


@pytest.mark.parametrize("head_size_v", [128, 64])
def test_compile_sweep(fake_triton, head_size_v):
    """The sweep sizes its inputs as AITER checks them (including 128/64, which
    `supports_head_size_v` allows) and only compiles."""
    kernel = AiterUnifiedAttentionKernel()
    layer = FakeLayer(head_size=128, head_size_v=head_size_v)
    (key,) = get_keys(kernel, layer, make_config(max_num_batched_tokens=32))
    assert key.head_size_v == head_size_v
    assert key.block_table_width == BLOCK_TABLE_WIDTH

    kernel.compile(key)  # FakeImpl asserts the output and block table shapes.

    assert layer.impl.calls
    assert all(tokens <= 32 for _, tokens, _, _ in layer.impl.calls)
    assert layer.impl.launch_warmup == {True}


# Lifetime -----------------------------------------------------------------


def test_equal_keys_use_their_own_layer(fake_triton):
    """A second warmup with an equal key compiles against its own cache."""
    kernel = AiterUnifiedAttentionKernel()
    first, second = FakeLayer(), FakeLayer()
    (first_key,) = get_keys(kernel, first)
    (second_key,) = get_keys(kernel, second)
    assert first.kv_cache.data_ptr() != second.kv_cache.data_ptr()
    assert first_key == second_key

    kernel.compile(first_key)
    kernel.compile(second_key)
    assert first.impl.cache_ptrs == {first.kv_cache[0].data_ptr()}
    assert second.impl.cache_ptrs == {second.kv_cache[0].data_ptr()}


@pytest.mark.parametrize("fails", [False, True])
def test_compile_does_not_keep_the_layer_alive(fake_triton, fails):
    kernel = AiterUnifiedAttentionKernel()
    layer = FakeLayer()
    layer.impl.fail = fails
    (key,) = get_keys(kernel, layer)
    if fails:
        with pytest.raises(RuntimeError, match="launch failed"):
            kernel.compile(key)
    else:
        kernel.compile(key)
    cache = weakref.ref(layer.kv_cache)
    layer_ref = key.layer_ref

    del layer
    gc.collect()

    assert layer_ref() is None
    assert cache() is None
    kernel.compile(key)  # Nothing left to compile; must not raise.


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
