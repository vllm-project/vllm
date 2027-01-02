# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integration edge-case tests for MultiConnector (NixlConnector + OffloadingConnector).

Tests cover:
  - Output correctness across block-size boundaries (proxy vs direct prefill).
  - Decode-side Prometheus metrics validation (local_cache_hit,
    external_kv_transfer, local_compute) for cold/warm/partial cache scenarios.
  - Prefill-side CPU offload recovery after GPU cache eviction.

Requires running servers started by run_multi_connector_edge_case_test.sh.
"""

import os
import time
from functools import cache

import requests

from tests.v1.kv_connector.pd_test_utils import (
    PROMPT_SOURCES,
    complete,
    fetch_metrics,
    metrics_delta,
)


def _url(role: str) -> str:
    host = os.getenv(f"{role}_HOST", "localhost")
    return f"http://{host}:{os.environ[f'{role}_PORT']}"


PREFILL = _url("PREFILL")
DECODE = _url("DECODE")
PROXY = _url("PROXY")
BLOCK_SIZE = int(os.getenv("BLOCK_SIZE", "128"))
NIXL_BYTES = "vllm:nixl_bytes_transferred_sum"
LOAD_BYTES = "vllm:kv_offload_load_bytes_total"


@cache
def _get_model() -> str:
    response = requests.get(f"{DECODE}/v1/models", timeout=10)
    response.raise_for_status()
    return response.json()["data"][0]["id"]


def _complete(url: str, prompt: str, max_tokens: int = 20) -> tuple[str, int]:
    response = complete(url, _get_model(), prompt, max_tokens)
    return response["choices"][0]["text"], response["usage"]["prompt_tokens"]


def _decode(prompt: str, *, direct: bool = False) -> tuple[str, int, dict[str, float]]:
    before = fetch_metrics(DECODE, NIXL_BYTES)
    text, tokens = _complete(DECODE if direct else PROXY, prompt)

    # Wait for this request's prompt accounting and the asynchronous NIXL stats.
    deadline = time.monotonic() + 15
    while True:
        delta = metrics_delta(before, fetch_metrics(DECODE, NIXL_BYTES))
        accounted = sum(delta[key] for key in PROMPT_SOURCES)
        if accounted >= tokens and (direct or delta[NIXL_BYTES] > 0):
            return text, tokens, delta
        assert time.monotonic() < deadline, f"Missing decode metrics: {delta}"
        time.sleep(0.2)


# ── Prompts (unique per test to avoid cross-test cache interference) ──────

SHORT_PROMPT = "Red Hat is "

MEDIUM_PROMPT = (
    "Red Hat is the best company in the world to work for because it works "
    "on open source software, which means that all the contributions are "
    "delivered to the community. As a result,"
)


def _make_prompt(n_tokens: int) -> str:
    """Build a prompt of ~n_tokens tokens (1 word ~ 1 token)."""
    return "word " * n_tokens


BLOCK_BOUNDARY_PROMPT = _make_prompt(BLOCK_SIZE)
ABOVE_BOUNDARY_PROMPT = _make_prompt(BLOCK_SIZE + 2)
MULTI_BLOCK_PROMPT = _make_prompt(BLOCK_SIZE * 4)

FULL_CACHE_HIT_PROMPT = (  # noqa: E501
    "The history of computing begins with Charles Babbage who designed the "
    "Analytical Engine in the 1830s which is considered the first general "
    "purpose computer design in history. Ada Lovelace is widely regarded as "
    "the first computer programmer for her work on the Analytical Engine. "
    "The modern era of computing began with Alan Turing who formalized the "
    "concept of computation with his Turing machine in 1936. During World "
    "War Two Turing worked at Bletchley Park to break the Enigma cipher. "
    "After the war the first electronic computers were built including ENIAC "
    "at the University of Pennsylvania and Colossus at Bletchley Park. "
    "These early machines filled entire rooms and used vacuum tubes for logic. "
    "The invention of the transistor at Bell Labs in 1947 revolutionized "
    "computing by making smaller and more reliable machines possible. "
    "The integrated circuit followed in the late 1950s combining multiple "
    "transistors on a single chip. This led to the microprocessor in the 1970s "
    "and eventually to the personal computer revolution of the 1980s."
)

PARTIAL_CACHE_PREFIX = (  # noqa: E501
    "Machine learning has transformed the field of artificial intelligence "
    "by enabling computers to learn patterns from data without being "
    "explicitly programmed for every task. The field has evolved dramatically "
    "since its inception in the 1950s when Arthur Samuel coined the term while "
    "working at IBM. Early approaches focused on symbolic reasoning and expert "
    "systems that encoded human knowledge as rules. The statistical revolution "
    "of the 1990s shifted the paradigm toward data driven methods. Support "
    "vector machines and random forests became popular for classification tasks. "
    "The breakthrough of deep learning in 2012 with AlexNet winning ImageNet "
    "changed everything. Neural networks with many layers could automatically "
    "learn hierarchical feature representations from raw data."
)
PARTIAL_CACHE_EXTENDED = PARTIAL_CACHE_PREFIX + (
    " Transformers have become the dominant architecture for natural language "
    "processing tasks including translation, summarization, and generation. "
    "The attention mechanism allows models to weigh the importance of different "
    "parts of the input sequence. Large language models like GPT and BERT "
    "demonstrated that pre-training on massive text corpora followed by fine "
    "tuning on specific tasks could achieve state of the art results across "
    "a wide range of benchmarks. Scaling laws suggest that larger models "
    "trained on more data continue to improve in capability."
)

# ═══════════════════════════════════════════════════════════════════════════
# Output correctness across block-size boundaries (decode-side metrics)
#
# Each test sends via proxy, verifies output matches prefill_direct at
# temperature=0, and checks decode-side metrics for NIXL transfer.
# ═══════════════════════════════════════════════════════════════════════════


def _check_transfer(prompt: str):
    proxy_text, _, delta = _decode(prompt)
    prefill_text, _ = _complete(PREFILL, prompt)
    assert proxy_text == prefill_text
    assert delta["external_kv_transfer"] > 0, (
        f"Decode may have silently fallen back to local compute: {delta}"
    )


def test_short_prompt_correctness():
    """Short prompt (< block_size): output matches prefill, NIXL used."""
    _check_transfer(SHORT_PROMPT)


def test_block_boundary_correctness():
    """Exactly block_size tokens: output matches prefill, NIXL used."""
    _check_transfer(BLOCK_BOUNDARY_PROMPT)


def test_above_block_boundary_correctness():
    """Just above block_size (partial second block): output matches prefill."""
    _check_transfer(ABOVE_BOUNDARY_PROMPT)


def test_multi_block_correctness():
    """Multi-block prompt (~4x block_size): output matches prefill, NIXL used."""
    _check_transfer(MULTI_BLOCK_PROMPT)


# ═══════════════════════════════════════════════════════════════════════════
# Decode-side KV source validation via Prometheus metrics
#
# Scrape vllm:prompt_tokens_by_source_total from the DECODE server to
# verify which code path (GPU prefix, NIXL, local compute) was exercised.
# ═══════════════════════════════════════════════════════════════════════════


def test_cold_decode_no_cache_hit_metrics():
    """Cold decode: external_kv_transfer==P, local_cache_hit==0, local_compute==0."""
    proxy_text, P, d = _decode(MEDIUM_PROMPT)

    print(f"COLD DECODE: {P} prompt tokens, metrics delta: {d}")
    assert len(proxy_text) > 0, "proxy returned empty response"
    assert d["external_kv_transfer"] == P, (
        f"expected external_kv_transfer={P}, got {d['external_kv_transfer']}"
    )
    assert d["local_compute"] == 0, (
        f"expected local_compute=0, got {d['local_compute']}"
    )
    assert d["local_cache_hit"] == 0, (
        f"expected local_cache_hit=0, got {d['local_cache_hit']}"
    )


def test_full_decode_gpu_cache_hit_metrics():
    """Prime decode, resend via proxy: local_cache_hit==cached blocks."""
    _decode(FULL_CACHE_HIT_PROMPT, direct=True)

    proxy_text, P, d = _decode(FULL_CACHE_HIT_PROMPT)

    cached = (P // BLOCK_SIZE) * BLOCK_SIZE
    expected_nixl = P - cached

    print(f"FULL CACHE HIT: {P} tokens, cached={cached}, nixl={expected_nixl}")
    print(f"  metrics delta: {d}")
    assert len(proxy_text) > 0, "proxy returned empty response"
    assert d["local_cache_hit"] == cached, (
        f"expected local_cache_hit={cached}, got {d['local_cache_hit']}"
    )
    assert d["external_kv_transfer"] == expected_nixl, (
        f"expected external_kv_transfer={expected_nixl}, "
        f"got {d['external_kv_transfer']}"
    )
    assert d["local_compute"] == 0, (
        f"expected local_compute=0, got {d['local_compute']}"
    )


def test_partial_decode_gpu_cache_hit_metrics():
    """Prime with prefix, extend via proxy: partial local_cache_hit."""
    _, prefix_tokens, _ = _decode(PARTIAL_CACHE_PREFIX, direct=True)
    cached = (prefix_tokens // BLOCK_SIZE) * BLOCK_SIZE
    assert cached >= BLOCK_SIZE, (
        f"PARTIAL_CACHE_PREFIX too short ({prefix_tokens} tokens) for partial "
        f"cache hit test with block_size={BLOCK_SIZE}"
    )

    proxy_text, P, d = _decode(PARTIAL_CACHE_EXTENDED)

    expected_nixl = P - cached

    print(f"PARTIAL CACHE HIT: {P} tokens, cached={cached}, nixl={expected_nixl}")
    print(f"  metrics delta: {d}")
    assert len(proxy_text) > 0, "proxy returned empty response"
    assert d["external_kv_transfer"] == expected_nixl, (
        f"expected external_kv_transfer={expected_nixl}, "
        f"got {d['external_kv_transfer']}"
    )
    assert d["local_cache_hit"] == cached, (
        f"expected local_cache_hit={cached}, got {d['local_cache_hit']}"
    )
    assert d["local_compute"] == 0, (
        f"expected local_compute=0, got {d['local_compute']}"
    )


def test_decode_direct_all_local_compute():
    """Direct decode (no proxy): local_compute==P, no transfers."""
    prompt = "The speed of light is approximately"
    text, P, d = _decode(prompt, direct=True)

    print(f"DIRECT DECODE: {text!r} ({P} tokens), metrics delta: {d}")
    assert len(text.strip()) > 0, "empty output from direct decode"
    assert d["local_compute"] == P, (
        f"expected local_compute={P}, got {d['local_compute']}"
    )
    assert d["external_kv_transfer"] == 0, (
        f"expected external_kv_transfer=0, got {d['external_kv_transfer']}"
    )
    assert d[NIXL_BYTES] == 0, f"Unexpected NIXL transfer on direct decode: {d}"


# ═══════════════════════════════════════════════════════════════════════════
# Prefill-side CPU offload validation via Prometheus metrics
#
# Scrape vllm:prompt_tokens_by_source_total from the PREFILL server.
# Exercises the OffloadingConnector read path: after GPU cache eviction,
# the OffloadingConnector restores KV from CPU (NixlConnector cannot help
# for direct requests without kv_transfer_params).
# ═══════════════════════════════════════════════════════════════════════════

EVICTION_PROMPT = (  # noqa: E501
    "Quantum computing leverages quantum mechanical phenomena like "
    "superposition and entanglement to perform computations that would be "
    "intractable for classical computers. This has implications for "
    "cryptography, drug discovery, and optimization problems. Richard Feynman "
    "first proposed the idea of quantum computing in 1982 when he observed "
    "that simulating quantum systems on classical computers was exponentially "
    "hard. Peter Shor developed a quantum algorithm for factoring large "
    "numbers in polynomial time which threatens RSA encryption. Grover search "
    "algorithm provides a quadratic speedup for unstructured search problems. "
    "Companies like IBM Google and Rigetti are building quantum processors "
    "with increasing numbers of qubits. Error correction remains a major "
    "challenge as quantum states are extremely fragile and prone to decoherence. "
    "Alright with that out of the way, please count to 5000 with me! "
    "1 2 3 4 5 6 7 8 9 10"
)


def test_prefill_cpu_offload_after_gpu_eviction():
    """Prefill-side: evict GPU, re-request directly, CPU offload restores KV."""
    text1, _ = _complete(PREFILL, EVICTION_PROMPT, max_tokens=30)

    for i in range(100):
        _complete(PREFILL, f"Eviction prompt number {i}: " + _make_prompt(200))

    # Offload counters are created on the first transfer.
    before = fetch_metrics(PREFILL, LOAD_BYTES).get(LOAD_BYTES, 0)
    text2, _ = _complete(PREFILL, EVICTION_PROMPT, max_tokens=30)

    deadline = time.monotonic() + 10
    while True:
        after = fetch_metrics(PREFILL, LOAD_BYTES).get(LOAD_BYTES, 0)
        if after > before:
            break
        assert time.monotonic() < deadline, (
            f"Missing CPU to GPU load: {before=} {after=}"
        )
        time.sleep(0.2)

    print(f"PREFILL CPU OFFLOAD: run1={text1[:60]!r}, run2={text2[:60]!r}")
    print(f"  CPU to GPU bytes: {after - before}")
    assert text1 == text2, f"inconsistent after eviction: {text1=!r}, {text2=!r}"
