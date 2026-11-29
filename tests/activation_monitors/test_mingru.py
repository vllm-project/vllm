# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.activation_monitors.mingru import MinGRURecurrence

FEATURES, MEMORY, OUTPUTS = 16, 8, 2


def mingru_tensors(seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    return {
        "memory.input_norm.weight": torch.rand(FEATURES, generator=generator),
        "memory.gate.weight": randn(MEMORY, FEATURES),
        "memory.gate.bias": randn(MEMORY),
        "memory.candidate.weight": randn(MEMORY, FEATURES),
        "memory.candidate.bias": randn(MEMORY),
        "readout.weight": randn(OUTPUTS, MEMORY),
        "readout.bias": randn(OUTPUTS),
    }


def sequential_scores(tensors, features, pool_window, epsilon=1e-6):
    """MinGRU written as its per-token update, without the log-space scan."""
    normalized = torch.nn.functional.rms_norm(
        features.float(), (FEATURES,), tensors["memory.input_norm.weight"], epsilon
    )
    normalized = normalized.to(torch.bfloat16).float()
    gates = (
        normalized @ tensors["memory.gate.weight"].T + tensors["memory.gate.bias"]
    ).double()
    candidates = (
        normalized @ tensors["memory.candidate.weight"].T
        + tensors["memory.candidate.bias"]
    ).double()
    memory = torch.zeros(MEMORY, dtype=torch.float64)
    raw = []
    for gate, candidate in zip(gates, candidates):
        z = gate.sigmoid()
        value = torch.where(candidate >= 0, candidate + 0.5, candidate.sigmoid())
        memory = (1 - z) * memory + z * value
        raw.append(memory.float() @ tensors["readout.weight"].T)
    raw = torch.stack(raw) + tensors["readout.bias"]
    return torch.stack(
        [raw[max(0, t - pool_window + 1) : t + 1].mean(0) for t in range(len(raw))]
    )


@pytest.mark.parametrize("pool_window", [1, 4])
def test_scan_matches_per_token_update(pool_window):
    tensors = mingru_tensors()
    recurrence = MinGRURecurrence(tensors, torch.bfloat16, 1e-6, pool_window)
    features = torch.randn(64, FEATURES).to(torch.bfloat16)

    scores = recurrence.scan(features, recurrence.initial_state())

    torch.testing.assert_close(
        scores, sequential_scores(tensors, features, pool_window), atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("pool_window", [1, 4])
def test_scan_is_chunk_invariant(pool_window):
    """State crosses chunks as FP32, so prefill chunking and decode steps must
    not move scores."""
    recurrence = MinGRURecurrence(mingru_tensors(), torch.bfloat16, 1e-6, pool_window)
    features = torch.randn(200, FEATURES).to(torch.bfloat16)
    whole = recurrence.scan(features, recurrence.initial_state())

    generator = torch.Generator().manual_seed(1)
    random_cuts = torch.randperm(199, generator=generator)[:12].add(1).sort().values
    for cuts in (list(range(1, 200)), random_cuts.tolist()):
        state = recurrence.initial_state()
        bounds = [0, *cuts, 200]
        chunked = torch.cat(
            [recurrence.scan(features[a:b], state) for a, b in zip(bounds, bounds[1:])]
        )
        assert state.num_positions == 200
        torch.testing.assert_close(chunked, whole, atol=1e-5, rtol=1e-5)


def test_batched_scan_matches_separate_scans():
    """The scorer scans many requests' chunks at once; padding must not leak
    into any sequence's scores or state. Matmuls over a different number of
    rows may round differently, so the match is to float32 precision."""
    recurrence = MinGRURecurrence(mingru_tensors(), torch.bfloat16, 1e-6, 4)
    chunks = [torch.randn(n, FEATURES).to(torch.bfloat16) for n in (1, 7, 3, 0, 12)]
    separate = [recurrence.initial_state() for _ in chunks]
    batched = [recurrence.initial_state() for _ in chunks]
    for _ in range(2):
        expected = [recurrence.scan(c, s) for c, s in zip(chunks, separate)]
        actual = recurrence.scan_batch(chunks, batched)
        for e, a in zip(expected, actual):
            torch.testing.assert_close(a, e, atol=1e-6, rtol=1e-6)
    for s, b in zip(separate, batched):
        torch.testing.assert_close(b.memory, s.memory, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(b.history, s.history, atol=1e-6, rtol=1e-6)
        assert b.num_positions == s.num_positions
