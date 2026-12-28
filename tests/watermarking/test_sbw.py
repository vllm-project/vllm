# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SBW watermarking (SBWWatermarker + SBWWatermarkDetector).

Test structure mirrors tests/watermarking/test_gumbel.py and
tests/watermarking/test_watermarking.py.
"""

import numpy as np
import pytest
import torch

from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config.vllm import VllmConfig
from vllm.config.watermarking import WatermarkConfig
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.watermarking import SBWWatermarkDetector, SBWWatermarker
from vllm.v1.watermarking.factory import create_watermarker
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.worker.cpu.sampler import CPUWatermarkSampler
from vllm.v1.worker.cpu.states import CPURequestState
from vllm.v1.worker.gpu.states import RequestState

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_watermarker(
    key: int = 15485863,
    scheme: str = "selfhash",
    context_width: int | None = None,
    gamma: float = 0.25,
    delta: float = 2.0,
) -> SBWWatermarker:
    return SBWWatermarker(
        key=key,
        scheme=scheme,
        context_width=context_width,
        gamma=gamma,
        delta=delta,
    )


# SBWWatermarker.sample() accepts an optional random_sampler; without one it
# falls back to argmax. In production the samplers apply the bias via bias()
# before sampling-param processing (see GPUWatermarkSampler.sample).


# ---------------------------------------------------------------------------
# WatermarkConfig integration
# ---------------------------------------------------------------------------


def test_sbw_config_creates_watermarker():
    wm = create_watermarker(WatermarkConfig(key=42, algorithm="sbw"))
    assert isinstance(wm, SBWWatermarker)


def test_sbw_config_defaults_to_lefthash():
    """Default SBW to lefthash and its single-token context."""
    wm = create_watermarker(WatermarkConfig(key=42, algorithm="sbw"))
    assert isinstance(wm, SBWWatermarker)
    assert wm.scheme == "lefthash"
    assert wm.context_width == 1


def test_sbw_config_selfhash_default_context_width():
    wm = create_watermarker(
        WatermarkConfig(key=42, algorithm="sbw", sbw_scheme="selfhash")
    )
    assert wm.context_width == 4


def test_sbw_config_lefthash_default_context_width():
    wm = create_watermarker(
        WatermarkConfig(key=42, algorithm="sbw", sbw_scheme="lefthash")
    )
    assert wm.context_width == 1


def test_sbw_config_context_width_override():
    wm = create_watermarker(WatermarkConfig(key=42, algorithm="sbw", context_width=2))
    assert wm.context_width == 2


def test_sbw_with_speculative_decoding_is_rejected():
    """SBW has no spec-decode path; the engine must reject the combination
    cleanly at config validation instead of crashing at worker init."""
    config = VllmConfig(watermark_config=WatermarkConfig(key=42, algorithm="sbw"))
    config.speculative_config = fake_speculative_config(
        method="mtp",
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
        parallel_drafting=None,
    )
    with pytest.raises(ValueError, match="does not support speculative decoding"):
        config._check_supports_watermarking()


# ---------------------------------------------------------------------------
# SBWWatermarker construction validation
# ---------------------------------------------------------------------------


class TestSBWWatermarkerValidation:
    def test_invalid_key_too_large(self):
        with pytest.raises(ValueError, match="64 bits"):
            SBWWatermarker(key=2**65)

    def test_invalid_scheme(self):
        with pytest.raises(ValueError, match="scheme"):
            SBWWatermarker(key=42, scheme="unknown")

    def test_gamma_zero_invalid(self):
        with pytest.raises(ValueError, match="gamma"):
            SBWWatermarker(key=42, gamma=0.0)

    def test_gamma_one_invalid(self):
        with pytest.raises(ValueError, match="gamma"):
            SBWWatermarker(key=42, gamma=1.0)

    def test_delta_negative_invalid(self):
        with pytest.raises(ValueError, match="delta"):
            SBWWatermarker(key=42, delta=-0.1)

    def test_context_width_zero_invalid(self):
        with pytest.raises(ValueError, match="context_width"):
            SBWWatermarker(key=42, context_width=0)

    def test_selfhash_construction_warns_about_key_assessment(self, monkeypatch):
        """Selfhash warns that the deployed key needs false-positive assessment."""
        messages: list[str] = []
        monkeypatch.setattr(
            "vllm.v1.watermarking.sbw.logger.warning_once",
            lambda message, *args, **kwargs: messages.append(message),
        )
        SBWWatermarker(key=42, scheme="selfhash")
        assert len(messages) == 1
        assert "Assess the deployed key" in messages[0]

        # The lefthash default is calibrated: no warning.
        messages.clear()
        SBWWatermarker(key=42)
        assert messages == []


# ---------------------------------------------------------------------------
# Watermarker contract (mirrors test_watermarker_contract in test_watermarking.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["selfhash", "lefthash"])
def test_watermarker_contract(scheme: str):
    """sample() returns correct shapes and deterministic biased logits."""
    cw = 4 if scheme == "selfhash" else 1
    wm = _make_watermarker(scheme=scheme, context_width=cw)
    logits = torch.zeros(2, 128)
    contexts = torch.randint(0, 1000, (2, cw))

    first = wm.sample(logits, contexts)
    second = wm.sample(logits, contexts)

    assert first.token_ids.shape == (2,)  # placeholder shape is correct
    assert first.logits.shape == logits.shape
    # Biased logits are deterministic for the same input
    assert torch.equal(first.logits, second.logits)


def test_sample_returns_biased_logits():
    """sample() must return biased (not original) logits."""
    wm = _make_watermarker(delta=3.0)
    logits = torch.zeros(1, 50)
    contexts = torch.zeros(1, 4, dtype=torch.long)
    result = wm.sample(logits, contexts)
    # At least some tokens must be biased up by delta.
    assert (result.logits > 0).any()


def test_sample_delta_zero_unchanged():
    """delta=0 → logits unchanged, token drawn from unbiased distribution."""
    wm = _make_watermarker(delta=0.0)
    logits = torch.randn(2, 100)
    contexts = torch.zeros(2, 4, dtype=torch.long)
    result = wm.sample(logits, contexts)
    torch.testing.assert_close(result.logits, logits)


def test_sample_gamma_controls_fraction():
    """Green-list fraction should approximate gamma over a large vocabulary."""
    gamma = 0.3
    wm = _make_watermarker(scheme="lefthash", context_width=1, gamma=gamma, delta=1.0)
    logits = torch.zeros(1, 2000)
    contexts = torch.tensor([[7]], dtype=torch.long)
    result = wm.sample(logits, contexts)
    frac = (result.logits > 0).float().mean().item()
    assert abs(frac - gamma) < 0.05, f"Expected ~{gamma:.0%} green, got {frac:.2%}"


def test_sample_different_keys_different_greenlists():
    wm1 = _make_watermarker(key=111, scheme="lefthash", context_width=1)
    wm2 = _make_watermarker(key=222, scheme="lefthash", context_width=1)
    logits = torch.zeros(1, 500)
    ctx = torch.tensor([[3]], dtype=torch.long)
    r1 = wm1.sample(logits.clone(), ctx)
    r2 = wm2.sample(logits.clone(), ctx)
    assert not torch.equal(r1.logits, r2.logits)


def test_sample_selfhash_and_lefthash_differ():
    wm_s = _make_watermarker(key=42, scheme="selfhash", context_width=4)
    wm_l = _make_watermarker(key=42, scheme="lefthash", context_width=4)
    logits = torch.zeros(1, 200)
    ctx = torch.randint(0, 100, (1, 4))
    rs = wm_s.sample(logits.clone(), ctx)
    rl = wm_l.sample(logits.clone(), ctx)
    assert not torch.equal(rs.logits, rl.logits)


def test_sample_context_width_1_selfhash_does_not_crash():
    """Selfhash with cw=1 triggers the empty-prefix path; must not raise."""
    wm = _make_watermarker(scheme="selfhash", context_width=1)
    logits = torch.zeros(2, 50)
    contexts = torch.zeros(2, 1, dtype=torch.long)
    result = wm.sample(logits, contexts)
    assert result.token_ids.shape == (2,)


# ---------------------------------------------------------------------------
# CUDA tests (skip if no GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="requires CUDA")
@pytest.mark.parametrize("scheme", ["selfhash", "lefthash"])
@pytest.mark.parametrize("key", [42, 2**32 + 7, 15485863, 2**63, 2**64 - 1])
def test_cuda_matches_cpu(scheme: str, key: int):
    """CUDA and CPU must produce bit-identical biased logits.

    The key range includes the sign boundary: keys with the top bit set
    wrap into signed int64 for tensor creation, and both devices must
    agree on the wrapped bit pattern.
    """
    cw = 4 if scheme == "selfhash" else 1
    wm = _make_watermarker(key=key, scheme=scheme, context_width=cw)
    torch.manual_seed(0)
    logits_cpu = torch.randn(8, 512)
    contexts_cpu = torch.randint(0, 50000, (8, cw))

    result_cpu = wm.sample(logits_cpu.clone(), contexts_cpu)
    result_cuda = wm.sample(logits_cpu.clone().cuda(), contexts_cpu.cuda())

    torch.testing.assert_close(
        result_cuda.logits.cpu(), result_cpu.logits, rtol=0, atol=0
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="requires CUDA")
def test_cuda_handles_noncontiguous_inputs():
    wm = _make_watermarker(scheme="lefthash", context_width=1)
    logits = torch.randn(8, 200, device="cuda")[:, ::2]  # non-contiguous
    contexts = torch.zeros(8, 1, dtype=torch.long, device="cuda")
    # Must not raise or produce wrong shapes.
    result = wm.sample(logits, contexts)
    assert result.token_ids.shape == (8,)


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class TestSBWDetector:
    def test_watermarked_text_detected(self):
        """Tokens sampled with realistic params should yield a detectable signal.

        Uses context_width=4 and diverse random logits so the context changes
        at every step, giving the detector many independently-seeded positions
        to score.
        """
        key, gamma, delta = 15485863, 0.25, 2.0
        cw = 4
        wm = _make_watermarker(
            key=key, scheme="selfhash", context_width=cw, gamma=gamma, delta=delta
        )
        detector = SBWWatermarkDetector(
            key=key, scheme="selfhash", context_width=cw, gamma=gamma
        )
        # Generate 300 tokens with diverse random logits (varied context each step).
        torch.manual_seed(0)
        tokens: list[int] = list(torch.randint(0, 500, (cw,)).tolist())
        for _ in range(300):
            logits = torch.randn(1, 500)
            ctx = torch.tensor([tokens[-cw:]], dtype=torch.long)
            result = wm.sample(logits, ctx)
            # SBW returns biased logits; sample greedily from them.
            tokens.append(result.logits.argmax(dim=-1)[0].item())

        detection = detector.detect(tokens)
        assert detection.p_value < 0.01

    def test_lefthash_watermarked_text_is_detected(self):
        """A lefthash-watermarked sequence must be detected with the same scheme."""
        key, gamma, delta = 15485863, 0.25, 2.0
        wm = _make_watermarker(
            key=key, scheme="lefthash", context_width=1, gamma=gamma, delta=delta
        )
        detector = SBWWatermarkDetector(
            key=key, scheme="lefthash", context_width=1, gamma=gamma
        )
        # Diverse random logits vary the single-token context at every step,
        # giving the detector many independently-seeded positions to score.
        torch.manual_seed(0)
        tokens: list[int] = list(torch.randint(0, 500, (1,)).tolist())
        for _ in range(300):
            logits = torch.randn(1, 500)
            ctx = torch.tensor([[tokens[-1]]], dtype=torch.long)
            result = wm.sample(logits, ctx)
            # SBW returns biased logits; sample greedily from them.
            tokens.append(result.logits.argmax(dim=-1)[0].item())

        detection = detector.detect(tokens)
        assert detection.p_value < 0.01

    def test_unwatermarked_text_not_detected(self):
        """Random tokens should not be flagged as watermarked."""
        torch.manual_seed(42)
        detector = SBWWatermarkDetector(key=15485863, scheme="selfhash")
        tokens = torch.randint(0, 1000, (300,)).tolist()
        detection = detector.detect(tokens)
        # p-value should not be very small (test at very conservative threshold).
        assert detection.p_value > 0.001

    def test_detector_wrong_key_does_not_detect(self):
        """Detection with a wrong key should not find the watermark."""
        key_gen, key_det = 111, 222
        wm = _make_watermarker(
            key=key_gen, scheme="lefthash", context_width=1, delta=5.0
        )
        detector = SBWWatermarkDetector(key=key_det, scheme="lefthash", context_width=1)
        tokens: list[int] = [0]
        for _ in range(199):
            logits = torch.zeros(1, 500)
            ctx = torch.tensor([[tokens[-1]]], dtype=torch.long)
            result = wm.sample(logits, ctx)
            tokens.append(result.logits.argmax(dim=-1)[0].item())
        detection = detector.detect(tokens)
        assert detection.p_value > 0.01

    def test_detector_deduplicates_by_default(self):
        """Repeated contexts deduplicate (same as Gumbel detector), and the
        first partial context position is not scored."""
        detector = SBWWatermarkDetector(key=42, scheme="lefthash", context_width=1)
        # Position 0 is partial (-1 padded); positions 1-4 share one context
        # → only 1 scored.
        detection = detector.detect([1, 1, 1, 1, 1])
        assert detection.num_scored_tokens == 1

    def test_detector_can_disable_deduplication(self):
        detector = SBWWatermarkDetector(
            key=42, scheme="lefthash", context_width=1, deduplicate_contexts=False
        )
        # With dedup off every full context scores: the one partial position
        # stays excluded. Context (1,) recurs, but each scored position is a
        # distinct (seed, target) draw: (key*1, 2), (key*2, 1), (key*1, 3).
        detection = detector.detect([1, 2, 1, 3])
        assert detection.num_scored_tokens == 3

    def test_detector_deduplicates_repeated_seed_target_draws(self):
        """Distinct contexts producing the same (seed, target) draw score once.

        Selfhash with context_width=1 seeds every position with key*h(v)^2
        whatever the context, so the same token under different single-token
        contexts is one Philox evaluation replayed, not independent evidence.
        """
        detector = SBWWatermarkDetector(key=42, scheme="selfhash", context_width=1)
        # Positions 1-3 score contexts (7,), (8,), (9,): distinct, so the
        # context rule keeps all three, but every draw is (key*h(9)^2, 9).
        detection = detector.detect([7, 9, 9, 9])
        assert detection.num_scored_tokens == 1

    def test_seed_target_dedup_applies_without_context_dedup(self):
        """The draw rule is accounting, not the generation-mirror knob: the
        same Philox evaluation is one draw even when the scope biases every
        occurrence (deduplicate_contexts off)."""
        detector = SBWWatermarkDetector(
            key=42, scheme="selfhash", context_width=1, deduplicate_contexts=False
        )
        detection = detector.detect([7, 9, 9, 9])
        assert detection.num_scored_tokens == 1

    def test_distinct_targets_under_one_seed_stay_independent(self):
        """Same seed, different tokens: distinct counters of one Philox key
        are independent draws and must all count (guards against collapsing
        a context to a single trial)."""
        detector = SBWWatermarkDetector(
            key=42, scheme="lefthash", context_width=1, deduplicate_contexts=False
        )
        # Scored draws: (key*7, 9), (key*9, 8), (key*8, 7), (key*7, 11); the
        # first and last share the seed but not the counter.
        detection = detector.detect([7, 9, 8, 7, 11])
        assert detection.num_scored_tokens == 4


# ---------------------------------------------------------------------------
# GPUWatermarkSampler -- SBW bias through the real sampling pipeline
# ---------------------------------------------------------------------------
# These tests run the production sampler end to end on CUDA: real
# RequestState, real UVA buffers, real top-k/top-p filtering and the real
# Gumbel kernel. The bias must land on the raw logits, before top-k/top-p
# filtering, so a green token just below the cutoff is promoted into the
# candidate set.
# ---------------------------------------------------------------------------


def _make_cuda_watermark_sampler(
    watermarker: SBWWatermarker, num_reqs: int, vocab_size: int
) -> tuple[GPUWatermarkSampler, RequestState]:
    """Build the real sampler on a real RequestState, on CUDA.

    The Triton top-k/top-p kernel only accepts CUDA tensors, so this is the
    lightest real path that runs the production filtering after the
    watermark bias.
    """
    device = torch.device("cuda")
    req_states = RequestState(
        max_num_reqs=num_reqs,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=0,
        vocab_size=vocab_size,
        device=device,
    )
    sampler = GPUWatermarkSampler(
        watermarker,
        vllm_config=VllmConfig(),
        max_num_reqs=num_reqs,
        vocab_size=vocab_size,
        device=device,
        req_states=req_states,
    )
    return sampler, req_states


def _seed_decode_step(
    req_states: RequestState, req_idx: int, prompt: list[int], generated: list[int]
) -> None:
    """Advance a request to a decode step so its PRF context is fully valid.

    With one committed generated token and context_width 1, the context is
    that token; a request with no generated tokens yet has an empty context
    window, which the sampler masks out.
    """
    req_states.all_token_ids.stage_write(req_idx, 0, prompt + generated)
    req_states.total_len.stage_write_elem(req_idx, len(prompt) + len(generated))
    req_states.prefill_len.np[req_idx] = len(prompt)
    req_states.prompt_len.np[req_idx] = len(prompt)
    req_states.apply_staged_writes()


def _green_tokens(
    watermarker: SBWWatermarker, context: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    """Boolean mask of the green list for `context`, from the real PRF."""
    zeros = torch.zeros(1, vocab_size, device=context.device)
    biased = watermarker.bias(
        zeros, context, torch.ones(1, dtype=torch.bool, device=context.device)
    )
    return biased[0] != 0


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="requires CUDA")
def test_sbw_gpu_sampler_promotes_green_token_past_top_k():
    """A green runner-up just below the top-1 cutoff must be sampled.

    The bias runs on the raw logits, before top-k filtering: +delta promotes
    the green token to the top of the candidate set. If the bias ran after
    filtering instead, the token would be filtered out before it could be
    promoted and the raw argmax would be sampled.
    """
    vocab_size = 128
    watermarker = _make_watermarker(scheme="lefthash", context_width=1, delta=10.0)
    sampler, req_states = _make_cuda_watermark_sampler(watermarker, 1, vocab_size)
    _seed_decode_step(req_states, 0, prompt=[1, 2, 3, 4], generated=[9])
    sampler.add_request(
        0, SamplingParams(watermarking=True, temperature=1.0, top_k=1, seed=0)
    )
    sampler.apply_staged_writes()

    green = _green_tokens(watermarker, torch.tensor([[9]], device="cuda"), vocab_size)
    loser = int((~green).nonzero()[0])  # non-green raw argmax
    winner = int(green.nonzero()[0])  # green, below the cutoff

    raw_logits = torch.zeros(1, vocab_size, device="cuda")
    raw_logits[0, loser] = 5.0
    raw_logits[0, winner] = 4.0

    sampled, _ = sampler.sample(
        raw_logits,
        torch.tensor([0], device="cuda"),
        torch.tensor([0], device="cuda"),
        np.array([0]),
        torch.tensor([5], dtype=torch.int64, device="cuda"),
        torch.tensor([9], device="cuda"),
        torch.zeros(1, dtype=torch.int64, device="cuda"),
        np.array([1]),
    )
    assert sampled.item() == winner


# ---------------------------------------------------------------------------
# CPU / GPU parity of the processed draw-input scores
# ---------------------------------------------------------------------------


def _make_cpu_watermark_sampler(
    watermarker: SBWWatermarker, num_reqs: int, vocab_size: int
) -> tuple[CPUWatermarkSampler, CPURequestState]:
    """Build the real CPU sampler on a real CPURequestState."""
    device = torch.device("cpu")
    req_states = CPURequestState(
        max_num_reqs=num_reqs,
        max_model_len=64,
        max_num_batched_tokens=64,
        vocab_size=vocab_size,
        device=device,
    )
    sampler = CPUWatermarkSampler(
        watermarker,
        vllm_config=VllmConfig(),
        max_num_reqs=num_reqs,
        vocab_size=vocab_size,
        device=device,
        req_states=req_states,
    )
    return sampler, req_states


def _seed_cpu_decode_step(
    req_states: CPURequestState, req_idx: int, prompt: list[int], generated: list[int]
) -> None:
    """Advance a CPU request to a decode step (mirror of _seed_decode_step)."""
    req_states.all_token_ids[req_idx, : len(prompt) + len(generated)] = torch.tensor(
        prompt + generated, dtype=torch.int32
    )
    req_states.prefill_len_np[req_idx] = len(prompt)
    req_states.prompt_len_np[req_idx] = len(prompt)
    req_states.total_len[req_idx] = len(prompt) + len(generated)


def _cpu_draw_input(
    sampler: CPUWatermarkSampler,
    raw: torch.Tensor,
    req_idx: int,
    input_ids: int,
    total_len: int,
) -> torch.Tensor:
    """Return CPU scores after bias and sampling-parameter processing.

    Stop before the C++ CPU draw, which CUDA wheels do not include.
    """
    expanded = torch.tensor([req_idx])
    biased = sampler._bias_raw_logits(raw, expanded, np.array([req_idx]))
    processed = sampler.apply_sampling_params(
        biased,
        expanded,
        expanded,
        np.array([req_idx]),
        torch.tensor([total_len], dtype=torch.int64),
        torch.tensor([input_ids]),
        torch.zeros(1, dtype=torch.int64),
        np.array([1]),
        skip_top_k_top_p=True,
    )
    return processed


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="requires CUDA")
def test_parity_processed_scores_temperature_gain():
    """With T=0.5 both backends must show a draw-input gain of delta/T.

    Fails on the pre-fix CPU sampler, which biased after temperature: its
    draw input then gained only delta.
    """
    delta, temperature = 2.0, 0.5
    vocab_size = 128
    watermarker = _make_watermarker(scheme="lefthash", context_width=1, delta=delta)
    gpu_sampler, gpu_req_states = _make_cuda_watermark_sampler(
        watermarker, 1, vocab_size
    )
    cpu_sampler, cpu_req_states = _make_cpu_watermark_sampler(
        watermarker, 1, vocab_size
    )
    _seed_decode_step(gpu_req_states, 0, prompt=[1, 2, 3, 4], generated=[9])
    _seed_cpu_decode_step(cpu_req_states, 0, prompt=[1, 2, 3, 4], generated=[9])
    params = SamplingParams(watermarking=True, temperature=temperature, seed=0)
    gpu_sampler.add_request(0, params)
    gpu_sampler.apply_staged_writes()
    cpu_sampler.add_request(0, params)

    green = _green_tokens(watermarker, torch.tensor([[9]]), vocab_size)
    loser = int((~green).nonzero()[0])
    winner = int(green.nonzero()[0])
    raw = torch.zeros(1, vocab_size)
    raw[0, loser] = 1.0
    raw[0, winner] = 0.5

    expanded = torch.tensor([0])
    _, gpu_out = gpu_sampler.sample(
        raw.cuda(),
        expanded.cuda(),
        expanded.cuda(),
        np.array([0]),
        torch.tensor([5], dtype=torch.int64).cuda(),
        torch.tensor([9]).cuda(),
        torch.zeros(1, dtype=torch.int64).cuda(),
        np.array([1]),
    )
    cpu_out = _cpu_draw_input(cpu_sampler, raw, 0, input_ids=9, total_len=5)
    assert torch.equal(gpu_out.cpu(), cpu_out)

    # The transform itself, exactly: biased raw scores divided by T. Green
    # tokens read (raw + delta)/T at the draw input on both backends -- the
    # pre-fix CPU read raw/T + delta, i.e. a gain of delta, not delta/T.
    expected = torch.where(green, (raw[0] + delta) / temperature, raw[0] / temperature)
    for out in (gpu_out.cpu(), cpu_out):
        assert torch.equal(out[0], expected)
        assert torch.equal(out[0, winner], torch.tensor((0.5 + delta) / temperature))
        assert torch.equal(out[0, loser], torch.tensor(1.0 / temperature))


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="requires CUDA")
def test_parity_processed_scores_min_p_promotion():
    """A green token below the min-p cut must survive on both backends.

    min_p=0.5 prunes logits below max - log(0.5); a green token 1.0 under
    the max is below the cut on raw scores, so min-p sees it only when the
    bias ran first. Fails on the pre-fix CPU sampler.
    """
    delta = 10.0
    vocab_size = 128
    watermarker = _make_watermarker(scheme="lefthash", context_width=1, delta=delta)
    gpu_sampler, gpu_req_states = _make_cuda_watermark_sampler(
        watermarker, 1, vocab_size
    )
    cpu_sampler, cpu_req_states = _make_cpu_watermark_sampler(
        watermarker, 1, vocab_size
    )
    _seed_decode_step(gpu_req_states, 0, prompt=[1, 2, 3, 4], generated=[9])
    _seed_cpu_decode_step(cpu_req_states, 0, prompt=[1, 2, 3, 4], generated=[9])
    params = SamplingParams(watermarking=True, temperature=1.0, min_p=0.5, seed=0)
    gpu_sampler.add_request(0, params)
    gpu_sampler.apply_staged_writes()
    cpu_sampler.add_request(0, params)

    green = _green_tokens(watermarker, torch.tensor([[9]]), vocab_size)
    loser = int((~green).nonzero()[0])
    winner = int(green.nonzero()[0])
    raw = torch.zeros(1, vocab_size)
    raw[0, loser] = 6.0  # argmax, not green
    raw[0, winner] = 5.0  # green, 1.0 below the raw min-p cut
    assert not bool(green[loser])
    assert bool(green[winner])

    expanded = torch.tensor([0])
    _, gpu_out = gpu_sampler.sample(
        raw.cuda(),
        expanded.cuda(),
        expanded.cuda(),
        np.array([0]),
        torch.tensor([5], dtype=torch.int64).cuda(),
        torch.tensor([9]).cuda(),
        torch.zeros(1, dtype=torch.int64).cuda(),
        np.array([1]),
    )
    cpu_out = _cpu_draw_input(cpu_sampler, raw, 0, input_ids=9, total_len=5)
    assert torch.equal(gpu_out.cpu(), cpu_out)

    # The promotion, exactly: the bias runs before min-p, so the green
    # candidate at 5.0 + delta becomes the row max, the threshold moves up
    # with it, and the old argmax is pruned. With bias after min-p (pre-fix
    # CPU) the green token is already -inf and stays lost.
    expected = torch.full((vocab_size,), float("-inf"))
    expected[winner] = 5.0 + delta
    for out in (gpu_out.cpu(), cpu_out):
        assert torch.equal(out[0], expected)


# ---------------------------------------------------------------------------
# Context-guard contract: partial and repeated contexts are not biased
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="requires CUDA")
@pytest.mark.parametrize("scope", ["none", "single_turn", "all"])
def test_parity_context_guards_partial_and_repeated(scope):
    """Partial and repeated contexts must be unbiased, per the scope knob.

    A fresh request's first decode steps have a partial context window
    (-1 padded): those rows are guarded in every scope. A row whose context
    already occurred in the generated history is guarded unless the scope is
    "none". Fails on the pre-fix samplers, which biased both rows.
    """
    delta = 5.0
    vocab_size = 128
    watermarker = _make_watermarker(scheme="lefthash", context_width=1, delta=delta)
    # History with a repetition: [7, 8, 9, 10] occurs, then recurs; with
    # context_width 1, generating after the second 10 repeats context 10.
    history = [7, 8, 9, 10, 7, 8, 9, 10, 7, 8]
    gpu_sampler, gpu_req_states = _make_cuda_watermark_sampler(
        watermarker, 2, vocab_size
    )
    cpu_sampler, cpu_req_states = _make_cpu_watermark_sampler(
        watermarker, 2, vocab_size
    )
    for sampler in (gpu_sampler, cpu_sampler):
        sampler.deduplicate_contexts = scope
    # Slot 0: mid-decode, full context, but the context repeated earlier.
    _seed_decode_step(gpu_req_states, 0, prompt=[1, 2, 3, 4], generated=history)
    _seed_cpu_decode_step(cpu_req_states, 0, prompt=[1, 2, 3, 4], generated=history)
    # Slot 1: fresh request with a 1-token prompt -> partial context
    # ([-1, -1, -1, 1]): the window needs 4 preceding tokens.
    _seed_decode_step(gpu_req_states, 1, prompt=[1], generated=[])
    _seed_cpu_decode_step(cpu_req_states, 1, prompt=[1], generated=[])
    for req_idx in range(2):
        params = SamplingParams(watermarking=True, temperature=1.0, seed=0)
        gpu_sampler.add_request(req_idx, params)
        cpu_sampler.add_request(req_idx, params)
    gpu_sampler.apply_staged_writes()

    raw = torch.randn(2, vocab_size, generator=torch.Generator().manual_seed(3))
    rows = torch.tensor([0, 1])
    gpu_out = _sample_both_rows(gpu_sampler, raw.cuda(), rows, total_len=[14, 1])
    cpu_out = _cpu_draw_input_two_rows(cpu_sampler, raw, rows, total_len=[14, 1])

    # Row 0's context repeats within the generated history: unbiased unless
    # the scope is "none" (the off switch restores bias on repeats). Row 1's
    # context is partial: never biased, in any scope.
    assert torch.equal(gpu_out.cpu(), cpu_out)
    repeated_is_unbiased = torch.equal(gpu_out[0].cpu(), raw[0])
    assert repeated_is_unbiased == (scope != "none")
    assert torch.equal(gpu_out[1].cpu(), raw[1]), (
        "partial-context row must never be biased, in any scope"
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="requires CUDA")
def test_detector_skips_partial_contexts():
    """The detector must not score -1-padded (partial) context positions.

    Generation never biases them; scoring them would add unwatermarked
    evidence to the z-test. With context_width w and fewer than w tokens,
    every position is partial: nothing is scored.
    """
    detector = SBWWatermarkDetector(key=42, scheme="lefthash", context_width=4)
    result = detector.detect([7, 8, 9])
    assert result.num_scored_tokens == 0
    assert result.score == 0.0
    assert not result.is_watermarked

    # Mixed stream: the first w positions are partial (each needs w
    # preceding tokens), the rest are scored.
    tokens = [7, 8, 9, 10, 11, 12]
    result = detector.detect(tokens)
    assert result.num_scored_tokens == len(tokens) - 4


def _sample_both_rows(
    sampler: GPUWatermarkSampler, raw: torch.Tensor, rows: torch.Tensor, total_len
):
    """Run the real GPU sample() over two rows with per-row total_len."""
    expanded = rows.to(torch.int64).to(raw.device)
    total = torch.tensor(total_len, dtype=torch.int64, device=raw.device)
    _, out = sampler.sample(
        raw,
        expanded,
        expanded,
        rows.numpy(),
        total,
        torch.tensor([9, 9], device=raw.device),
        torch.zeros(len(rows), dtype=torch.int64, device=raw.device),
        np.ones(len(rows), dtype=np.int64),
    )
    return out


def _cpu_draw_input_two_rows(
    sampler: CPUWatermarkSampler, raw: torch.Tensor, rows: torch.Tensor, total_len
):
    """Run the real CPU pre-draw pipeline over two rows."""
    expanded = rows.to(torch.int64)
    biased = sampler._bias_raw_logits(raw, expanded, rows.numpy())
    return sampler.apply_sampling_params(
        biased,
        expanded,
        expanded,
        rows.numpy(),
        torch.tensor(total_len, dtype=torch.int64),
        torch.tensor([9, 9]),
        torch.zeros(len(rows), dtype=torch.int64),
        np.ones(len(rows), dtype=np.int64),
        skip_top_k_top_p=True,
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="requires CUDA")
def test_sbw_gpu_sampler_mixed_batch_token_ids():
    """In a mixed batch, only the watermarked row is promoted past top-k.

    Both rows start with identical logits and context. The same green
    runner-up would win in either row if both were watermarked.
    """
    vocab_size = 128
    watermarker = _make_watermarker(scheme="lefthash", context_width=1, delta=10.0)
    sampler, req_states = _make_cuda_watermark_sampler(watermarker, 2, vocab_size)
    for req_idx in range(2):
        _seed_decode_step(req_states, req_idx, prompt=[1, 2, 3, 4], generated=[9])
    for req_idx, watermarking in ((0, True), (1, False)):
        sampler.add_request(
            req_idx,
            SamplingParams(watermarking=watermarking, temperature=1.0, top_k=1, seed=0),
        )
    sampler.apply_staged_writes()

    green = _green_tokens(watermarker, torch.tensor([[9]], device="cuda"), vocab_size)
    loser = int((~green).nonzero()[0])
    winner = int(green.nonzero()[0])

    raw_logits = torch.zeros(2, vocab_size, device="cuda")
    raw_logits[:, loser] = 5.0
    raw_logits[:, winner] = 4.0
    idx = torch.arange(2, device="cuda")

    sampled, _ = sampler.sample(
        raw_logits,
        idx,
        idx,
        np.array([0, 1]),
        torch.tensor([5, 5], dtype=torch.int64, device="cuda"),
        torch.tensor([9, 9], device="cuda"),
        torch.zeros(2, dtype=torch.int64, device="cuda"),
        np.array([1, 1]),
    )
    assert sampled.tolist() == [winner, loser]


# ---------------------------------------------------------------------------
# End-to-end greedy decoding detection test
# ---------------------------------------------------------------------------


def test_sbw_greedy_decoding_detected():
    """SBW watermark applied with greedy decoding (argmax) should be detectable.

    This is the key advantage of SBW over Gumbel: bias-based watermarking works
    with temperature=0 because the logit shift changes which token has the
    highest probability, whereas Gumbel's noise-based approach requires
    randomness from temperature > 0.
    """
    key, gamma, delta = 15485863, 0.25, 2.0
    cw = 4
    wm = _make_watermarker(
        key=key, scheme="selfhash", context_width=cw, gamma=gamma, delta=delta
    )
    detector = SBWWatermarkDetector(
        key=key, scheme="selfhash", context_width=cw, gamma=gamma
    )

    # Generate 200 tokens using pure greedy decoding (argmax on biased logits).
    # This simulates temperature=0 inference.
    torch.manual_seed(123)
    tokens: list[int] = list(torch.randint(0, 500, (cw,)).tolist())  # seed context
    for _ in range(200):
        # Random logits to ensure varied context at each step
        logits = torch.randn(1, 500)
        ctx = torch.tensor([tokens[-cw:]], dtype=torch.long)
        result = wm.sample(logits, ctx)
        # Greedy: always pick the argmax of the biased logits
        tokens.append(result.logits.argmax(dim=-1)[0].item())

    detection = detector.detect(tokens)
    assert detection.p_value < 0.01, (
        f"SBW watermark not detected with greedy decoding: p_value={detection.p_value}"
    )
