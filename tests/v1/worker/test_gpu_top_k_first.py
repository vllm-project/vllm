# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k selected before the soft-cap (sample/top_k_first.py and
RejectionSampler.verify_top_k_first) against today's path, which soft-caps all
262,144 logits before top-k, top-p and verification.

Probabilities are compared within 1e-6: both sides take the same fp32 logits
and keep the same tokens, and differ only in the order the softmax sums them
(a few fp32 ulps, about 1e-7, per probability).
"""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.logits_processor import apply_soft_cap
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.top_k_first import (
    MAX_TOP_K,
    select_top_k_soft_capped,
    soft_cap_preserves_order,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

VOCAB_SIZE = 262144
SOFT_CAP = 30.0
PROB_TOL = 1e-6
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
ROOT = Path(__file__).resolve().parents[3]
cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _gemma_like_rows(num_rows: int, seed: int, device: str) -> torch.Tensor:
    """Raw bf16 logits: a wide base and a few hundred high logits whose spread
    varies by row, so the cap ties logits around rank 64 in many rows."""
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(num_rows, VOCAB_SIZE, generator=generator) * 2.5 - 2.0
    ids = torch.randint(0, VOCAB_SIZE, (num_rows, 300), generator=generator)
    mean = torch.empty(num_rows, 1).uniform_(6.0, 24.0, generator=generator)
    std = torch.empty(num_rows, 1).uniform_(2.0, 7.0, generator=generator)
    top = torch.randn(num_rows, 300, generator=generator) * std + mean
    logits.scatter_(1, ids, top)
    return logits.to(device=device, dtype=torch.bfloat16)


def _reference_probs(
    raw: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Today's probabilities: soft-cap every logit, then keep the k largest
    (lowest ids first among ties) and the fewest of those reaching top_p (lowest
    ids first among equal probabilities). This is what apply_top_k_top_p_triton
    keeps; test_reference_matches_triton_kernel checks it on GPU. NaN logits
    are never kept."""
    logits = apply_soft_cap(raw, SOFT_CAP).float() / temperature.unsqueeze(1)
    logits = logits.nan_to_num(nan=float("-inf"))
    values, order = logits.sort(dim=1, descending=True, stable=True)
    ranks = torch.arange(VOCAB_SIZE, device=raw.device)
    keep = ranks < top_k.unsqueeze(1)
    probs = values.masked_fill(~keep, float("-inf")).softmax(dim=1)
    keep &= ((probs.cumsum(dim=1) - probs) < top_p.unsqueeze(1)) | (
        top_p.unsqueeze(1) >= 1.0
    )
    probs = values.masked_fill(~keep, float("-inf")).softmax(dim=1)
    return torch.zeros_like(probs).scatter_(1, order, probs)


def _top_k_first(
    raw: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    temperature: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(probabilities over the vocabulary, kept token ids) of
    select_top_k_soft_capped, one request per row."""
    rows = torch.arange(raw.shape[0], device=raw.device)
    logits, ids = select_top_k_soft_capped(
        raw, rows, top_k, top_p, temperature, SOFT_CAP
    )
    assert ids.min() >= 0 and ids.max() < VOCAB_SIZE
    probs = torch.zeros(raw.shape[0], VOCAB_SIZE, device=raw.device)
    probs.scatter_add_(1, ids, logits.softmax(dim=1).nan_to_num())
    kept = [set(row[x > float("-inf")].tolist()) for row, x in zip(ids, logits)]
    return probs, kept


def _assert_same_probs(got: torch.Tensor, want: torch.Tensor) -> None:
    assert torch.equal(got > 0, want > 0), "kept different tokens"
    assert (got - want).abs().max().item() <= PROB_TOL


def _params(num_rows, device, top_k=MAX_TOP_K, top_p=1.0, temperature=1.0):
    return (
        torch.full((num_rows,), top_k, dtype=torch.int32, device=device),
        torch.full((num_rows,), top_p, dtype=torch.float32, device=device),
        torch.full((num_rows,), temperature, dtype=torch.float32, device=device),
    )


def _random_params(num_rows: int, seed: int, device: str):
    rng = np.random.default_rng(seed)
    return (
        torch.tensor(
            rng.choice([64, 64, 64, 1, 7, 40], size=num_rows),
            dtype=torch.int32,
            device=device,
        ),
        torch.tensor(
            rng.choice([0.9, 0.9, 0.5, 0.95, 1.0], size=num_rows),
            dtype=torch.float32,
            device=device,
        ),
        torch.tensor(
            rng.choice([1.0, 1.0, 0.7], size=num_rows),
            dtype=torch.float32,
            device=device,
        ),
    )


def _check(raw: torch.Tensor, top_k, top_p, temperature) -> list[set[int]]:
    got, kept = _top_k_first(raw, top_k, top_p, temperature)
    _assert_same_probs(got, _reference_probs(raw, top_k, top_p, temperature))
    return kept


@pytest.mark.parametrize("device", DEVICES)
def test_random_rows_match_full_vocab(device: str):
    """1,000 rows, mixed k, top-p and temperature. Top-p cuts inside the top-k
    in most rows, and in many the capped top-64 is not the raw top-64."""
    num_cut = num_not_raw_top_k = 0
    for chunk in range(20):
        raw = _gemma_like_rows(50, seed=chunk, device=device)
        top_k, top_p, temperature = _random_params(50, seed=chunk, device=device)
        kept = _check(raw, top_k, top_p, temperature)
        num_cut += sum(len(ids) < k for ids, k in zip(kept, top_k.tolist()))

        _, kept = _top_k_first(raw, *_params(50, device))
        raw_top = raw.float().topk(MAX_TOP_K, dim=1).indices
        num_not_raw_top_k += sum(
            ids != set(top.tolist()) for ids, top in zip(kept, raw_top)
        )
    assert num_cut > 300
    assert num_not_raw_top_k > 200


def _capped_tie(lo: float, hi: float, device: str) -> tuple[float, float]:
    """Two distinct bf16 raw logits in [lo, hi] that the cap makes equal."""
    raw = torch.arange(lo, hi, 1 / 64, device=device).to(torch.bfloat16).unique()
    capped = apply_soft_cap(raw, SOFT_CAP)
    i = int((capped[1:] == capped[:-1]).nonzero()[0])
    return raw[i + 1].item(), raw[i].item()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lower_id_ranks_65", [True, False])
def test_tie_across_ranks_64_and_65_keeps_lowest_id(
    device: str, lower_id_ranks_65: bool
):
    rank_64, rank_65 = _capped_tie(11.0, 13.0, device)
    raw = torch.full((1, VOCAB_SIZE), -5.0)
    raw[0, 1000:1063] = torch.linspace(25.0, 16.0, 63)
    low_id, high_id = 10, 5000
    raw[0, low_id] = rank_65 if lower_id_ranks_65 else rank_64
    raw[0, high_id] = rank_64 if lower_id_ranks_65 else rank_65
    raw = raw.to(device=device, dtype=torch.bfloat16)
    kept = _check(raw, *_params(1, device))
    assert low_id in kept[0] and high_id not in kept[0]


@pytest.mark.parametrize("device", DEVICES)
def test_tie_group_much_wider_than_k(device: str):
    """300 tokens share the k-th capped logit, most of them past rank 64."""
    generator = torch.Generator().manual_seed(1)
    raw = torch.randn(4, VOCAB_SIZE, generator=generator)
    tie_a, tie_b = _capped_tie(11.0, 13.0, device)
    for row in range(4):
        ids = torch.randperm(VOCAB_SIZE, generator=generator)[:340]
        raw[row, ids[:40]] = torch.linspace(25.0, 16.0, 40)
        raw[row, ids[40:]] = torch.where(torch.rand(300) < 0.5, tie_a, tie_b)
    raw = raw.to(device=device, dtype=torch.bfloat16)
    for top_p in (1.0, 0.9):
        _check(raw, *_params(4, device, top_p=top_p))


@pytest.mark.parametrize("device", DEVICES)
def test_saturated_rows_keep_lowest_ids(device: str):
    """100 raw-distinct logits above 103 all cap to 30.0."""
    generator = torch.Generator().manual_seed(2)
    raw = torch.randn(2, VOCAB_SIZE, generator=generator)
    saturated = torch.randperm(VOCAB_SIZE, generator=generator)[:100]
    raw[:, saturated] = torch.linspace(110.0, 400.0, 100)
    raw = raw.to(device=device, dtype=torch.bfloat16)
    assert (apply_soft_cap(raw[0, saturated], SOFT_CAP) == SOFT_CAP).all()
    kept = _check(raw, *_params(2, device))
    assert kept[0] == set(sorted(saturated.tolist())[:MAX_TOP_K])
    _check(raw, *_params(2, device, top_p=0.9))


@pytest.mark.parametrize("device", DEVICES)
def test_infinite_logits(device: str):
    """+inf caps to 30.0 like a saturated logit; -inf (one row of all -inf
    but 70 tokens) caps to -30.0."""
    generator = torch.Generator().manual_seed(3)
    raw = torch.randn(4, VOCAB_SIZE, generator=generator)
    special = torch.randperm(VOCAB_SIZE, generator=generator)[:100]
    raw[0, special[:3]] = float("inf")  # +inf above everything else
    raw[1, special[:3]] = float("inf")  # +inf tied with saturated logits
    raw[1, special[3:]] = 200.0
    raw[2] = float("inf")
    raw[3] = float("-inf")
    raw[3, special[:70]] = torch.linspace(1.0, 5.0, 70)
    raw = raw.to(device=device, dtype=torch.bfloat16)
    kept = _check(raw, *_params(4, device))
    assert set(special[:3].tolist()) <= kept[0]
    assert kept[2] == set(range(MAX_TOP_K))
    _check(raw, *_params(4, device, top_p=0.9))


@pytest.mark.parametrize("device", DEVICES)
def test_nan_logits_are_never_kept(device: str):
    generator = torch.Generator().manual_seed(4)
    raw = torch.randn(3, VOCAB_SIZE, generator=generator) * 3
    nan_ids = torch.randperm(VOCAB_SIZE, generator=generator)[:5]
    raw[:2, nan_ids] = float("nan")
    raw[2] = float("nan")
    raw = raw.to(device=device, dtype=torch.bfloat16)

    # With k valid logits among the raw top-64, the top-k of the others.
    _check(raw[:2], *_params(2, device, top_k=40, top_p=0.9))
    # With fewer (when top-k ranks NaN first), the valid ones: no NaN, and
    # nothing capped below today's k-th.
    capped = apply_soft_cap(raw[:2], SOFT_CAP).float()
    want = _reference_probs(raw[:2], *_params(2, device)) > 0
    _, kept = _top_k_first(raw[:2], *_params(2, device))
    for row in range(2):
        kept_ids = torch.tensor(sorted(kept[row]), device=device)
        assert not kept[row] & set(nan_ids.tolist())
        assert len(kept[row]) >= MAX_TOP_K - len(nan_ids)
        assert capped[row, kept_ids].min() >= capped[row][want[row]].min()
    # No valid logit: nothing kept, every id in the vocabulary.
    _, kept = _top_k_first(raw[2:], *_params(1, device))
    assert kept == [set()]


@pytest.mark.parametrize("device", DEVICES)
def test_all_equal_row_keeps_lowest_ids(device: str):
    """Every logit equal: the k lowest ids. Today's Triton kernel keeps the
    whole vocabulary on such a row instead (its pivot equals the maximum)."""
    raw = torch.full((1, VOCAB_SIZE), 3.0, dtype=torch.bfloat16, device=device)
    for top_p, num_kept in ((1.0, MAX_TOP_K), (0.9, 58)):
        kept = _check(raw, *_params(1, device, top_p=top_p))
        assert kept[0] == set(range(num_kept))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_soft_cap_preserves_order(dtype: torch.dtype):
    assert soft_cap_preserves_order(dtype, torch.device("cpu"), SOFT_CAP)
    assert not soft_cap_preserves_order(torch.float32, torch.device("cpu"), SOFT_CAP)


# ---------------------------------------------------------------- model runner


def _method(path: Path, class_name: str, method_name: str, namespace: dict):
    tree = ast.parse(path.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    fn = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    fn.decorator_list = []
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(ast.Module(body=[future, fn], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[method_name]


RUNNER_PATH = ROOT / "vllm/v1/worker/gpu/model_runner.py"
WORKER_PATH = ROOT / "vllm/v1/worker/gpu_worker.py"
needs_source = pytest.mark.skipif(
    not RUNNER_PATH.exists(), reason="needs the vllm source tree"
)


@needs_source
def test_top_k_first_soft_cap_gate():
    gate = _method(
        RUNNER_PATH,
        "GPUModelRunner",
        "_top_k_first_soft_cap",
        {
            "MAX_TOP_K": MAX_TOP_K,
            "soft_cap_preserves_order": soft_cap_preserves_order,
        },
    )

    def runner(model_attrs=None, lora_config=None, use_pp=False, vocab_size=MAX_TOP_K):
        model = SimpleNamespace(compute_logits_before_soft_cap=None)
        model.__dict__.update(model_attrs or {})
        return SimpleNamespace(
            model=model,
            lora_config=lora_config,
            use_pp=use_pp,
            vocab_size=vocab_size,
            device=torch.device("cpu"),
        )

    def language_model(dtype=torch.bfloat16, soft_cap=SOFT_CAP, **processor):
        return SimpleNamespace(
            lm_head=SimpleNamespace(tp_size=1, weight=torch.zeros(1, dtype=dtype)),
            logits_processor=SimpleNamespace(
                soft_cap=soft_cap, **({"head_dtype": dtype, "scale": 1.0} | processor)
            ),
        )

    # ModelConfig.head_dtype defaults to the model dtype (bf16/fp16), not None.
    assert gate(runner(), language_model()) == SOFT_CAP
    assert gate(runner(), language_model(dtype=torch.float16)) == SOFT_CAP
    assert gate(runner(), language_model(head_dtype=None)) == SOFT_CAP
    assert gate(runner(), language_model(soft_cap=None)) is None
    assert gate(runner(), language_model(soft_cap=0.0)) is None
    assert gate(runner(use_pp=True), language_model()) is None
    assert gate(runner(vocab_size=MAX_TOP_K - 1), language_model()) is None
    assert gate(runner(), language_model(dtype=torch.float32)) is None
    assert gate(runner(), language_model(scale=2.0)) is None
    assert gate(runner(), language_model(head_dtype=torch.float32)) is None
    assert gate(runner(), language_model(head_dtype=torch.float16)) is None
    assert gate(runner(lora_config=object()), language_model()) is None
    suppressed = runner({"_suppress_token_ids": [3]})
    assert gate(suppressed, language_model()) is None
    no_method = SimpleNamespace(
        model=object(),
        lora_config=None,
        use_pp=False,
        vocab_size=MAX_TOP_K,
        device="cpu",
    )
    assert gate(no_method, language_model()) is None


class _FakeOutput:
    def __init__(self, path, logits, draft_logits=None):
        self.path, self.logits, self.draft_logits = path, logits, draft_logits
        self.num_sampled = self.num_rejected = None


class _FakeRejectionSampler(RejectionSampler):
    def __call__(self, logits, input_batch, draft_logits=None):
        return _FakeOutput("rejection", logits, draft_logits)

    def verify_top_k_first(self, logits, input_batch, draft_logits=None):
        return _FakeOutput("top_k_first", logits, draft_logits)


@needs_source
def test_sample_routes_top_k_first_batches():
    sample = _method(RUNNER_PATH, "GPUModelRunner", "sample", {})
    hidden = torch.zeros(4, 2)
    raw, capped = torch.full((4, 8), 1.0), torch.full((4, 8), 2.0)
    num_reqs = 3
    sampler = SimpleNamespace(
        samples_top_k_only=np.ones(num_reqs, dtype=bool),
        get_logprobs_dims=lambda idx_mapping_np: None,
        sampling_states=SimpleNamespace(
            top_k=SimpleNamespace(np=np.full(num_reqs, 64))
        ),
    )
    rejection_sampler = object.__new__(_FakeRejectionSampler)
    rejection_sampler.sampler = sampler
    rejection_sampler.top_k_first_enabled = True
    rejection_sampler.top_k_first_soft_cap = SOFT_CAP
    bitmasks = []
    runner = SimpleNamespace(
        allowed_rows_model=None,
        batch_sharder=None,
        rejection_sampler=rejection_sampler,
        sampler=lambda logits, batch: _FakeOutput("sampler", logits),
        speculator=SimpleNamespace(draft_logits=None),
        model=SimpleNamespace(compute_logits_before_soft_cap=lambda h: raw),
        model_state=SimpleNamespace(compute_sample_logits=lambda h: capped),
        structured_outputs_worker=SimpleNamespace(
            apply_grammar_bitmask=lambda *args: bitmasks.append(args)
        ),
        sample_path="",
    )

    def run(num_draft_tokens=3, grammar_output=None):
        batch = SimpleNamespace(
            num_reqs=num_reqs,
            num_draft_tokens=num_draft_tokens,
            logits_indices=torch.arange(4),
            idx_mapping_np=np.arange(num_reqs),
        )
        output, _, _ = sample(runner, hidden, batch, grammar_output)
        assert runner.sample_path == output.path
        return output.path, output.logits is raw

    assert run() == ("top_k_first", True)
    assert run(num_draft_tokens=0) == ("sampler", False)
    grammar_output = SimpleNamespace(
        structured_output_request_ids=[], grammar_bitmask=None
    )
    assert run(grammar_output=grammar_output) == ("rejection", False)
    assert len(bitmasks) == 1

    # A safety request (temperature 0, allowed ids) in the batch.
    sampler.samples_top_k_only[2] = False
    assert run() == ("rejection", False)
    sampler.samples_top_k_only[2] = True

    sampler.get_logprobs_dims = lambda idx_mapping_np: (5, 0)
    assert run() == ("rejection", False)
    sampler.get_logprobs_dims = lambda idx_mapping_np: None

    sampler.sampling_states.top_k.np[0] = MAX_TOP_K + 1
    assert run() == ("rejection", False)
    sampler.sampling_states.top_k.np[0] = MAX_TOP_K

    rejection_sampler.top_k_first_enabled = False
    assert run() == ("rejection", False)
    rejection_sampler.top_k_first_enabled = True
    assert run() == ("top_k_first", True)

    sentinel_draft_logits = object()
    runner.speculator.draft_logits = sentinel_draft_logits
    batch = SimpleNamespace(
        num_reqs=num_reqs,
        num_draft_tokens=3,
        logits_indices=torch.arange(4),
        idx_mapping_np=np.arange(num_reqs),
    )
    output, _, _ = sample(runner, hidden, batch, None)
    assert output.path == "top_k_first"
    assert output.draft_logits is sentinel_draft_logits


@needs_source
@pytest.mark.parametrize("dev_mode", [True, False])
def test_worker_switch(dev_mode: bool):
    envs = SimpleNamespace(VLLM_SERVER_DEV_MODE=dev_mode)
    recorder = SimpleNamespace(next_step=41)
    namespace = {
        "envs": envs,
        "flight_recorder": SimpleNamespace(get=lambda: recorder),
    }
    worker_cls = type(
        "Worker",
        (),
        {
            name: _method(WORKER_PATH, "Worker", name, namespace)
            for name in ("get_top_k_first", "set_top_k_first")
        },
    )
    worker = worker_cls()
    worker.model_runner = SimpleNamespace(
        rejection_sampler=SimpleNamespace(
            top_k_first_enabled=True, top_k_first_soft_cap=SOFT_CAP
        )
    )
    if not dev_mode:
        with pytest.raises(RuntimeError, match="VLLM_SERVER_DEV_MODE"):
            worker.set_top_k_first(False)
        with pytest.raises(RuntimeError, match="VLLM_SERVER_DEV_MODE"):
            worker.get_top_k_first()
        return
    assert worker.set_top_k_first(False) == {
        "enabled": False,
        "supported": True,
        "applies_from_recorder_step": 41,
    }
    assert not worker.model_runner.rejection_sampler.top_k_first_enabled
    for bad in ("false", 1, None):
        with pytest.raises(ValueError, match="bool"):
            worker.set_top_k_first(bad)
    assert not worker.model_runner.rejection_sampler.top_k_first_enabled
    worker.model_runner = SimpleNamespace(rejection_sampler=None)
    assert worker.get_top_k_first()["supported"] is False


def test_warmup_runs_top_k_first_steps(monkeypatch):
    warmup = pytest.importorskip("vllm.v1.worker.gpu.warmup")
    calls = []
    monkeypatch.setattr(warmup, "_fixed_draft_counts", lambda runner: nullcontext())
    monkeypatch.setattr(
        warmup, "_warmup_kernels", lambda *args, **kwargs: calls.append(kwargs)
    )
    rejection_sampler = SimpleNamespace(top_k_first_soft_cap=SOFT_CAP)
    runner = SimpleNamespace(
        speculative_config=object(),
        rejection_sampler=rejection_sampler,
        adaptive_verification=None,
        speculator=None,
    )
    warmup.warmup_kernels(runner, None, None)
    params = calls[-1]["sampling_params"]
    assert (params.temperature, params.top_k, params.top_p) == (1.0, MAX_TOP_K, 0.9)

    calls.clear()
    rejection_sampler.top_k_first_soft_cap = None
    warmup.warmup_kernels(runner, None, None)
    assert all("sampling_params" not in call for call in calls)


# ------------------------------------------------------------------------ GPU


@cuda_only
def test_reference_matches_triton_kernel():
    """The reference keeps what apply_top_k_top_p_triton keeps."""
    from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton

    for chunk in range(20):
        raw = _gemma_like_rows(50, seed=chunk, device="cuda")
        top_k, top_p, _ = _random_params(50, seed=chunk, device="cuda")
        logits = apply_soft_cap(raw, SOFT_CAP).float()
        kept = apply_top_k_top_p_triton(logits, top_k, top_p) > float("-inf")
        want = _reference_probs(raw, top_k, top_p, torch.ones(50, device="cuda"))
        assert torch.equal(kept, want > 0)


def _verify_inputs(num_reqs: int, num_steps: int, seed: int):
    """Raw logits and drafts for num_reqs requests of num_steps + 1 rows each.

    A quarter of the requests each: drafts the target accepts with certainty
    (top-p keeps one token), drafts outside the top-k (always rejected, then
    resampled), drafts among the row's top tokens (accepted at random, the
    residual on rejection), and placeholder drafts that verification rejects.
    """
    device = "cuda"
    rows_per_req = num_steps + 1
    num_rows = num_reqs * rows_per_req
    raw = _gemma_like_rows(num_rows, seed=seed, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    quarter = num_reqs // 4
    peaked = torch.arange(quarter * rows_per_req, device=device)
    peak_ids = torch.randint(
        0, VOCAB_SIZE, (peaked.numel(),), generator=generator, device=device
    )
    # Peaked rows: one logit far above the rest, so top-p keeps it alone.
    raw[peaked] = (
        torch.randn(peaked.numel(), VOCAB_SIZE, generator=generator, device=device)
        * 2.5
        - 2.0
    ).to(torch.bfloat16)
    raw[peaked, peak_ids] = 80.0
    top_ids = raw.float().topk(8, dim=1).indices
    pick = torch.randint(0, 8, (num_rows,), generator=generator, device=device)
    drafts = top_ids.gather(1, pick.unsqueeze(1)).squeeze(1)
    drafts[peaked] = peak_ids
    outside = slice(quarter * rows_per_req, 2 * quarter * rows_per_req)
    drafts[outside] = raw[outside].float().argmin(dim=1)
    # Row r's input is the draft verified by row r - 1.
    input_ids = torch.cat([drafts.new_zeros(1), drafts[:-1]])
    local_pos = torch.arange(rows_per_req, device=device).repeat(num_reqs)
    input_ids[local_pos == 0] = 0

    positions = torch.arange(num_rows, device=device) + 100
    prefill_len = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    placeholders = torch.arange(3 * quarter, num_reqs, device=device)
    prefill_len[placeholders] = (positions[placeholders * rows_per_req] + 1).int()
    cu_num_logits = torch.arange(num_reqs + 1, dtype=torch.int32) * rows_per_req
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=device)
    input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        input_ids=input_ids,
        positions=positions,
        logits_indices=torch.arange(num_rows, device=device),
        idx_mapping=idx_mapping,
        idx_mapping_np=np.arange(num_reqs),
        expanded_idx_mapping=idx_mapping.repeat_interleave(rows_per_req),
        expanded_local_pos=local_pos.to(torch.int32),
        cu_num_logits=cu_num_logits.to(device),
        cu_num_logits_np=cu_num_logits.numpy(),
        seq_lens=torch.full((num_reqs,), 10**6, dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.full((num_reqs,), 10**6, dtype=torch.int32),
    )
    return raw, input_batch, prefill_len


def _rejection_sampler(num_reqs: int, num_steps: int, prefill_len: torch.Tensor):
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    states = SamplingStates(num_reqs, VOCAB_SIZE)

    def apply_sampling_params(logits, expanded_idx_mapping, idx, idx_np, *args):
        # Sampler.apply_sampling_params with no logits processors or min-p.
        logits = logits.float()
        states.apply_temperature(logits, expanded_idx_mapping, idx_np)
        return states.apply_top_k_top_p(logits, expanded_idx_mapping, idx_np)

    sampler = SimpleNamespace(
        sampling_states=states,
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=prefill_len)),
        apply_sampling_params=apply_sampling_params,
        get_logprobs_dims=lambda idx_mapping_np: None,
        logprobs_mode="raw_logprobs",
        use_fp64_gumbel=False,
        trace_replay_state=None,
        compute_nans=False,
        return_sampling_mask=False,
        may_mask_logits=np.ones(num_reqs, dtype=bool),
        samples_top_k_only=np.ones(num_reqs, dtype=bool),
    )
    rejection_sampler = object.__new__(RejectionSampler)
    rejection_sampler.sampler = sampler
    rejection_sampler.num_speculative_steps = num_steps
    rejection_sampler.enable_adaptive_verification = False
    rejection_sampler.use_block_verification = False
    rejection_sampler.synthetic_conditional_rates = None
    rejection_sampler.fly_window_size = 0
    rejection_sampler.fly_entropy_threshold = 0.3
    rejection_sampler.fly_entropy_top_k = 3
    rejection_sampler.watermark_key = None
    rejection_sampler.top_k_first_enabled = True
    rejection_sampler.top_k_first_soft_cap = SOFT_CAP
    return rejection_sampler, states


@cuda_only
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_verify_top_k_first_matches_full_vocab(temperature: float):
    """Same accepted drafts and resampled tokens as verification over the
    soft-capped full vocabulary, seed by seed."""
    num_reqs, num_steps, num_seeds = 32, 15, 40
    raw, input_batch, prefill_len = _verify_inputs(num_reqs, num_steps, 0)
    capped = apply_soft_cap(raw, SOFT_CAP)
    rejection_sampler, states = _rejection_sampler(num_reqs, num_steps, prefill_len)
    quarter = num_reqs // 4
    num_sampled_by_kind = np.zeros(4)
    num_resampled = 0
    for seed in range(num_seeds):
        for req in range(num_reqs):
            params = SamplingParams(
                temperature=temperature,
                top_k=MAX_TOP_K,
                top_p=0.9,
                seed=seed * num_reqs + req,
            )
            states.add_request(req, params)
        states.apply_staged_writes()
        assert rejection_sampler.can_verify_top_k_first(input_batch)

        want = rejection_sampler(capped, input_batch)
        got = rejection_sampler.verify_top_k_first(raw, input_batch)
        num_sampled = want.num_sampled.cpu()
        assert torch.equal(got.num_sampled.cpu(), num_sampled)
        assert torch.equal(got.num_rejected.cpu(), want.num_rejected.cpu())
        for req in range(num_reqs):
            n = int(num_sampled[req])
            assert torch.equal(
                got.sampled_token_ids[req, :n], want.sampled_token_ids[req, :n]
            )
        num_sampled_by_kind += num_sampled.view(4, quarter).sum(dim=1).numpy()
        num_resampled += int((num_sampled < num_steps + 1).sum())

    total = num_seeds * quarter
    # Certain acceptance: every draft and the bonus token.
    assert num_sampled_by_kind[0] == total * (num_steps + 1)
    # Certain rejection of the first draft, then one resampled token.
    assert num_sampled_by_kind[1] == total
    # Random acceptance: some drafts accepted, some rejected.
    assert total < num_sampled_by_kind[2] < total * (num_steps + 1)
    # Placeholders: rejected, one token sampled from the first row.
    assert num_sampled_by_kind[3] == total
    assert num_resampled > 0


def _write_tiny_gemma4_config(model_dir: Path) -> None:
    import json

    vocab = 256
    cfg = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "dtype": "bfloat16",
        "tie_word_embeddings": True,
        "bos_token_id": 2,
        "eos_token_id": [1],
        "pad_token_id": 0,
        "boi_token_id": 245,
        "eoi_token_id": 246,
        "boa_token_id": 247,
        "eoa_token_id": 248,
        "eoa_token_index": 248,
        "image_token_id": 249,
        "audio_token_id": 250,
        "video_token_id": 251,
        "vision_soft_tokens_per_image": 4,
        "vision_config": {
            "model_type": "gemma4_vision",
            "dtype": "bfloat16",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "global_head_dim": 64,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "position_embedding_size": 64,
            "default_output_length": 4,
            "hidden_activation": "gelu_pytorch_tanh",
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
        },
        "text_config": {
            "model_type": "gemma4_text",
            "dtype": "bfloat16",
            "vocab_size": vocab,
            "vocab_size_per_layer_input": vocab,
            "hidden_size": 256,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 2,
            "head_dim": 64,
            "global_head_dim": 128,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attention_k_eq_v": True,
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": SOFT_CAP,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 128,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True,
            "use_cache": True,
            "use_double_wide_mlp": False,
            "enable_moe_block": False,
            "num_kv_shared_layers": 0,
            "bos_token_id": 2,
            "eos_token_id": 1,
            "pad_token_id": 0,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg))


@cuda_only
def test_gemma4_real_engine_activates_top_k_first_and_allowed_rows(
    tmp_path: Path, monkeypatch
):
    """A real Gemma4 engine with ModelConfig.head_dtype == bfloat16 enables
    both top_k_first verification and allowed_rows argmax, and switches
    top_k_first live via set_top_k_first."""
    import gc

    from vllm import LLM, TokensPrompt
    from vllm.config.model import ModelConfig

    model_dir = tmp_path / "tiny-gemma4"
    model_dir.mkdir()
    _write_tiny_gemma4_config(model_dir)

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    monkeypatch.setenv("VLLM_FLIGHT_RECORDER", "1")
    monkeypatch.setenv("VLLM_FLIGHT_RECORDER_DIR", str(tmp_path / "flight"))

    def _drain_sample_paths(engine: LLM) -> list[str]:
        snap = engine.collective_rpc("drain_flight_recorder")[0]
        assert snap is not None
        idx = snap["step_columns"].index("sample_path")
        return [row[idx] for row in snap["steps"]]

    llm = LLM(
        model=str(model_dir),
        load_format="dummy",
        dtype="bfloat16",
        language_model_only=True,
        skip_tokenizer_init=True,
        enforce_eager=True,
        gpu_memory_utilization=0.3,
        max_model_len=512,
        max_num_seqs=4,
        speculative_config={
            "method": "ngram",
            "num_speculative_tokens": 3,
            "prompt_lookup_min": 1,
            "prompt_lookup_max": 3,
        },
    )
    try:
        info = llm.collective_rpc("get_top_k_first")[0]
        assert info["enabled"] is True
        assert info["supported"] is True

        head_dtype, allowed_on = llm.collective_rpc(
            lambda w: (
                w.model_runner.model.get_language_model().logits_processor.head_dtype,
                w.model_runner.allowed_rows_model is not None,
            )
        )[0]
        assert head_dtype == torch.bfloat16
        assert allowed_on is True

        # Every token 0..255 appears followed by 3 tokens, so 1-gram lookup
        # always proposes 3 drafts after prefill regardless of dummy weights.
        prompt = TokensPrompt(prompt_token_ids=list(range(256)) + [0, 1, 2, 3])
        _drain_sample_paths(llm)

        llm.generate(
            [prompt],
            SamplingParams(
                temperature=1.0,
                top_k=MAX_TOP_K,
                top_p=0.9,
                max_tokens=6,
                ignore_eos=True,
            ),
            use_tqdm=False,
        )
        paths_on = _drain_sample_paths(llm)
        assert "top_k_first" in paths_on

        switched = llm.collective_rpc("set_top_k_first", kwargs={"enabled": False})[0]
        assert switched["enabled"] is False
        assert switched["supported"] is True

        llm.generate(
            [prompt],
            SamplingParams(
                temperature=1.0,
                top_k=MAX_TOP_K,
                top_p=0.9,
                max_tokens=6,
                ignore_eos=True,
            ),
            use_tqdm=False,
        )
        paths_off = _drain_sample_paths(llm)
        assert "rejection" in paths_off
        assert "top_k_first" not in paths_off

        # Single-token greedy request with allowed_token_ids hits allowed_rows.
        allowed = [5, 7, 11]
        out = llm.generate(
            [TokensPrompt(prompt_token_ids=[10, 11, 12, 13])],
            SamplingParams(temperature=0.0, max_tokens=1, allowed_token_ids=allowed),
            use_tqdm=False,
        )
        assert out[0].outputs[0].token_ids[0] in allowed
        paths_allowed = _drain_sample_paths(llm)
        assert "allowed_rows" in paths_allowed
    finally:
        llm.llm_engine.engine_core.shutdown()
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    # An explicit fp32 head_dtype override must still disable both fast paths.
    fp32_cfg = ModelConfig(
        model=str(model_dir),
        dtype="bfloat16",
        max_model_len=512,
        language_model_only=True,
        hf_overrides={"head_dtype": "float32"},
    )
    assert fp32_cfg.head_dtype == torch.float32
