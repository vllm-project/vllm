# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel-level tests for cascaded GPU Suffix -> Neural Draft Model speculator."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip("requires CUDA, ROCm or XPU", allow_module_level=True)

from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.suffix.cascade import (  # noqa: E402
    SuffixCascadeSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import (  # noqa: E402
    SuffixSpeculator,
)

DEVICE = torch.device(current_platform.device_type)


class _StubNeuralSpeculator(DraftModelSpeculator):
    """Minimal GPU stub mimicking DFlash2 (sparse candidate logits) or dense
    neural drafters without loading model weights."""

    def __init__(
        self,
        max_reqs: int,
        k_neural: int,
        vocab_size: int = 1024,
        with_logits: bool = False,
        sparse_logits: bool = True,
        adaptive: bool = False,
    ):
        self.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1)
        )
        self.device = DEVICE
        self.max_num_reqs = max_reqs
        self.num_speculative_steps = k_neural
        self.vocab_size = vocab_size
        self.supports_mm_inputs = False
        self.num_query_per_req = k_neural + 1
        self.enable_adaptive_verification = adaptive
        self.pcp_manager = None
        self.propose_calls: list[int | None] = []
        self.draft_tokens = torch.zeros(
            (max_reqs, k_neural), dtype=torch.int64, device=DEVICE
        )
        self.draft_token_confidence_probs = torch.full(
            (max_reqs, k_neural), 0.75, dtype=torch.float32, device=DEVICE
        )
        self.acceptance_estimator = (
            SimpleNamespace(
                valid=torch.zeros((max_reqs, k_neural), dtype=torch.bool, device=DEVICE)
            )
            if adaptive
            else None
        )
        self._sparse_logits = sparse_logits
        self.custom_sparse_candidates: dict[int, list[int]] | None = None
        self.draft_logits: DraftLogitsCache | None = None
        self.candidate_sampler = None
        if with_logits:
            self.draft_logits = DraftLogitsCache(
                max_reqs,
                k_neural,
                vocab_size,
                dtype=torch.float32,
                fill=-float("inf") if sparse_logits else 0.0,
                device=DEVICE,
                sharded=False,
            )
            if sparse_logits:
                self.candidate_sampler = SimpleNamespace(
                    top_k=4,
                    cached_candidate_ids=torch.zeros(
                        (max_reqs, k_neural, 4), dtype=torch.int64, device=DEVICE
                    ),
                )

    def draft_logits_spec(self, vllm_config):
        return torch.float32, (-float("inf") if self._sparse_logits else 0.0)

    def add_request(self, req_index, new_req_data):
        pass

    def on_requests_finished(self, finished_req_ids):
        pass

    def reset_state(self):
        pass

    def init_cudagraph_manager(self, cudagraph_mode):
        pass

    def capture(self):
        pass

    def load_draft_model(self, target_model, target_attn_layer_names):
        return None

    def propose(self, input_batch, *args, num_speculative_tokens=None, **kwargs):
        self.propose_calls.append(num_speculative_tokens)
        n = input_batch.num_reqs
        if num_speculative_tokens == 0:
            return self.draft_tokens[:n]
        # Deterministic neural tokens in [500, 500 + K) so they never collide
        # with suffix test tokens in [1, 200).
        base = torch.arange(
            500, 500 + self.num_speculative_steps, dtype=torch.int64, device=DEVICE
        )
        self.draft_tokens[:n] = base.unsqueeze(0) + (
            input_batch.idx_mapping.to(torch.int64).unsqueeze(1) * 10
        )
        if self.acceptance_estimator is not None:
            self.acceptance_estimator.valid[input_batch.idx_mapping] = True
        if self.draft_logits is not None:
            row_mapping = self.draft_logits.row_mapping
            for b in range(n):
                req = int(input_batch.idx_mapping[b].item())
                row = int(row_mapping[req].item()) if row_mapping is not None else req
                if row < 0:
                    continue
                for s in range(self.num_speculative_steps):
                    tok = int(self.draft_tokens[b, s].item())
                    if self.candidate_sampler is not None:
                        old = self.candidate_sampler.cached_candidate_ids[row, s]
                        self.draft_logits.values[row, s, old] = -float("inf")
                        if (
                            self.custom_sparse_candidates is not None
                            and s in self.custom_sparse_candidates
                        ):
                            cand_list = self.custom_sparse_candidates[s]
                        else:
                            cand_list = [tok, tok + 1, tok + 2, tok + 3]
                        cands = torch.tensor(
                            cand_list,
                            dtype=torch.int64,
                            device=DEVICE,
                        )
                        self.candidate_sampler.cached_candidate_ids[row, s] = cands
                        self.draft_logits.values[row, s, cands] = torch.tensor(
                            [2.0, 1.0, 0.5, 0.1], dtype=torch.float32, device=DEVICE
                        )
                    else:
                        self.draft_logits.values[row, s].fill_(-10.0)
                        self.draft_logits.values[row, s, tok] = 3.0
        return self.draft_tokens[:n]


def _make_cascade(
    w: int,
    k_neural: int,
    min_match: int = 4,
    min_valid: int = 4,
    max_reqs: int = 8,
    max_len: int = 512,
    with_logits: bool = False,
    sparse_logits: bool = True,
    adaptive: bool = False,
):
    spec = SimpleNamespace(
        num_speculative_tokens=w,
        suffix_decoding_max_tree_depth=64,
        suffix_decoding_corpus_tokens=1024,
        suffix_decoding_max_cached_requests=100,
        enable_adaptive_verification=adaptive,
        suffix_cascade_min_match=min_match,
        suffix_cascade_min_valid=min_valid,
        suffix_cascade_neural_tokens=k_neural,
    )
    cfg = SimpleNamespace(
        speculative_config=spec,
        scheduler_config=SimpleNamespace(max_num_seqs=max_reqs),
        model_config=SimpleNamespace(max_model_len=max_len),
    )

    def buf(*shape):
        return SimpleNamespace(
            gpu=torch.zeros(*shape, dtype=torch.int32, device=DEVICE)
        )

    req_states = SimpleNamespace(
        all_token_ids=buf(max_reqs, max_len),
        total_len=buf(max_reqs),
        prompt_len=SimpleNamespace(np=np.zeros(max_reqs, dtype=np.int32)),
        req_id_to_index={},
    )
    suffix = SuffixSpeculator(cfg, DEVICE, req_states)
    neural = _StubNeuralSpeculator(
        max_reqs=max_reqs,
        k_neural=k_neural,
        with_logits=with_logits,
        sparse_logits=sparse_logits,
        adaptive=adaptive,
    )
    cascade = SuffixCascadeSpeculator(cfg, DEVICE, req_states, neural, suffix)
    return cascade, req_states, neural


def _set_hist(req_states, slot: int, tokens: list[int]):
    req_states.all_token_ids.gpu[slot, : len(tokens)] = torch.tensor(
        tokens, dtype=torch.int32, device=DEVICE
    )
    req_states.total_len.gpu[slot] = len(tokens)
    req_states.prompt_len.np[slot] = len(tokens)


def _run_propose(cascade, req_states, slots: list[int], num_spec_tokens=None):
    n = len(slots)
    max_reqs = req_states.total_len.gpu.shape[0]
    last_sampled = torch.zeros(max_reqs, 1, dtype=torch.int64, device=DEVICE)
    for s in slots:
        last = int(req_states.total_len.gpu[s]) - 1
        last_sampled[s, 0] = req_states.all_token_ids.gpu[s, last]
    batch = SimpleNamespace(
        num_reqs=n,
        idx_mapping=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        idx_mapping_np=np.array(slots),
    )
    return cascade.propose(
        batch,
        {},
        {},
        None,
        None,
        torch.ones(n, dtype=torch.int32, device=DEVICE),
        torch.zeros(n, dtype=torch.int32, device=DEVICE),
        last_sampled,
        None,
        None,
        None,
        num_speculative_tokens=num_spec_tokens,
    )


def test_mixed_batch_wide_suffix_and_neural_fallback():
    """Slot 0 hits a 40-token suffix match (W=32); slot 1 misses and falls back
    to 15 neural tokens with zero confidence on trailing slots 15..32."""
    cascade, req_states, _ = _make_cascade(
        w=32, k_neural=15, min_match=4, min_valid=4, adaptive=True
    )
    assert isinstance(cascade, DraftModelSpeculator)

    # Slot 0: repeating code-edit pattern [10..55] followed by anchor [10..15]
    pattern = list(range(10, 60))
    _set_hist(req_states, 0, pattern + list(range(10, 16)))
    # Slot 1: unique tokens with no suffix repeat
    _set_hist(req_states, 1, list(range(100, 130)))
    # Slot 2: short 2-token repeat (< min_match=4) -> must fall back to neural
    _set_hist(req_states, 2, [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2])

    drafts = _run_propose(cascade, req_states, [0, 1, 2])
    used = cascade.used_suffix[:3].cpu().tolist()
    assert used == [1, 0, 0]
    assert cascade.num_drafted_per_req[:3].cpu().tolist() == [32, 15, 15]

    # Slot 0 gets all 32 exact continuation tokens [16..48).
    assert drafts[0].cpu().tolist() == list(range(16, 48))
    # Slot 1 gets 15 neural tokens [510..525) then filler last_tok=129.
    assert drafts[1, :15].cpu().tolist() == list(range(510, 525))
    assert drafts[1, 15:].cpu().tolist() == [129] * 17
    # Slot 2 (short match < min_match) gets 15 neural tokens [520..535).
    assert drafts[2, :15].cpu().tolist() == list(range(520, 535))

    # Adaptive verification confidences: neural slots have 0.75, trailing
    # filler slots have 0.0 so they are trimmed before target forward.
    confs = cascade.draft_token_confidence_probs[:3].cpu()
    assert (confs[0] > 0.0).all()
    assert torch.allclose(confs[1, :15], torch.full((15,), 0.75))
    assert (confs[1, 15:] == 0.0).all()

    # Online acceptance stat isolation:
    # - slot 0 used suffix -> neural acceptance_estimator.valid cleared,
    #   suffix last_bucket kept
    # - slots 1, 2 used neural -> suffix last_bucket cleared (-1), neural valid kept
    assert cascade.suffix.last_bucket[0].item() >= 0
    assert cascade.suffix.last_bucket[1].item() == -1
    assert cascade.suffix.last_bucket[2].item() == -1
    assert not cascade.neural.acceptance_estimator.valid[0].any()
    assert cascade.neural.acceptance_estimator.valid[1].all()
    assert cascade.neural.acceptance_estimator.valid[2].all()


@pytest.mark.parametrize("sparse_logits", [True, False])
def test_probabilistic_draft_logits_one_hot_and_clean_switch(sparse_logits: bool):
    """Suffix-selected rows write exact one-hot draft_logits (0.0 at suffix
    token, -inf elsewhere) and cleanly restore neural logits when switching
    back on the next step."""
    cascade, req_states, _ = _make_cascade(
        w=32,
        k_neural=15,
        min_match=4,
        min_valid=4,
        with_logits=True,
        sparse_logits=sparse_logits,
    )
    pattern = list(range(10, 60))
    _set_hist(req_states, 0, pattern + list(range(10, 16)))
    _set_hist(req_states, 1, list(range(100, 130)))

    # Step 1: slot 0 uses suffix (W=32), slot 1 uses neural (K=15).
    drafts = _run_propose(cascade, req_states, [0, 1])
    vals = cascade.draft_logits.values
    for s in range(32):
        tok = int(drafts[0, s].item())
        row_logits = vals[0, s]
        assert row_logits[tok].item() == 0.0
        finite = torch.isfinite(row_logits).nonzero().flatten().tolist()
        assert finite == [tok], f"step {s}: expected one-hot [{tok}], got {finite}"

    # Slot 1 neural logits untouched in 0..15; trailing 15..32 one-hot on filler.
    tok1_0 = int(drafts[1, 0].item())
    assert vals[1, 0, tok1_0].item() == (2.0 if sparse_logits else 3.0)
    assert vals[1, 20, 129].item() == 0.0
    assert torch.isfinite(vals[1, 20]).nonzero().flatten().tolist() == [129]

    # Step 2: slot 0 now misses suffix -> switches back to neural cleanly
    # without leaving stale 0.0 suffix tokens behind.
    _set_hist(req_states, 0, list(range(200, 230)))
    drafts2 = _run_propose(cascade, req_states, [0])
    assert cascade.used_suffix[0].item() == 0
    assert drafts2[0, :15].cpu().tolist() == list(range(500, 515))
    # Previous suffix token 16 must be cleared back to -inf (for sparse) or
    # overwritten by dense neural logits (-10.0).
    assert vals[0, 0, 16].item() == (-float("inf") if sparse_logits else -10.0)
    assert vals[0, 0, 500].item() == (2.0 if sparse_logits else 3.0)


@pytest.mark.parametrize("sharded", [False, True])
def test_sparse_draft_logits_reused_row_preserves_overlapping_topk(sharded: bool):
    """When a physical draft_logits row is reused (same slot or a simulated
    TP2 sharded row swap) and an old suffix token lands inside DFlash2's new
    top-k candidates, the sparse kernel must preserve DFlash2's new score
    while still clearing non-overlapping stale suffix tokens to -inf."""
    w, k_neural, max_reqs = 16, 6, 4
    cascade, req_states, neural = _make_cascade(
        w=w,
        k_neural=k_neural,
        min_match=4,
        min_valid=4,
        max_reqs=max_reqs,
        with_logits=True,
        sparse_logits=True,
    )
    if sharded:
        # Simulate TP=2 batch-sharded cache with 2 local physical rows.
        local_rows = max_reqs // 2
        cache = SimpleNamespace(
            values=torch.full(
                (local_rows, w, neural.vocab_size),
                -float("inf"),
                dtype=torch.float32,
                device=DEVICE,
            ),
            row_mapping=torch.tensor([0, -1, 1, -1], dtype=torch.int32, device=DEVICE),
        )
        neural.draft_logits = cache
        cascade.draft_logits = cache
        cascade._prev_suffix_tok = torch.full(
            (local_rows, w), -1, dtype=torch.int64, device=DEVICE
        )
        neural.candidate_sampler.cached_candidate_ids = torch.zeros(
            (local_rows, k_neural, 4), dtype=torch.int64, device=DEVICE
        )

    # Step 1: req 0 hits a suffix match (tokens [16..32)) on physical row 0.
    pattern = list(range(10, 40))
    _set_hist(req_states, 0, pattern + list(range(10, 16)))
    _set_hist(req_states, 1, list(range(200, 220)))
    drafts1 = _run_propose(cascade, req_states, [0, 1])
    assert cascade.used_suffix[0].item() == 1
    assert drafts1[0].cpu().tolist() == list(range(16, 32))
    assert cascade._prev_suffix_tok[0].cpu().tolist() == list(range(16, 32))

    # Step 2: reuse physical row 0 for a neural-owned request (either req 0
    # directly when unsharded, or req 1 after a simulated TP2 row swap where
    # batch [1, 0] assigns req 1 -> local row 0 and req 0 -> remote shard -1).
    # Place old suffix tokens [16, 17, 18] at different positions in DFlash2's
    # new top-k, while leaving steps 3..5's old suffix tokens outside top-k.
    neural.custom_sparse_candidates = {
        0: [16, 600, 601, 602],  # overlap at top-k rank 0 (score 2.0)
        1: [610, 17, 611, 612],  # overlap at top-k rank 1 (score 1.0)
        2: [620, 621, 622, 18],  # overlap at top-k rank 3 (score 0.1)
        3: [630, 631, 632, 633],  # no overlap -> old suffix token 19 cleared
    }
    expected_filler = 219
    if sharded:
        # Real TP=2 assign for batch [1, 0]: req 1 takes local row 0, req 0 is -1.
        cascade.draft_logits.row_mapping.copy_(
            torch.tensor([-1, 0, -1, 1], dtype=torch.int32, device=DEVICE)
        )
        slots_step2 = [1, 0]
    else:
        _set_hist(req_states, 0, list(range(200, 220)))
        slots_step2 = [0]

    _run_propose(cascade, req_states, slots_step2)
    assert cascade.used_suffix[0].item() == 0

    vals = cascade.draft_logits.values
    expected_scores = [2.0, 1.0, 0.5, 0.1]
    # Overlapping steps 0, 1, 2: every top-k candidate (including old suffix
    # tokens 16, 17, 18) keeps DFlash2's exact score and nothing else is finite.
    for step, cands in (
        (0, [16, 600, 601, 602]),
        (1, [610, 17, 611, 612]),
        (2, [620, 621, 622, 18]),
    ):
        row_logits = vals[0, step]
        for tok, score in zip(cands, expected_scores):
            assert row_logits[tok].item() == pytest.approx(score), (
                f"sharded={sharded} step={step} tok={tok}: expected {score}, "
                f"got {row_logits[tok].item()}"
            )
        finite = sorted(torch.isfinite(row_logits).nonzero().flatten().tolist())
        assert finite == sorted(cands)

    # Non-overlapping steps 3..5: stale suffix tokens 19..21 must be cleared
    # to -inf while DFlash2's 4 candidates stay intact.
    assert vals[0, 3, 19].item() == -float("inf")
    finite3 = sorted(torch.isfinite(vals[0, 3]).nonzero().flatten().tolist())
    assert finite3 == [630, 631, 632, 633]
    for step in (4, 5):
        assert vals[0, step, 16 + step].item() == -float("inf")

    # Leading neural slots cleared tracker to -1; trailing slots swapped from
    # old suffix token (16 + s) to exact one-hot on the new request's filler.
    assert (cascade._prev_suffix_tok[0, :k_neural] == -1).all()
    for step in range(k_neural, w):
        assert vals[0, step, 16 + step].item() == -float("inf")
        assert vals[0, step, expected_filler].item() == 0.0
        finite_t = torch.isfinite(vals[0, step]).nonzero().flatten().tolist()
        assert finite_t == [expected_filler]


def test_dense_draft_logits_o1_fast_path_and_transitions():
    """Dense logits tracker avoids O(V) sweeps on trailing slots (>= K_NEURAL),
    always sweeps leading slots (< K_NEURAL) that dense neural.propose()
    overwrites each step, survives reset_state(), and handles dynamic
    num_spec_tokens < K_NEURAL."""
    cascade, req_states, _ = _make_cascade(
        w=16,
        k_neural=6,
        min_match=4,
        min_valid=4,
        with_logits=True,
        sparse_logits=False,
    )
    assert cascade._prev_suffix_tok is not None
    # Dense caches initialize with fill=0.0, so tracker starts dirty (-2).
    assert (cascade._prev_suffix_tok == -2).all()

    pattern = list(range(10, 40))
    _set_hist(req_states, 0, pattern + list(range(10, 16)))
    _set_hist(req_states, 1, list(range(100, 120)))

    # Step 1: slot 0 uses suffix (O(V) clear from initial 0.0 -> one-hot),
    # slot 1 uses neural (trailing 6..16 cleared to one-hot).
    drafts1 = _run_propose(cascade, req_states, [0, 1])
    vals = cascade.draft_logits.values
    prev = cascade._prev_suffix_tok
    assert (prev[0, 6:] == drafts1[0, 6:]).all()
    assert (prev[1, 6:] == 119).all()

    # Step 2: trailing slots (>= K_NEURAL=6) must take the O(1) path (no O(V)
    # sweep), while leading suffix slots (< K_NEURAL=6) must still sweep away
    # the dense logits freshly written by neural.propose() on step 2.
    sentinel_idx = 900
    vals[0, 6, sentinel_idx] = 7.0
    vals[1, 10, sentinel_idx] = 7.0
    # Advance slot 0 by 1 token so suffix tokens shift by +1 (step 0: 16->17,
    # step 6: 22->23), while slot 1 keeps last_tok=119 on trailing slot 10.
    _set_hist(req_states, 0, pattern + list(range(10, 17)))
    drafts2 = _run_propose(cascade, req_states, [0, 1])
    assert drafts2[0, 0].item() == 17
    assert drafts2[0, 6].item() == 23
    # Leading slot 0 was rewritten by dense neural.propose() and must be exact
    # one-hot [17] with zero stale dense logits left behind.
    assert vals[0, 0, 17].item() == 0.0
    assert torch.isfinite(vals[0, 0]).nonzero().flatten().tolist() == [17]
    # Trailing slots 6 (changed 22->23) and 10 (unchanged 119->119) used O(1).
    assert vals[0, 6, 22].item() == -float("inf")
    assert vals[0, 6, 23].item() == 0.0
    assert vals[0, 6, sentinel_idx].item() == 7.0
    assert vals[1, 10, 119].item() == 0.0
    assert vals[1, 10, sentinel_idx].item() == 7.0
    vals[0, 6, sentinel_idx] = -float("inf")
    vals[1, 10, sentinel_idx] = -float("inf")

    # Step 3: reset_state() must NOT clobber physical buffer tracking; slot 0
    # switching to neural and back to suffix produces exact one-hot logits.
    cascade.reset_state()
    assert (cascade._prev_suffix_tok[1, 6:] == 119).all()
    _set_hist(req_states, 0, list(range(200, 220)))
    _run_propose(cascade, req_states, [0])
    assert vals[0, 0, 500].item() == 3.0
    assert vals[0, 0, 999].item() == -10.0

    _set_hist(req_states, 0, pattern + list(range(10, 16)))
    drafts4 = _run_propose(cascade, req_states, [0])
    tok0 = int(drafts4[0, 0].item())
    assert vals[0, 0, tok0].item() == 0.0
    assert torch.isfinite(vals[0, 0]).nonzero().flatten().tolist() == [tok0]

    # Step 4: dynamic num_spec_tokens < K_neural must convert slots
    # eff_k_neural..K_neural to exact one-hot filler logits even when a
    # one-pass dense drafter wrote all K_NEURAL columns.
    _set_hist(req_states, 1, list(range(300, 320)))
    _run_propose(cascade, req_states, [1], num_spec_tokens=3)
    assert torch.isfinite(vals[1, 4]).nonzero().flatten().tolist() == [319]
    assert (cascade._prev_suffix_tok[1, 6:] == 319).all()
    assert torch.isfinite(vals[1, 6]).nonzero().flatten().tolist() == [319]


def test_dynamic_zero_spec_tokens_skips_suffix():
    """When dynamic batch-size schedule sets num_speculative_tokens=0, neural
    receives 0 (to keep context KV synced) and suffix scan is skipped."""
    cascade, req_states, neural = _make_cascade(w=32, k_neural=15)
    _set_hist(req_states, 0, list(range(10, 60)) + list(range(10, 16)))
    _run_propose(cascade, req_states, [0], num_spec_tokens=0)
    assert neural.propose_calls == [0]
    assert cascade.used_suffix[0].item() == 0
    assert cascade.num_drafted_per_req[0].item() == 0


def test_dynamic_narrower_spec_tokens_clamps_neural_cols():
    """When dynamic batch-size schedule narrows num_speculative_tokens below
    K_neural (e.g. 8 < 15), neural receives 8 and fallback fills past 8."""
    cascade, req_states, neural = _make_cascade(w=32, k_neural=15, adaptive=True)
    _set_hist(req_states, 0, list(range(100, 130)))
    drafts = _run_propose(cascade, req_states, [0], num_spec_tokens=8)
    assert neural.propose_calls == [8]
    assert cascade.used_suffix[0].item() == 0
    assert cascade.num_drafted_per_req[0].item() == 8
    assert drafts[0, :8].cpu().tolist() == list(range(500, 508))
    assert drafts[0, 8:].cpu().tolist() == [129] * 24
    assert (cascade.draft_token_confidence_probs[0, 8:].cpu() == 0.0).all()


def test_dflash_config_cascade_query_and_lookahead_tokens():
    """DFlashSpeculatorConfig reports K_neural+1 draft queries while reserving
    max(W, K_neural+1) lookahead KV slots for wide suffix verification."""
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

    spec = SimpleNamespace(
        num_speculative_tokens=32,
        prefill_context_kv_only=False,
        suffix_cascade_min_match=4,
        suffix_cascade_neural_tokens=15,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(dflash_config={"block_size": 16})
        ),
    )
    cfg = DFlashSpeculatorConfig(spec)
    assert cfg.num_query_tokens == 16
    assert cfg.num_lookahead_tokens == 32
    assert cfg.max_num_draft_seqs(2048) == 2048 // 16


def test_init_speculator_wraps_draft_model_with_inner_k_neural(monkeypatch):
    """init_speculator passes an inner VllmConfig with K_neural to the neural
    factory and wraps it in SuffixCascadeSpeculator at full width W."""
    import vllm.v1.worker.gpu.spec_decode as spec_decode_mod

    captured_cfgs: list = []

    class _FakeFactory(_StubNeuralSpeculator):
        def __init__(self, vllm_config, device):
            captured_cfgs.append(vllm_config)
            super().__init__(
                max_reqs=vllm_config.scheduler_config.max_num_seqs,
                k_neural=vllm_config.speculative_config.num_speculative_tokens,
            )

    monkeypatch.setattr(
        spec_decode_mod, "resolve_obj_by_qualname", lambda _q: _FakeFactory
    )
    spec = SimpleNamespace(
        method="dflash",
        num_speculative_tokens=32,
        suffix_decoding_max_tree_depth=64,
        suffix_decoding_corpus_tokens=1024,
        suffix_decoding_max_cached_requests=100,
        enable_adaptive_verification=False,
        suffix_cascade_min_match=4,
        suffix_cascade_min_valid=4,
        suffix_cascade_neural_tokens=15,
        num_speculative_tokens_per_batch_size=[(1, 4, 32), (5, 8, 15), (9, 256, 0)],
        speculator_config=SimpleNamespace(speculator_class="fake.Factory"),
    )
    cfg = SimpleNamespace(
        speculative_config=spec,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        model_config=SimpleNamespace(max_model_len=256),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[33, 66],
            max_cudagraph_capture_size=66,
        ),
    )
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(
            gpu=torch.zeros((4, 256), dtype=torch.int32, device=DEVICE)
        ),
        total_len=SimpleNamespace(
            gpu=torch.zeros((4,), dtype=torch.int32, device=DEVICE)
        ),
        prompt_len=SimpleNamespace(np=np.zeros(4, dtype=np.int32)),
        req_id_to_index={},
    )
    speculator = spec_decode_mod.init_speculator(cfg, DEVICE, req_states)
    assert isinstance(speculator, SuffixCascadeSpeculator)
    assert speculator.num_speculative_steps == 32
    assert speculator.neural_steps == 15
    assert len(captured_cfgs) == 1
    assert captured_cfgs[0].speculative_config.num_speculative_tokens == 15
    assert captured_cfgs[0].speculative_config.suffix_cascade_min_match == 0
    assert captured_cfgs[
        0
    ].speculative_config.num_speculative_tokens_per_batch_size == [
        (1, 4, 15),
        (5, 8, 15),
        (9, 256, 0),
    ]
    assert captured_cfgs[0].compilation_config.cudagraph_capture_sizes is None
    assert captured_cfgs[0].compilation_config.max_cudagraph_capture_size is None
    # Outer config must remain unmodified.
    assert cfg.speculative_config.num_speculative_tokens == 32
    assert cfg.speculative_config.suffix_cascade_min_match == 4
    assert cfg.compilation_config.cudagraph_capture_sizes == [33, 66]


def test_load_model_attaches_late_draft_logits_mm_inputs_and_eplb():
    """DraftModelSpeculator allocates draft_logits and sets supports_mm_inputs
    inside load_model(); SuffixCascadeSpeculator must attach the wide W cache
    and mirror supports_mm_inputs and set_eplb_state."""

    class _LateInitNeural(_StubNeuralSpeculator):
        def __init__(self, max_reqs: int, k_neural: int):
            super().__init__(max_reqs=max_reqs, k_neural=k_neural, with_logits=False)
            self.use_draft_logits = True
            self.eplb_state = None
            self.init_draft_logits_steps: list[int] = []

        def _init_draft_logits(self, target_model):
            self.init_draft_logits_steps.append(self.num_speculative_steps)
            self.draft_logits = DraftLogitsCache(
                self.max_num_reqs,
                self.num_speculative_steps,
                self.vocab_size,
                dtype=torch.float32,
                fill=-float("inf"),
                device=self.device,
                sharded=False,
            )

        def load_draft_model(self, target_model, target_attn_layer_names):
            assert self.use_draft_logits is True
            return SimpleNamespace()

        def load_model(self, target_model):
            self.load_draft_model(target_model, set())
            self.supports_mm_inputs = True
            if self.use_draft_logits:
                self._init_draft_logits(target_model)

        def set_eplb_state(self, eplb_state):
            self.eplb_state = eplb_state

    spec = SimpleNamespace(
        num_speculative_tokens=32,
        suffix_decoding_max_tree_depth=64,
        suffix_decoding_corpus_tokens=1024,
        suffix_decoding_max_cached_requests=100,
        enable_adaptive_verification=False,
        suffix_cascade_min_match=4,
        suffix_cascade_min_valid=4,
        suffix_cascade_neural_tokens=15,
    )
    cfg = SimpleNamespace(
        speculative_config=spec,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        model_config=SimpleNamespace(max_model_len=256),
    )
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(
            gpu=torch.zeros((4, 256), dtype=torch.int32, device=DEVICE)
        ),
        total_len=SimpleNamespace(
            gpu=torch.zeros((4,), dtype=torch.int32, device=DEVICE)
        ),
        prompt_len=SimpleNamespace(np=np.zeros(4, dtype=np.int32)),
        req_id_to_index={},
    )
    neural = _LateInitNeural(max_reqs=4, k_neural=15)
    suffix = SuffixSpeculator(cfg, DEVICE, req_states)
    cascade = SuffixCascadeSpeculator(cfg, DEVICE, req_states, neural, suffix)
    assert cascade.draft_logits is None
    assert not cascade.supports_mm_inputs

    cascade.load_model(target_model=SimpleNamespace())
    assert cascade.draft_logits is not None
    assert cascade.draft_logits is neural.draft_logits
    assert cascade.draft_logits.values.shape == (4, 32, 1024)
    # Must have allocated directly at W=32 without allocating narrow K=15 first.
    assert neural.init_draft_logits_steps == [32]
    assert neural.num_speculative_steps == 15
    assert "_init_draft_logits" not in vars(neural)
    assert cascade.supports_mm_inputs is True

    sentinel = object()
    cascade.set_eplb_state(sentinel)
    assert neural.eplb_state is sentinel


def test_init_speculator_recomputes_inner_cudagraph_sizes(monkeypatch):
    """init_speculator calls _set_cudagraph_sizes() on inner_vllm_config so the
    neural drafter captures CUDA graphs instead of running eagerly."""
    import vllm.v1.worker.gpu.spec_decode as spec_decode_mod

    class _FakeVllmCfg:
        def __init__(self, spec, comp):
            self.speculative_config = spec
            self.scheduler_config = SimpleNamespace(max_num_seqs=4)
            self.model_config = SimpleNamespace(max_model_len=256)
            self.compilation_config = comp
            self.recomputed_for: list[int] = []

        def _set_cudagraph_sizes(self):
            k = self.speculative_config.num_speculative_tokens
            self.recomputed_for.append(k)
            self.compilation_config.cudagraph_capture_sizes = [k + 1]
            self.compilation_config.max_cudagraph_capture_size = k + 1

    captured: list = []

    class _FakeFactory(_StubNeuralSpeculator):
        def __init__(self, vllm_config, device):
            captured.append(vllm_config)
            super().__init__(
                max_reqs=vllm_config.scheduler_config.max_num_seqs,
                k_neural=vllm_config.speculative_config.num_speculative_tokens,
            )

    monkeypatch.setattr(
        spec_decode_mod, "resolve_obj_by_qualname", lambda _q: _FakeFactory
    )
    spec = SimpleNamespace(
        method="dflash",
        num_speculative_tokens=32,
        suffix_decoding_max_tree_depth=64,
        suffix_decoding_corpus_tokens=1024,
        suffix_decoding_max_cached_requests=100,
        enable_adaptive_verification=False,
        suffix_cascade_min_match=4,
        suffix_cascade_min_valid=4,
        suffix_cascade_neural_tokens=15,
        speculator_config=SimpleNamespace(speculator_class="fake.Factory"),
    )
    comp = SimpleNamespace(
        cudagraph_capture_sizes=[33, 66], max_cudagraph_capture_size=66
    )
    cfg = _FakeVllmCfg(spec, comp)
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(
            gpu=torch.zeros((4, 256), dtype=torch.int32, device=DEVICE)
        ),
        total_len=SimpleNamespace(
            gpu=torch.zeros((4,), dtype=torch.int32, device=DEVICE)
        ),
        prompt_len=SimpleNamespace(np=np.zeros(4, dtype=np.int32)),
        req_id_to_index={},
    )
    spec_decode_mod.init_speculator(cfg, DEVICE, req_states)
    assert captured[0].compilation_config.cudagraph_capture_sizes == [16]
    assert captured[0].compilation_config.max_cudagraph_capture_size == 16
    assert cfg.compilation_config.cudagraph_capture_sizes == [33, 66]


def test_speculative_config_cascade_validation():
    """SpeculativeConfig validates suffix_cascade_* bounds and method rules."""
    from vllm.config.speculative import SpeculativeConfig

    with pytest.raises(ValueError, match="suffix_cascade_min_match"):
        SpeculativeConfig(
            method="suffix", num_speculative_tokens=8, suffix_cascade_min_match=-1
        )
    with pytest.raises(ValueError, match="suffix_cascade_min_valid"):
        SpeculativeConfig(
            method="suffix", num_speculative_tokens=8, suffix_cascade_min_valid=0
        )
    with pytest.raises(ValueError, match="suffix_cascade_neural_tokens requires"):
        SpeculativeConfig(
            method="suffix",
            num_speculative_tokens=8,
            suffix_cascade_min_match=0,
            suffix_cascade_neural_tokens=4,
        )
    with pytest.raises(ValueError, match="requires a draft-model speculator"):
        SpeculativeConfig(
            method="suffix",
            num_speculative_tokens=8,
            suffix_cascade_min_match=4,
        )
    # Passing a draft checkpoint with method="suffix" should fail loudly rather
    # than silently dropping `model` and running suffix-only.
    with pytest.raises(ValueError, match="suffix_cascade_min_match"):
        SpeculativeConfig(
            method="suffix",
            model="some/dflash-drafter",
            num_speculative_tokens=32,
        )
    with pytest.raises(ValueError, match="does not load a draft model"):
        SpeculativeConfig(
            method="suffix",
            model="some/dflash-drafter",
        )
    # Plain suffix configs (unset model or defaulted/round-tripped "suffix")
    # must continue to work.
    assert SpeculativeConfig(method="suffix").num_speculative_tokens == 8
    cfg_default = SpeculativeConfig(method="suffix", num_speculative_tokens=8)
    assert cfg_default.model == "suffix"
    cfg_roundtrip = SpeculativeConfig(
        method="suffix", model="suffix", num_speculative_tokens=8
    )
    assert cfg_roundtrip.num_speculative_tokens == 8


def test_cascade_delegated_signatures_match_draft_model_speculator():
    """Every delegated method on SuffixCascadeSpeculator matches the parameter
    arity and names of DraftModelSpeculator."""
    import inspect

    for name in (
        "init_cudagraph_manager",
        "capture",
        "release_graphs",
        "load_model",
        "load_draft_model",
        "free_unused_weights",
        "set_eplb_state",
        "supports_batch_sharded_draft_logits",
        "set_attn",
        "update_max_model_len",
        "prepare_propose",
        "prepare_watermarking",
        "add_request",
        "on_requests_finished",
        "reset_state",
        "shutdown",
        "propose",
    ):
        base_params = list(
            inspect.signature(getattr(DraftModelSpeculator, name)).parameters
        )
        sub_params = list(
            inspect.signature(getattr(SuffixCascadeSpeculator, name)).parameters
        )
        assert len(sub_params) == len(base_params), (
            f"{name}: SuffixCascadeSpeculator has {sub_params}, "
            f"DraftModelSpeculator has {base_params}"
        )


def test_num_drafted_per_req_non_identity_slots_and_release_graphs():
    """num_drafted_per_req is indexed by request slot (not batch row), tracks
    partial suffix continuations and inner neural.num_drafted_per_req, and
    release_graphs() delegates to the wrapped neural speculator."""
    cascade, req_states, neural = _make_cascade(
        w=32, k_neural=15, min_match=4, min_valid=4
    )
    # Slot 5 (batch row 0): 6-token match [10..15] at index 0..5 followed by
    # 10 tokens before end of sequence -> n_valid == 10 < W == 32.
    _set_hist(
        req_states,
        5,
        [10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 10, 11, 12, 13, 14, 15],
    )
    # Slot 2 (batch row 1): no suffix repeat -> neural fallback.
    _set_hist(req_states, 2, list(range(100, 130)))

    drafts = _run_propose(cascade, req_states, [5, 2])
    assert cascade.used_suffix[:2].cpu().tolist() == [1, 0]
    assert drafts[0, :4].cpu().tolist() == [20, 21, 22, 23]
    assert cascade.num_drafted_per_req[5].item() == 10
    assert cascade.num_drafted_per_req[2].item() == 15

    # Respect inner neural.num_drafted_per_req when present.
    neural.num_drafted_per_req = torch.full((8,), 9, dtype=torch.int32, device=DEVICE)
    _run_propose(cascade, req_states, [5, 2])
    assert cascade.num_drafted_per_req[5].item() == 10
    assert cascade.num_drafted_per_req[2].item() == 9

    released: list[str] = []
    neural.release_graphs = lambda: released.append("neural")
    cascade.release_graphs()
    assert released == ["neural"]
