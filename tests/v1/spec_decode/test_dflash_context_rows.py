# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A sliding-window DFlash draft projects only the context rows its KV cache
backs. The K/V its draft steps read, and the drafts, must not change."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vllm.config.aux_output import AuxOutputConfig
from vllm.model_executor.models.interfaces import EagleModelMixin
from vllm.utils.hashing import sha256
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from ..core.test_prefix_caching import make_kv_cache_manager, make_request
from ..core.utils import new_kv_cache_group

BLOCK, WINDOW, DRAFTS, HIDDEN, TAPS = 16, 256, 7, 8, 3
LOOKAHEAD, STEPS = DRAFTS + 1, 2
NUM_BLOCKS, MAX_TOKENS, VOCAB = 1000, 8192, 997


class _Draft(nn.Module):
    """A draft's context path (fc, K/V, a cache by slot) and one attention over
    the cached window."""

    def __init__(self) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.fc = torch.randn(TAPS * HIDDEN, HIDDEN, generator=g)
        self.kv = torch.randn(HIDDEN, 2 * HIDDEN, generator=g)
        self.query = torch.randn(DRAFTS, HIDDEN, generator=g)
        self.head = torch.randn(HIDDEN, VOCAB, generator=g)
        self.cache = torch.full((NUM_BLOCKS * BLOCK, 2 * HIDDEN), float("nan"))
        self.projected_rows = 0

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states @ self.fc

    def precompute_and_store_context_kv(self, states, positions, slots) -> None:
        self.projected_rows += states.shape[0]
        kv = states @ self.kv + 0.01 * positions[:, None]
        stored = slots != PAD_SLOT_ID
        self.cache[slots[stored]] = kv[stored]

    def draft(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kv = self.cache[slots]
        key, value = kv.split(HIDDEN, dim=1)
        out = torch.softmax(self.query @ key.T / HIDDEN, dim=-1) @ value
        return kv, (out @ self.head).argmax(-1)


def _speculator(monkeypatch, kv_cache_config, skip_rows: bool) -> DFlashSpeculator:
    monkeypatch.setattr(
        DraftModelSpeculator,
        "set_attn",
        lambda self, *_: setattr(self, "attn_groups", [[], ["draft"]]),
    )
    spec = DFlashSpeculator.__new__(DFlashSpeculator)
    spec.model = _Draft()
    spec.dtype, spec.device = torch.float32, torch.device("cpu")
    spec.max_num_tokens = MAX_TOKENS
    spec.num_speculative_steps = DRAFTS
    spec.requires_non_causal = True
    spec.supports_decode_metadata_update = False
    spec.context_kv_only, spec.pcp_manager = False, None
    spec.num_query_per_req = DRAFTS
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1 << 16)
    )
    spec.draft_tokens = torch.zeros(64, DRAFTS, dtype=torch.int32)
    spec._has_target_pcp = not skip_rows  # which projects every row
    spec._num_rejected = None
    spec._aux_staging = torch.zeros(MAX_TOKENS, TAPS * HIDDEN)
    spec.hidden_states = torch.full((MAX_TOKENS, HIDDEN), float("nan"))
    spec.context_positions = torch.zeros(MAX_TOKENS, dtype=torch.int64)
    spec.target_input_buffers = SimpleNamespace(query_start_loc=None)
    spec.set_attn(None, kv_cache_config, None, None, [], [])
    spec.draft_kv_cache_group_ids = []  # The engine maps the slots itself.
    return spec


class _Engine:
    """Chunked prefills and decodes on a real KV cache manager, their draft
    context stored with every row and with the backed rows only."""

    def __init__(self, monkeypatch, num_graph_reqs: int) -> None:
        init_none_hash(sha256)
        spec = AttentionSpec(
            block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
        draft = DFlashSlidingWindowManager.layer_config(
            spec,
            sliding_window=WINDOW,
            num_speculative_tokens=DRAFTS,
            max_in_flight_steps=STEPS,
            num_lookahead_tokens=LOOKAHEAD,
        )
        config = KVCacheConfig(
            num_blocks=NUM_BLOCKS,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(["target"], spec),
                new_kv_cache_group(["draft"], draft),
            ],
            prefix_cache_retention_interval=0,
        )
        self.manager = make_kv_cache_manager(
            kv_cache_config=config,
            max_model_len=1 << 16,
            enable_caching=True,
            hash_block_size=BLOCK,
        )
        self.num_graph_reqs = num_graph_reqs
        self.all_rows = _speculator(monkeypatch, config, skip_rows=False)
        self.backed_rows = _speculator(monkeypatch, config, skip_rows=True)
        self.embed = torch.randn(1 << 16, TAPS * HIDDEN)

    def slots(self, request, positions: np.ndarray) -> torch.Tensor:
        """As the prepare kernel maps them: null blocks have no slot."""
        blocks = np.array(self.manager.get_block_ids(request.request_id)[1])
        blocks = blocks[positions // BLOCK]
        slots = blocks * BLOCK + positions % BLOCK
        return torch.from_numpy(np.where(blocks != 0, slots, PAD_SLOT_ID))

    def step(self, *chunks) -> None:
        """One target step of `(request, num_tokens)` chunks."""
        tokens, positions, slots, lengths = [], [], [], []
        for request, n in chunks:
            blocks, hit = None, 0
            if request.num_computed_tokens == 0:
                blocks, hit, _ = self.manager.get_computed_blocks(request)
                request.num_computed_tokens = 0
            start = request.num_computed_tokens + hit
            known = request.all_token_ids[start : start + n]
            if len(known) > 1:
                n = len(known)  # the end of the prompt
            # Else a verify step, whose drafts the request does not hold yet.
            allocated = self.manager.allocate_slots(
                request, n, hit, blocks, num_lookahead_tokens=LOOKAHEAD
            )
            assert allocated is not None
            pos = np.arange(start, start + n)
            tokens += [*known, *[0] * (n - len(known))]
            positions.append(torch.from_numpy(pos))
            slots.append(self.slots(request, pos))
            lengths.append(n)
            request.num_computed_tokens = start + n
        starts = np.cumsum([0, *lengths])
        batch = SimpleNamespace(
            num_reqs=len(chunks),
            num_tokens=len(tokens),
            query_start_loc_np=starts,
            seq_lens_cpu_upper_bound=torch.tensor(
                [request.num_computed_tokens for request, _ in chunks]
            ),
        )
        aux = self.embed[torch.tensor(tokens)]
        for spec in (self.all_rows, self.backed_rows):
            # What a target may return: no other row is valid.
            valid = torch.full_like(aux, float("nan"))
            for start, end in spec.context_rows(starts.tolist()):
                valid[start:end] = aux[start:end]
            states = list(valid.split(HIDDEN, dim=1))
            spec.context_positions[: len(tokens)] = torch.cat(positions)
            spec._context_slot_mappings[0, : len(tokens)] = torch.cat(slots)
            if self.num_graph_reqs:
                spec._prepare_graph_replay(
                    batch, self.num_graph_reqs, aux[:, :0], states, None, False
                )
                spec._prepare_graph_forward(self.num_graph_reqs, None)
            else:
                spec.propose(
                    batch,
                    attn_metadata={},
                    slot_mappings={},
                    last_hidden_states=aux[:, :0],
                    aux_hidden_states=states,
                    num_sampled=None,
                    num_rejected=None,
                    last_sampled=None,
                    next_prefill_tokens=None,
                    temperature=None,
                    seeds=None,
                    num_speculative_tokens=0,
                )

    def check_draft(self, request) -> None:
        """Both draft steps after the last computed token agree."""
        end = request.num_computed_tokens
        slots = self.slots(request, np.arange(max(0, end - WINDOW + 1), end))
        assert (slots != PAD_SLOT_ID).all()
        kv, tokens = self.backed_rows.model.draft(slots)
        expected_kv, expected_tokens = self.all_rows.model.draft(slots)
        assert expected_kv.isfinite().all()
        torch.testing.assert_close(kv, expected_kv)
        assert tokens.tolist() == expected_tokens.tolist()

    def request(self, name: str, tokens: list[int]):
        return make_request(name, tokens, BLOCK, sha256)

    def prefill(self, request, *chunks: int) -> None:
        for n in chunks:
            self.step((request, n))
        assert request.num_computed_tokens == request.num_tokens
        self.check_draft(request)


@pytest.fixture(params=[0, 1, 8], ids=["eager", "graph1", "graph8"])
def engine(request, monkeypatch):
    return _Engine(monkeypatch, request.param)


@pytest.mark.parametrize(
    "chunks", [(3000,), (1000, 2000), (1001, 1700, 299), (2990, 10)]
)
def test_chunk_ends(engine, chunks):
    engine.prefill(engine.request("a", list(range(3000))), *chunks)
    assert engine.backed_rows.model.projected_rows < 3000
    assert engine.all_rows.model.projected_rows >= 3000


@pytest.mark.parametrize("shared", [2990, 2900, 1500])
def test_prefix_hit(engine, shared):
    """Hits that end inside the window of the next request, and before it."""
    prompt = list(range(3000))
    first = engine.request("a", prompt)
    engine.prefill(first, 1000, 2000)
    engine.manager.free(first)
    for i, extra in enumerate((1, 100, 1000)):
        tail = [10000 * (i + 1) + t for t in range(extra)]
        fork = engine.request(f"b{i}", prompt[:shared] + tail)
        engine.prefill(fork, 4000)
        engine.manager.free(fork)


@pytest.mark.parametrize("first_chunk", [980, 1008, 1200])
def test_resumed_after_preemption(engine, first_chunk):
    """A resumed request whose first chunk ends near its prompt's end caches the
    draft K/V there, and the next turn hits it."""
    prompt = list(range(1000))
    request = engine.request("a", prompt)
    engine.prefill(request, 1000)
    request.append_output_token_ids(list(range(10000, 10600)))
    engine.manager.free(request)
    request.status, request.num_computed_tokens = RequestStatus.PREEMPTED, 0
    assert engine.manager.reset_prefix_cache()
    engine.prefill(request, first_chunk, 4000)
    engine.manager.free(request)
    engine.prefill(engine.request("b", prompt + list(range(20000, 20100))), 4000)


def test_session_resumes_below_its_last_steps(engine):
    """A streaming session's next turn starts from the settled tokens, in blocks
    that the steps in flight, and their lookahead slots, had backed. A later
    request can hit those blocks."""
    prompt, turn = list(range(1001)), list(range(10000, 12500))
    request = engine.request("a", prompt)
    engine.prefill(request, len(prompt))
    request.append_output_token_ids(30000)
    for _ in range(STEPS):
        engine.step((request, DRAFTS + 1))
    # Only the first step's own token settled.
    request.num_computed_tokens = request.num_tokens
    request._all_token_ids.extend(turn)
    request.update_block_hashes()
    request.num_prompt_tokens = 1040
    engine.prefill(request, 4000)
    shared = list(request.all_token_ids[:1040])
    engine.manager.free(request)
    engine.prefill(engine.request("b", shared + list(range(20000, 20200))), 4000)


def test_mixed_step(engine):
    """Verify steps of decoding requests beside several prompts' chunks."""
    decodes = [
        engine.request(f"d{i}", list(range(i * 5000, i * 5000 + 600))) for i in range(3)
    ]
    for request in decodes:
        engine.prefill(request, 600)
        request.append_output_token_ids(list(range(30000, 30000 + LOOKAHEAD)))
    long = engine.request("long", list(range(40000, 42500)))
    short = engine.request("short", list(range(50000, 50040)))
    other = engine.request("other", list(range(60000, 61000)))
    engine.step(
        *((r, LOOKAHEAD) for r in decodes), (short, 40), (other, 1000), (long, 1500)
    )
    for request in (*decodes, short, other):
        engine.check_draft(request)
    engine.prefill(long, 1000)


def test_bounded_replay_projects_every_row(engine, monkeypatch):
    """A target group's bounded replay can start a chunk anywhere below the
    blocks the draft already has."""
    config = engine.manager.kv_cache_config
    group = config.kv_cache_groups[0]
    replay = SlidingWindowManager.layer_config(
        next(iter(group.kv_cache_specs.values())),
        sliding_window=128,
        bounded_replay=True,
    )
    config.kv_cache_groups.append(new_kv_cache_group(["replay"], replay))
    spec = _speculator(monkeypatch, config, skip_rows=True)
    assert spec.context_rows([0, 3000]) == [(0, 3000)]


@pytest.mark.parametrize("exported_layers", [None, [3, 9]])
def test_target_may_drop_rows_only_the_draft_reads(monkeypatch, exported_layers):
    """Exported hidden states are the target's too, and hold every row."""

    class Decoder(nn.Module, EagleModelMixin):
        pass

    target = nn.Module()
    target.model = Decoder()
    monkeypatch.setattr(DraftModelSpeculator, "load_model", lambda *_: None)
    spec = DFlashSpeculator.__new__(DFlashSpeculator)
    spec.dtype, spec.dcp_size = torch.bfloat16, 1
    spec.vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            hidden_state_layer_ids=exported_layers, object_key_prefix="run"
        )
    )
    spec.load_model(target)
    reads = target.model.aux_hidden_state_reads
    if exported_layers:
        assert reads is None
    else:
        spec._backed_chunk_rows = (10, 300)
        assert reads.dtype == torch.bfloat16
        assert reads.rows([0, 3000]) == [(0, 10), (2700, 3000)]
