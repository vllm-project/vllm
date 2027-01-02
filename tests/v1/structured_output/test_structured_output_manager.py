# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event

import numpy as np
import pytest
from transformers import AutoTokenizer

from vllm.config import (
    DeviceConfig,
    KVTransferConfig,
    SchedulerConfig,
    StructuredOutputsConfig,
    VllmConfig,
)
from vllm.config.model import ModelConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.config.structured_outputs import StructuredOutputsBackend
from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
from vllm.parser.engine.parser_engine import ReasoningEnd
from vllm.reasoning import ReasoningParser
from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_outlines import OutlinesBackend, OutlinesGrammar
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend
from vllm.v1.structured_output.request import get_structured_output_key

TOKENIZER = "gpt2"
THINK_END = "\n"  # reasoning-end marker (single GPT-2 token)
IMPLICIT_THINK_END = "z"  # accepted in strings, rejected at the object start
EOS = "<|eos|>"  # resolved to tokenizer.eos_token_id
JSON_SCHEMA = '{"type": "object"}'
BACKENDS = ("xgrammar", "guidance")
REGEX_BACKENDS = (*BACKENDS, "outlines")
DIGITS_REGEX = "[0-9]+"
MAX_WAIT_SECONDS = 5
NUM_SPEC_TOKENS = 8


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER)


@dataclass(frozen=True, slots=True)
class FlowCase:
    """One bitmask -> accept -> post-accept bitmask scenario."""

    raw_drafts: tuple[str | int, ...]
    expected_row_pattern: str
    expected_reasoning: bool | None
    expect_terminated: bool
    prefix: str = ""
    expected_validated: tuple[str, ...] | None = None
    reasoning_ended: bool | None = False
    engine_reasoner: bool = False
    xfail_guidance: str | None = None


class MockReasoner(ReasoningParser):
    def __init__(self, tokenizer, marker: int | None = None):
        super().__init__(tokenizer)
        self.marker = marker

    def is_reasoning_end(self, input_ids):
        if self.marker is None:
            return True
        return self.marker in list(input_ids)

    def is_reasoning_end_streaming(self, input_ids, delta_ids):
        return self.is_reasoning_end(delta_ids)


class MockEngineReasoner(ParserEngineReasoningAdapter):
    """Ends reasoning implicitly on `marker`, which is also content, and
    explicitly on `end_marker` when one is given."""

    def __init__(self, tokenizer, marker: int, end_marker: int | None = None):
        self.marker = marker
        self.end_marker = end_marker

    @property
    def reasoning_end_token_ids(self):
        return frozenset({self.marker, self.end_marker} - {None})

    @property
    def implicit_reasoning_end_token_ids(self):
        return frozenset({self.marker})

    def find_reasoning_end(self, token_ids):
        for offset, token in enumerate(token_ids):
            if token in self.reasoning_end_token_ids:
                return ReasoningEnd(offset, token == self.marker)
        return ReasoningEnd(len(token_ids), False)


def _single_token(tokenizer, text: str) -> int:
    token_ids = tokenizer.encode(text)
    assert len(token_ids) == 1, (text, token_ids)
    return token_ids[0]


def _to_token_ids(tokenizer, texts: tuple[str | int, ...]) -> list[int]:
    """Convert literal text, EOS, or speculative-padding tokens to IDs."""
    return [
        t
        if isinstance(t, int)
        else tokenizer.eos_token_id
        if t == EOS
        else _single_token(tokenizer, t)
        for t in texts
    ]


@pytest.mark.parametrize("mode", ["uncommitted", "committed", "mask"])
@pytest.mark.parametrize("close_tail", [None, 1, 2, 3])
def test_kimi_reopened_draft_keeps_first_constraint(tokenizer, mode, close_tail):
    close = tokenizer.encode("<|close|>think<|sep|>")
    reopen = tokenizer.encode("<|open|>think<|sep|>")
    prefix = tokenizer.encode(".") + close
    split = 0 if close_tail is None else len(prefix) - close_tail
    draft = prefix[split:] + reopen
    manager, request = _build_harness(
        tokenizer,
        "xgrammar",
        reasoning_ended=False,
        num_spec_tokens=len(draft) if mode == "mask" else 0,
    )
    manager.reasoner_cls = KimiK3ReasoningParser
    assert request.structured_output_request is not None
    request.append_output_token_ids(tokenizer.encode("Plan") + prefix[:split])
    if mode == "committed":
        request.append_output_token_ids(draft)
    try:
        bounds = manager._get_constraint_bounds(
            request, draft, spec_tokens_committed=mode == "committed"
        )
        boundary = len(prefix) - split
        assert bounds.grammar_start == bounds.constraint_start == boundary
        assert request.structured_output_request.reasoning_ended is False
        if mode == "mask":
            mask = manager.grammar_bitmask(
                {request.request_id: request},
                [request.request_id],
                {request.request_id: draft},
            )
            assert mask is not None
            token = reopen[0]
            assert not (int(mask[boundary, token // 32]) & (1 << (token % 32)))
            accepted = prefix[split:] + tokenizer.encode("{}")
            request.append_output_token_ids(accepted)
            assert manager.accept_tokens(request, accepted)
            assert request.structured_output_request.reasoning_ended is True
    finally:
        manager.clear_backend()


def test_kimi_context_free_end_keeps_first_close(boundary_parser_model):
    tokenizer = AutoTokenizer.from_pretrained(boundary_parser_model)
    reasoner = KimiK3ReasoningParser(tokenizer)
    close = tokenizer.encode("<|close|>think<|sep|>")
    reopen = tokenizer.encode("<|open|>think<|sep|>")
    draft = tokenizer.encode(".") + close + reopen
    assert not reasoner.is_reasoning_end(draft)
    if len(close) != len(reopen):
        assert reasoner.find_reasoning_end(draft) is None
        return
    assert reasoner.find_reasoning_end(draft) == ReasoningEnd(len(close), False)
    assert reasoner.find_reasoning_end(tokenizer.encode(" still thinking")) == (
        ReasoningEnd(len(tokenizer.encode(" still thinking")), False)
    )
    # Without the history, a suffix could complete an earlier close.
    for n in range(1, len(close)):
        assert reasoner.find_reasoning_end(close[n:] + reopen) is None


@pytest.fixture(scope="module", params=["gpt2", "atomic", "unequal"])
def boundary_parser_model(request, tmp_path_factory):
    from transformers import AutoConfig

    path = tmp_path_factory.mktemp("boundary-parsers")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<think>",
                "</think>",
                "<|START_THINKING|>",
                "<|END_THINKING|>",
                "<|CHATBOT_TOKEN|>",
                "<mm:think>",
                "</mm:think>",
                "]~b]",
                "<ifm|think>",
                "</ifm|think>",
                "<ifm|tool_calls>",
            ]
        }
    )
    if request.param != "gpt2":
        tokenizer.add_special_tokens(
            {
                "additional_special_tokens": ["<|open|>", "<|close|>", "<|sep|>"]
                if request.param == "atomic"
                else ["<|open|>"]
            },
        )
    tokenizer.save_pretrained(path)
    config = AutoConfig.from_pretrained(TOKENIZER)
    config.vocab_size = len(tokenizer)
    config.save_pretrained(path)
    return str(path)


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize(
    "parser,opening,closing,kwargs",
    [
        ("deepseek_r1", "<think>", "</think>", {}),
        ("deepseek_v3", "<think>", "</think>", {"thinking": True}),
        ("hy_v3", "<think>", "</think>", {"reasoning_effort": "high"}),
        ("step3", "<think>", "</think>", {}),
        ("cohere_command3", "<|START_THINKING|>", "<|END_THINKING|>", {}),
        ("cohere_command4", "<|START_THINKING|>", "<|END_THINKING|>", {}),
        ("minimax_m2_append_think", "<think>", "</think>", {}),
        ("minimax_m3", "<mm:think>", "</mm:think>", {}),
        ("k2_horizon", "<ifm|think>", "</ifm|think>", {}),
        ("kimi_k3", "<|open|>think<|sep|>", "<|close|>think<|sep|>", {}),
        (
            "kimi_k3",
            "<|open|>think<|sep|>",
            "<|close|>think<|sep|>",
            {"thinking": False},
        ),
    ],
)
def test_single_token_checks_preserve_first_boundary(
    boundary_parser_model, parser, opening, closing, kwargs, committed
):
    """Singleton deltas must preserve the earliest full-delta boundary."""
    manager = StructuredOutputManager(
        VllmConfig(
            model_config=ModelConfig(model=boundary_parser_model),
            device_config=DeviceConfig(device="cpu"),
            structured_outputs_config=StructuredOutputsConfig(
                backend="xgrammar", reasoning_parser=parser
            ),
        )
    )
    tokenizer = manager.tokenizer
    opened, closed, plain = map(tokenizer.encode, (opening, closing, "."))
    history = closed + opened + plain * 5
    cases = [(history, []), (history, plain * 32)]
    tail: list[int]
    for split in range(len(closed)):
        for tail in ([], plain, opened, opened + closed, opened[:1], plain * 32):
            cases.append((history + closed[:split], closed[split:] + tail))
    parser_kwargs = {"chat_template_kwargs": kwargs}
    try:
        for before, draft in cases:
            req = Request(
                request_id="boundary",
                prompt_token_ids=before,
                sampling_params=SamplingParams(
                    structured_outputs=StructuredOutputsParams(json=JSON_SCHEMA)
                ),
                pooling_params=None,
                reasoning_ended=False,
                reasoning_parser_kwargs=parser_kwargs,
            )
            if committed:
                req.append_output_token_ids(draft)
            assert manager.reasoner_cls is not None
            reference = manager.reasoner_cls(tokenizer, **parser_kwargs)
            expected = next(
                (
                    i
                    for i in range(1, len(draft) + 1)
                    if reference.is_reasoning_end_streaming(
                        before + draft[:i], draft[:i]
                    )
                ),
                len(draft) + 1,
            )
            assert manager._get_constraint_bounds(req, draft, committed) == (
                expected,
                expected,
            ), (parser, before, draft, committed)
            assert list(req.all_token_ids) == before + (draft if committed else [])
            assert req.structured_output_request is not None
            assert req.structured_output_request.reasoning_ended is False
    finally:
        manager.clear_backend()


def _wait_for_grammar(request: Request) -> None:
    structured_req = request.structured_output_request
    assert structured_req is not None

    deadline = time.time() + MAX_WAIT_SECONDS
    while not structured_req._check_grammar_completion():
        if time.time() > deadline:
            pytest.fail("Grammar compilation timed out")
        time.sleep(0.01)


def _create_manager(
    *,
    enable_in_reasoning: bool = False,
    num_spec_tokens: int = NUM_SPEC_TOKENS,
    skip_verification: bool = False,
    use_reasoner: bool = True,
) -> StructuredOutputManager:
    vllm_config = VllmConfig(
        model_config=ModelConfig(tokenizer=TOKENIZER),
        device_config=DeviceConfig(device="cpu"),
        structured_outputs_config=StructuredOutputsConfig(
            backend="auto",
            enable_in_reasoning=enable_in_reasoning,
        ),
        speculative_config=SpeculativeConfig(
            model="[ngram]",
            num_speculative_tokens=num_spec_tokens,
            prefill_skip_draft_verification=skip_verification,
        )
        if num_spec_tokens
        else None,
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"shared_storage_path": "local_storage"},
        )
        if skip_verification
        else None,
    )
    manager = StructuredOutputManager(vllm_config)
    if use_reasoner:
        manager.reasoner_cls = MockReasoner
    return manager


def _build_request(
    manager: StructuredOutputManager,
    tokenizer,
    *,
    request_id: str,
    backend: StructuredOutputsBackend,
    prefix: str = "",
    reasoning_ended: bool | None = None,
    reasoning_parser_kwargs: dict | None = None,
    structured_outputs: StructuredOutputsParams | None = None,
) -> Request:
    sampling_params = SamplingParams(
        structured_outputs=structured_outputs
        or StructuredOutputsParams(json=JSON_SCHEMA)
    )
    assert sampling_params.structured_outputs is not None
    sampling_params.structured_outputs._backend = backend
    sampling_params.update_from_generation_config({}, tokenizer.eos_token_id)

    prompt_ids = tokenizer.encode(prefix) if prefix else []
    request = Request(
        request_id=request_id,
        prompt_token_ids=prompt_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        reasoning_ended=reasoning_ended,
        reasoning_parser_kwargs=reasoning_parser_kwargs,
    )
    manager.grammar_init(request)

    _wait_for_grammar(request)
    structured_req = request.structured_output_request
    assert request.prompt_token_ids is not None
    assert structured_req is not None
    grammar = structured_req.grammar
    assert grammar is not None and not isinstance(grammar, Exception)
    if request.prompt_token_ids:
        assert grammar.accept_tokens(
            request.request_id,
            request.prompt_token_ids,
        )
    return request


def _build_harness(
    tokenizer,
    backend: StructuredOutputsBackend,
    prefix: str = "",
    use_reasoner: bool = True,
    reasoning_ended: bool | None = None,
    enable_in_reasoning: bool = False,
    reasoning_parser_kwargs: dict | None = None,
    structured_outputs: StructuredOutputsParams | None = None,
    num_spec_tokens: int = NUM_SPEC_TOKENS,
    skip_verification: bool = False,
) -> tuple[StructuredOutputManager, Request]:
    manager = _create_manager(
        enable_in_reasoning=enable_in_reasoning,
        num_spec_tokens=num_spec_tokens,
        skip_verification=skip_verification,
        use_reasoner=use_reasoner,
    )
    request = _build_request(
        manager,
        tokenizer,
        request_id=f"{backend}-flow",
        backend=backend,
        prefix=prefix,
        reasoning_ended=reasoning_ended,
        reasoning_parser_kwargs=reasoning_parser_kwargs,
        structured_outputs=structured_outputs,
    )
    return manager, request


@pytest.mark.parametrize("skip_verification", [False, True])
def test_bitmask_rows_match_worker_mask_stride(tokenizer, skip_verification: bool):
    manager, request = _build_harness(
        tokenizer,
        "xgrammar",
        use_reasoner=False,
        num_spec_tokens=3,
        skip_verification=skip_verification,
    )
    req_id = request.request_id
    bitmask = manager.grammar_bitmask({req_id: request}, [req_id], {})
    assert bitmask is not None
    assert bitmask.shape[0] == (1 if skip_verification else 4)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("raw_drafts", "expected_length"),
    [
        ((THINK_END, "1", "2", -1), 3),
        ((THINK_END, "1", "z", "2"), 3),
        (("1", "z", "2", -1), 3),
        (("z", THINK_END, "1", "z", "2", -1), 4),
    ],
)
def test_trim_spec_tokens_with_grammar(
    tokenizer,
    backend: StructuredOutputsBackend,
    raw_drafts: tuple[str | int, ...],
    expected_length: int,
):
    manager, request = _build_harness(
        tokenizer,
        backend,
        reasoning_ended=False,
        reasoning_parser_kwargs={
            "marker": _single_token(tokenizer, THINK_END),
        },
        structured_outputs=StructuredOutputsParams(regex=DIGITS_REGEX),
    )

    spec_tokens = _to_token_ids(tokenizer, raw_drafts)

    # The reasoning marker makes the manager find the grammar boundary from
    # the real request state instead of hard-coding a boundary in the test.
    trimmed = manager.trim_spec_tokens(request, spec_tokens)
    assert trimmed == spec_tokens[:expected_length]


def _row_pattern(bitmask, masked_ids=()) -> str:
    """U: unconstrained; R: all but `masked_ids` allowed; C: grammar rows."""
    reasoning_row = np.full(bitmask.shape[1], -1, dtype=np.int32)
    for token_id in masked_ids:
        reasoning_row.view(np.uint32)[token_id >> 5] &= ~np.uint32(1 << (token_id & 31))

    def kind(row) -> str:
        if (row == -1).all():
            return "U"
        if masked_ids and (row == reasoning_row).all():
            return "R"
        return "C"

    return "".join(kind(row) for row in bitmask)


def _run_real_flow(
    manager: StructuredOutputManager,
    request: Request,
    raw_drafts: list[int],
    expected_validated: list[int],
    expected_row_pattern: str,
    expected_reasoning: bool | None,
    expect_terminated: bool,
    masked_ids: list[int] | None = None,
) -> None:
    assert len(expected_validated) <= len(raw_drafts)

    bitmask = manager.grammar_bitmask(
        requests={request.request_id: request},
        structured_output_request_ids=[request.request_id],
        scheduled_spec_decode_tokens={request.request_id: raw_drafts},
    )
    assert bitmask is not None
    assert bitmask.shape[0] == NUM_SPEC_TOKENS + 1
    row_pattern = _row_pattern(bitmask[: len(raw_drafts) + 1], masked_ids or ())
    assert row_pattern == expected_row_pattern

    structured_req = request.structured_output_request
    assert structured_req is not None
    grammar = structured_req.grammar
    assert grammar is not None and not isinstance(grammar, Exception)
    assert not grammar.is_terminated()
    # `bitmask[i]` is the grammar state after the first `i` scheduled tokens.
    # These tests commit the validated prefix, so the matching post-accept
    # state is already present in the scheduled bitmask.
    expected_post_accept_row = bitmask[len(expected_validated)].copy()

    # Mirror the scheduler flow: sampled tokens are appended before
    # StructuredOutputManager.accept_tokens() advances the grammar.
    request.append_output_token_ids(list(expected_validated))
    assert manager.accept_tokens(request, list(expected_validated))

    post_accept_bitmask = manager.grammar_bitmask(
        requests={request.request_id: request},
        structured_output_request_ids=[request.request_id],
        scheduled_spec_decode_tokens={},
    )
    assert post_accept_bitmask is not None
    assert post_accept_bitmask.shape[0] == NUM_SPEC_TOKENS + 1
    assert (post_accept_bitmask[0] == expected_post_accept_row).all()
    assert structured_req.reasoning_ended == expected_reasoning
    assert grammar.is_terminated() is expect_terminated


FLOW_CASES = [
    pytest.param(
        FlowCase(
            raw_drafts=(" ", "z", " "),
            expected_row_pattern="UUUU",
            expected_reasoning=False,
            expect_terminated=False,
        ),
        id="inactive",
    ),
    pytest.param(
        FlowCase(
            prefix='{"a"',
            raw_drafts=(":", ' "', "b", '"}', -1, -1),
            expected_validated=(":", ' "', "b", '"}'),
            expected_row_pattern="CCCCCUU",
            expected_reasoning=True,
            expect_terminated=False,
            reasoning_ended=True,
        ),
        id="active_all_valid",
    ),
    pytest.param(
        FlowCase(
            prefix='{"a"',
            raw_drafts=("z", ":", ' "', "b"),
            expected_validated=(),
            expected_row_pattern="CUUUU",
            expected_reasoning=True,
            expect_terminated=False,
            reasoning_ended=True,
        ),
        id="active_first_token_invalid",
    ),
    pytest.param(
        FlowCase(
            prefix='{"a"',
            raw_drafts=(":", "z", ' "', "b"),
            expected_validated=(":",),
            expected_row_pattern="CCUUU",
            expected_reasoning=True,
            expect_terminated=False,
            reasoning_ended=True,
        ),
        id="active_later_token_invalid",
    ),
    pytest.param(
        FlowCase(
            prefix='{"a": "b"}',
            raw_drafts=(EOS, " ", " "),
            expected_validated=(EOS,),
            expected_row_pattern="CUUU",
            expected_reasoning=True,
            expect_terminated=True,
            reasoning_ended=True,
            xfail_guidance=(
                "guidance validate_tokens rejects EOS on an already-complete "
                "object even though accept_tokens would accept it"
            ),
        ),
        id="active_first_token_terminates",
    ),
    pytest.param(
        FlowCase(
            prefix='{"a"',
            raw_drafts=(":", ' "', "b", '"}', EOS, " "),
            expected_validated=(":", ' "', "b", '"}', EOS),
            expected_row_pattern="CCCCCUU",
            expected_reasoning=True,
            expect_terminated=True,
            reasoning_ended=True,
        ),
        id="active_later_token_terminates",
    ),
    pytest.param(
        FlowCase(
            raw_drafts=(THINK_END, "{", ' "', "b"),
            expected_row_pattern="UCCCC",
            expected_reasoning=True,
            expect_terminated=False,
        ),
        id="becomes_active_on_first_token",
    ),
    pytest.param(
        FlowCase(
            raw_drafts=(" ", THINK_END, "{", ' "'),
            expected_row_pattern="UUCCC",
            expected_reasoning=True,
            expect_terminated=False,
        ),
        id="becomes_active_on_middle_token",
    ),
    pytest.param(
        FlowCase(
            raw_drafts=(" ", " ", THINK_END),
            expected_row_pattern="UUUC",
            expected_reasoning=True,
            expect_terminated=False,
        ),
        id="becomes_active_on_last_token",
    ),
    pytest.param(
        FlowCase(
            raw_drafts=(" ", THINK_END, "z", "{"),
            expected_validated=(" ", THINK_END),
            expected_row_pattern="UUCUU",
            expected_reasoning=True,
            expect_terminated=False,
        ),
        id="becomes_active_first_token_invalid",
    ),
    pytest.param(
        FlowCase(
            raw_drafts=(" ", THINK_END, "{", "z"),
            expected_validated=(" ", THINK_END, "{"),
            expected_row_pattern="UUCCU",
            expected_reasoning=True,
            expect_terminated=False,
        ),
        id="becomes_active_later_token_invalid",
    ),
    pytest.param(
        FlowCase(
            raw_drafts=(" ", THINK_END, "{", "}", EOS, " "),
            expected_validated=(" ", THINK_END, "{", "}", EOS),
            expected_row_pattern="UUCCCUU",
            expected_reasoning=True,
            expect_terminated=True,
        ),
        id="becomes_active_terminates",
    ),
    pytest.param(
        FlowCase(
            prefix='{"a": "',
            raw_drafts=(IMPLICIT_THINK_END,),
            expected_row_pattern="UC",
            expected_reasoning=True,
            expect_terminated=False,
            engine_reasoner=True,
        ),
        id="implicit_end_accepted",
    ),
    pytest.param(
        FlowCase(
            raw_drafts=(" ", IMPLICIT_THINK_END, "{", "}"),
            expected_validated=(" ",),
            # The grammar cannot start with the marker, so reasoning rows mask it.
            expected_row_pattern="RRUUU",
            expected_reasoning=False,
            expect_terminated=False,
            engine_reasoner=True,
        ),
        id="implicit_end_rejected",
    ),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", FLOW_CASES)
def test_real_flow(
    tokenizer,
    backend: StructuredOutputsBackend,
    case: FlowCase,
):
    if backend == "guidance" and case.xfail_guidance:
        pytest.xfail(case.xfail_guidance)

    marker = IMPLICIT_THINK_END if case.engine_reasoner else THINK_END
    reasoner_kwargs = {"marker": _single_token(tokenizer, marker)}
    manager, request = _build_harness(
        tokenizer,
        backend,
        prefix=case.prefix,
        reasoning_ended=case.reasoning_ended,
        reasoning_parser_kwargs=reasoner_kwargs,
    )
    if case.engine_reasoner:
        manager.reasoner_cls = MockEngineReasoner

    raw_drafts = _to_token_ids(tokenizer, case.raw_drafts)
    expected_texts = (
        case.raw_drafts if case.expected_validated is None else case.expected_validated
    )
    expected_validated = _to_token_ids(tokenizer, expected_texts)

    _run_real_flow(
        manager,
        request,
        raw_drafts=raw_drafts,
        expected_validated=expected_validated,
        expected_row_pattern=case.expected_row_pattern,
        expected_reasoning=case.expected_reasoning,
        expect_terminated=case.expect_terminated,
        masked_ids=[reasoner_kwargs["marker"]] if case.engine_reasoner else None,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("structured_outputs", "raw_drafts", "expected_row_pattern"),
    [
        # JSON cannot start with the marker: reasoning rows mask it and keep
        # every other token, including the explicit end, allowed.
        pytest.param(
            StructuredOutputsParams(json=JSON_SCHEMA), (" ", " "), "RRR", id="json"
        ),
        # The grammar can start with the marker: it stays allowed and, once
        # sampled, is the first token the grammar consumes.
        pytest.param(
            StructuredOutputsParams(regex="z[0-9]+"),
            (" ", IMPLICIT_THINK_END, "1"),
            "UUCC",
            id="regex_starts_with_marker",
        ),
    ],
)
def test_reasoning_rows_mask_grammar_invalid_implicit_end(
    tokenizer,
    backend: StructuredOutputsBackend,
    structured_outputs: StructuredOutputsParams,
    raw_drafts: tuple[str, ...],
    expected_row_pattern: str,
):
    marker = _single_token(tokenizer, IMPLICIT_THINK_END)
    manager, request = _build_harness(
        tokenizer,
        backend,
        reasoning_ended=False,
        reasoning_parser_kwargs={
            "marker": marker,
            "end_marker": _single_token(tokenizer, THINK_END),
        },
        structured_outputs=structured_outputs,
    )
    manager.reasoner_cls = MockEngineReasoner
    drafts = _to_token_ids(tokenizer, raw_drafts)

    bitmask = manager.grammar_bitmask(
        requests={request.request_id: request},
        structured_output_request_ids=[request.request_id],
        scheduled_spec_decode_tokens={request.request_id: drafts},
    )
    assert bitmask is not None
    assert _row_pattern(bitmask[: len(drafts) + 1], [marker]) == expected_row_pattern


@pytest.mark.parametrize("backend", BACKENDS)
def test_parallel_fill_masks_grammar_invalid_implicit_end(
    tokenizer, backend: StructuredOutputsBackend
):
    marker, end = _to_token_ids(tokenizer, (IMPLICIT_THINK_END, THINK_END))
    manager, request = _build_harness(
        tokenizer,
        backend,
        reasoning_ended=False,
        reasoning_parser_kwargs={"marker": marker, "end_marker": end},
        num_spec_tokens=0,
    )
    manager.reasoner_cls = MockEngineReasoner

    def row_pattern() -> str:
        bitmask = manager.grammar_bitmask(
            requests={request.request_id: request},
            structured_output_request_ids=[request.request_id],
            scheduled_spec_decode_tokens={},
        )
        assert bitmask is not None
        return _row_pattern(bitmask, [marker])

    manager.fill_bitmask_parallel_threshold = 0
    with ThreadPoolExecutor(max_workers=1) as executor:
        manager.executor_for_fillmask = executor
        assert row_pattern() == "R"
        request.append_output_token_ids([end])
        assert manager.accept_tokens(request, [end])
        assert row_pattern() == "C"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("use_reasoner", "reasoning_ended", "enable_in_reasoning"),
    [
        pytest.param(True, False, True, id="enable_in_reasoning"),
        pytest.param(True, True, False, id="reasoning_ended"),
        pytest.param(False, False, False, id="no_reasoner"),
        pytest.param(True, None, False, id="inferred"),
    ],
)
def test_initial_constraint_activation(
    tokenizer,
    backend: StructuredOutputsBackend,
    use_reasoner: bool,
    reasoning_ended: bool | None,
    enable_in_reasoning: bool,
):
    manager, request = _build_harness(
        tokenizer,
        backend,
        use_reasoner=use_reasoner,
        reasoning_ended=reasoning_ended,
        enable_in_reasoning=enable_in_reasoning,
        reasoning_parser_kwargs={
            "marker": _single_token(tokenizer, THINK_END)
            if reasoning_ended is not None
            else None
        },
        num_spec_tokens=1,
    )

    open_brace = _single_token(tokenizer, "{")
    bitmask = manager.grammar_bitmask(
        requests={request.request_id: request},
        structured_output_request_ids=[request.request_id],
        scheduled_spec_decode_tokens={request.request_id: [open_brace]},
    )
    assert bitmask is not None
    assert _row_pattern(bitmask) == "CC"
    request.append_output_token_ids([open_brace])
    assert manager.accept_tokens(request, [open_brace])

    # Short-circuit paths must not construct a request-local reasoner (#52573).
    if enable_in_reasoning or reasoning_ended is True:
        structured_req = request.structured_output_request
        assert structured_req is not None
        assert structured_req.reasoner is None


@pytest.fixture
def manager():
    manager = _create_manager(use_reasoner=False)
    yield manager
    manager.clear_backend()


@pytest.mark.parametrize(
    ("raw_drafts", "expected_validated", "expected_row_pattern", "terminated"),
    [
        pytest.param(("1", "2"), None, "CCC", False, id="all_valid"),
        # EOS is only valid once the regex has matched; rows after EOS are
        # unconstrained since the request stops there.
        pytest.param(("1", EOS, "2"), ("1", EOS), "CCUU", True, id="terminates"),
        pytest.param((EOS, "1"), (), "CUU", False, id="early_eos"),
    ],
)
def test_mixed_backend_flows(
    tokenizer,
    manager,
    raw_drafts: tuple[str, ...],
    expected_validated: tuple[str, ...] | None,
    expected_row_pattern: str,
    terminated: bool,
):
    validated = _to_token_ids(
        tokenizer, raw_drafts if expected_validated is None else expected_validated
    )
    requests = [
        _build_request(
            manager,
            tokenizer,
            request_id=f"regex-{backend}",
            backend=backend,
            structured_outputs=StructuredOutputsParams(regex=DIGITS_REGEX),
        )
        for backend in REGEX_BACKENDS
    ]
    for request in requests:
        _run_real_flow(
            manager,
            request,
            raw_drafts=_to_token_ids(tokenizer, raw_drafts),
            expected_validated=validated,
            expected_row_pattern=expected_row_pattern,
            # accept_tokens() latches reasoning_ended once it accepts any token.
            expected_reasoning=True if validated else None,
            expect_terminated=terminated,
        )


def test_outlines_termination(tokenizer):
    """outlines_core never advances on EOS; termination must still be
    tracked exactly once per accepted EOS and undone by rollback."""
    manager, request = _build_harness(
        tokenizer,
        "outlines",
        use_reasoner=False,
        structured_outputs=StructuredOutputsParams(regex=DIGITS_REGEX),
    )
    structured_req = request.structured_output_request
    assert structured_req is not None
    grammar = structured_req.grammar
    assert isinstance(grammar, OutlinesGrammar)
    one, eos = _to_token_ids(tokenizer, ("1", EOS))

    assert not grammar.accept_tokens(request.request_id, [eos])
    assert grammar.accept_tokens(request.request_id, [one])
    # Polling must not change the result.
    assert not any(grammar.is_terminated() for _ in range(3))
    assert grammar.accept_tokens(request.request_id, [eos])
    assert all(grammar.is_terminated() for _ in range(3))
    assert grammar.num_processed_tokens == 2

    grammar.rollback(2)
    assert not grammar.is_terminated()
    assert grammar.num_processed_tokens == 0
    assert grammar.validate_tokens([eos]) == []
    assert grammar.accept_tokens(request.request_id, [one, eos, one])
    assert grammar.is_terminated()


def test_outlines_choice_with_non_bmp_characters(tokenizer):
    """The choice spec is JSON, which encodes emoji as surrogate pairs."""
    choices = ["😀 yes", "no"]
    backend = OutlinesBackend(
        VllmConfig(), tokenizer=tokenizer, vocab_size=len(tokenizer)
    )
    request_type, grammar_spec = get_structured_output_key(
        StructuredOutputsParams(choice=choices)
    )

    grammar = backend.compile_grammar(request_type, grammar_spec)

    assert grammar.accept_tokens("", tokenizer.encode(choices[0]))


def test_xgrammar_compiles_choice_without_rewrite(tokenizer):
    """Frontends that skip Python request validation send `choice` as is."""
    choices = ["yes", "no\nplease"]
    backend = XgrammarBackend(
        VllmConfig(), tokenizer=tokenizer, vocab_size=len(tokenizer)
    )
    request_type, grammar_spec = get_structured_output_key(
        StructuredOutputsParams(choice=choices)
    )

    def accepts(text: str) -> bool:
        grammar = backend.compile_grammar(request_type, grammar_spec)
        return grammar.accept_tokens("", tokenizer.encode(text))

    assert accepts(choices[1])
    assert not accepts("maybe")


def test_clear_backend_waits_for_running_grammar_and_cancels_pending(
    tokenizer, monkeypatch
):
    """Keep the compiler alive until running work finishes during shutdown."""
    manager, request = _build_harness(tokenizer, "xgrammar", use_reasoner=False)
    manager.executor.shutdown(wait=True)
    manager.executor = ThreadPoolExecutor(max_workers=1)
    started, release = Event(), Event()
    backend = manager.backends["xgrammar"]
    compile_grammar = backend.compile_grammar

    def delayed_compile(*args, **kwargs):
        started.set()
        assert release.wait(MAX_WAIT_SECONDS)
        return compile_grammar(*args, **kwargs)

    monkeypatch.setattr(backend, "compile_grammar", delayed_compile)
    try:
        manager.grammar_init(request)
        assert request.structured_output_request is not None
        running = request.structured_output_request._grammar
        assert isinstance(running, Future)
        assert started.wait(MAX_WAIT_SECONDS)
        pending_request = Request(
            request_id="pending-at-shutdown",
            prompt_token_ids=[],
            sampling_params=request.sampling_params,
            pooling_params=None,
        )
        manager.grammar_init(pending_request)
        assert pending_request.structured_output_request is not None
        pending = pending_request.structured_output_request._grammar
        assert isinstance(pending, Future)
        # Cancellation releases the running task without timing-based sleeps.
        pending.add_done_callback(lambda _: release.set())
        manager.clear_backend()
        release.set()
        assert running.result(timeout=MAX_WAIT_SECONDS) is not None
        assert pending.cancelled()
        assert not manager.backends
        manager.clear_backend()
    finally:
        release.set()
        manager.executor.shutdown(wait=True, cancel_futures=True)


@pytest.mark.parametrize("skip_tokenizer_init", [False, True])
@pytest.mark.parametrize("max_num_seqs", [1, 256])
def test_clear_backend_without_grammar(skip_tokenizer_init, max_num_seqs):
    """Stop initialized thread pools even if no request needed a backend."""
    manager = StructuredOutputManager(
        VllmConfig(
            model_config=ModelConfig(
                tokenizer=TOKENIZER, skip_tokenizer_init=skip_tokenizer_init
            ),
            scheduler_config=SchedulerConfig(
                max_num_seqs=max_num_seqs,
                max_model_len=128,
                is_encoder_decoder=False,
            ),
            device_config=DeviceConfig(device="cpu"),
        )
    )
    manager.clear_backend()
    manager.clear_backend()
    assert not manager.backends
    executors = []
    if not skip_tokenizer_init:
        executors.append(manager.executor)
    if max_num_seqs > manager.fill_bitmask_parallel_threshold:
        executors.append(manager.executor_for_fillmask)
    for executor in executors:
        with pytest.raises(RuntimeError, match="cannot schedule new futures"):
            executor.submit(int, 0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("num_spec_tokens", [1, 2])
def test_parallel_spec_decode_bitmask_matches_serial(
    tokenizer, backend: StructuredOutputsBackend, num_spec_tokens: int
):
    manager, _ = _build_harness(
        tokenizer, backend, reasoning_ended=True, num_spec_tokens=num_spec_tokens
    )
    valid = _to_token_ids(tokenizer, (":", ' "'))[:num_spec_tokens]
    invalid = _to_token_ids(tokenizer, ("z", ":"))[:num_spec_tokens]
    patterns = [valid, invalid, valid[:1] + [-1] * (num_spec_tokens - 1)]

    requests, req_ids, spec_tokens = {}, [], {}
    for idx in range(12):
        _, req = _build_harness(
            tokenizer,
            backend,
            prefix='{"a"',
            reasoning_ended=True,
            num_spec_tokens=num_spec_tokens,
        )
        req.request_id = f"spec_par_{idx}"
        requests[req.request_id] = req
        req_ids.append(req.request_id)
        spec_tokens[req.request_id] = patterns[idx % len(patterns)]

    try:
        manager.fill_bitmask_parallel_threshold = 10_000
        serial = manager.grammar_bitmask(requests, req_ids, spec_tokens).copy()

        manager.fill_bitmask_parallel_threshold = 0
        with ThreadPoolExecutor(max_workers=4) as executor:
            manager.executor_for_fillmask = executor
            par1 = manager.grammar_bitmask(requests, req_ids, spec_tokens).copy()
            par2 = manager.grammar_bitmask(requests, req_ids, spec_tokens).copy()

        assert np.array_equal(par1, serial)
        assert np.array_equal(par2, serial)
    finally:
        manager.executor_for_fillmask = None
        manager.clear_backend()


def test_parallel_spec_bitmask_exception_rolls_back_and_waits(tokenizer):
    """If one worker raises mid-spec, its grammar still rolls back and all
    other workers finish writing before grammar_bitmask() propagates."""
    import threading
    import time

    manager, _ = _build_harness(
        tokenizer, "xgrammar", reasoning_ended=True, num_spec_tokens=2
    )
    valid = _to_token_ids(tokenizer, (":", ' "'))[:2]

    worker_finished = threading.Event()
    rollback_counts: list[int] = []

    class _FailingGrammar:
        def __init__(self, inner):
            self._inner = inner
            self._calls = 0

        def is_terminated(self) -> bool:
            return self._inner.is_terminated()

        def fill_bitmask(self, bitmask, idx: int) -> None:
            self._calls += 1
            if self._calls == 2:
                raise RuntimeError("injected xgrammar error")
            self._inner.fill_bitmask(bitmask, idx)

        def accept_tokens(self, req_id: str, tokens: list[int]) -> bool:
            return self._inner.accept_tokens(req_id, tokens)

        def rollback(self, k: int) -> None:
            rollback_counts.append(k)
            self._inner.rollback(k)

    class _SlowGrammar:
        def __init__(self, inner):
            self._inner = inner

        def is_terminated(self) -> bool:
            return self._inner.is_terminated()

        def fill_bitmask(self, bitmask, idx: int) -> None:
            time.sleep(0.05)
            self._inner.fill_bitmask(bitmask, idx)
            worker_finished.set()

        def accept_tokens(self, req_id: str, tokens: list[int]) -> bool:
            return self._inner.accept_tokens(req_id, tokens)

        def rollback(self, k: int) -> None:
            self._inner.rollback(k)

    _, req_fail = _build_harness(
        tokenizer, "xgrammar", prefix='{"a"', reasoning_ended=True, num_spec_tokens=2
    )
    req_fail.request_id = "fail_req"
    req_fail.structured_output_request.grammar = _FailingGrammar(
        req_fail.structured_output_request.grammar
    )

    _, req_slow = _build_harness(
        tokenizer, "xgrammar", prefix='{"a"', reasoning_ended=True, num_spec_tokens=2
    )
    req_slow.request_id = "slow_req"
    req_slow.structured_output_request.grammar = _SlowGrammar(
        req_slow.structured_output_request.grammar
    )

    try:
        manager.fill_bitmask_parallel_threshold = 0
        with ThreadPoolExecutor(max_workers=2) as executor:
            manager.executor_for_fillmask = executor
            with pytest.raises(RuntimeError, match="injected xgrammar error"):
                manager.grammar_bitmask(
                    {"fail_req": req_fail, "slow_req": req_slow},
                    ["fail_req", "slow_req"],
                    {"fail_req": valid, "slow_req": valid},
                )
        assert rollback_counts == [1]
        assert worker_finished.is_set()
    finally:
        manager.executor_for_fillmask = None
        manager.clear_backend()


@pytest.mark.parametrize("backend", BACKENDS)
def test_parallel_spec_bitmask_mixed_reasoning_matches_serial(
    tokenizer, backend: StructuredOutputsBackend
):
    """Mixed batch of reasoning-active, reasoning-boundary, JSON-active, and
    padded spec requests matches serial execution bit-for-bit."""
    marker, end = _to_token_ids(tokenizer, (IMPLICIT_THINK_END, THINK_END))
    manager, _ = _build_harness(
        tokenizer,
        backend,
        reasoning_ended=False,
        reasoning_parser_kwargs={"marker": marker, "end_marker": end},
        num_spec_tokens=2,
    )
    manager.reasoner_cls = MockEngineReasoner

    json_draft = _to_token_ids(tokenizer, (":", ' "'))[:2]
    cross_draft = [end, _to_token_ids(tokenizer, ("{",))[0]]
    think_draft = _to_token_ids(tokenizer, ("hello", " world"))[:2]

    requests, req_ids, spec_tokens = {}, [], {}
    for idx in range(12):
        mode = idx % 4
        _, req = _build_harness(
            tokenizer,
            backend,
            prefix='{"a"' if mode >= 2 else "",
            reasoning_ended=(mode >= 2),
            reasoning_parser_kwargs={"marker": marker, "end_marker": end},
            num_spec_tokens=2,
        )
        req.request_id = f"mix_{idx}"
        requests[req.request_id] = req
        req_ids.append(req.request_id)
        if mode == 0:
            spec_tokens[req.request_id] = think_draft
        elif mode == 1:
            spec_tokens[req.request_id] = cross_draft
        elif mode == 2:
            spec_tokens[req.request_id] = json_draft
        else:
            spec_tokens[req.request_id] = [json_draft[0], -1]

    try:
        manager.fill_bitmask_parallel_threshold = 10_000
        serial = manager.grammar_bitmask(requests, req_ids, spec_tokens).copy()

        manager.fill_bitmask_parallel_threshold = 0
        with ThreadPoolExecutor(max_workers=4) as executor:
            manager.executor_for_fillmask = executor
            par1 = manager.grammar_bitmask(requests, req_ids, spec_tokens).copy()
            par2 = manager.grammar_bitmask(requests, req_ids, spec_tokens).copy()

        assert np.array_equal(par1, serial)
        assert np.array_equal(par2, serial)
    finally:
        manager.executor_for_fillmask = None
        manager.clear_backend()
