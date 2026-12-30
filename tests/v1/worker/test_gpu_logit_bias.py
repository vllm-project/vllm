# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA required for Model Runner V2 logit bias tests",
        allow_module_level=True,
    )

from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState, apply_logit_bias
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device(current_platform.device_type)
VOCAB_SIZE = 128
STOP_TOKEN = 3
OTHER_TOKEN = 4
PROMPT_LEN = 2
MIN_TOKENS = 10
# min_len is PROMPT_LEN + MIN_TOKENS, so this position is below the minimum
# and the kernel masks stop tokens.
POS = 5


def _params(structured: bool) -> SamplingParams:
    return SamplingParams(
        min_tokens=MIN_TOKENS,
        stop_token_ids=[STOP_TOKEN],
        structured_outputs=(
            StructuredOutputsParams(json={"type": "boolean"}) if structured else None
        ),
    )


def _only_stop_token_left(num_rows: int) -> torch.Tensor:
    """Logits as a terminal grammar leaves them: every token masked but one."""
    logits = torch.full((num_rows, VOCAB_SIZE), -float("inf"), device=DEVICE)
    logits[:, STOP_TOKEN] = 1.0
    return logits


def _apply(logits: torch.Tensor, structured: list[bool]) -> torch.Tensor:
    """Run the fused bias kernel with one logits row per request."""
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=1,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    # add_request() reads prompt_len per slot; every slot here uses the same one.
    req_states.prompt_len.np[:] = PROMPT_LEN

    state = LogitBiasState(None, LogitsProcRequestState.from_request_state(req_states))
    for req_idx, is_structured in enumerate(structured):
        state.add_request(req_idx, _params(is_structured))
    state.apply_staged_writes()

    num_reqs = len(structured)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE)
    state.apply(
        logits,
        LogitsContext(
            expanded_idx_mapping=idx_mapping,
            idx_mapping=idx_mapping,
            idx_mapping_np=np.arange(num_reqs, dtype=np.intp),
            expanded_local_pos=torch.zeros(num_reqs, dtype=torch.int32, device=DEVICE),
            input_ids=torch.zeros(num_reqs, dtype=torch.int32, device=DEVICE),
            pos=torch.full((num_reqs,), POS, dtype=torch.int32, device=DEVICE),
            seq_lens_upper_bound_np=np.full(num_reqs, POS + 1, dtype=np.int64),
        ),
    )
    return logits.cpu()


def test_v2_min_tokens_restores_stop_token_when_row_would_be_empty():
    """Structured output plus min_tokens must not leave an all -inf row."""
    out = _apply(_only_stop_token_left(1), structured=[True])
    assert out[0, STOP_TOKEN] == 1.0


def test_v2_min_tokens_keeps_empty_row_without_structured_output():
    """Plain min_tokens requests keep the pre-existing masking behavior."""
    out = _apply(_only_stop_token_left(1), structured=[False])
    assert torch.isneginf(out).all()


def test_v2_min_tokens_keeps_masking_when_other_candidates_remain():
    """The fallback must not weaken min_tokens while a non-stop token is legal."""
    logits = _only_stop_token_left(1)
    logits[0, OTHER_TOKEN] = 2.0

    out = _apply(logits, structured=[True])

    assert torch.isneginf(out[0, STOP_TOKEN])
    assert out[0, OTHER_TOKEN] == 2.0


def test_v2_min_tokens_mixed_batch_gates_restore_per_request():
    """CHECK_ALL_MASKED_ROWS is a batch-wide constexpr, so a mixed batch must
    still consult the per-request flag."""
    out = _apply(_only_stop_token_left(2), structured=[True, False])

    assert out[0, STOP_TOKEN] == 1.0
    assert torch.isneginf(out[1]).all()


def _make_state(vocab_size: int = VOCAB_SIZE) -> LogitBiasState:
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=1,
        vocab_size=vocab_size,
        device=DEVICE,
    )
    req_states.prompt_len.np[:] = PROMPT_LEN
    return LogitBiasState(None, LogitsProcRequestState.from_request_state(req_states))


@pytest.mark.parametrize(
    "bad_id",
    [
        -1,
        VOCAB_SIZE,
        VOCAB_SIZE + 500,
        1 << 100,
        True,
        False,
        np.bool_(True),
        1.0,
        1.5,
        float("nan"),
        float("inf"),
        "5",
        None,
        np.timedelta64(1),
    ],
)
def test_v2_validate_token_ids_rejects_non_int_and_out_of_range(bad_id: object):
    from vllm.v1.worker.gpu.sample.logit_bias import _validate_token_ids

    with pytest.raises(ValueError, match="test_field"):
        _validate_token_ids([0, bad_id], VOCAB_SIZE, "test_field")  # type: ignore[list-item]


def test_v2_validate_token_ids_accepts_python_and_numpy_ints():
    from vllm.v1.worker.gpu.sample.logit_bias import _validate_token_ids

    _validate_token_ids(
        [0, VOCAB_SIZE - 1, np.int32(5), np.int64(7), np.uint32(9)],
        VOCAB_SIZE,
        "test_field",
    )


def test_v2_logit_bias_state_rejects_invalid_vocab_size():
    from types import SimpleNamespace

    for bad_vocab in (0, -1, (1 << 31) + 1):
        fake_req_states = SimpleNamespace(
            prompt_len=SimpleNamespace(np=np.zeros(2, dtype=np.int32)),
            vocab_size=bad_vocab,
            max_num_reqs=2,
            device=DEVICE,
        )
        with pytest.raises(ValueError, match="vocab_size"):
            LogitBiasState(None, fake_req_states)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_id", [-1, VOCAB_SIZE, VOCAB_SIZE + 500, True])
def test_v2_logit_bias_add_request_rejects_out_of_range_token_ids(bad_id: int):
    state = _make_state()

    params_allowed = SamplingParams(allowed_token_ids=[0, bad_id])
    with pytest.raises(ValueError, match="allowed_token_ids"):
        state.add_request(0, params_allowed)

    params_bias = SamplingParams(logit_bias={bad_id: 1.5})
    with pytest.raises(ValueError, match="logit_bias"):
        state.add_request(0, params_bias)

    params_stop = SamplingParams(min_tokens=1, stop_token_ids=[STOP_TOKEN, bad_id])
    with pytest.raises(ValueError, match="stop_token_ids"):
        state.add_request(0, params_stop)


def test_v2_logit_bias_min_tokens_zero_and_generation_config_eos():
    state = _make_state()
    # When min_tokens == 0, stop_token_ids are not consumed by LogitBiasState.
    params_unused = SamplingParams(min_tokens=0, stop_token_ids=[VOCAB_SIZE + 5])
    assert not state.add_request(0, params_unused)
    assert state.num_stop_token_ids.np[0] == 0

    # Valid EOS injected via update_from_generation_config works with min_tokens > 0.
    params_eos = SamplingParams(min_tokens=2)
    params_eos.update_from_generation_config({"eos_token_id": [STOP_TOKEN]}, None)
    assert state.add_request(1, params_eos)
    assert state.num_stop_token_ids.np[1] == 1


def test_v2_logit_bias_add_request_validation_is_atomic(monkeypatch):
    """A rejected `add_request` must not mutate any slot fields or stage writes."""
    state = _make_state()
    assert state.add_request(
        0,
        SamplingParams(
            allowed_token_ids=[1, 2],
            logit_bias={1: 2.0},
            min_tokens=3,
            stop_token_ids=[STOP_TOKEN],
            structured_outputs=StructuredOutputsParams(json={"type": "boolean"}),
        ),
    )
    assert not state.add_request(1, SamplingParams())

    staged_calls: list[str] = []
    for attr in (
        "allowed_token_ids",
        "logit_bias_token_ids",
        "logit_bias",
        "stop_token_ids",
    ):
        tensor = getattr(state, attr)

        def _spy(*args, _name=attr, **kwargs):
            staged_calls.append(_name)

        monkeypatch.setattr(tensor, "stage_write", _spy)

    # Valid allowed + valid bias + invalid stop must reject without partial writes.
    bad_stop_params = SamplingParams(
        allowed_token_ids=[5],
        logit_bias={5: 1.0},
        min_tokens=10,
        stop_token_ids=[VOCAB_SIZE],
    )
    with pytest.raises(ValueError, match="stop_token_ids"):
        state.add_request(0, bad_stop_params)
    with pytest.raises(ValueError, match="stop_token_ids"):
        state.add_request(1, bad_stop_params)

    assert staged_calls == []
    assert state.num_allowed_token_ids.np[0] == 2
    assert state.num_logit_bias.np[0] == 1
    assert state.num_stop_token_ids.np[0] == 1
    assert state.min_lens.np[0] == PROMPT_LEN + 3
    assert state.restore_when_all_masked.np[0] == 1
    assert state.use_logit_bias[0]
    assert not state.use_logit_bias[1]


def _zero_bias_state(
    num_reqs: int = 3,
    allowed_w: int = 16,
    bias_w: int = 16,
    stop_w: int = 16,
) -> tuple[torch.Tensor, ...]:
    def z(shape: tuple[int, ...] | int, dt: torch.dtype = torch.int32) -> torch.Tensor:
        return torch.zeros(shape, device=DEVICE, dtype=dt)

    return (
        z(num_reqs),  # num_allowed_token_ids
        z((num_reqs, allowed_w)),  # allowed_token_ids
        z(num_reqs),  # num_logit_bias
        z((num_reqs, bias_w)),  # logit_bias_token_ids
        z((num_reqs, bias_w), torch.float32),  # logit_bias
        z(num_reqs),  # min_lens
        z(num_reqs),  # num_stop_token_ids
        z(num_reqs),  # restore_when_all_masked
        z((num_reqs, stop_w)),  # stop_token_ids
    )


def _guarded_logits(
    num_tokens: int, vocab_size: int, dtype: torch.dtype, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate logits bracketed by sentinel guard rows so OOB checks never
    touch outside the allocation even on unpatched builds."""
    buf = torch.full((num_tokens + 2, vocab_size), 7.0, device=DEVICE, dtype=dtype)
    lg = buf[1:-1]
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    base = torch.randn(
        (num_tokens, vocab_size), device=DEVICE, dtype=dtype, generator=gen
    )
    lg.copy_(base)
    return buf, lg, base


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_v2_apply_logit_bias_oob_bias_ids(dtype: torch.dtype):
    """Out-of-range `logit_bias` IDs on an interior row must not corrupt
    adjacent requests' rows or guard rows."""
    vocab_size = VOCAB_SIZE
    buf, lg, base = _guarded_logits(3, vocab_size, dtype)
    eim = torch.tensor([0, 1, 2], device=DEVICE, dtype=torch.int32)
    pos = torch.zeros(3, device=DEVICE, dtype=torch.int32)
    na, al, nb, bi, bv, ml, ns, rs, st = _zero_bias_state(num_reqs=3)

    # Interior row 1 carries valid IDs (0, 5, V-1) plus positive and negative OOB IDs.
    nb[1] = 5
    bi[1, :5] = torch.tensor(
        [0, 5, vocab_size - 1, vocab_size + 20, -5], device=DEVICE, dtype=torch.int32
    )
    bv[1, :5] = torch.tensor(
        [1.0, 3.0, -2.0, 9.0, -9.0], device=DEVICE, dtype=torch.float32
    )
    apply_logit_bias(lg, eim, pos, na, al, nb, bi, bv, ml, ns, rs, st)

    expected = base.clone()
    expected[1, 0] = (expected[1, 0].float() + 1.0).to(dtype)
    expected[1, 5] = (expected[1, 5].float() + 3.0).to(dtype)
    expected[1, vocab_size - 1] = (expected[1, vocab_size - 1].float() - 2.0).to(dtype)
    assert torch.equal(lg, expected)
    assert (buf[0] == 7.0).all() and (buf[-1] == 7.0).all()


@pytest.mark.parametrize("check_restore", [False, True])
def test_v2_apply_logit_bias_oob_stop_ids(check_restore: bool):
    """Out-of-range `stop_token_ids` on an interior row must not mask or write
    into neighboring rows under either `check_all_masked_rows` mode."""
    vocab_size = VOCAB_SIZE
    buf, lg, base = _guarded_logits(3, vocab_size, torch.float32)
    eim = torch.tensor([0, 1, 2], device=DEVICE, dtype=torch.int32)
    pos = torch.zeros(3, device=DEVICE, dtype=torch.int32)
    na, al, nb, bi, bv, ml, ns, rs, st = _zero_bias_state(num_reqs=3)

    ml[1] = 5
    ns[1] = 3
    rs[1] = int(check_restore)
    st[1, :3] = torch.tensor(
        [STOP_TOKEN, vocab_size + 20, -5], device=DEVICE, dtype=torch.int32
    )
    apply_logit_bias(
        lg,
        eim,
        pos,
        na,
        al,
        nb,
        bi,
        bv,
        ml,
        ns,
        rs,
        st,
        check_all_masked_rows=check_restore,
    )

    expected = base.clone()
    expected[1, STOP_TOKEN] = -float("inf")
    assert torch.equal(lg, expected)
    assert (buf[0] == 7.0).all() and (buf[-1] == 7.0).all()


def test_v2_apply_logit_bias_oob_stop_restore_edge_cases():
    """All-masked restore ignores OOB, NaN, and +inf stop IDs while restoring
    valid finite stop tokens and leaving neighboring rows untouched."""
    vocab_size = VOCAB_SIZE
    buf = torch.full((5, vocab_size), 7.0, device=DEVICE, dtype=torch.float32)
    lg = buf[1:-1]
    lg.fill_(-float("inf"))
    lg[0, OTHER_TOKEN] = 2.0
    lg[1, STOP_TOKEN] = 1.0
    lg[1, STOP_TOKEN + 1] = float("nan")
    lg[1, STOP_TOKEN + 2] = float("inf")
    lg[2, OTHER_TOKEN] = 3.0

    eim = torch.tensor([0, 1, 2], device=DEVICE, dtype=torch.int32)
    pos = torch.zeros(3, device=DEVICE, dtype=torch.int32)
    na, al, nb, bi, bv, ml, ns, rs, st = _zero_bias_state(num_reqs=3)
    # Row 1: valid finite + NaN + +inf + OOB stop IDs on an otherwise all -inf row.
    ml[1] = 5
    ns[1] = 5
    rs[1] = 1
    st[1, :5] = torch.tensor(
        [STOP_TOKEN, STOP_TOKEN + 1, STOP_TOKEN + 2, vocab_size + 10, -3],
        device=DEVICE,
        dtype=torch.int32,
    )
    # Row 2: all-OOB stop IDs must not touch row 2 or neighboring rows.
    ml[2] = 5
    ns[2] = 2
    rs[2] = 1
    st[2, :2] = torch.tensor([vocab_size + 5, -2], device=DEVICE, dtype=torch.int32)

    apply_logit_bias(
        lg, eim, pos, na, al, nb, bi, bv, ml, ns, rs, st, check_all_masked_rows=True
    )

    expected_r1 = torch.full((vocab_size,), -float("inf"), device=DEVICE)
    expected_r1[STOP_TOKEN] = 1.0
    assert torch.equal(lg[1], expected_r1)
    assert lg[0, OTHER_TOKEN].item() == 2.0
    assert lg[2, OTHER_TOKEN].item() == 3.0
    assert (buf[0] == 7.0).all() and (buf[-1] == 7.0).all()


def test_v2_apply_logit_bias_oob_allowed_ids():
    """Out-of-range `allowed_token_ids` never read/write guard rows; duplicates
    work cleanly and an all-OOB allowlist fails closed to all `-inf`."""
    vocab_size = VOCAB_SIZE
    buf, lg, base = _guarded_logits(3, vocab_size, torch.float32)
    eim = torch.tensor([0, 1, 2], device=DEVICE, dtype=torch.int32)
    pos = torch.zeros(3, device=DEVICE, dtype=torch.int32)
    na, al, nb, bi, bv, ml, ns, rs, st = _zero_bias_state(num_reqs=3)

    # Row 1: duplicate valid ID (5, 5) + OOB positive & negative IDs.
    na[1] = 4
    al[1, :4] = torch.tensor(
        [5, 5, vocab_size + 10, -3], device=DEVICE, dtype=torch.int32
    )
    # Row 2: all-OOB allowlist -> fail-closed all -inf.
    na[2] = 2
    al[2, :2] = torch.tensor([vocab_size + 20, -4], device=DEVICE, dtype=torch.int32)
    apply_logit_bias(lg, eim, pos, na, al, nb, bi, bv, ml, ns, rs, st)

    expected_r1 = torch.full((vocab_size,), -float("inf"), device=DEVICE)
    expected_r1[5] = base[1, 5]
    assert torch.equal(lg[0], base[0])
    assert torch.equal(lg[1], expected_r1)
    assert torch.isneginf(lg[2]).all()
    assert (buf[0] == 7.0).all() and (buf[-1] == 7.0).all()


def test_v2_apply_logit_bias_count_exceeds_non_pow2_width():
    """Counts larger than a non-power-of-2 metadata table width must not read
    into the next request's metadata row (independently testing ALLOWED_WIDTH,
    BIAS_WIDTH, and STOP_WIDTH)."""
    vocab_size = VOCAB_SIZE
    buf, lg, base = _guarded_logits(2, vocab_size, torch.float32)
    eim = torch.tensor([0, 1], device=DEVICE, dtype=torch.int32)
    pos = torch.zeros(2, device=DEVICE, dtype=torch.int32)
    # Width 3 (< BLOCK_SIZE=16 via stop_w=16) for allowed & bias, and width 3
    # (< BLOCK_SIZE=4) tested with stop_w=3 below.
    na, al, nb, bi, bv, ml, ns, rs, st = _zero_bias_state(
        num_reqs=2, allowed_w=3, bias_w=3, stop_w=3
    )
    # Row 0 allows {2, 3, 5}, biases {2, 3, 4}, stops {4}.
    # Row 1 holds sentinels at col 0 that would independently corrupt row 0 if
    # any table-width guard were missing:
    # - al[1, 0]=10 would un-mask token 10
    # - bi[1, 0]=5 (allowed & un-stopped!) would add +50.0 to token 5
    # - st[1, 0]=2 (allowed!) would mask token 2 to -inf
    na[0] = 4
    al[0] = torch.tensor([2, 3, 5], device=DEVICE, dtype=torch.int32)
    al[1] = torch.tensor([10, 11, 12], device=DEVICE, dtype=torch.int32)
    nb[0] = 4
    bi[0] = torch.tensor([2, 3, 4], device=DEVICE, dtype=torch.int32)
    bi[1] = torch.tensor([5, 11, 12], device=DEVICE, dtype=torch.int32)
    bv[0] = torch.tensor([1.0, 2.0, 3.0], device=DEVICE, dtype=torch.float32)
    bv[1] = torch.tensor([50.0, 50.0, 50.0], device=DEVICE, dtype=torch.float32)
    ml[0] = 5
    ns[0] = 4
    st[0] = torch.tensor([4, 4, 4], device=DEVICE, dtype=torch.int32)
    st[1] = torch.tensor([2, 3, 10], device=DEVICE, dtype=torch.int32)

    apply_logit_bias(lg, eim, pos, na, al, nb, bi, bv, ml, ns, rs, st)

    expected_r0 = torch.full((vocab_size,), -float("inf"), device=DEVICE)
    expected_r0[2] = base[0, 2] + 1.0
    expected_r0[3] = base[0, 3] + 2.0
    expected_r0[5] = base[0, 5]
    assert torch.equal(lg[0], expected_r0)
    assert torch.equal(lg[1], base[1])
    assert (buf[0] == 7.0).all() and (buf[-1] == 7.0).all()


def test_v2_apply_logit_bias_empty_batch_and_shape_mismatch():
    vocab_size = VOCAB_SIZE
    empty_lg = torch.empty((0, vocab_size), device=DEVICE, dtype=torch.float32)
    apply_logit_bias(
        empty_lg,
        torch.empty(0, device=DEVICE, dtype=torch.int32),
        torch.empty(0, device=DEVICE, dtype=torch.int32),
        *_zero_bias_state(num_reqs=1),
    )

    # Mismatched logit_bias_token_ids vs logit_bias shapes raise ValueError.
    lg = torch.zeros((1, vocab_size), device=DEVICE, dtype=torch.float32)
    na, al, nb, bi, _, ml, ns, rs, st = _zero_bias_state(num_reqs=1, bias_w=4)
    bad_bv = torch.zeros((1, 8), device=DEVICE, dtype=torch.float32)
    with pytest.raises(ValueError, match="identical shapes"):
        apply_logit_bias(
            lg,
            torch.zeros(1, device=DEVICE, dtype=torch.int32),
            torch.zeros(1, device=DEVICE, dtype=torch.int32),
            na,
            al,
            nb,
            bi,
            bad_bv,
            ml,
            ns,
            rs,
            st,
        )
