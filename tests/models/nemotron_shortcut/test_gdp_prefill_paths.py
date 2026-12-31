# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GDP prefill's fused and overlapped paths give the bits of the kernels
they replace: the one-launch front end against the conv, split-norm and gates
kernels; the split-norm against the copies and l2norm launches; PDL launches
against plain ones; the split prefill's gather and scatter against
index_select / index_copy_; and the mixed-step fork against the serial order.
FlashInfer's one-kernel conv + split-norm is not bit-identical and
is compared within a tolerance."""

import pytest
import torch

from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.models.nemotron_shortcut.nvidia import (
    gdp_front,
    gdp_pdl,
    gdp_splitgather,
    mixfork,
)
from vllm.models.nemotron_shortcut.nvidia.gdp import plan_gdp_checkpoint_split
from vllm.models.nemotron_shortcut.nvidia.gdp_splitnorm import split_heads_l2norm
from vllm.models.nemotron_shortcut.nvidia.mixed_fast import gdp_gates
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")

HEADS, NH = 4, 3  # GDP heads on this rank, Householder steps
NV, NK, NQ = NH * HEADS, NH * HEADS, HEADS  # 64-wide value, 128-wide key / query heads
CONV_DIM = NV * 64 + (NK + NQ) * 128
STATE_LEN = 3 + 7  # conv state positions: the conv's 3 and 7 draft tokens


def _bits_equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    return x.shape == y.shape and torch.equal(
        x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
    )


def _rows(num_tokens: int, width: int, device, scale: float = 1.0) -> torch.Tensor:
    # Rows of a wider buffer, as the projection's slices are.
    buf = torch.randn(num_tokens, width + 136, device=device) * scale
    return buf.to(torch.bfloat16)[:, 64 : 64 + width]


@pytest.mark.parametrize(
    "lengths,strided,aligned_stride,offsets",
    [
        ((5,), False, False, None),
        ((64, 1, 130), False, False, None),
        ((200, 3), False, False, None),
        ((1, 2, 63, 64, 65, 193), False, False, None),
        # Exercise the last lane of the parallel chunk lookup and tile tails.
        ((1, 2, 64, 65) * 16, False, False, None),
        ((200, 3), True, False, None),
        ((64, 1, 130), False, True, (10, 0, 65)),
    ],
)
@pytest.mark.parametrize("pdl", [False, True])
def test_front_matches_the_three_kernels(
    lengths, strided, aligned_stride, offsets, pdl
):
    """The fused front end's value / key / query, g / beta and conv state
    windows equal causal_conv1d_fn -> split_heads_l2norm -> gdp_gates."""
    if pdl and not current_platform.is_arch_support_pdl():
        pytest.skip("needs PDL")
    device = torch.device(current_platform.device_type)
    torch.manual_seed(len(lengths))
    num_tokens, nseq = sum(lengths), len(lengths)
    x = _rows(num_tokens, CONV_DIM, device)
    if aligned_stride:
        # Async copies need a row stride divisible by 16.
        # The projection slice above is a multiple of 8 only.
        x = x.contiguous()
    weight = (torch.randn(CONV_DIM, 4, device=device) * 0.5).to(torch.bfloat16)
    # Conv state slots [slots, dim, kernel - 1 + draft tokens]; slot 0 is null.
    conv_state = torch.randn(nseq + 2, CONV_DIM, 5, device=device).to(torch.bfloat16)
    cache_indices = torch.arange(1, nseq + 1, device=device, dtype=torch.int32)
    if strided:
        # With no speculative decodes the slots can be a block table column.
        table = cache_indices.new_zeros(nseq, 5)
        table[:, 1] = cache_indices
        cache_indices = table[:, 1]
    has_initial_state = torch.arange(nseq, device=device) % 2 == 0
    starts = torch.tensor([0, *lengths]).cumsum(0)
    query_start_loc = starts.to(device=device, dtype=torch.int32)
    nums8 = torch.tensor([-(-n // 8) for n in lengths])
    a = _rows(num_tokens, HEADS, device, scale=4)
    b = _rows(num_tokens, NH * HEADS, device, scale=3)
    dt_bias = torch.randn(HEADS, device=device)
    neg_exp_a = -torch.randn(HEADS, device=device).exp()

    expected_state = conv_state.clone()
    conv = causal_conv1d_fn(
        x.transpose(0, 1),
        weight,
        None,
        activation="silu",
        conv_states=expected_state,
        has_initial_state=has_initial_state,
        cache_indices=cache_indices,
        query_start_loc=query_start_loc,
    ).transpose(0, 1)
    expected = split_heads_l2norm(conv, NV, NK, NQ)
    gates = gdp_gates(a, b, dt_bias, neg_exp_a, NH)
    assert expected is not None and gates is not None
    operands = (*expected, *gates)
    phase_rows = None
    num_phase_rows = 0
    valid_rows = [slice(None)]
    if offsets is not None:
        split = plan_gdp_checkpoint_split(list(offsets), list(lengths), device)
        assert split is not None and split.tokens is not None
        phase_rows = split.phase_rows
        num_phase_rows = split.num_phase_rows
        n1 = split.num_tokens_1
        gathered = gdp_splitgather.gather(split.tokens, n1, operands)
        assert phase_rows is not None and gathered is not None
        operands = gathered
        # The gap between phases is uninitialized.
        valid_rows = [slice(n1), slice(gdp_splitgather.padded_n1(n1), None)]
    got = gdp_front.front(
        x,
        weight,
        conv_state,
        cache_indices,
        has_initial_state,
        query_start_loc,
        nums8,
        a,
        b,
        dt_bias,
        neg_exp_a,
        NV,
        NK,
        NQ,
        NH,
        pdl=pdl,
        phase_rows=phase_rows,
        num_phase_rows=num_phase_rows,
    )
    assert got is not None
    for name, actual, want in zip(
        ("value", "key", "query", "g", "beta"), got, operands
    ):
        assert actual.shape == want.shape, name
        for rows in valid_rows:
            assert _bits_equal(actual[rows], want[rows]), name
    assert _bits_equal(conv_state, expected_state)


@pytest.mark.parametrize("num_tokens", [1, 33, 300])
def test_split_norm_matches_l2norm(num_tokens):
    """The split-norm kernel's value / key / query equal the value copy and
    the l2norm_fwd launch over the key and query rows that it replaces."""
    device = torch.device(current_platform.device_type)
    torch.manual_seed(num_tokens)
    x = _rows(num_tokens, CONV_DIM, device)
    got = split_heads_l2norm(x, NV, NK, NQ)
    assert got is not None
    value, key, query = x.split([NV * 64, NK * 128, NQ * 128], dim=-1)
    expected = (
        value.contiguous(),
        l2norm_fwd(key.contiguous().view(-1, 128)),
        l2norm_fwd(query.contiguous().view(-1, 128)),
    )
    for name, actual, want in zip(("value", "key", "query"), got, expected):
        assert _bits_equal(actual, want.view(actual.shape)), name


# The GDP layer shape FlashInfer's conv + split-norm kernel is built for: value
# (64 wide), key and query (128 wide) heads, and the in_proj row width.
CONV_HEADS = (120, 120, 40)
CONV_CHANNELS = 120 * 64 + 160 * 128
CONV_ROW = 40 * 64 + CONV_CHANNELS + 4 * 40


def _conv_l2norm(*operands):
    from flashinfer.cake_gdp import cake_gdp_prefill_conv_l2norm

    return cake_gdp_prefill_conv_l2norm(*operands, null_slot=NULL_BLOCK_ID)


def _conv_l2norm_case(lengths, dim_first, column, seed=0):
    """(pages, operands) of the FlashInfer conv + split-norm on the mixer's layouts:
    the conv slice of in_proj rows, the conv state of page-strided slots
    ([slots, dim, STATE_LEN] as the mixer views either layout) and a
    block-table column of slots. Empty sequences sit on the pad slot."""
    device = torch.device(current_platform.device_type)
    torch.manual_seed(seed)
    dim, stride = CONV_CHANNELS, CONV_ROW
    num_tokens, nseq = sum(lengths), len(lengths)
    rows = torch.randn(num_tokens, stride, device=device).to(torch.bfloat16)
    x = rows[:, column : column + dim]
    weight = (torch.randn(dim, 4, device=device) * 0.5).to(torch.bfloat16)
    # Each page holds the conv state and then the temporal state.
    num_slots, size = nseq + 4, dim * STATE_LEN
    pages = torch.randn(num_slots, size + 4096, device=device).to(torch.bfloat16)
    if dim_first:
        conv_state = pages[:, :size].view(num_slots, dim, STATE_LEN)
    else:
        conv_state = pages[:, :size].view(num_slots, STATE_LEN, dim).transpose(1, 2)
    table = torch.zeros(nseq, 3, dtype=torch.int32, device=device)
    table[:, 1] = torch.randperm(num_slots - 1, device=device)[:nseq] + 1
    table[torch.tensor(lengths, device=device) == 0, 1] = PAD_SLOT_ID
    has_initial_state = torch.rand(nseq, device=device) < 0.5
    starts = torch.tensor([0, *lengths]).cumsum(0)
    query_start_loc = starts.to(device=device, dtype=torch.int32)
    tables = (table[:, 1], has_initial_state, query_start_loc)
    return pages, (x, weight, conv_state, *tables)


def _conv_split_norm(x, weight, conv_state, cache_indices, has_initial_state, qsl):
    conv = causal_conv1d_fn(
        x.transpose(0, 1),
        weight,
        None,
        activation="silu",
        conv_states=conv_state,
        has_initial_state=has_initial_state,
        cache_indices=cache_indices,
        query_start_loc=qsl,
    ).transpose(0, 1)
    expected = split_heads_l2norm(conv, *CONV_HEADS)
    assert expected is not None
    return expected


def _exact_conv_split_norm(
    x, weight, conv_state, cache_indices, has_initial_state, qsl
):
    """The conv, SiLU and q/k L2 norm in FP64 from the same BF16 operands."""
    value, key, query = (
        torch.zeros(x.size(0), n, w, dtype=torch.float64, device=x.device)
        for n, w in zip(CONV_HEADS, (64, 128, 128))
    )
    starts = qsl.tolist()
    for i, (start, end) in enumerate(zip(starts, starts[1:])):
        if start == end:
            continue
        history = conv_state[cache_indices[i], :, :3].double()
        if not has_initial_state[i]:
            history = torch.zeros_like(history)
        seq = torch.cat([history, x[start:end].double().T], dim=1)
        conv = torch.nn.functional.conv1d(
            seq[None], weight.double()[:, None], groups=seq.size(0)
        )[0].T
        v, k, q = torch.nn.functional.silu(conv).split(
            [value[0].numel(), key[0].numel(), query[0].numel()], dim=1
        )
        value[start:end] = v.view(-1, *value.shape[1:])
        for out, heads in ((key, k), (query, q)):
            heads = heads.view(-1, *out.shape[1:])
            norm = torch.rsqrt(heads.square().sum(-1, keepdim=True) + 1e-6)
            out[start:end] = heads * norm
    return value, key, query


def _assert_within_bf16_rounding(actual: torch.Tensor, exact: torch.Tensor) -> None:
    # Every element, so a single wrong head or token fails. Key and query are
    # rounded to BF16 before the norm and on output, up to 2^-7 of the head's
    # largest value together; allow 2^-6.
    actual = actual.double()
    assert actual.shape == exact.shape
    tol = exact.abs().amax(-1, keepdim=True) * 2**-6
    assert bool(((actual - exact).abs() <= tol).all())


def _conv_l2norm_supported() -> bool:
    if not current_platform.is_cuda():
        return False
    from flashinfer.cake_gdp import is_cake_gdp_prefill_conv_l2norm_supported

    return is_cake_gdp_prefill_conv_l2norm_supported(
        torch.device("cuda"), CONV_HEADS, 64, 128, 4, CONV_ROW, torch.bfloat16
    )


needs_conv_l2norm = pytest.mark.skipif(
    not _conv_l2norm_supported(), reason="needs SM100 or SM103"
)


@needs_conv_l2norm
@pytest.mark.parametrize(
    "lengths",
    [
        (1,),
        (3,),
        (37,),
        (160,),
        (161,),
        (448,),
        (449,),
        (2176,),
        (8192,),
        (544,) * 4,
        (1, 2, 3, 4, 5, 100),
        (3000, 5, 1, 2000, 2, 64),
        (64,) * 40,
        (0, 5, 0, 700),
    ],
)
@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize("column", [0, 2560])
def test_conv_l2norm_matches_conv_and_split_norm(lengths, dim_first, column):
    """The CAKE kernels' value / key / query are within 2^-6 of each head's
    largest value of the exact form, element by element (BF16 rounding before
    and after the norm, tanh-form SiLU, approximate rsqrt) over each kernel's
    token range, with the conv slice at its row's start or
    past the gate. The conv states equal theirs bit for bit: positions past
    the first 3, the rest of each page and the slots of other or empty
    sequences are untouched."""
    pages, operands = _conv_l2norm_case(lengths, dim_first, column, seed=sum(lengths))
    x, weight, conv_state, *tables = operands
    before = pages.clone()
    expected_state = conv_state.clone()
    exact = _exact_conv_split_norm(x, weight, conv_state, *tables)
    _conv_split_norm(x, weight, expected_state, *tables)
    got = _conv_l2norm(*operands)
    for actual, want in zip(got, exact, strict=True):
        _assert_within_bf16_rounding(actual, want)
    assert _bits_equal(conv_state, expected_state)
    size = CONV_CHANNELS * STATE_LEN
    assert _bits_equal(pages[:, size:], before[:, size:])
    # `before` is laid out as `pages`, so the state view carries over.
    before_state = before.as_strided(conv_state.shape, conv_state.stride())
    assert _bits_equal(conv_state[..., 3:], before_state[..., 3:])


@needs_conv_l2norm
def test_conv_l2norm_skips_the_null_slot():
    """A sequence on the null block (padding) leaves that slot alone, as
    causal_conv1d_fn does, and the other sequences are unaffected."""
    _, operands = _conv_l2norm_case((50, 60), dim_first=False, column=2560)
    x, weight, conv_state, cache_indices, *tables = operands
    cache_indices[0] = NULL_BLOCK_ID
    expected_state = conv_state.clone()
    exact = _exact_conv_split_norm(x, weight, conv_state, cache_indices, *tables)
    _conv_split_norm(x, weight, expected_state, cache_indices, *tables)
    got = _conv_l2norm(*operands)
    # causal_conv1d_fn leaves a null-slot sequence's rows unwritten.
    for actual, want in zip(got, exact, strict=True):
        _assert_within_bf16_rounding(actual[50:], want[50:])
    assert _bits_equal(conv_state, expected_state)


@needs_conv_l2norm
def test_conv_l2norm_keeps_a_cancelling_residual():
    """Conv products that cancel once rounded to BF16 leave an FP32 residual,
    which the L2 norm scales to a unit-length key head, as in the exact form."""
    _, operands = _conv_l2norm_case((1, 300), dim_first=False, column=0)
    x, weight, conv_state, cache_indices, has_initial_state, _ = operands
    first_key = CONV_HEADS[0] * 64
    head = slice(first_key, first_key + 128)
    # 64 (1 + 2^-6) - (1 + 2^-7) * 64 (1 + 2^-7) = -2^-8 exactly, but each
    # product rounded to BF16 is 64 (1 + 2^-6).
    weight[head] = torch.tensor([0.0, 0.0, -(1 + 2**-7), 1.0]).to(weight)
    conv_state[cache_indices[0], head, 2] = 64 * (1 + 2**-7)
    x[0, head] = 64 * (1 + 2**-6)
    has_initial_state[0] = True
    exact = _exact_conv_split_norm(x, weight, conv_state, *operands[3:])
    got = _conv_l2norm(*operands)
    for actual, want in zip(got, exact, strict=True):
        _assert_within_bf16_rounding(actual, want)
    key = got[1][0, 0].double()
    assert abs(key.norm().item() - 1) < 1e-2


def test_pdl_launches_follow_the_platform():
    """PDL launches are on exactly where the platform supports PDL: decided
    once from the GPU, with no probe launch."""
    assert gdp_pdl.supported() == current_platform.is_arch_support_pdl()
    assert gdp_front.platform_pdl() == current_platform.is_arch_support_pdl()


@pytest.fixture
def pdl_supported():
    if not gdp_pdl.supported():
        pytest.skip("needs PDL (Hopper or newer)")


@pytest.mark.parametrize("num_rows", [1, 37])
@pytest.mark.parametrize("stride", [1, 3])
def test_pdl_row_copies_match_indexing(pdl_supported, num_rows, stride):
    """The state gather (with the zero fill) and scatter as one PDL launch
    each equal PyTorch's indexing."""
    device = torch.device(current_platform.device_type)
    torch.manual_seed(num_rows)
    pool = torch.randn(64, HEADS, 64, 128, device=device)
    index = torch.randperm(63, device=device, dtype=torch.int32)[:num_rows]
    index[0] = -1
    index = index.repeat_interleave(stride)[stride - 1 :: stride]
    keep = torch.rand(num_rows, device=device) < 0.6
    gathered = gdp_pdl.gather_rows(pool, index, keep)
    expected = pool[index.long()].masked_fill(~keep[:, None, None, None], 0)
    assert gathered is not None and _bits_equal(gathered, expected)
    rows = torch.randn(num_rows, HEADS, 64, 128, device=device)
    expected_pool = pool.clone()
    expected_pool[index.long()] = rows
    assert gdp_pdl.scatter_rows(pool, index, rows)
    assert _bits_equal(pool, expected_pool)


@pytest.mark.parametrize("num_tokens", [1, 33, 300])
def test_pdl_launches_match_plain_launches(pdl_supported, num_tokens):
    """The split-norm and gates kernels launched with PDL give the bits of
    their plain launches."""
    device = torch.device(current_platform.device_type)
    torch.manual_seed(num_tokens)
    x = _rows(num_tokens, CONV_DIM, device)
    plain = split_heads_l2norm(x, NV, NK, NQ)
    overlapped = split_heads_l2norm(x, NV, NK, NQ, pdl=True)
    assert plain is not None and overlapped is not None
    assert all(_bits_equal(p, o) for p, o in zip(plain, overlapped))
    a = _rows(num_tokens, HEADS, device, scale=4)
    b = _rows(num_tokens, NH * HEADS, device, scale=3)
    dt_bias = torch.randn(HEADS, device=device)
    neg_exp_a = -torch.randn(HEADS, device=device).exp()
    plain_gates = gdp_gates(a, b, dt_bias, neg_exp_a, NH)
    pdl_gates = gdp_gates(a, b, dt_bias, neg_exp_a, NH, pdl=True)
    assert plain_gates is not None and pdl_gates is not None
    assert all(_bits_equal(p, o) for p, o in zip(plain_gates, pdl_gates))


@pytest.mark.parametrize("pdl", [False, True])
def test_split_gather_matches_index_select(pdl):
    """Both phases' rows of the five prefill operands in one launch, phase 2
    from a 64-row multiple, and the phase-ordered output scattered back."""
    if pdl and not gdp_pdl.supported():
        pytest.skip("needs PDL (Hopper or newer)")
    device = torch.device(current_platform.device_type)
    torch.manual_seed(5)
    num_tokens, n1 = 150, 70
    tokens = torch.randperm(num_tokens, device=device)
    tensors = (
        torch.randn(num_tokens, HEADS, 128, device=device).to(torch.bfloat16),
        torch.randn(num_tokens, NH, HEADS, 128, device=device).to(torch.bfloat16),
        torch.randn(num_tokens, NH, HEADS, 64, device=device).to(torch.bfloat16),
        torch.rand(num_tokens, HEADS, device=device),
        torch.rand(num_tokens, NH, HEADS, device=device),
    )
    gathered = gdp_splitgather.gather(tokens, n1, tensors, pdl=pdl)
    assert gathered is not None
    n1p = gdp_splitgather.padded_n1(n1)
    assert n1p % 64 == 0 and n1p >= n1
    for got, t in zip(gathered, tensors):
        assert _bits_equal(got[:n1], t.index_select(0, tokens[:n1]))
        assert _bits_equal(got[n1p:], t.index_select(0, tokens[n1:]))
    phase_ordered = gathered[2]
    out = torch.zeros_like(tensors[2])
    assert gdp_splitgather.scatter(tokens, n1, phase_ordered, out, pdl=pdl)
    expected = torch.zeros_like(out)
    expected.index_copy_(0, tokens[:n1], phase_ordered[:n1])
    expected.index_copy_(0, tokens[n1:], phase_ordered[n1p:])
    assert _bits_equal(out, expected) and _bits_equal(out, tensors[2])


def test_fork_matches_serial_order():
    """The verify and prefill branches on two streams give what they give one
    after the other, eagerly and in a captured graph; the join orders every
    later read after both."""
    device = torch.device(current_platform.device_type)
    torch.manual_seed(11)
    x = torch.randn(512, 256, device=device)
    y = torch.randn(2048, 128, device=device)

    def decode():
        return (x * 2 + 1).sin().cumsum(0)

    def prefill():
        return torch.tanh(y.exp() - 1).cumsum(1).cumsum(0)

    serial = (decode(), prefill())
    forked = mixfork.run_pair(decode, prefill, device)
    assert all(_bits_equal(s, f) for s, f in zip(serial, forked))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured: tuple[torch.Tensor, torch.Tensor] = mixfork.run_pair(
            decode, prefill, device
        )
        total = captured[0].sum() + captured[1].sum()
    graph.replay()
    torch.accelerator.synchronize()
    assert all(_bits_equal(s, c) for s, c in zip(serial, captured))
    assert torch.equal(total, serial[0].sum() + serial[1].sum())


def test_checkpoint_split_shared_by_interleaved_groups():
    """Interleaved groups reuse a split only for matching checkpoint layouts."""
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )
    from vllm.models.nemotron_shortcut.nvidia import gdp

    device = torch.device(current_platform.device_type)

    def checkpoint(offset: int) -> MambaPrefillCheckpointMetadata:
        offsets = [0, offset, 0]
        return MambaPrefillCheckpointMetadata(
            torch.tensor(offsets, dtype=torch.int32, device=device),
            torch.tensor([0, 1, 0], dtype=torch.int32, device=device),
            offsets=offsets,
            query_lens=[100, 200, 30],
        )

    group = checkpoint(64)
    first = gdp._gdp_checkpoint_split(group, device)
    assert first is not None
    assert gdp._gdp_checkpoint_split(checkpoint(64), device) is first
    other = gdp._gdp_checkpoint_split(checkpoint(128), device)
    assert other is not None and other is not first
    assert gdp._gdp_checkpoint_split(group, device) is first
    assert other.cu_seqlens_1.tolist() == [0, 100, 228, 258]
    assert first.cu_seqlens_1.tolist() == [0, 100, 164, 194]
