# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash IndexPool on ROCm: the fused query and pool kernels against the
eager chain."""

import pytest
import torch
import torch.nn.functional as F

from tests.kernels.test_hy_v4_flash_kernels import (
    _ROPE,
    _capture,
    _fwht_quantize_reference,
    _hadamard,
)
from tests.models.hy_v4_flash.test_rocm_modules import (
    _STEPS,
    _assert_indexer_rows,
    _assert_pool_matches_reference,
    _IndexerHarness,
    requires_rocm_indexpool,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

DEVICE = "cuda"
_DIM, _RATIO, _PAGE = 128, 4, 64


@pytest.fixture(autouse=True)
def _seed():
    set_random_seed(0)


def _module_inverse():
    """The indexer's `rope_inverse` buffer: built on the CPU, then moved."""
    from vllm.models.hy_v4_flash.amd.indexpool_ops import rope_inverse_frequencies

    return rope_inverse_frequencies(64, _ROPE).to(DEVICE)


def _rotate(x, positions, inverse):
    """Eager interleaved MRoPE of the last 64 lanes with a given frequency table."""
    if positions.ndim == 1:
        frequency = positions.float()[:, None] * inverse
    else:
        planes = positions.float()[:, :, None] * inverse
        lanes = torch.arange(32, device=x.device)
        frequency = torch.where((lanes % 3 == 1) & (lanes < 30), planes[1], planes[0])
        frequency = torch.where((lanes % 3 == 2) & (lanes < 30), planes[2], frequency)
    nope, pe = x.split((64, 64), dim=-1)
    pe = pe.reshape(*pe.shape[:-1], 32, 2).transpose(-2, -1).reshape(pe.shape)
    frequency = torch.cat((frequency, frequency), -1)
    if pe.ndim == 3:
        frequency = frequency[:, None]
    left, right = pe.float().chunk(2, dim=-1)
    rotated = (
        pe.float() * frequency.cos() + torch.cat((-right, left), -1) * frequency.sin()
    )
    return torch.cat((nope, rotated.to(x.dtype)), dim=-1)


def _positions(count, three_axis):
    # Large coordinates: a one-ulp change of a rotary frequency moves the angle.
    shape = (3, count) if three_axis else (count,)
    return torch.randint(0, 24576, shape, device=DEVICE)


@requires_rocm_indexpool
@pytest.mark.parametrize("tokens", [1, 37, 300])
@pytest.mark.parametrize("heads", [16, 4], ids=["h16", "h4-padded"])
@pytest.mark.parametrize("three_axis", [True, False], ids=["mrope", "1d"])
def test_quantize_query_matches_eager_chain(tokens, heads, three_axis):
    """FP8 query codes and scale-folded head weights are bitwise those of the
    eager rotate, FWHT and quantize chain, for queries sliced out of a padded
    batch; padded heads are zero; the codes round the orthonormal Hadamard
    transform of the rotated query to within half an e4m3 ulp."""
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import quantize_query

    padding, padded = 5, 16
    magnitude = 10 ** (torch.rand(tokens + padding, 1, device=DEVICE) * 6 - 3)
    data = torch.randn(tokens + padding, heads * _DIM, device=DEVICE) * magnitude
    if tokens > 1:
        data[0] = 0
        data[1, 5] = 3e4
    projection = data.bfloat16()
    head_weights = torch.randn(tokens + padding, heads, device=DEVICE).bfloat16()
    positions = _positions(tokens + padding, three_axis)
    inverse = _module_inverse()

    quant, weights = quantize_query(
        projection[:tokens].view(tokens, heads, _DIM),
        head_weights[:tokens],
        positions[..., :tokens],
        _ROPE,
        padded,
        inverse,
    )

    rotated = _rotate(
        projection[:tokens].reshape(tokens, heads, _DIM),
        positions[..., :tokens],
        inverse,
    ).reshape(-1, _DIM)
    expected_quant, scale = _fwht_quantize_reference(rotated)
    expected_weights = head_weights[:tokens].float() * (heads**-0.5 * _DIM**-0.5)
    expected_weights = expected_weights * scale.reshape(tokens, heads)
    assert quant.shape == (tokens, padded, _DIM)
    assert quant.dtype == current_platform.fp8_dtype()
    assert torch.equal(
        quant[:, :heads].reshape(-1, _DIM).view(torch.uint8),
        expected_quant.view(torch.uint8),
    )
    assert torch.equal(weights[:, :heads], expected_weights)
    assert not bool(quant[:, heads:].view(torch.uint8).any())
    assert not bool(weights[:, heads:].any())

    exact = rotated.double() @ _hadamard(_DIM, DEVICE) * _DIM**-0.5
    scale = scale.double()[:, None]
    error = (quant[:, :heads].reshape(-1, _DIM).double() * scale - exact).abs()
    assert bool((error <= (2**-4 + 1e-5) * exact.abs() + 2**-10 * scale).all())


def _pool_inputs(slots, three_axis):
    blocks, owners_count, columns = 64, 4, 16
    active = torch.rand(slots, device=DEVICE) > 0.2
    groups = torch.randperm(_PAGE * columns, device=DEVICE)[:slots]
    return {
        "raw": torch.randn(slots, _RATIO, _DIM, device=DEVICE).bfloat16(),
        "positions": _positions(slots, three_axis),
        "table": torch.randperm(blocks, device=DEVICE)
        .int()
        .reshape(owners_count, columns),
        "owners": torch.randint(0, owners_count, (slots,), device=DEVICE).int(),
        # Inactive slots may name groups past the table; they must not be written.
        "groups": torch.where(active, groups, groups + _PAGE * columns),
        "active": active,
        "cache": torch.randint(
            0, 256, (blocks, _PAGE, _DIM + 4), dtype=torch.uint8, device=DEVICE
        ),
    }


@requires_rocm_indexpool
@pytest.mark.parametrize("slots", [0, 1, 29])
@pytest.mark.parametrize("three_axis", [True, False], ids=["mrope", "1d"])
def test_pool_quantize_write_matches_eager_chain(slots, three_axis):
    """Active slots land as the eager chain's 128 FP8 bytes at `row * 128` and
    its 4-byte FP32 scale after the page's code rows, bitwise; inactive slots
    and every other byte of the pool stay untouched."""
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import pool_quantize_write

    state = _pool_inputs(slots, three_axis)
    value_weight, gate_weight = torch.randn(2, _DIM, _DIM, device=DEVICE) * 0.1
    ape = torch.randn(_RATIO, _DIM, device=DEVICE)
    norm_weight = torch.rand(_DIM, device=DEVICE) + 0.5
    inverse = _module_inverse()
    raw = state["raw"].float()
    values, gates = F.linear(raw, value_weight), F.linear(raw, gate_weight)

    expected = state["cache"].clone()
    probabilities = (gates + ape).softmax(1)
    pooled = F.rms_norm((values * probabilities).sum(1), (_DIM,), norm_weight, 1e-5)
    quant, scale = _fwht_quantize_reference(
        _rotate(pooled.bfloat16(), state["positions"], inverse)
    )
    for slot in state["active"].nonzero().flatten().tolist():
        group = int(state["groups"][slot])
        flat = expected[int(state["table"][state["owners"][slot], group // _PAGE])]
        flat = flat.view(-1)
        row = group % _PAGE
        flat[row * _DIM : (row + 1) * _DIM] = quant[slot].view(torch.uint8)
        flat[_PAGE * _DIM + row * 4 : _PAGE * _DIM + (row + 1) * 4] = scale[
            slot : slot + 1
        ].view(torch.uint8)

    pool_quantize_write(
        torch.cat((values, gates), -1),
        ape,
        norm_weight,
        1e-5,
        state["positions"],
        _ROPE,
        state["cache"],
        state["table"],
        state["owners"],
        state["groups"],
        state["active"],
        False,
        inverse,
    )
    torch.testing.assert_close(state["cache"], expected, rtol=0, atol=0)


@requires_rocm_indexpool
def test_pool_quantize_write_compiles_once():
    """The slot count and position stride follow the prefill length: a new
    value, 1 and multiples of 16 included, must not compile a new variant."""
    from vllm.models.hy_v4_flash.nvidia import indexpool_ops

    kernel = indexpool_ops._pool_quantize_write_kernel
    ape = torch.randn(_RATIO, _DIM, device=DEVICE)
    norm_weight = torch.ones(_DIM, device=DEVICE)
    inverse = _module_inverse()
    variants = []
    for slots in (29, 1, 16, 255, 256):
        state = _pool_inputs(slots, three_axis=True)
        indexpool_ops.pool_quantize_write(
            torch.randn(slots, _RATIO, 2 * _DIM, device=DEVICE),
            ape,
            norm_weight,
            1e-5,
            state["positions"],
            _ROPE,
            state["cache"],
            state["table"],
            state["owners"],
            state["groups"],
            state["active"],
            False,
            inverse,
        )
        variants.append(sum(len(cache[0]) for cache in kernel.device_caches.values()))
    assert len(set(variants)) == 1, variants


@requires_rocm_indexpool
def test_pool_write_replays_under_cuda_graph():
    """The ROCm IndexPool write path (prepare, project, pool-quantize-write,
    retain tails) captured for a decode batch replays new inputs bitwise
    equal to eager execution."""
    from vllm.models.hy_v4_flash.amd.indexpool_prepare import (
        prepare_groups,
        write_tails,
    )
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import pool_quantize_write

    batch, padding = 6, 2
    value_weight, gate_weight = torch.randn(2, _DIM, _DIM, device=DEVICE) * 0.1
    ape = torch.randn(_RATIO, _DIM, device=DEVICE)
    norm_weight = torch.rand(_DIM, device=DEVICE) + 0.5
    inverse = _module_inverse()
    pool_table = torch.randperm(64).int().reshape(batch + 2, 8)[:batch].to(DEVICE)
    tail_table = torch.randperm(batch).int()[:, None].to(DEVICE)

    def inputs():
        lengths = torch.randint(1, 8 * _PAGE * _RATIO, (batch,)).int()
        # Several requests complete a group on this decode step.
        lengths[:3] = torch.tensor([4, 8, 4 * 37])
        return {
            "keys": torch.randn(batch + padding, _DIM, device=DEVICE).bfloat16(),
            "positions": torch.randint(0, 2**20, (3, batch + padding), device=DEVICE),
            "lengths": lengths.to(DEVICE),
            "cache": torch.randint(0, 256, (64, _PAGE, _DIM + 4), dtype=torch.uint8).to(
                DEVICE
            ),
            "tail": torch.randn(batch, _RATIO * 2, _DIM + 3, device=DEVICE),
        }

    def step(state):
        starts = torch.arange(batch + 1, device=DEVICE, dtype=torch.int32)
        raw, coordinates, owners, groups, group_live, *_ = prepare_groups(
            state["keys"],
            state["positions"],
            state["tail"],
            tail_table,
            starts,
            state["lengths"],
            batch,
            _RATIO,
        )
        raw = raw.float()
        pool_quantize_write(
            torch.cat((F.linear(raw, value_weight), F.linear(raw, gate_weight)), -1),
            ape,
            norm_weight,
            1e-5,
            coordinates,
            _ROPE,
            state["cache"],
            pool_table,
            owners,
            groups,
            group_live,
            False,
            inverse,
        )
        write_tails(
            state["keys"],
            state["positions"],
            state["tail"],
            tail_table,
            starts,
            state["lengths"],
        )

    static = inputs()
    graph, _ = _capture(lambda: step(static))
    for _ in range(2):
        fresh = inputs()
        for name, tensor in fresh.items():
            static[name].copy_(tensor)
        graph.replay()
        step(fresh)
        torch.accelerator.synchronize()
        assert torch.equal(static["cache"], fresh["cache"])
        assert torch.equal(static["tail"], fresh["tail"])


@requires_rocm_indexpool
def test_compressed_indexer_eager_chain_matches_reference(
    dist_init, default_vllm_config, workspace_init
):
    """With the fused kernels off, as on GPUs other than gfx942 and gfx950,
    the indexer selects the reference top groups and leaves reference FP8 keys
    in the pool over the same multi-step batches."""
    harness = _IndexerHarness(4, group_topk=6, three_axis=True)
    assert harness.module.fused
    harness.module.fused = False
    for chunks in _STEPS:
        rows = sum(end - start for _, start, end in chunks) + 5
        _assert_indexer_rows(harness, harness.run(chunks, rows), chunks)
    for request, _, end in _STEPS[-1]:
        _assert_pool_matches_reference(harness, request, end // _RATIO)
