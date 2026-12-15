# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's fused DSpark draft head on 8 ranks against the vocabulary-sharded
Markov loop it replaces (`MuseSparkFusedMarkov` with a vocabulary shard).

Weights and hidden states are small multiples of powers of two, so the lm_head
and bias GEMMs are exact in fp32 whatever their accumulation order: the base
logits and biases are the loop's bits, the drafted tokens must be equal on every
rank, and the cached logits within one ulp (the fp32 tanh)."""

from functools import partial

import pytest
import torch

from vllm.models.muse_spark.amd.ops.fused_draft_head import _exchange
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from ..models.test_muse_spark_rocm_fused_markov_sampling import (
    MAX_REQS,
    N_SPEC,
    SOFT_CAP,
    VOCAB,
    _assert_within_one_ulp,
    _speculator,
)
from ..utils import multi_gpu_test
from .eplb_utils import distributed_run, set_env_vars_and_device

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Muse Spark ROCm kernels"
)

WORLD = 8
HIDDEN = 512
# lm_head columns a rank (a multiple of 64, as the vocab-parallel lm_head pads);
# the last rank's shard is partly padding.
WIDTH = 576
TEMPS = [0.0, 0.7, 1.0]


@triton.jit
def _exchange_launch(
    keys_ptr, tokens_ptr, slot_ptr, count_ptr, epoch_ptr, mbox_ptr, peers_ptr,
    health_ptr, vocab, NSPEC: tl.constexpr, R: tl.constexpr,
):  # fmt: skip
    """The fused head's step exchanges on one rank of one program."""
    epoch = tl.load(epoch_ptr, volatile=True)
    rr = tl.arange(0, 2)
    for i in tl.static_range(NSPEC):
        keys = tl.load(keys_ptr + i * 2 + rr)
        t = _exchange(
            keys, rr, rr < R, i, epoch, slot_ptr, count_ptr, epoch_ptr, mbox_ptr,
            peers_ptr, health_ptr, 0, vocab, 1, NSPEC, R, 1,
        )  # fmt: skip
        tl.store(tokens_ptr + rr * NSPEC + i, t, mask=rr < R)


# From a fresh epoch, where epoch * N_SPEC crosses 2^14, and across the epoch wrap.
@pytest.mark.parametrize("first_epoch", [0, (1 << 14) // N_SPEC - 1, 0x3FFF - 3])
def test_mailbox_words_change_every_launch(first_epoch):
    """Each launch, at 1 or 2 requests, rewrites every mailbox word it can poll
    with a non-zero tag that the word did not hold before: a poll never takes a
    word nobody wrote or one left from an earlier launch. Each request's tokens
    are the winners of its keys."""
    dev = "cuda"
    mbox = torch.zeros(N_SPEC * 2, dtype=torch.uint64, device=dev)
    peers = torch.tensor([mbox.data_ptr()], dtype=torch.int64, device=dev)
    slot = torch.zeros(N_SPEC * 2 * 16, dtype=torch.uint64, device=dev)
    count = torch.zeros(N_SPEC * 32, dtype=torch.int32, device=dev)
    epoch = torch.full((4,), first_epoch, dtype=torch.int32, device=dev)
    health = torch.zeros(8, dtype=torch.int32, device=dev)
    tokens = torch.empty(2, N_SPEC, dtype=torch.int64, device=dev)
    g = torch.Generator(device=dev).manual_seed(0)
    tags = torch.zeros_like(mbox, dtype=torch.int64)
    for num_reqs in (1, 2, 1, 1, 2, 2, 1):
        want = torch.randint(0, VOCAB, (N_SPEC, 2), generator=g, device=dev)
        # (score, complement of the token id) as the head packs them
        keys = (
            torch.randint(1, 1 << 30, want.shape, generator=g, device=dev) << 32
        ) | (0xFFFFFFFF - want)
        _exchange_launch[(1,)](
            keys.view(torch.uint64), tokens, slot, count, epoch, mbox, peers, health,
            VOCAB, NSPEC=N_SPEC, R=num_reqs,
        )  # fmt: skip
        assert torch.equal(tokens[:num_reqs], want.t()[:num_reqs])
        new_tags = (mbox.view(torch.int64) >> 18) & 0x3FFF
        assert (new_tags != 0).all() and (new_tags != tags).all(), (tags, new_tags)
        tags = new_tags
    assert not health.any()


def _exact(shape, scale: float, generator: torch.Generator) -> torch.Tensor:
    """bf16 integers in [-8, 8] times `scale` (a power of two)."""
    x = torch.randint(-8, 9, shape, generator=generator, device="cuda")
    return (x.float() * scale).bfloat16()


class _PlainLogits:
    scale, soft_cap, head_dtype = 1.0, None, None

    def __call__(self, head, hidden, skip_gather=False):
        return head.quant_method.apply(head, hidden)


def _draft(rank: int, soft_cap: float | None, greedy: bool):
    """The speculator, the sharded loop and the fused head of this rank."""
    from types import SimpleNamespace

    from transformers import PreTrainedConfig

    from vllm.config import KernelConfig, SpeculativeConfig, VllmConfig
    from vllm.models.muse_spark.amd.ops import fused_markov_sampling as fms
    from vllm.models.muse_spark.amd.ops.fused_draft_head import (
        MuseSparkFusedDraftHead,
    )

    spec = _speculator(
        torch.device("cuda"),
        1.0,
        seed=WORLD,
        cache_dtype=torch.bfloat16,
        greedy=greedy,
    )
    # Same weights on every rank (one seed); each rank keeps its columns.
    g = torch.Generator(device="cuda").manual_seed(1)
    model = spec.model
    markov_head = model.model.markov_head
    markov_head.markov_w1.weight.data.copy_(
        _exact(markov_head.markov_w1.weight.shape, 2.0**-3, g)
    )
    w2 = markov_head.markov_w2.weight
    w2.data.copy_(_exact(w2.shape, 2.0**-6, g))
    lm_head = _exact((WORLD * WIDTH, HIDDEN), 2.0**-3, g)
    lm_head[VOCAB:] = 0
    hidden = _exact((MAX_REQS * N_SPEC, HIDDEN), 2.0**-2, g)

    start, end = rank * WIDTH, min(VOCAB, (rank + 1) * WIDTH)
    local = lm_head[start : start + WIDTH].contiguous()
    model.output_soft_cap_temp = soft_cap
    model.vllm_config = VllmConfig(
        kernel_config=KernelConfig(monokernel=True),
        speculative_config=SpeculativeConfig(
            method="ngram", num_speculative_tokens=N_SPEC
        ),
    )
    model.config = PreTrainedConfig(hidden_size=HIDDEN)
    model.lm_head = SimpleNamespace(weight=local)
    # Plain bf16 logits, as the launch computes them.
    model.logits_processor = _PlainLogits()
    model.compute_draft_logits_local = lambda h: h.bfloat16() @ local.t()

    # As VocabShardedVerifier.create sets them.
    spec.vocab_shard = (start, end, WIDTH)
    if spec.draft_logits is not None:
        spec.draft_logits.vocab_shard = (start, end, WIDTH)
    loop = fms.MuseSparkFusedMarkov(model)
    loop._checked, loop._reason = True, None
    loop.set_shard(start, end, WIDTH)
    return spec, loop, MuseSparkFusedDraftHead(model, loop), hidden, (start, end)


def _new_state(spec, generator: torch.Generator) -> None:
    """New seeds and anchor tokens, the same on every rank."""
    spec.seeds.copy_(
        torch.randint(0, 2**62, spec.seeds.shape, generator=generator, device="cuda")
    )
    ids = spec.input_buffers.input_ids
    ids.copy_(torch.randint(0, VOCAB, ids.shape, generator=generator, device="cuda"))


def _drafted(spec, num_reqs: int, columns: tuple[int, int], run) -> tuple:
    """(tokens, this rank's cached columns or None without a cache) of one
    sampling call."""
    spec.draft_tokens.fill_(-1)
    if spec.draft_logits is not None:
        spec.draft_logits.values.zero_()
    assert run() is not False
    torch.accelerator.synchronize()
    tokens = spec.draft_tokens[:num_reqs].clone()
    if spec.draft_logits is None:
        return tokens, None
    slots = spec.sample_idx_mapping[: num_reqs * N_SPEC : N_SPEC].long()
    start, end = columns
    return tokens, spec.draft_logits.values[slots][..., start:end].clone()


def _check(tokens, cache, ref_tokens, ref_cache) -> None:
    assert torch.equal(tokens, ref_tokens)
    if ref_cache is not None:
        _assert_within_one_ulp(cache, ref_cache)
    parts = [torch.empty_like(tokens) for _ in range(WORLD)]
    torch.distributed.all_gather(parts, tokens)
    assert all(torch.equal(tokens, p) for p in parts)


def fused_draft_head_matches_the_loop(
    env: dict[str, str], world_size: int, soft_cap: float | None, greedy: bool
) -> None:
    set_env_vars_and_device(env)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized

    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(world_size, 1)
    from vllm.models.muse_spark.amd.mono import decoder

    # No target monokernel here: the test checks the head's health words itself.
    decoder.health_checks_polled = lambda: True
    rank = int(env["RANK"])
    spec, loop, head, hidden, columns = _draft(rank, soft_cap, greedy)
    g = torch.Generator(device="cuda").manual_seed(2)
    head.prepare()
    with torch.inference_mode():
        # The first call runs the loop, then checks it runs sharded.
        assert head.sample(spec, 1, hidden)
        assert head._state == "on", head._state

        for temp in TEMPS:
            spec.temperature.fill_(temp)
            # 3 requests: the loop's steps.
            for num_reqs in (1, 2, 3):
                for _ in range(2):
                    _new_state(spec, g)
                    ref = _drafted(
                        spec, num_reqs, columns,
                        partial(loop.sample, spec, num_reqs, hidden),
                    )  # fmt: skip
                    got = _drafted(
                        spec, num_reqs, columns,
                        partial(head.sample, spec, num_reqs, hidden),
                    )  # fmt: skip
                    _check(*got, *ref)

    # One captured graph replayed with new state: the epoch tags need no reset.
    spec.temperature.fill_(1.0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        head.sample(spec, 2, hidden)
    for _ in range(3):
        _new_state(spec, g)
        ref = _drafted(spec, 2, columns, partial(loop.sample, spec, 2, hidden))
        got = _drafted(spec, 2, columns, graph.replay)
        _check(*got, *ref)

    assert not head.health.any()
    torch.distributed.barrier()
    head.peers.close()


@multi_gpu_test(num_gpus=WORLD)
@pytest.mark.parametrize("soft_cap", [SOFT_CAP, None])
@pytest.mark.parametrize("greedy", [False, True], ids=["cached", "greedy_drafts"])
def test_muse_spark_fused_draft_head_matches_the_loop(
    tmp_path, monkeypatch, soft_cap, greedy
):
    """The fused draft head draws the sharded loop's tokens on every rank and
    caches its logits, at 1-3 requests (3 runs the loop), at target temperature
    0 and above, eager and replayed from a CUDA graph; greedy drafts (no cache)
    take the launch too."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("the fused Markov launches run on gfx950")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    distributed_run(fused_draft_head_matches_the_loop, WORLD, soft_cap, greedy)
