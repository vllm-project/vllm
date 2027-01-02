# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 mono step-glue launches on CDNA3 and CDNA4 against the
launches they replace, bit for bit over every tensor they write:

- `swa_group_meta`: the target's causal SWA metadata of all groups in one
  launch, against `swa_decode_meta.launch` per group.
- `glue.engram_masks`, `glue.embed_ids` and `glue.mean_hc` against the torch
  ops they replace.
- `draft_swa_meta`: the DSpark draft's non-causal SWA metadata of all groups in
  one launch, against `compute_token_to_req_indices` and
  `swa_decode_meta.launch` per group.
- `draft_prepare`: `prepare_dflash_inputs` of all draft KV cache groups in one
  launch, against one stock launch per group, in the two configurations the
  DSpark draft runs (anchor, and non-anchor with one more query than samples).

The buffers start from a sentinel, so a launch that wrote nothing differs from
the stock one. `StopIds` with no stop ids hands every call one cached zero
tensor instead of a fresh `torch.zeros`."""

import logging
import random
from dataclasses import dataclass, field

import pytest
import torch

from tests.utils import create_new_process_for_each_test
from vllm.platforms import current_platform

DEVICE = "cuda"
NUM_GROUPS = 3
SENTINEL = -7


def _on_cdna3_or_4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() in (3, 4)


needs_cdna3_or_4 = pytest.mark.skipif(
    not _on_cdna3_or_4(), reason="the mono kernels target CDNA3 and CDNA4"
)


def _full(shape, dtype, value) -> torch.Tensor:
    return torch.full(shape, value, dtype=dtype, device=DEVICE)


# ---------------------------------------------------------------- dswa


@dataclass
class _SwaBuilder:
    """The buffers of a SWA group's metadata builder that the launches read."""

    window_size: int = 128
    block_size: int = 64
    decode_swa_lens: torch.Tensor = field(
        default_factory=lambda: _full((64,), torch.int32, SENTINEL)
    )
    decode_swa_ragged_indices_buffer: torch.Tensor = None
    decode_swa_ragged_indptr_buffer: torch.Tensor = field(
        default_factory=lambda: _full((65,), torch.int32, SENTINEL)
    )
    decode_swa_ragged_counts_buffer: torch.Tensor = field(
        default_factory=lambda: _full((64,), torch.int32, 0)
    )


@dataclass
class _SwaMetadata:
    """The tensors of a SWA group's attention metadata that the launches write."""

    slot_mapping: torch.Tensor
    is_valid_token: torch.Tensor
    decode_swa_indices: torch.Tensor
    block_table: torch.Tensor
    replay_start: torch.Tensor
    token_to_req_indices: torch.Tensor


def _swa_group(num_tokens, width, group, block_table, slot_mapping):
    builder = _SwaBuilder()
    builder.decode_swa_ragged_indices_buffer = _full(
        (64 * width,), torch.int32, SENTINEL
    )
    metadata = _SwaMetadata(
        slot_mapping=slot_mapping,
        is_valid_token=torch.zeros(num_tokens, dtype=torch.bool, device=DEVICE),
        decode_swa_indices=_full((num_tokens, 1, width), torch.int32, SENTINEL),
        # every group has its own block table
        block_table=(block_table + group * 7).contiguous(),
        replay_start=torch.zeros(
            block_table.shape[0], dtype=torch.int32, device=DEVICE
        ),
        token_to_req_indices=_full((num_tokens,), torch.int32, SENTINEL),
    )
    return builder, metadata


def _written(builder, metadata, num_tokens) -> dict[str, torch.Tensor]:
    return {
        "is_valid_token": metadata.is_valid_token,
        "decode_swa_indices": metadata.decode_swa_indices,
        "token_to_req_indices": metadata.token_to_req_indices,
        "decode_swa_lens": builder.decode_swa_lens,
        "ragged_indices": builder.decode_swa_ragged_indices_buffer,
        "ragged_indptr": builder.decode_swa_ragged_indptr_buffer[: num_tokens + 1],
    }


@needs_cdna3_or_4
@pytest.mark.parametrize(
    "num_tokens,num_reqs,width,padding",
    [(6, 1, 160, 0), (12, 2, 160, 3), (8, 2, 192, 0), (30, 5, 160, 6)],
)
def test_draft_swa_groups_match_per_group_launches(
    num_tokens: int, num_reqs: int, width: int, padding: int
):
    """`padding` trailing tokens have slot -1 (a padded batch)."""
    from vllm.models.deepseek_v41.amd.mono import draft_swa_meta
    from vllm.models.deepseek_v41.amd.ops import swa_decode_meta
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

    g = torch.Generator().manual_seed(11 + num_tokens)
    per_req = num_tokens // num_reqs
    qsl = torch.arange(0, num_reqs + 1, dtype=torch.int32) * per_req
    # the boundaries of the padded requests repeat the last one
    qsl = torch.cat([qsl, qsl[-1:].repeat(2)]).to(DEVICE)
    seq_lens = torch.randint(per_req + 1, 2000, (num_reqs + 2,), generator=g)
    seq_lens = seq_lens.to(torch.int32).to(DEVICE)
    block_table = torch.randint(0, 5000, (num_reqs + 2, 64), generator=g)
    block_table = block_table.to(torch.int32).to(DEVICE)
    slot_mapping = torch.randint(0, 100000, (num_tokens,), generator=g)
    if padding:
        slot_mapping[-padding:] = -1
    slot_mapping = slot_mapping.to(DEVICE)

    stock = [
        _swa_group(num_tokens, width, i, block_table, slot_mapping)
        for i in range(NUM_GROUPS)
    ]
    fused = [
        _swa_group(num_tokens, width, i, block_table, slot_mapping)
        for i in range(NUM_GROUPS)
    ]
    for b, m in stock:
        compute_token_to_req_indices(
            qsl, m.token_to_req_indices, num_tokens, num_tokens
        )
        swa_decode_meta.launch(
            m.slot_mapping, m.is_valid_token, m.decode_swa_indices,
            b.decode_swa_lens, b.decode_swa_ragged_indices_buffer,
            b.decode_swa_ragged_indptr_buffer, b.decode_swa_ragged_counts_buffer,
            qsl, seq_lens, m.token_to_req_indices, m.block_table, m.replay_start,
            num_tokens, b.window_size, b.block_size, noncausal=True,
        )  # fmt: skip
    draft_swa_meta._launch(fused, qsl, seq_lens, num_tokens)

    for group, ((b1, m1), (b2, m2)) in enumerate(zip(stock, fused)):
        want, got = _written(b1, m1, num_tokens), _written(b2, m2, num_tokens)
        assert (want["decode_swa_indices"] != SENTINEL).any()  # the stock wrote
        for name in want:
            assert torch.equal(want[name], got[name]), (group, name)


# ---------------------------------------------------------------- dprep


@dataclass
class _InputBuffers:
    input_ids: torch.Tensor
    positions: torch.Tensor
    is_padding: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor


@dataclass
class _InputBatch:
    num_reqs: int
    num_scheduled_tokens: torch.Tensor
    positions: torch.Tensor
    query_start_loc: torch.Tensor
    idx_mapping: torch.Tensor


MAX_REQS, MAX_TOKENS = 8, 128


def _prepare_outputs(num_samples: int) -> dict:
    return dict(
        input_buffers=_InputBuffers(
            input_ids=_full((MAX_TOKENS,), torch.int32, SENTINEL),
            positions=_full((MAX_TOKENS,), torch.int64, SENTINEL),
            is_padding=torch.zeros(MAX_TOKENS, dtype=torch.bool, device=DEVICE),
            query_start_loc=_full((MAX_REQS + 1,), torch.int32, SENTINEL),
            seq_lens=_full((MAX_REQS,), torch.int32, SENTINEL),
        ),
        context_positions=_full((2 * MAX_TOKENS,), torch.int64, SENTINEL),
        sample_indices=_full((MAX_REQS * num_samples,), torch.int64, SENTINEL),
        sample_pos=_full((MAX_REQS * num_samples,), torch.int64, SENTINEL),
        sample_idx_mapping=_full((MAX_REQS * num_samples,), torch.int32, SENTINEL),
        temperature=_full((MAX_REQS,), torch.float32, -1.0),
        seeds=_full((MAX_REQS,), torch.int64, SENTINEL),
        # one slot mapping pair per group
        query_slot_mapping=[
            _full((MAX_TOKENS,), torch.int64, -9) for _ in range(NUM_GROUPS)
        ],
        context_slot_mapping=[
            _full((2 * MAX_TOKENS,), torch.int64, -9) for _ in range(NUM_GROUPS)
        ],
    )


def _outputs_args(outputs: dict) -> dict:
    return {
        k: outputs[k]
        for k in (
            "input_buffers",
            "context_positions",
            "sample_indices",
            "sample_pos",
            "sample_idx_mapping",
            "temperature",
            "seeds",
        )
    }


def _group_args(outputs: dict, tables: list, i: int) -> dict:
    block_table, block_size, block_stride = tables[i]
    return dict(
        query_slot_mapping=outputs["query_slot_mapping"][i],
        context_slot_mapping=outputs["context_slot_mapping"][i],
        block_table=block_table,
        block_size=block_size,
        block_stride=block_stride,
    )


def _flat(outputs: dict) -> dict[str, torch.Tensor]:
    flat = {k: v for k, v in vars(outputs["input_buffers"]).items()}
    for key in ("context_positions", "sample_indices", "sample_pos"):
        flat[key] = outputs[key]
    for key in ("sample_idx_mapping", "temperature", "seeds"):
        flat[key] = outputs[key]
    for i in range(NUM_GROUPS):
        flat[f"query_slot_mapping{i}"] = outputs["query_slot_mapping"][i]
        flat[f"context_slot_mapping{i}"] = outputs["context_slot_mapping"][i]
    return flat


@needs_cdna3_or_4
@pytest.mark.parametrize(
    "num_query,num_samples,anchor",
    [(5, 5, True), (6, 5, False)],
    ids=["anchor", "non_anchor"],
)
def test_draft_prepare_groups_match_per_group_launches(
    num_query: int, num_samples: int, anchor: bool
):
    """(6, 5, anchor) is not a configuration: the sample slots of the stock
    launches overlap and race with each other."""
    import vllm.v1.worker.gpu.spec_decode.dflash.speculator as dflash
    from vllm.models.deepseek_v41.amd.mono import draft_prepare

    for case in range(4):
        g = torch.Generator().manual_seed(100 + case)
        num_reqs = random.Random(case).choice([1, 2, 3, 4])
        per_req = [int(torch.randint(1, 7, (1,), generator=g)) for _ in range(num_reqs)]
        qsl = torch.tensor([0, *torch.tensor(per_req).cumsum(0).tolist()])
        batch = _InputBatch(
            num_reqs=num_reqs,
            num_scheduled_tokens=torch.tensor(per_req, dtype=torch.int32),
            positions=torch.randint(10, 3000, (MAX_TOKENS,), generator=g).to(DEVICE),
            query_start_loc=qsl.to(torch.int32).to(DEVICE),
            idx_mapping=torch.randperm(MAX_REQS, generator=g)[:num_reqs]
            .to(torch.int32)
            .to(DEVICE),
        )
        rand = torch.randint
        num_sampled = rand(0, 6, (num_reqs,), generator=g).to(torch.int32).to(DEVICE)
        num_rejected = torch.stack(
            [rand(0, p, (1,), generator=g)[0] for p in per_req]
        ).to(torch.int32)
        shared = dict(
            input_batch=batch,
            num_sampled=num_sampled,
            num_rejected=num_rejected.to(DEVICE),
            last_sampled=rand(0, 100000, (MAX_REQS,), generator=g).to(DEVICE),
            next_prefill_tokens=rand(0, 100000, (MAX_REQS,), generator=g).to(DEVICE),
            input_temperature=torch.rand(MAX_REQS, generator=g).to(DEVICE),
            input_seeds=rand(0, 1000, (MAX_REQS,), generator=g).to(DEVICE),
            cp_rank=0,
            cp_size=1,
            cp_interleave=1,
            parallel_drafting_token_id=151643,
            num_query_per_req=num_query,
            num_speculative_steps=num_samples,
            max_num_reqs=MAX_REQS,
            max_num_tokens=MAX_TOKENS,
            max_model_len=100000,
            sample_from_anchor=anchor,
            num_reqs_override=num_reqs,
        )
        # per group: block table, block size, block stride
        tables = [
            (
                rand(0, 9000, (MAX_REQS, 80), generator=g).to(torch.int32).to(DEVICE),
                size,
                stride,
            )
            for size, stride in [(64, 64), (128, 128), (64, 256)]
        ]

        stock, fused = _prepare_outputs(num_samples), _prepare_outputs(num_samples)
        for i in range(NUM_GROUPS):
            dflash.prepare_dflash_inputs(
                **shared, **_outputs_args(stock), **_group_args(stock, tables, i)
            )
        groups = [_group_args(fused, tables, i) for i in range(NUM_GROUPS)]
        assert draft_prepare.prepare_groups(
            {**shared, **_outputs_args(fused)}, groups
        ), "the fused launch declined a plain batch"
        torch.accelerator.synchronize()

        want, got = _flat(stock), _flat(fused)
        assert (want["input_ids"] != SENTINEL).any()  # the stock wrote
        for name in want:
            assert torch.equal(want[name], got[name]), (case, name)
        # the rows that `draft_head.sampled_rows` takes as a slice
        if anchor or num_reqs == 1:
            n, first = num_reqs * num_samples, int(not anchor)
            rows = torch.arange(first, first + n, device=DEVICE)
            assert torch.equal(want["sample_indices"][:n], rows), case

    # one group is left to the per-group launches
    assert not draft_prepare.prepare_groups(
        {**shared, **_outputs_args(fused)}, groups[:1]
    )


# ---------------------------------------------------------------- zst


def test_stop_ids_without_stop_ids_share_one_zero_tensor():
    from vllm.models.deepseek_v41.amd.mono.lm_head.kernels import StopIds

    cpu = torch.device("cpu")
    ids, stride, num, min_lens = StopIds(None, None, None, 0).args(cpu)
    again = StopIds(None, None, None, 0).args(cpu)
    assert ids is again[0] and num is again[2] and min_lens is again[3]
    assert stride == 0 and not ids.any()
    # with stop ids the tensors are the batch's own
    own = StopIds(torch.ones(2, 4, dtype=torch.int32), torch.ones(2), torch.ones(2), 4)
    assert own.args(cpu)[0] is own.ids


# ---------------------------------------------------------------- target swa


def _target_swa_groups_match_per_group_launches() -> None:
    """The decode batches of `swa_decode_meta`'s own test (short sequences and
    ones at 128k, padded tokens, replay starts, null blocks) of up to the rows
    that the launch takes. Each of the 8 groups has its own block table and
    padded tokens and, where the table holds the blocks for it, block size."""
    from tests.kernels.models.amd.test_dsv41_gfx942_decode_meta import (
        WINDOW,
        _swa_buffers,
        _swa_case,
    )
    from vllm.models.deepseek_v41.amd.mono import swa_group_meta
    from vllm.models.deepseek_v41.amd.ops import swa_decode_meta

    outputs = ("is_valid", "indices", "lens", "ragged", "indptr")
    g = torch.Generator().manual_seed(1000)
    row_tiles = set()
    for _ in range(80):
        c = _swa_case(g, swa_group_meta.GROUPS_MAX_ROWS)
        if c is None:
            continue
        n = c["n"]
        row_tiles.add(1 << (n - 1).bit_length())
        groups = [
            dict(
                slot_mapping=c["slot_mapping"].roll(i),
                block_table=c["block_table"].roll(i, 1),
                block_size=(c["block_size"], 128)[i % 2],
            )
            for i in range(8)
        ]
        stock = [_swa_buffers(WINDOW, False) for _ in groups]
        for group, b in zip(groups, stock):
            swa_decode_meta.launch(
                group["slot_mapping"], b["is_valid"][:n], b["indices"], b["lens"],
                b["ragged"], b["indptr"], b["counts"], c["query_start_loc"],
                c["seq_lens"], c["token_to_req"], group["block_table"],
                c["replay_start"], n, WINDOW, group["block_size"],
            )  # fmt: skip
        fused = [_swa_buffers(WINDOW, False) for _ in groups]
        for b, ref in zip(fused, stock):
            b["is_valid"][:n].copy_(~ref["is_valid"][:n])  # must be overwritten
            for name in outputs[1:]:
                b[name].fill_(SENTINEL)
        swa_group_meta.launch_groups(
            [
                swa_group_meta.SwaGroup(
                    **group,
                    **{name: b[name] for name in outputs},
                    replay_start=c["replay_start"],
                    window_size=WINDOW,
                )
                for group, b in zip(groups, fused)
            ],
            c["query_start_loc"],
            c["seq_lens"],
            n,
        )
        for i, (ref, got) in enumerate(zip(stock, fused)):
            ends = (n, n, None, int(ref["indptr"][n]), n + 1)
            for name, end in zip(outputs, ends):
                assert torch.equal(ref[name][:end], got[name][:end]), (n, i, name)
    # the launch's row tiles of 1, 2 and more requests of 6 rows
    assert {8, 16, 32} <= row_tiles, row_tiles


@needs_cdna3_or_4
def test_target_swa_groups_match_per_group_launches():
    _target_swa_groups_match_per_group_launches()


@create_new_process_for_each_test("spawn")
def _run_target_swa_groups_after_warmup() -> None:
    from tests.kernels.models.amd.test_dsv41_gfx942_decode_meta import WINDOW
    from vllm.models.deepseek_v41.amd.mono import swa_group_meta
    from vllm.models.deepseek_v41.amd.ops import swa_decode_meta
    from vllm.utils import jit_monitor

    kernels = ("_decode_swa_meta_groups_kernel", "_decode_swa_meta_kernel")
    compiled: list[str] = []

    class Compiled(logging.Handler):
        """Collects the two kernels' names from the verbose JIT monitor's
        warnings, one a compilation: "... during inference: <kernel> (...)"."""

        def emit(self, record: logging.LogRecord) -> None:
            name = record.getMessage().partition("during inference: ")[2]
            name = name.split(" ", 1)[0].rstrip(".")
            if name in kernels:
                compiled.append(name)

    jit_monitor.logger.addHandler(Compiled())
    jit_monitor.activate(verbose=True)
    for warmup, inputs in (
        (swa_group_meta.launch_groups_warmup, dict(width=WINDOW)),
        (swa_decode_meta.launch_warmup, dict(width=WINDOW, block_size=64)),
    ):
        for key in warmup.get_warmup_keys(**inputs):
            warmup.compile(key)
    assert set(compiled) == set(kernels), "the JIT monitor saw no compile in warmup"
    compiled.clear()
    _target_swa_groups_match_per_group_launches()
    assert not compiled, compiled


@needs_cdna3_or_4
def test_target_swa_groups_warmup_covers_every_step():
    """After the warmups that startup runs, no decode batch compiles the fused
    launch's kernel or the per-group launch's: the graph capture does not make
    the first, and with it no startup step makes the second for a row or two,
    which the decoder replay batch of a prefill step still launches."""
    _run_target_swa_groups_after_warmup()


# ---------------------------------------------------------------- forward glue


@needs_cdna3_or_4
@pytest.mark.parametrize("num_ids,depth", [(700, 4), (1, 1)])
def test_engram_masks_match_torch(num_ids: int, depth: int):
    from vllm.models.deepseek_v41.amd.mono import glue

    g = torch.Generator().manual_seed(num_ids)
    sentinel = 3
    ids = torch.randint(0, 6, (num_ids,), generator=g, dtype=torch.int32).to(DEVICE)
    lookback = torch.randint(-1, 6, (num_ids // 6 + 2, depth), generator=g)
    lookback = lookback.to(torch.int32).to(DEVICE)
    image, keep, dead = glue.engram_masks(ids, lookback, sentinel)
    assert torch.equal(image, ids == sentinel)
    assert torch.equal(keep, ids != sentinel)
    assert torch.equal(dead, lookback == sentinel)


@needs_cdna3_or_4
@pytest.mark.parametrize("num_ids", [1, 37])
def test_embed_ids_match_vocab_parallel_embedding(num_ids: int):
    """`VocabParallelEmbedding.forward` of a rank's shard without added vocab,
    before its all-reduce."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        get_masked_input_and_mask,
    )
    from vllm.models.deepseek_v41.amd.mono import glue

    g = torch.Generator().manual_seed(40 + num_ids)
    vocab_start, vocab_end, dim = 1000, 1300, 5120
    weight = torch.randn(vocab_end - vocab_start, dim, generator=g)
    weight = weight.to(torch.bfloat16).to(DEVICE)
    ids = torch.randint(900, 1400, (num_ids,), generator=g, dtype=torch.int32)
    ids = ids.to(DEVICE)
    out = glue.embed_ids(ids, weight, vocab_start, vocab_end)
    rows, unowned = get_masked_input_and_mask(
        ids, vocab_start, vocab_end, 0, vocab_end, vocab_end
    )
    want = torch.nn.functional.embedding(rows.long(), weight)
    want.masked_fill_(unowned.unsqueeze(-1), 0)
    assert out.dtype == want.dtype and out.shape == want.shape
    assert torch.equal(out.view(torch.int16), want.view(torch.int16))


@needs_cdna3_or_4
@pytest.mark.parametrize("num_tokens", [6, 700])
def test_mean_hc_matches_torch_mean_bit_for_bit(num_tokens: int):
    """Streams whose mean depends on the order of the fp32 adds (magnitudes
    far apart, a pair that cancels) and subnormal ones, more of them than one
    launch takes. A 2-D entry is a mean already and is returned as it is."""
    from vllm.models.deepseek_v41.amd.mono import glue

    g = torch.Generator().manual_seed(num_tokens)
    shape = (num_tokens, 4, 5120)
    cancel = torch.randn(shape, generator=g)
    cancel[:, 0] *= 2.0**30
    cancel[:, 2] = -cancel[:, 0]
    # every bf16 subnormal but the zeros, of either sign
    subnormal = torch.randint(1, 0x80, shape, generator=g, dtype=torch.int16)
    subnormal |= torch.randint(0, 2, shape, generator=g, dtype=torch.int16) * -0x8000
    exponents = torch.randint(-20, 21, shape, generator=g)
    streams = {
        "normal": torch.randn(shape, generator=g),
        "a mean": torch.randn(num_tokens, 5120, generator=g),
        "spread": torch.ldexp(torch.randn(shape, generator=g), exponents),
        "cancel": cancel,
        "subnormal": subnormal.view(torch.bfloat16),
        "fifth": torch.randn(shape, generator=g),
    }
    inputs = [s.to(torch.bfloat16).to(DEVICE) for s in streams.values()]
    got = glue.mean_hc(inputs)
    assert got[1] is inputs[1]
    differ = [
        name
        for name, s, o in zip(streams, inputs, got)
        if s.dim() == 3
        and not torch.equal(o.view(torch.int16), s.mean(dim=1).view(torch.int16))
    ]
    assert not differ, differ
