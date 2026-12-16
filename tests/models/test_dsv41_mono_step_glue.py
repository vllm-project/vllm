# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 mono step-glue launches on CDNA4 against the launches they
replace, bit for bit over every tensor they write:

- `draft_swa_meta`: the DSpark draft's non-causal SWA metadata of all groups in
  one launch, against `compute_token_to_req_indices` and
  `swa_decode_meta.launch` per group.
- `draft_prepare`: `prepare_dflash_inputs` of all draft KV cache groups in one
  launch, against one stock launch per group, in the two configurations the
  DSpark draft runs (anchor, and non-anchor with one more query than samples),
  and with prefix-only query keys, with and without rejection memory.

The buffers start from a sentinel, so a launch that wrote nothing differs from
the stock one. `StopIds` with no stop ids hands every call one cached zero
tensor instead of a fresh `torch.zeros`."""

import random
from dataclasses import dataclass, field

import pytest
import torch

from vllm.platforms import current_platform

DEVICE = "cuda"
NUM_GROUPS = 3
SENTINEL = -7


def _on_cdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 4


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


@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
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


@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
@pytest.mark.parametrize(
    "num_query,num_samples,anchor,query_kv,rejection_memory",
    [
        (5, 5, True, None, False),
        (6, 5, False, None, False),
        (6, 5, False, 1, False),
        (6, 5, False, 1, True),
    ],
    ids=["anchor", "non_anchor", "prefix_only", "prefix_only_rejection_memory"],
)
def test_draft_prepare_groups_match_per_group_launches(
    num_query: int,
    num_samples: int,
    anchor: bool,
    query_kv: int | None,
    rejection_memory: bool,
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
            num_query_kv_per_req=query_kv,
            rejection_memory=rejection_memory,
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
