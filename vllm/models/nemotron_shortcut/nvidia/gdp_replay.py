# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bookkeeping of FlashInfer's GDP replay decode (`gdp_conv_replay`), enabled
with `--use-replayssm` on a Gated DeltaProduct model.

The op keeps, per mamba block, a checkpoint plus K / U / g history rings and
never advances its own cursors. The model keeps them in one
`GdpReplayTrackers`, shared by every GDP layer, one set per request:

- `base`: conv ring cursor; wraps at the ring's row count.
- `hist_len`: tokens replayed from the checkpoint; flushes at `FLUSH_MIN`.
- `ring_bank`: which half of the banked K / U / g rings holds the history.
- `prev_query_len`: tokens the request ran in its last replay step, 0 after a
  reset (new request or prefill), which marks "nothing to commit".

A request holds one mamba block in each KV-cache group, and every group sees
the same requests and tokens each step, so the cursors are the same in every
group. They are kept once, at the request's block in the first group (the
group of the model's first GDP layer); block ids are unique across groups, so
that column belongs to the request alone.

Each step, one kernel commits the previous step and plans this step's op
inputs for every group (`GdpReplayStep`). The model launches it at the start
of its forward, before any in_proj, so no layer's in_proj -> replay op PDL
chain has it in between; a GDP layer that runs without that plan makes it
itself. Every GDP layer reads its group's plan. The same launch draws the step's
stochastic-rounding seeds, one per GDP layer. The commit sits in the forward,
where the attention metadata carries the previous step's accepted counts, so
the bookkeeping stays inside a captured CUDA graph.
"""

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

# The op's default flush threshold: a step with hist_len >= FLUSH_MIN folds
# the history into the checkpoint.
FLUSH_MIN = 9

# Set on a step's attention metadata by the first GDP layer of its group to
# run, and the step's plan for the group.
_CLAIMED = "_gdp_replay_claimed"
_STEP = "_gdp_replay_step"

# Rows per program of the after-sampling commit.
_COMMIT_BLOCK = 128

# KV-cache groups one launch plans; more take a launch per chunk.
_GROUPS_PER_LAUNCH = 8


@dataclass
class GdpReplayStep:
    """One KV-cache group's `gdp_conv_replay` inputs for one step, `padded`
    rows each (live rows first, then padding rows the op skips)."""

    slots: torch.Tensor  # int32 block ids; NULL_BLOCK_ID on padding rows
    valid_len: torch.Tensor  # int32 tokens per row; 0 on padding rows
    base: torch.Tensor  # int32 cursors after the commit
    hist_len: torch.Tensor
    ring_bank: torch.Tensor
    batch: int  # live rows
    tokens: int  # window width per row
    padded: int
    dst: torch.Tensor | None = None
    """Where each ragged-window token goes in the `batch * tokens`
    rectangle; None when every window is full."""


@triton.jit
def _copy_slots(
    slots_ptr, slot_stride, rows, live, inside, out_ptr, NULL: tl.constexpr
):
    """A group's block-table column into its contiguous op input."""
    slot = tl.load(slots_ptr + rows * slot_stride, mask=live, other=NULL)
    tl.store(out_ptr + rows, slot.to(tl.int32), mask=inside)


# One compile for every batch size and window layout: Triton would otherwise
# specialize the counts and strides on == 1 and on divisibility by 16, and a
# step whose counts fall in a class warmup missed would compile mid-serving.
@triton.jit(
    do_not_specialize=[
        "st0", "st1", "st2", "st3", "st4", "st5", "st6", "st7",
        "out_stride", "batch", "padded", "write_dst",
    ]
)  # fmt: skip
def _commit_step_kernel(
    sp0, st0, sp1, st1, sp2, st2, sp3, st3,
    sp4, st4, sp5, st5, sp6, st6, sp7, st7,
    loc_ptr,
    accepted_ptr,
    base_ptr,
    hist_ptr,
    bank_ptr,
    prev_ptr,
    plan_ptr,
    slots_out_ptr,
    out_stride,
    dst_ptr,
    write_dst,
    rng_ptr,
    seeds_ptr,
    step_slots_ptr,
    step_batch_ptr,
    batch,
    padded,
    modulus,
    NUM_GROUPS: tl.constexpr,
    COMMIT: tl.constexpr,
    COMMIT_NOW: tl.constexpr,
    NUM_SEEDS: tl.constexpr,
    SEED_BLOCK: tl.constexpr,
    TOKENS: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    FLUSH_MIN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    """`GdpReplayTrackers.commit` and the step's op inputs for up to 8
    KV-cache groups, whose slot columns are sp0..sp7 (strides st0..st7). With
    COMMIT (the first chunk of groups), it also commits the cursors at group
    0's slots, writes the shared plan rows (valid_len, base, hist_len,
    ring_bank) at plan_ptr, the ragged-window map if `write_dst`, and draws
    the step's NUM_SEEDS seeds. Group g's slots go to slots_out_ptr + g *
    out_stride. Without COMMIT_NOW the previous step was already committed
    after sampling (`commit_sampled`): it only plans, and records the step's
    rows for that commit at step_slots_ptr / step_batch_ptr."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = rows < batch
    inside = rows < padded
    if COMMIT:
        if tl.program_id(0) == 0:
            # Fresh seeds every step: Philox of a per-process key at offsets
            # step * NUM_SEEDS + i, so no seed repeats across steps or layers.
            # Each goes to its own 16-B slot (the op's alignment).
            key = tl.load(rng_ptr)
            count = tl.load(rng_ptr + 1)
            tl.store(rng_ptr + 1, count + 1)
            i = tl.arange(0, SEED_BLOCK)
            seeds = tl.randint(key, count * NUM_SEEDS + i).to(tl.int64) & 0xFFFFFFFF
            tl.store(seeds_ptr + 2 * i, seeds, mask=i < NUM_SEEDS)
        start = tl.load(loc_ptr + rows, mask=live, other=0)
        valid = tl.load(loc_ptr + rows + 1, mask=live, other=0) - start
        if COMMIT_NOW:
            accepted = tl.load(accepted_ptr + rows, mask=live, other=0)
        slot = tl.load(sp0 + rows * st0, mask=live, other=NULL_BLOCK_ID).to(tl.int64)
        base = tl.load(base_ptr + slot, mask=live, other=0)
        hist = tl.load(hist_ptr + slot, mask=live, other=0)
        bank = tl.load(bank_ptr + slot, mask=live, other=0)
        if COMMIT_NOW:
            committed = tl.load(prev_ptr + slot, mask=live, other=0) > 0
            flush = committed & (hist >= FLUSH_MIN)
            base = tl.where(flush, (base + hist) % modulus, base)
            bank = tl.where(flush, bank ^ 1, bank)
            hist = tl.where(committed, tl.where(flush, 0, hist) + accepted, hist)
            tl.store(base_ptr + slot, base, mask=live)
            tl.store(hist_ptr + slot, hist, mask=live)
            tl.store(bank_ptr + slot, bank, mask=live)
        else:
            tl.store(step_slots_ptr + rows, slot.to(tl.int32), mask=live)
            if tl.program_id(0) == 0:
                tl.store(step_batch_ptr, batch)
        tl.store(prev_ptr + slot, valid, mask=live)
        tl.store(plan_ptr + rows, valid, mask=inside)
        tl.store(plan_ptr + out_stride + rows, base, mask=inside)
        tl.store(plan_ptr + 2 * out_stride + rows, hist, mask=inside)
        tl.store(plan_ptr + 3 * out_stride + rows, bank, mask=inside)
        # Ragged windows: token t of request r goes to row r * TOKENS + t of
        # the op's rectangle.
        t = tl.arange(0, TOKEN_BLOCK)[None, :]
        in_window = live[:, None] & (t < valid[:, None]) & (write_dst != 0)
        position = (rows[:, None] * TOKENS + t).to(tl.int64)
        tl.store(dst_ptr + start[:, None] + t, position, mask=in_window)
    _copy_slots(sp0, st0, rows, live, inside, slots_out_ptr, NULL_BLOCK_ID)
    if NUM_GROUPS > 1:
        _copy_slots(
            sp1, st1, rows, live, inside, slots_out_ptr + out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 2:
        _copy_slots(
            sp2, st2, rows, live, inside, slots_out_ptr + 2 * out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 3:
        _copy_slots(
            sp3, st3, rows, live, inside, slots_out_ptr + 3 * out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 4:
        _copy_slots(
            sp4, st4, rows, live, inside, slots_out_ptr + 4 * out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 5:
        _copy_slots(
            sp5, st5, rows, live, inside, slots_out_ptr + 5 * out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 6:
        _copy_slots(
            sp6, st6, rows, live, inside, slots_out_ptr + 6 * out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 7:
        _copy_slots(
            sp7, st7, rows, live, inside, slots_out_ptr + 7 * out_stride, NULL_BLOCK_ID
        )


# Launched every step on the host's critical path after sampling: compiled
# once (`GdpReplayTrackers._commit_launcher`) and launched without Triton's JIT
# dispatch, so no argument may specialize the compiled code.
@triton.jit(
    do_not_specialize=[
        "step_slots_ptr", "step_batch_ptr", "num_sampled_ptr", "base_ptr",
        "hist_ptr", "bank_ptr", "prev_ptr", "num_rows", "modulus",
    ]
)  # fmt: skip
def _commit_sampled_kernel(
    step_slots_ptr,
    step_batch_ptr,
    num_sampled_ptr,
    base_ptr,
    hist_ptr,
    bank_ptr,
    prev_ptr,
    num_rows,
    modulus,
    FLUSH_MIN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """`GdpReplayTrackers.commit` right after sampling: row r of the step's
    plan is batch row r (decoding rows come first), and kept
    max(num_sampled[r], 1) tokens. A block commits once: its prev_query_len
    is cleared."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (rows < num_rows) & (rows < tl.load(step_batch_ptr))
    slot = tl.load(step_slots_ptr + rows, mask=live, other=0).to(tl.int64)
    committed = live & (tl.load(prev_ptr + slot, mask=live, other=0) > 0)
    accepted = tl.maximum(tl.load(num_sampled_ptr + rows, mask=committed, other=1), 1)
    base = tl.load(base_ptr + slot, mask=committed, other=0)
    hist = tl.load(hist_ptr + slot, mask=committed, other=0)
    bank = tl.load(bank_ptr + slot, mask=committed, other=0)
    flush = hist >= FLUSH_MIN
    tl.store(
        base_ptr + slot, tl.where(flush, (base + hist) % modulus, base), mask=committed
    )
    tl.store(bank_ptr + slot, tl.where(flush, bank ^ 1, bank), mask=committed)
    tl.store(hist_ptr + slot, tl.where(flush, 0, hist) + accepted, mask=committed)
    tl.store(prev_ptr + slot, 0, mask=committed)


class GdpReplayTrackers:
    """The replay cursors of every request, sized when the cache binds, and
    the step's stochastic-rounding seeds, one per GDP layer."""

    def __init__(self) -> None:
        self.trackers = torch.empty(4, 0, dtype=torch.int32)
        """base, hist_len, ring_bank and prev_query_len, one row each, so a
        reset is one kernel."""
        self.base, self.hist_len, self.ring_bank, self.prev_query_len = self.trackers
        self.seeds = torch.zeros(1, 2, dtype=torch.int64)
        """The step's stochastic-rounding seeds, one per GDP layer, each in
        its own 16-B slot (`[:, 0]`); drawn fresh every step (also under CUDA
        graph replay)."""
        self.rng = torch.zeros(2, dtype=torch.int64)
        """The seeds' source: a per-process Philox key and the number of steps
        drawn."""
        self.base_modulus = 0
        """The banked layout wraps `base` at the conv ring's row count."""
        self.layers: list[str] = []
        """The GDP layers sharing these trackers, in model order."""
        self._group_layers: list[str] | None = None
        """One layer per KV-cache group, the first layer's group first."""
        self._no_dst = torch.empty(1, dtype=torch.int64)
        self.commit_after_sampling = (
            os.environ.get("VLLM_GDP_REPLAY_COMMIT", "after_sampling")
            == "after_sampling"
        )
        """Commit each step right after sampling (`commit_sampled`, called by
        the model runner) instead of at the start of the next forward."""
        self.step_slots = torch.zeros(0, dtype=torch.int32)
        """The last plan's slot per row (first group), for `commit_sampled`."""
        self.step_batch = torch.zeros(1, dtype=torch.int32)
        """The last plan's live rows."""
        self._commit_compiled: Any = None
        """`_commit_sampled_kernel` compiled once; False if unavailable."""

    def register(self, layer: str) -> int:
        """Add a GDP layer; returns its index into the step's seeds. Every
        layer registers when the model is built, before the cache binds."""
        if self.base.numel() > 0:
            raise RuntimeError(
                f"GDP layer {layer} registered after the replay trackers bound "
                "the cache; the seed table has no slot for it"
            )
        self.layers.append(layer)
        return len(self.layers) - 1

    def bind(self, conv_state: torch.Tensor) -> None:
        """Size the trackers for a GDP layer's conv ring `[blocks, rows,
        channels]`. Every layer binds at start-up, and again when an extensible
        cache remaps after CUDA graph capture. The first bind allocates; later
        binds keep the addresses, which captured graphs and live requests hold,
        and so must fit."""
        num_blocks, rows = conv_state.shape[:2]
        if self.base.numel() > 0:
            if (
                self.base.numel() < num_blocks
                or self.base.device != conv_state.device
                or self.base_modulus != rows
            ):
                raise RuntimeError(
                    f"GDP replay trackers hold {self.base.numel()} blocks of "
                    f"{self.base_modulus} conv rows; a rebind to {num_blocks} "
                    f"blocks of {rows} rows on {conv_state.device} would drop "
                    "them"
                )
            return

        device = conv_state.device
        self.trackers = torch.zeros(4, num_blocks, dtype=torch.int32, device=device)
        self.base, self.hist_len, self.ring_bank, self.prev_query_len = self.trackers
        num_seeds = max(1, len(self.layers))
        self.seeds = torch.zeros(num_seeds, 2, dtype=torch.int64, device=device)
        key = int(torch.randint(0, 2**31, (1,)))
        self.rng = torch.tensor([key, 0], dtype=torch.int64, device=device)
        self._no_dst = torch.empty(1, dtype=torch.int64, device=device)
        self.step_slots = torch.zeros(num_blocks, dtype=torch.int32, device=device)
        self.step_batch = torch.zeros(1, dtype=torch.int32, device=device)
        self.base_modulus = rows

    def seed(self, layer: int) -> torch.Tensor:
        """GDP layer `layer`'s stochastic-rounding seed this step, the op's
        16-B aligned int64 [1]."""
        return self.seeds[layer, :1]

    @staticmethod
    def claim(metadata: object) -> bool:
        """True for the first GDP layer of a KV-cache group to run this step.

        Every layer of a group gets the same attention metadata object, and
        the runner builds a new one each step, so the first layer to see it
        resets the group's prefilled blocks and the rest skip it."""
        if getattr(metadata, _CLAIMED, False):
            return False
        setattr(metadata, _CLAIMED, True)
        return True

    def group_metadata(
        self, context: Mapping[str, object] | None, metadata: object
    ) -> list[object]:
        """This step's attention metadata of every KV-cache group, the group
        of the model's first GDP layer first. Every layer of a group shares
        one metadata object, so the groups are the distinct objects; without
        a per-layer `context` (a standalone layer), `metadata` is the only
        group."""
        if context is None:
            return [metadata]
        if self._group_layers is None:
            missing = [name for name in self.layers if context.get(name) is None]
            if missing:
                raise RuntimeError(
                    f"GDP replay plans every GDP layer's group at once, but the "
                    f"step has no attention metadata for {missing}"
                )
            seen: set[int] = set()
            self._group_layers = []
            for name in self.layers:
                if id(context[name]) not in seen:
                    seen.add(id(context[name]))
                    self._group_layers.append(name)
        groups = [context[name] for name in self._group_layers]
        assert any(group is metadata for group in groups)
        return groups

    def reset(self, slots: torch.Tensor) -> None:
        """Zero the trackers of freshly prefilled blocks. Padding rows hold
        NULL_BLOCK_ID (0), a block no request owns, so writing it is harmless.
        Every group resets its own blocks; only the first group's are read,
        and the others' columns belong to no other request.
        `index_fill_`, not `tracker[index] = 0`: assigning a Python scalar
        copies it to the device with a blocking memcpy."""
        self.trackers.index_fill_(1, slots.long(), 0)

    def commit(
        self,
        slots: torch.Tensor,
        num_accepted: torch.Tensor,
        query_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the previous step's accepted counts at the requests' `slots`
        and record this step's query lengths. Returns this step's `base`,
        `hist_len` and `ring_bank` per row, the op's inputs. The PyTorch
        reference of `_commit_step_kernel`, and its CPU path.

        `num_accepted[r]` is the number of tokens row r kept from its previous
        step (accepted drafts plus the target token); it is ignored for blocks
        with nothing to commit.
        """
        index = slots.long()
        base = self.base[index]
        hist_len = self.hist_len[index]
        ring_bank = self.ring_bank[index]
        committed = self.prev_query_len[index] > 0

        flush = committed & (hist_len >= FLUSH_MIN)
        base = torch.where(flush, (base + hist_len) % self.base_modulus, base)
        ring_bank = ring_bank ^ flush.to(ring_bank.dtype)
        hist_len = torch.where(
            committed,
            torch.where(flush, 0, hist_len) + num_accepted.to(hist_len.dtype),
            hist_len,
        )

        self.base[index] = base
        self.hist_len[index] = hist_len
        self.ring_bank[index] = ring_bank
        self.prev_query_len[index] = query_lens.to(torch.int32)
        return base, hist_len, ring_bank

    def commit_step(
        self,
        metadatas: Sequence[object],
        slots: Sequence[torch.Tensor],
        query_start_loc: torch.Tensor,
        num_accepted: torch.Tensor,
        tokens: int,
        padded: int,
        num_rows: int,
    ) -> list[GdpReplayStep]:
        """Commit the previous step and plan this step's op inputs for every
        KV-cache group, `padded` rows of `tokens`-wide windows over `num_rows`
        scheduled tokens; group g's slots are `slots[g]` (the first group's
        hold the cursors). Called once per step, by the model's planning op or
        else the forward's first GDP layer; each group's plan is kept on its
        metadata for its layers."""
        num_groups = len(slots)
        batch = slots[0].size(0)
        loc = query_start_loc[: batch + 1].contiguous()
        num_accepted = num_accepted.contiguous()
        device = slots[0].device
        # valid_len, base, hist_len, ring_bank, then each group's slots: rows
        # of one allocation, each starting 16-B aligned as gdp_conv_replay
        # needs.
        row = -(-padded // 4) * 4
        out = torch.empty(4 + num_groups, row, dtype=torch.int32, device=device)
        ragged = num_rows != batch * tokens
        dst = (
            torch.empty(num_rows, dtype=torch.int64, device=device) if ragged else None
        )
        if device.type == "cuda":
            self._launch(slots, loc, num_accepted, out, row, dst, tokens, batch, padded)
        else:
            valid = (loc[1:] - loc[:-1]).to(torch.int32)
            if self.commit_after_sampling:
                index = slots[0].long()
                committed = (
                    self.base[index],
                    self.hist_len[index],
                    self.ring_bank[index],
                )
                self.prev_query_len[index] = valid
                self.step_slots[:batch] = slots[0]
                self.step_batch[0] = batch
            else:
                committed = self.commit(slots[0].contiguous(), num_accepted, valid)
            out.zero_()
            for tensor, live in zip(out[:4], (valid, *committed), strict=True):
                tensor[:batch] = live
            out[4:] = NULL_BLOCK_ID
            for group_slots, tensor in zip(slots, out[4:], strict=True):
                tensor[:batch] = group_slots
            self.seeds[:, 0] = torch.randint(0, 2**32, (self.seeds.size(0),))
            if dst is not None:
                repeats = (loc[1:] - loc[:-1]).long()
                request = torch.repeat_interleave(
                    torch.arange(batch), repeats, output_size=num_rows
                )
                start = torch.repeat_interleave(
                    loc[:batch].long(), repeats, output_size=num_rows
                )
                dst.copy_(request * tokens + torch.arange(num_rows) - start)
        valid_len, base, hist_len, ring_bank = out[:4, :padded]
        steps = []
        for metadata, group_slots in zip(metadatas, out[4:, :padded], strict=True):
            step = GdpReplayStep(
                slots=group_slots,
                valid_len=valid_len,
                base=base,
                hist_len=hist_len,
                ring_bank=ring_bank,
                batch=batch,
                tokens=tokens,
                padded=padded,
                dst=dst,
            )
            setattr(metadata, _STEP, step)
            steps.append(step)
        return steps

    def _launch(self, slots, loc, num_accepted, out, row, dst, tokens, batch, padded):
        """`_commit_step_kernel` over every group: one launch for up to 8
        groups, one more per further 8."""
        block = 128
        num_seeds = self.seeds.size(0)
        for first in range(0, len(slots), _GROUPS_PER_LAUNCH):
            chunk = slots[first : first + _GROUPS_PER_LAUNCH]
            pointers: list[object] = []
            for g in range(_GROUPS_PER_LAUNCH):
                # The kernel reads each group's slots with its stride: a
                # block-table column. Unused pointers repeat the last group.
                group_slots = chunk[min(g, len(chunk) - 1)]
                pointers += [group_slots, group_slots.stride(0)]
            _commit_step_kernel[(triton.cdiv(padded, block),)](
                *pointers,
                loc,
                num_accepted,
                self.base,
                self.hist_len,
                self.ring_bank,
                self.prev_query_len,
                out,
                out[4 + first],
                row,
                self._no_dst if dst is None else dst,
                0 if dst is None else 1,
                self.rng,
                self.seeds,
                self.step_slots,
                self.step_batch,
                batch,
                padded,
                self.base_modulus,
                NUM_GROUPS=len(chunk),
                COMMIT=first == 0,
                COMMIT_NOW=not self.commit_after_sampling,
                NUM_SEEDS=num_seeds,
                SEED_BLOCK=max(2, triton.next_power_of_2(num_seeds)),
                TOKENS=tokens,
                TOKEN_BLOCK=triton.next_power_of_2(tokens),
                FLUSH_MIN=FLUSH_MIN,
                NULL_BLOCK_ID=NULL_BLOCK_ID,
                BLOCK=block,
            )

    def commit_sampled(self, num_sampled: torch.Tensor, num_rows: int) -> None:
        """Commit this step right after sampling. `num_sampled[r]` is the
        tokens batch row r kept; the model runner calls this once per step
        with the step's `num_rows` batch rows, as it does Mamba-2's ReplaySSM
        postprocess. Rows past the last plan's live rows, and blocks already
        committed (or reset by a prefill), are skipped."""
        if not self.commit_after_sampling or self.base.numel() == 0 or num_rows == 0:
            return
        if self.base.device.type == "cuda":
            args = (
                self.step_slots,
                self.step_batch,
                num_sampled,
                self.base,
                self.hist_len,
                self.ring_bank,
                self.prev_query_len,
                num_rows,
                self.base_modulus,
            )
            grid = (triton.cdiv(num_rows, _COMMIT_BLOCK), 1, 1)
            launch = self._commit_launcher(args, grid, num_sampled.dtype)
            if launch is None:
                _commit_sampled_kernel[grid](
                    *args, FLUSH_MIN=FLUSH_MIN, BLOCK=_COMMIT_BLOCK
                )
            else:
                launch[grid](*args)
            return
        batch = min(num_rows, int(self.step_batch[0]))
        index = self.step_slots[:batch].long()
        committed = self.prev_query_len[index] > 0
        index = index[committed]
        accepted = num_sampled[:batch][committed].clamp_min(1).to(torch.int32)
        hist_len = self.hist_len[index]
        flush = hist_len >= FLUSH_MIN
        self.base[index] = torch.where(
            flush, (self.base[index] + hist_len) % self.base_modulus, self.base[index]
        )
        self.ring_bank[index] = self.ring_bank[index] ^ flush.to(torch.int32)
        self.hist_len[index] = torch.where(flush, 0, hist_len) + accepted
        self.prev_query_len[index] = 0

    def _commit_launcher(self, args, grid, dtype) -> Any:
        """`_commit_sampled_kernel` compiled once, launched directly: about 6
        us of host time per step instead of about 10 through Triton's JIT
        dispatch. None (use the JIT launch) for other `num_sampled` dtypes,
        or if this Triton cannot hand out its compiled kernel."""
        if dtype != torch.int32:
            return None
        if self._commit_compiled is None:
            try:
                self._commit_compiled = _commit_sampled_kernel.warmup(
                    *args, grid=grid, FLUSH_MIN=FLUSH_MIN, BLOCK=_COMMIT_BLOCK
                )
            except Exception:  # noqa: BLE001 (any Triton without warmup)
                self._commit_compiled = False
        return self._commit_compiled or None

    @staticmethod
    def step_of(metadata: object) -> GdpReplayStep | None:
        """The plan of `metadata`'s group this step, if the model's planning
        op or the forward's first GDP layer has made it."""
        return getattr(metadata, _STEP, None)


def validate_gdp_replay(vllm_config: VllmConfig) -> None:
    """Reject configurations FlashInfer's `gdp_conv_replay` cannot run."""
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config
    config = model_config.hf_text_config
    if not current_platform.is_device_capability_family(100):
        raise ValueError("GDP replay runs on SM100-class GPUs only")
    geometry = (
        config.gdp_key_head_dim,
        config.gdp_head_dim,
        config.gdp_num_householder,
        config.gdp_conv_kernel,
    )
    if geometry != (128, 64, 3, 4):
        raise ValueError(
            "GDP replay supports key head dim 128, value head dim 64, 3 "
            "householder steps and conv width 4; got (key, value, "
            f"householder, conv) = {geometry}"
        )
    tp_size = parallel_config.tensor_parallel_size
    heads_per_rank, remainder = divmod(config.gdp_num_heads, tp_size)
    if remainder or heads_per_rank % 2:
        raise ValueError(
            "GDP replay needs an even number of GDP heads per TP rank; "
            f"{config.gdp_num_heads} heads at TP {tp_size}"
        )
    # Replay exists to roll back rejected drafts. Without spec decode it only
    # adds state, and a decode row could be routed to prefill.
    if not 1 <= vllm_config.num_speculative_tokens <= 7:
        raise ValueError(
            "GDP replay needs speculative decoding with 1 to 7 speculative "
            "tokens (at most 8 tokens per step); got "
            f"{vllm_config.num_speculative_tokens}"
        )
    if cache_config.enable_prefix_caching:
        raise ValueError(
            "GDP replay does not support prefix caching yet; "
            "use --no-enable-prefix-caching"
        )
    # The op takes BF16 activations and a BF16 conv ring.
    if model_config.dtype != torch.bfloat16 or cache_config.mamba_cache_dtype not in (
        "auto",
        "bfloat16",
    ):
        raise ValueError(
            "GDP replay needs a bfloat16 model and conv cache; got model dtype "
            f"{model_config.dtype} and --mamba-cache-dtype "
            f"{cache_config.mamba_cache_dtype}"
        )
    # The trackers commit each step from the previous step's accepted counts,
    # inside one forward over the whole batch.
    if parallel_config.pipeline_parallel_size > 1:
        raise ValueError("GDP replay currently requires pipeline_parallel_size=1")
    if parallel_config.use_ubatching:
        raise ValueError("GDP replay does not support microbatching")
    speculative_config = vllm_config.speculative_config
    if (
        speculative_config is not None
        and speculative_config.enable_adaptive_verification
    ):
        raise ValueError("GDP replay does not support adaptive verification")
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance:
        # A transferred block arrives without a prefill here, so nothing would
        # reset its replay trackers.
        raise ValueError(
            "GDP replay does not support KV connectors (P/D disaggregation, "
            "KV cache offload) yet"
        )
