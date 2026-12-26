# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Original JetSpec++ A1 selection and final candidate publication."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .draft_runtime import BLOCK_SIZE, DraftBlock

if TYPE_CHECKING:
    from .draft_runtime import DraftRuntime, DraftSnapshot
    from .native_graph import NativeJ3Final, NativeJ3Graph, NativeJ3Lease

ROWS = 4
_BLEND_FIELDS = ("a", "b", "c", "argmax", "top", "pos")
_TAU_LABELS = ("J0d0", "J1", "J2")
_CACHE_ROWS_SHA = "5dcede97f20ff45494d7a3e0176064ee3bb60183c00e84ad6df0a0f2495e4c27"
_TOPK_SELECT_SHA = "a3a73c64fe5b3619c3cf7b145f3b4a35734c5bd1771c4a530dfe2f048147054e"


def paper_tau_label(label):
    """Use the serving calibration cap while retaining the physical pass label."""
    return "J2" if label == "J3" else label


@dataclass(frozen=True)
class NativeA1Packet:
    """Private forecast-stream tensors for the leased round's final graph."""

    keys: torch.Tensor
    active: torch.Tensor
    fault: torch.Tensor


@dataclass(frozen=True)
class NativeProposal:
    ids: torch.Tensor
    p_top1: torch.Tensor
    label: str
    predicted: None = None


class ForecastNativeA1:
    """Select, refine and publish candidates on one forecast stream."""

    def __init__(self, runtime: DraftRuntime, bridge: NativeJ3Graph):
        self.runtime = runtime
        self.bridge = bridge
        self.graph = None

    @torch.inference_mode()
    def prepare(self) -> bool:
        from jetspec.engines.jetspec_plus_plus.draft.live_rows import (
            rows_chain_home_words,
        )
        from jetspec.engines.jetspec_plus_plus.draft.method.cache_rows import (
            cache_rows_chain,
        )
        from jetspec.engines.jetspec_plus_plus.runtime.config_values import (
            config_values,
        )
        from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import (
            kernel_value,
        )
        from jetspec.engines.jetspec_plus_plus.runtime.pass_labels import (
            chain_labels,
            chain_tau_values,
        )
        from jetspec.engines.jetspec_plus_plus.wire.contract import Offset

        if self.graph is not None:
            return True
        runtime, bridge = self.runtime, self.bridge
        if not bridge.graphs:
            return False
        config = runtime.config
        self.decoder = bridge.swap.decoder
        if (
            bridge.device != runtime.device
            or config.schedule != "J3-R3"
            or config.rows_min != ROWS
            or config.rows_cap != ROWS
            or config.rows_fill_zero
            or config.anchor_cap != 32
            or runtime._anchor_threshold != 1.0
            or not self.decoder._uses_shipped_state
            or bridge.front.select_cap != config.anchor_cap
            or bridge.front.lanes != BLOCK_SIZE
        ):
            return False
        values = config_values(bridge.config)
        if values.get("engine.engine_settings.decoder_frame") != "wire":
            return False
        root = bridge.reference / "jetspec/engines/jetspec_plus_plus"
        for name, expected in (
            ("draft/method/cache_rows.py", _CACHE_ROWS_SHA),
            ("draft/heads/topk_select.py", _TOPK_SELECT_SHA),
        ):
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Native A1 expected the pinned JetSpec++ file {name}")

        bridge._check_stream()
        with bridge.engine_scope(bridge.engine):
            if (
                chain_labels(run_config=bridge.config) != _TAU_LABELS
                or kernel_value("rows_k3", "0") != "0"
                or kernel_value("refine_k3", "0") != "1"
            ):
                return False
            self.cache_rows = cache_rows_chain
            self.offset = Offset
            self.coefficients = tuple(
                runtime._blend_coefficients[k] for k in _BLEND_FIELDS
            )
            self.temperature = runtime._row_temperature
            rp = bridge.rp
            self.prior = rp.new_zeros(BLOCK_SIZE, dtype=torch.float32)
            self.slots = torch.arange(ROWS, device=bridge.device)
            self.tau = rp.new_tensor(
                chain_tau_values(runtime._row_tau, run_config=bridge.config),
                dtype=torch.float64,
            )
            self.out = {
                "keys": rp.new_empty((ROWS, 2)),
                "active": rp.new_empty(ROWS, dtype=torch.bool),
                "requested": rp.new_empty(1),
                "row_home": rp.new_empty(rows_chain_home_words(ROWS, BLOCK_SIZE)),
                "err": rp.new_empty(1),
            }
            bridge.front.selection_thresholds.fill_(runtime._anchor_threshold)
            rp[Offset.TAU_IDX].zero_()
            rp[Offset.AFTER_MISS].zero_()
            for _ in range(2):
                self._body()
            bridge.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=bridge.stream):
                self._packet = self._body()
            self.graph = graph
            self._host_words = torch.empty(
                4 + 5 * ROWS, dtype=torch.int64, pin_memory=True
            )
            self._readback = torch.cuda.Event(blocking=True)
            self._readback.record(bridge.stream)
        return True

    def _body(self):
        bridge = self.bridge
        rp = bridge.rp
        logits, ids, probabilities, pack = self.decoder._stateful_decoder_chain_body(
            rp, bridge.tokens, bridge.front, bridge.bucket
        )
        keys, _, requested, _, error = self.cache_rows(
            bridge.tokens.pending_draft_ids,
            ids,
            probabilities,
            pack,
            logits,
            self.prior,
            ROWS,
            coefficients=self.coefficients,
            miss=rp[self.offset.AFTER_MISS],
            tau_idx=rp[self.offset.TAU_IDX],
            correction=rp[self.offset.CORRECTION],
            tau_table=self.tau,
            temperature=self.temperature,
            out=self.out,
            floor=ROWS,
            fill_zero=False,
            control=rp,
        )
        claimed = self.slots < requested
        accepted, bonus = keys.unbind(1)
        invalid = (
            (accepted < 0)
            | (accepted >= BLOCK_SIZE)
            | (bonus < 0)
            | (bonus >= bridge.vocab)
        )
        fault = (
            (error != 0)
            | (requested <= 0)
            | (requested > BLOCK_SIZE * bridge.front.select_cap)
            | (claimed & invalid).any()
        ).reshape(())
        active = claimed & ~fault
        return NativeA1Packet(keys.masked_fill(~active[:, None], -1), active, fault)

    @torch.inference_mode()
    def select(
        self, snapshot: DraftSnapshot, lease: NativeJ3Lease
    ) -> NativeA1Packet | None:
        """Return an owned device packet for the current lease, if compatible."""
        source = snapshot.source
        label = paper_tau_label(source._result.label)
        p_top1 = source._result.p_top1
        bridge = self.bridge
        if (
            self.graph is None
            or lease is None
            or lease is not bridge._lease
            or (lease.generation, lease.round_index)
            != (source.generation, source.round_index)
            or label not in _TAU_LABELS
            or p_top1.device != bridge.device
            or p_top1.dtype not in (torch.float32, torch.float64, torch.bfloat16)
            or p_top1.shape != (1, BLOCK_SIZE)
        ):
            return None
        bridge._check_stream()
        # This is A1_hyp for the next round. An already-installed true-state J0
        # must still predict every acceptance length, even after an incoming miss.
        rp = bridge.rp
        rp[self.offset.AFTER_MISS].zero_()
        rp[self.offset.CORRECTION].fill_(source.anchor_token)
        rp[self.offset.TAU_IDX].fill_(_TAU_LABELS.index(label))
        p_top1.record_stream(bridge.stream)
        self.prior.copy_(p_top1[0])
        self.graph.replay()
        packet = self._packet
        return NativeA1Packet(
            packet.keys.clone(), packet.active.clone(), packet.fault.clone()
        )

    def forecast(
        self, snapshot: DraftSnapshot
    ) -> dict[tuple[int, int], DraftBlock] | None:
        lease = self.bridge.predict(snapshot)
        if lease is None:
            return None
        try:
            packet = self.select(snapshot, lease)
            if packet is None:
                return None
            final = self.bridge.finalize(lease, packet)
            if final is None:
                raise RuntimeError("Native J3 dropped the selection packet")
            return self._unpack(final, snapshot.source)
        finally:
            self.bridge.discard(lease)

    def _unpack(
        self, final: NativeJ3Final, source: DraftBlock
    ) -> dict[tuple[int, int], DraftBlock] | None:
        from jetspec.engines.jetspec_plus_plus.draft.method.schedule import (
            completed_label,
        )

        ids, probabilities = final.ids, final.p_top1
        keys, active = final.keys, final.active
        vocab = self.bridge.vocab
        if (
            ids.shape != (ROWS, BLOCK_SIZE)
            or ids.dtype != torch.int64
            or probabilities.shape != ids.shape
            or probabilities.dtype != torch.float32
            or keys.shape != (ROWS, 2)
            or keys.dtype != torch.int64
            or active.shape != (ROWS,)
            or active.dtype != torch.bool
            or final.passes_run.shape != active.shape
            or final.wire_control.shape != (2,)
        ):
            raise ValueError("Invalid native J3 publication geometry")
        valid = (
            ((ids >= 0) & (ids < vocab)).all(dim=1)
            & ((probabilities[:, 1:] >= 0) & (probabilities[:, 1:] <= 1)).all(dim=1)
            & (ids[:, 0] == keys[:, 1])
        )
        header = torch.cat(
            (
                final.wire_control,
                final.error.reshape(1),
                final.published.long().reshape(1),
            )
        )
        metadata = torch.cat(
            (keys, active[:, None], valid[:, None], final.passes_run[:, None]), dim=1
        )
        self._host_words.copy_(
            torch.cat((header, metadata.flatten())), non_blocking=True
        )
        self._readback.record(self.bridge.stream)
        # Only the dedicated forecast thread waits to decode the owned packet.
        self._readback.synchronize()
        generation, round_index, error, published, *words = self._host_words.tolist()
        if (
            generation != source.generation
            or round_index != source.round_index + 1
            or not published
        ):
            raise RuntimeError("Invalid native J3 publication tag")
        if error:
            if error == (1 << 17) and not any(words[2::5]):
                return None
            raise RuntimeError(f"Invalid native J3 publication status {error}")
        candidates = {}
        max_passes = 1 if self.bridge.stage_a_only else 4
        for row, start in enumerate(range(0, len(words), 5)):
            accepted, anchor, enabled, row_valid, passes = words[start : start + 5]
            if not enabled:
                if (accepted, anchor) != (-1, -1):
                    raise RuntimeError("Inactive native row had an outcome key")
                continue
            lookup = (accepted, anchor)
            if (
                not 0 <= accepted < BLOCK_SIZE
                or not 0 <= anchor < vocab
                or not 1 <= passes <= max_passes
                or lookup in candidates
                or not row_valid
            ):
                raise RuntimeError("Invalid native J3 candidate")
            result = NativeProposal(
                ids[row : row + 1],
                probabilities[row : row + 1],
                completed_label(passes, max_depth=3),
            )
            candidates[lookup] = DraftBlock(
                generation, round_index, anchor, result.ids[0, 1:], result
            )
        return candidates
