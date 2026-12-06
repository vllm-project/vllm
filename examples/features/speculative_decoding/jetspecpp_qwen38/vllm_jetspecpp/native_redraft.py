# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the pinned JetSpec++ same-round miss redraft on SM89."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from .native_forecast import NativeProposal
from .native_graph import (
    HIDDEN,
    LANES,
    MAX_LIVE_CONTEXT,
    TAP_WIDTH,
    _clone_frozen,
    _environment,
    _rng_indices,
)

if TYPE_CHECKING:
    from .draft_runtime import DraftRuntime, DraftSequence


class NativeMissRedraft:
    """Replay one exact-prefix J0 row on its owning draft control stream.

    The caller owns request matching and commit. This bridge neither publishes
    nor modifies the sequence. Its returned tensors survive later replays.
    """

    def __init__(
        self,
        runtime: DraftRuntime,
        reference_root: Path,
        device: torch.device,
        max_context: int,
        stream: torch.cuda.Stream,
    ) -> None:
        if type(max_context) is not int or not 1 <= max_context <= MAX_LIVE_CONTEXT:
            raise ValueError("Invalid native miss-redraft context bound")
        self.driver = runtime._driver
        self.seed = runtime.config.seed
        self.reference = Path(reference_root).resolve(strict=True)
        self.device = device
        self.max_context = max_context
        self.prefix_bucket = (max_context + 255) // 256 * 256
        self.stream = stream
        self.graph: torch.cuda.CUDAGraph | None = None
        self.disabled_reason: str | None = None

    @torch.inference_mode()
    def prepare(self) -> bool:
        """Warm and capture the H1, B16, width-zero row."""
        if self.graph is not None:
            return True
        if (
            self.device.type != "cuda"
            or torch.cuda.get_device_capability(self.device) != (8, 9)
            or self.stream.device != self.device
        ):
            self.disabled_reason = "Native miss redraft requires an SM89 stream"
            return False

        head = self.driver.head
        parameter = next(head.parameters())
        if (
            parameter.dtype != torch.bfloat16
            or parameter.device != self.device
            or head.config.hidden_size != HIDDEN
            or head.fc.in_features != TAP_WIDTH
        ):
            self.disabled_reason = "Native miss redraft requires the BF16 27B draft"
            return False
        self._capture()
        return True

    def _capture(self) -> None:
        from jetspec.engines.jetspec_plus_plus.draft.config import as_run_config
        from jetspec.engines.jetspec_plus_plus.draft.live_rows import (
            BucketPass,
            passes_chain_segments,
        )
        from jetspec.engines.jetspec_plus_plus.runtime.engine import (
            Engine,
            engine_scope,
        )
        from jetspec.engines.jetspec_plus_plus.runtime.profile import enabled
        from jetspec.engines.jetspec_plus_plus.wire.contract import (
            PARAM_WORDS,
            Offset,
            allocate_token_buffers,
        )

        environment = _environment(self.reference, self.prefix_bucket)
        config = as_run_config(environment)
        engine = Engine.from_environment(environment.copy())
        driver = self.driver
        assert self.device.index is not None
        with torch.accelerator.device_index(self.device.index):
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream), engine_scope(engine):
                if enabled() or engine.precision_draft != "bf16":
                    raise RuntimeError("Unexpected native miss-redraft profile")
                drafter = SimpleNamespace(
                    head=_clone_frozen(driver.head),
                    embed_tokens=driver.embed_tokens,
                    lm_head=_clone_frozen(driver.lm_head),
                    block_size=LANES,
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                self.vocab = drafter.lm_head.weight.shape[0]
                self.tokens = allocate_token_buffers(
                    device=self.device, capacity=self.prefix_bucket + 1, lanes=LANES
                )
                rp = torch.zeros(PARAM_WORDS, device=self.device, dtype=torch.int64)
                self.length = rp[Offset.L]
                self.length.fill_(1)
                self.rng = rp[Offset.RNG_IDX : Offset.RNG_IDX + LANES - 1]
                self.key = rp.new_zeros((1, 2))
                self.width = rp.new_zeros(1)
                self.active = rp.new_ones(1, dtype=torch.bool)
                self.prefix = torch.zeros(
                    (self.prefix_bucket, TAP_WIDTH),
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                self.tail = self.prefix.new_zeros((1, LANES, TAP_WIDTH))
                self.bucket = BucketPass(
                    drafter,
                    N=1,
                    H=1,
                    prefix_bucket=self.prefix_bucket,
                    backend="flashinfer",
                    row_capacity=1,
                    flat=True,
                    graphs=False,
                    refresh=True,
                    anchor0=True,
                    wide=True,
                    run_config=config,
                )
                self.first = passes_chain_segments(
                    rp,
                    self.tokens,
                    self.key,
                    self.active,
                    self.tail,
                    self.bucket,
                    J=0,
                    refresh_at=(),
                    T_ref=0,
                    run_config=config,
                )["A"]
                self.outputs = self.bucket.chain_outputs
                for _ in range(3):
                    self._body()
                self.stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.stream):
                    self._body()
                graph.replay()
            self.stream.synchronize()
        self.graph = graph

    def _body(self) -> None:
        self.bucket.head.update_chain(
            self.prefix, self.tail, self.length, self.width, mark=True
        )
        self.first()

    def _accept(self, sequence: DraftSequence, accepted_count: int | None) -> bool:
        if (
            sequence.closed
            or sequence.active is not None
            or sequence.selected is not None
            or not sequence.after_miss
            or sequence.round_index <= 0
            or type(accepted_count) is not int
            or not 0 <= accepted_count < LANES
            or type(sequence.anchor_token) is not int
            or not 0 <= sequence.anchor_token < self.vocab
            or sequence.true_taps.ndim != 3
        ):
            return False
        taps = sequence.true_taps
        length = taps.shape[1]
        ids = sequence.context_ids
        return (
            1 <= length <= self.max_context
            and taps.shape == (1, length, TAP_WIDTH)
            and taps.dtype == torch.bfloat16
            and taps.device == self.device
            and ids.shape == (1, length + 1)
            and ids.dtype == torch.int64
            and ids.device == self.device
        )

    @torch.inference_mode()
    def propose(self, sequence: DraftSequence) -> NativeProposal | None:
        """Use the committed verifier outcome to redraft from the exact prefix."""
        accepted_count = sequence.last_accepted_drafts
        if self.graph is None or not self._accept(sequence, accepted_count):
            return None
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Native miss redraft must run on its owning stream")
        assert accepted_count is not None
        taps, context = sequence.true_taps, sequence.context_ids
        length = taps.shape[1]
        taps.record_stream(self.stream)
        context.record_stream(self.stream)
        self.prefix[:length].copy_(taps[0])
        self.length.fill_(length)
        self.tokens.committed_ids[: length + 1].copy_(context[0])
        indices = _rng_indices(length + 1, self.seed, sequence.prompt_index)
        self.rng.copy_(indices.pin_memory(), non_blocking=True)
        self.key[0, 0].fill_(accepted_count)
        anchor = sequence.anchor_token
        self.key[0, 1].fill_(anchor)
        self.graph.replay()

        ids, p_top1 = self.outputs["final_tokens"], self.outputs["final_p_top1"]
        if (
            ids.shape != (1, LANES)
            or ids.dtype != torch.int64
            or p_top1.shape != (1, LANES)
            or p_top1.dtype != torch.float32
        ):
            raise RuntimeError("Invalid native miss-redraft row geometry")
        valid = (
            (self.outputs["err"] == 0).all()
            & (self.outputs["passes_run"] == 1).all()
            & (self.key[0, 0] == accepted_count)
            & (self.key[0, 1] == anchor)
            & (context[0, -1] == anchor)
            & (ids[0, 0] == anchor)
            & ((ids >= 0) & (ids < self.vocab)).all()
            & ((p_top1 >= 0) & (p_top1 <= 1)).all()
        )
        torch._assert_async(
            valid, "Invalid native miss redraft for the committed verdict"
        )
        return NativeProposal(ids.clone(), p_top1.clone(), "J0d0")
