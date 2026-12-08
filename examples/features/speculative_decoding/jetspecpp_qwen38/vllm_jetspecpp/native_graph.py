# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native J3-R3 draft graphs for the pinned Qwen3.8-27B JetSpec++ example."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from .draft_runtime import BLOCK_SIZE as LANES
from .draft_runtime import _verify_file
from .target_tail_consumer import stage_native_prefix

if TYPE_CHECKING:
    from .draft_runtime import DraftSnapshot

ROWS = 4
HIDDEN = 5120
TAP_WIDTH = 5 * HIDDEN
_PREFIX_ALIGNMENT = 256
MIN_LIVE_CONTEXT = 512
MAX_LIVE_CONTEXT = 2560
_REFRESH_ROWS = 64
_WIRE_ROWS = 16
_REFERENCE_FILES = {
    "draft/live_rows.py": (
        "d9bccb7e36fd65100b25021db5682de2816be7f91c3f78e45648ce468f7b49ef"
    ),
    "draft/rows.py": (
        "e708143b1016de39acd6617a70d464962e21b882f698de938cae09eddbfbc43a"
    ),
    "draft/decoder_window.py": (
        "f6600b90a8acddfa25da629f8b970abfce1e6235e6709ca678ea320edca7ceaa"
    ),
    "wire/contract.py": (
        "4af134b4a1ff14b827f622c16b75685cb4d082e67f24ab4f64ebc9569c3a97ae"
    ),
    "config/engine.json": (
        "09216b22f3963523437a33f64628dae8f1b7c0be05533b3f4783c9ba69f5e10e"
    ),
    "models/decoder_head.py": (
        "0afe17fdd843f9010638172e14f92880eab728aa7211a5e4488e7c4d56669c0e"
    ),
    "draft/chain/refresh_swap.py": (
        "8e5c8461d9ae0f56906350d0b8a60c9589515fda31366f4f9ff47d044ee73882"
    ),
    "draft/drafter.py": (
        "8d9d2aadb454e0ad55cc967b65f452db2308bbf4f1701aaf5bf05211a9a3e66c"
    ),
    "draft/publish.py": (
        "5445d5a9507c008d6574c4e1b1e799034dff2f3ac8b975f96f15ced4b8b353d3"
    ),
    "draft/method/schedule.py": (
        "3ce446df157a0918cc5beaad1673ad8f5d85817248497d537138766ef23b9a5f"
    ),
}


@dataclass(frozen=True, eq=False)
class NativeJ3Lease:
    """The private native prediction from one immutable request and round."""

    generation: int
    round_index: int
    predicted: torch.Tensor


@dataclass(frozen=True)
class NativeJ3Final:
    ids: torch.Tensor
    p_top1: torch.Tensor
    keys: torch.Tensor
    active: torch.Tensor
    finished: torch.Tensor
    passes_run: torch.Tensor
    error: torch.Tensor
    published: torch.Tensor
    wire_control: torch.Tensor


def _clone_frozen(module):
    memo = {
        id(parameter): torch.nn.Parameter(parameter.detach(), requires_grad=False)
        for parameter in module.parameters()
    }
    memo.update({id(buffer): buffer for buffer in module.buffers()})
    return copy.deepcopy(module, memo)


def _rng_indices(length, seed, prompt_index):
    generator = torch.Generator(device="cpu").manual_seed(int(seed) ^ int(prompt_index))
    return torch.randint(length, (LANES - 1,), generator=generator)


def _environment(reference, prefix_bucket):
    from jetspec.engines.jetspec_plus_plus.draft import live_rows
    from jetspec.engines.jetspec_plus_plus.launch.entry import resolve_read
    from jetspec.engines.jetspec_plus_plus.runtime.launch_env import environment_name

    root = reference / "jetspec/engines/jetspec_plus_plus"
    if Path(live_rows.__file__).resolve() != (root / "draft/live_rows.py").resolve():
        raise ValueError("Imported JetSpec++ does not match the reference root")
    for path, digest in _REFERENCE_FILES.items():
        _verify_file(root, path, digest)
    resolved = resolve_read(
        dict(
            method="jetspecpp-j1r1-b16-floor4",
            model="qwen3.8-27b-p2-cal28",
            engine="fast-sm80",
            hardware="a100-pair",
            benchmark="gsm8k-128",
        ),
        ["method.schedule.j=3", "method.schedule.r=3", 'benchmark.dataset="math500"'],
        root=root / "config",
        prompts_root=reference / "bench/jetspec_plus_plus/prompts",
    )
    environment = resolved["environment"]
    values = {
        "decoder_cache_capacity": prefix_bucket,
        "w259_c1_cache_capacity": prefix_bucket + 128,
    }
    for key, value in values.items():
        environment[environment_name("engine", f"engine_settings.{key}")] = str(value)
    return environment


def _native_adapter(driver, config):
    from jetspec.engines.jetspec_plus_plus.draft.drafter import (
        ServingContextKVHead,
        ServingCtxKVC1Stream,
    )
    from jetspec.engines.jetspec_plus_plus.draft.method.adapter import CtxKVC1Stream
    from jetspec.engines.jetspec_plus_plus.models.target_linear import DraftLinear

    head = _clone_frozen(driver.adapter)
    head.__class__ = ServingContextKVHead
    for child in head.modules():
        if type(child) is CtxKVC1Stream:
            child.__class__ = ServingCtxKVC1Stream
    DraftLinear.bind(head)
    head.run_config = config
    head._front_embed_tokens = driver.embed_tokens
    return head


def _context_geometry(max_context: int) -> tuple[int, int]:
    if (
        type(max_context) is not int
        or not MIN_LIVE_CONTEXT <= max_context <= MAX_LIVE_CONTEXT
    ):
        raise ValueError(
            f"Native J3 requires a context limit of {MIN_LIVE_CONTEXT} to "
            f"{MAX_LIVE_CONTEXT} tokens"
        )
    pages = (max_context + _PREFIX_ALIGNMENT - 1) // _PREFIX_ALIGNMENT
    return pages * _PREFIX_ALIGNMENT, max_context + 2 * LANES - 1


def native_graph_hardware_error(
    device: torch.device, stream: torch.cuda.Stream
) -> str | None:
    """Check the device qualification shared by forecast and redraft."""
    if (
        device.type != "cuda"
        or torch.version.cuda is None
        or not torch.cuda.is_available()
        or stream.device != device
    ):
        return "Native JetSpec++ requires an NVIDIA CUDA stream on the draft GPU"
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) not in ((8, 9), (12, 0)):
        return (
            f"Native JetSpec++ supports SM89 and SM120 draft GPUs, got SM{major}{minor}"
        )
    return None


class NativeJ3Graph:
    """Keep one native prediction lease on the dedicated draft stream.

    The forecast executor must order snapshot readiness on this stream before
    prediction and finalize or discard the lease before predicting again.
    Returned tensors are owned copies of the graph outputs.
    """

    def __init__(
        self,
        driver,
        reference_root,
        device: torch.device,
        max_context: int,
        stream: torch.cuda.Stream,
        *,
        target_root,
        release_root,
        stage_a_only: bool = False,
    ):
        self.prefix_bucket, self._rotary_row = _context_geometry(max_context)
        self.driver = driver
        self.reference = Path(reference_root).resolve(strict=True)
        self.target = Path(target_root).resolve(strict=True)
        self.release = Path(release_root).resolve(strict=True)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = stream.device
        self.max_context = max_context
        self.stage_a_only = stage_a_only
        self.segments = ("A",) if stage_a_only else ("A", "B1r", "B2", "C")
        self.stream = stream
        self.lock = Lock()
        self.graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self.disabled_reason: str | None = None
        self._lease: NativeJ3Lease | None = None
        self._generation: int | None = None
        self._round_index = -1
        self._prefix_length = 0
        self._prefix_pointer: int | None = None
        self._staged_target_tail = None
        self._closed = False

    @torch.inference_mode()
    def prepare(self) -> bool:
        """Warm the qualified profile and capture its static graphs at startup."""
        with self.lock:
            if self._closed:
                return False
            if self.graphs:
                return True
            if reason := native_graph_hardware_error(self.device, self.stream):
                self.disabled_reason = reason
                return False
            head = self.driver.head
            parameter = next(head.parameters())
            if (
                parameter.dtype != torch.bfloat16
                or parameter.device != self.device
                or head.fc.in_features != TAP_WIDTH
                or head.config.hidden_size != HIDDEN
            ):
                self.disabled_reason = "Native J3 requires the Qwen3.8 BF16 B16 draft"
                return False

            from jetspec.engines.jetspec_plus_plus.draft.config import as_run_config
            from jetspec.engines.jetspec_plus_plus.draft.drafter import (
                _adapter_dense_shape,
            )
            from jetspec.engines.jetspec_plus_plus.runtime.engine import (
                Engine,
                engine_scope,
            )

            environment = _environment(self.reference, self.prefix_bucket)
            self.config = as_run_config(environment)
            self.engine = Engine.from_environment(environment.copy())
            self.engine_scope = engine_scope
            with torch.accelerator.device_index(self.device.index):
                self.stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(self.stream), self.engine_scope(self.engine):
                    self._prepare_native()
                    if _adapter_dense_shape(self.adapter):
                        raise RuntimeError("Native J3 requires the released hybrid C1")
                    self._verify_capacity(self._rotary_row)
                    self._capture()
            self.stream.synchronize()
            return True

    def _prepare_native(self):
        from jetspec.engines.jetspec_plus_plus.draft.chain.refresh_swap import (
            RefreshSwap,
            check_regime,
        )
        from jetspec.engines.jetspec_plus_plus.draft.drafter import bind_front_inputs
        from jetspec.engines.jetspec_plus_plus.draft.live_rows import (
            BucketPass,
            passes_chain_segments,
        )
        from jetspec.engines.jetspec_plus_plus.draft.method.schedule import Schedule
        from jetspec.engines.jetspec_plus_plus.draft.publish import ChainPublisher
        from jetspec.engines.jetspec_plus_plus.models.decoder_head import AnchorDecoder
        from jetspec.engines.jetspec_plus_plus.wire.contract import (
            OUTCOME_WORDS,
            PARAM_WORDS,
            Offset,
            OutcomeOffset,
            allocate_token_buffers,
        )

        config = self.config
        self.adapter = _native_adapter(self.driver, config)
        drafter = SimpleNamespace(
            adapter=SimpleNamespace(head=self.adapter),
            head=_clone_frozen(self.driver.head),
            embed_tokens=self.driver.embed_tokens,
            lm_head=_clone_frozen(self.driver.lm_head),
            block_size=LANES,
            device=self.device,
            dtype=torch.bfloat16,
        )
        self.vocab = drafter.lm_head.weight.shape[0]
        decoder = AnchorDecoder.load(
            self.release / "calibration", drafter, self.target, run_config=config
        )
        self.prefix = torch.zeros(
            self.prefix_bucket, TAP_WIDTH, device=self.device, dtype=drafter.dtype
        )
        self.adapter.prime_admission_prefix(
            object(), self.prefix[:1][None], run_config=config
        )
        self.front = bind_front_inputs(
            drafter, decoder, self.prefix_bucket, run_config=config
        )
        self.front.taps.zero_()
        self.front.hybrid_recurrent.zero_()
        self.front.hybrid_conv.zero_()
        self.front.decoder_prefix_taps.zero_()
        self.tokens = allocate_token_buffers(
            device=self.device, capacity=self.prefix_bucket + 1, lanes=LANES
        )
        self.rp = torch.zeros(PARAM_WORDS, device=self.device, dtype=torch.int64)
        self.length = self.rp[Offset.L]
        self.length.fill_(1)
        self.rp[Offset.C1_START].fill_(1)
        self.rng = self.rp[Offset.RNG_IDX : Offset.RNG_IDX + LANES - 1]
        self.keys_in = torch.zeros(ROWS, 2, device=self.device, dtype=torch.long)
        self.active_in = torch.ones(ROWS, device=self.device, dtype=torch.bool)
        self.keys = torch.empty_like(self.keys_in)
        self.wire_keys = torch.empty_like(self.keys_in)
        self.active = torch.empty_like(self.active_in)
        self.fault = torch.zeros((), device=self.device, dtype=torch.long)
        self.error = torch.zeros_like(self.fault)
        self.packet = torch.zeros(OUTCOME_WORDS, device=self.device, dtype=torch.long)
        self.publisher = ChainPublisher(
            device=self.device,
            hypotheses=_WIRE_ROWS,
            row_cap=_WIRE_ROWS,
            rows=ROWS,
            lanes=LANES,
            run_config=config,
        )
        self.published = torch.empty_like(self.fault, dtype=torch.bool)
        self.bucket = BucketPass(
            drafter,
            N=1,
            H=ROWS,
            prefix_bucket=self.prefix_bucket,
            backend="flashinfer",
            row_capacity=ROWS,
            flat=True,
            graphs=False,
            refresh=True,
            anchor0=True,
            wide=True,
            run_config=config,
        )
        check_regime(run_config=config)
        swap = RefreshSwap(
            decoder,
            self.front,
            SimpleNamespace(storage=self.prefix.view(self.prefix_bucket, 5, HIDDEN)),
            rows=ROWS,
            lanes=LANES,
            run_config=config,
        )
        self.swap = swap
        schedule = Schedule.parse("J3-R3")
        self.bodies = passes_chain_segments(
            self.rp,
            self.tokens,
            self.keys,
            self.active,
            self.front.staged_hidden,
            self.bucket,
            J=schedule.j,
            refresh_at=schedule.refresh_at,
            T_ref=_REFRESH_ROWS,
            refresh_swap=swap,
            run_config=config,
        )
        self.outputs = self.bucket.chain_outputs
        self.round_tag = self.packet[OutcomeOffset.ROUND]
        self.sequence_tag = self.packet[OutcomeOffset.SEQ_ID]
        self.c1_start = self.rp[Offset.C1_START]
        self.c1_count = self.rp[Offset.C1_COUNT]
        self.lanes = torch.arange(LANES, device=self.device, dtype=torch.long)

    def _verify_capacity(self, rotary_row):
        c1 = self.adapter
        cap = self.max_context
        prefix_rows = self.prefix_bucket + LANES
        rope = getattr(c1, "_c1_rope_table", None)
        if (
            rope is None
            or any(tensor.shape[0] <= rotary_row for tensor in rope)
            or c1._c1_capacity < cap
            or self.front.c1_bucket < cap + LANES
            or self.front.hybrid_prefix_key.shape[0] < prefix_rows
            or self.front.hybrid_prefix_value.shape[0] < prefix_rows
            or self.tokens.committed_ids.numel() < cap + 1
        ):
            raise RuntimeError("Native J3 has insufficient prefix or rotary capacity")
        refresh_extent = max(c1._c1_capacity + LANES, cap + LANES + _REFRESH_ROWS)
        if any(
            tensor.shape[-2] < refresh_extent for layer in c1._c1_kv for tensor in layer
        ):
            raise RuntimeError("Native J3 refresh scratch exceeds adapter K/V capacity")
        rows = self.bucket.head
        pages = self.prefix_bucket + LANES + 2 * ROWS * LANES
        if (
            rows.backend != "flashinfer"
            or rows.layout.num_kv != pages
            or rows.custom_mask_buffer.numel() < ROWS * LANES * pages // 8
        ):
            raise RuntimeError("Native J3 FlashInfer page or mask geometry differs")

    def _capture(self):
        bodies = {
            "append": self._append_body,
            "predict": self._query_body,
            "final": self._final_body,
        }
        for _ in range(2):
            for body in bodies.values():
                body()
        self.stream.synchronize()
        graphs = {}
        for name, body in bodies.items():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                body()
            graph.replay()
            graphs[name] = graph
        self.graphs = graphs

    def _append_body(self):
        positions = self.c1_start + self.lanes
        slots = torch.where(
            self.lanes < self.c1_count,
            positions,
            self.adapter._c1_capacity + self.lanes,
        )
        self.adapter._c1_extension_step(
            self.front.taps.view(1, LANES, -1), positions[None], slots
        )

    def _query_body(self):
        self.adapter.c1_chain_body(self.rp, self.tokens, self.front, self.bucket)

    def _final_body(self):
        valid = (
            (self.keys_in[:, 0] >= 0)
            & (self.keys_in[:, 0] < LANES)
            & (self.keys_in[:, 1] >= 0)
            & (self.keys_in[:, 1] < self.vocab)
        )
        self.active.copy_(self.active_in & valid & ~self.fault.bool())
        self.keys.copy_(torch.where(self.active[:, None], self.keys_in, 0))
        self.wire_keys.copy_(torch.where(self.active[:, None], self.keys_in, -1))
        self.bucket.head.update_chain(
            self.prefix, self.front.staged_hidden, self.length, self.keys[:, 0] + 1
        )
        for name in self.segments:
            self.bodies[name]()
        self.error.copy_(
            self.outputs["err"][0]
            | ((self.active_in & ~self.active).any().long() << 16)
            | ((self.fault != 0).long() << 17)
        )
        self.publisher.body(
            self.packet,
            self.outputs["final_tokens"],
            self.wire_keys,
            self.outputs["final_p_top1"],
            self.published,
        )

    def _check_stream(self):
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Native J3 must run on its owning forecast stream")

    def _prefix_start(self, generation, round_index, length, pointer):
        if self._generation is None or generation > self._generation:
            return 0
        if (
            generation < self._generation
            or round_index <= self._round_index
            or length <= self._prefix_length
            or pointer == self._prefix_pointer
        ):
            return None
        return self._prefix_length

    def _accept(self, snapshot: DraftSnapshot) -> bool:
        if snapshot.prefix is None:
            return False
        n = snapshot.prefix.length
        return (
            1 <= n <= self.max_context
            and snapshot.true_taps.shape == (1, n, TAP_WIDTH)
            and snapshot.true_taps.dtype == torch.bfloat16
            and snapshot.true_taps.device == self.device
            and snapshot.context_ids.shape == (1, n + 1)
            and snapshot.context_ids.dtype == torch.int64
            and snapshot.context_ids.device == self.device
            and snapshot.source.token_ids.shape == (LANES - 1,)
            and snapshot.source.token_ids.dtype == torch.int64
            and snapshot.source.token_ids.device == self.device
        )

    def _stage_inputs(self, snapshot: DraftSnapshot) -> None:
        n = snapshot.prefix.length
        source = snapshot.source
        for tensor in (snapshot.true_taps, snapshot.context_ids, source.token_ids):
            tensor.record_stream(self.stream)
        self.prefix[:n].copy_(snapshot.true_taps[0])
        if not stage_native_prefix(self, snapshot):
            (recurrent, conv), (key, value) = snapshot.prefix.states
            for target, candidate in (
                (self.front.hybrid_recurrent, recurrent),
                (self.front.hybrid_conv, conv),
                (self.front.hybrid_prefix_key[:n], key),
                (self.front.hybrid_prefix_value[:n], value),
            ):
                if target.dtype != candidate.dtype or candidate.device != self.device:
                    raise ValueError(
                        "Hybrid prefix state differs from the native graph"
                    )
                candidate.record_stream(self.stream)
                target.copy_(candidate.reshape_as(target))
        self.length.fill_(n)
        self.sequence_tag.fill_(source.generation)
        self.round_tag.fill_(source.round_index)
        self.tokens.committed_ids[: n + 1].copy_(snapshot.context_ids[0])
        self.tokens.pending_draft_ids.copy_(source.token_ids)
        indices = _rng_indices(n + 1, self.driver.config.seed, snapshot.prompt_index)
        self.rng.copy_(indices.pin_memory(), non_blocking=True)

    def _stage_append(self, taps, start, finish):
        count = finish - start
        self.c1_start.fill_(start)
        self.c1_count.fill_(count)
        self.front.taps[count:].zero_()
        if count:
            self.front.taps[:count].copy_(taps[0, start:finish].view(count, 5, HIDDEN))

    def _prime_snapshot(self, snapshot, start):
        self._stage_inputs(snapshot)
        if start == 0:
            taps = snapshot.true_taps
            length = snapshot.prefix.length
            cos, sin = self.adapter._c1_rope_table
            positions = torch.arange(length, device=self.device)[None]
            # The released hybrid arm's original _eager_extend uses this
            # per-layer projection, with precision already bound at startup.
            projected = self.adapter._cache_project(
                taps, positions, cos[:length][None], sin[:length][None]
            )
            for destination, source in zip(self.adapter._c1_kv, projected, strict=True):
                for cache, values in zip(destination, source, strict=True):
                    cache[:, :, :length].copy_(values)
            start = length
        n = snapshot.prefix.length
        while n - start > LANES:
            finish = start + LANES
            self._stage_append(snapshot.true_taps, start, finish)
            self.graphs["append"].replay()
            start = finish
        self._stage_append(snapshot.true_taps, start, n)

    @torch.inference_mode()
    def predict(self, snapshot: DraftSnapshot) -> NativeJ3Lease | None:
        """Return the sole native C1 prediction, or None for unsupported input."""
        with self.lock:
            if not self.graphs or self._lease is not None or not self._accept(snapshot):
                return None
            self._check_stream()
            source = snapshot.source
            n = snapshot.prefix.length
            pointer = snapshot.true_taps.data_ptr()
            start = self._prefix_start(
                source.generation, source.round_index, n, pointer
            )
            if start is None:
                return None
            self._prime_snapshot(snapshot, start)
            self.graphs["predict"].replay()
            lease = NativeJ3Lease(
                source.generation, source.round_index, self.front.staged_hidden.clone()
            )
            self._generation = source.generation
            self._round_index = source.round_index
            self._prefix_length = n
            self._prefix_pointer = pointer
            self._lease = lease
            return lease

    def _packet(self, packet):
        keys, active, fault = packet.keys, packet.active, packet.fault
        if (
            keys.shape != (ROWS, 2)
            or keys.dtype != torch.int64
            or keys.device != self.device
            or active.shape != (ROWS,)
            or active.dtype != torch.bool
            or active.device != self.device
            or fault.shape != ()
            or fault.dtype not in (torch.int64, torch.bool)
            or fault.device != self.device
        ):
            return None
        return keys, active, fault

    @torch.inference_mode()
    def finalize(self, lease: NativeJ3Lease, packet) -> NativeJ3Final | None:
        """Consume a lease and its exact ordered same-stream selection packet."""
        with self.lock:
            if self._lease is None or lease is not self._lease:
                return None
            self._check_stream()
            try:
                inputs = self._packet(packet)
                if inputs is None:
                    return None
                keys, active, fault = inputs
                for tensor in inputs:
                    tensor.record_stream(self.stream)
                self.keys_in.copy_(keys)
                self.active_in.copy_(active)
                self.fault.copy_(fault)
                self.graphs["final"].replay()
                return NativeJ3Final(
                    ids=self.outputs["final_tokens"].clone(),
                    p_top1=self.outputs["final_p_top1"].clone(),
                    keys=self.wire_keys.clone(),
                    active=self.active.clone(),
                    finished=self.outputs["finished"].clone(),
                    passes_run=self.outputs["passes_run"].clone(),
                    error=self.error.clone(),
                    published=self.published.clone(),
                    wire_control=self.publisher.views[1][0].clone(),
                )
            finally:
                self._lease = None

    def discard(self, lease: NativeJ3Lease) -> bool:
        """Retire an unused lease without waiting on the owner stream."""
        with self.lock:
            if self._lease is None or lease is not self._lease:
                return False
            self._check_stream()
            self._lease = None
            return True

    def close(self) -> None:
        with self.lock:
            if self.graphs:
                self.stream.synchronize()
                self.graphs.clear()
            self._lease = None
            self._closed = True
