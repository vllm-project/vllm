# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline Parallelism utils for V2 Model Runner."""

import queue
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)

PP_POSITIONS_KEY = "pp_positions"


@dataclass(slots=True)
class PendingRecv:
    """Per-step slot data for a deferred postprocess on the main stream."""

    event: torch.cuda.Event | None

    sampled_tokens: torch.Tensor  # [num_reqs, sample_len]
    num_sampled: torch.Tensor  # [num_reqs]
    num_rejected: torch.Tensor  # [num_reqs]
    idx_mapping: torch.Tensor  # [num_reqs]
    idx_mapping_np: np.ndarray  # [num_reqs]
    # Records which rows need a deferred postprocess (bool).
    need_sampled_mask: np.ndarray  # [num_reqs]
    # Snapshot of slot generation counters at receive time, used to
    # detect requests aborted since then.
    gen_at_receive_np: np.ndarray  # [num_reqs]
    draft_tokens: torch.Tensor | None = None  # [num_reqs, num_speculative_steps]
    # Set instead of `event` when the broadcast travelled over gloo.
    cpu_recv: "_CpuRecv | None" = None


class _CpuRecv:
    """One in-flight gloo broadcast, filled in by the relay's recv thread."""

    __slots__ = ("enqueued", "event", "error")

    def __init__(self) -> None:
        self.enqueued = threading.Event()
        self.event = torch.cuda.Event()
        self.error: BaseException | None = None

    def wait_enqueued(self) -> None:
        """Block until the H2D copy is on the stream, so `event` is recordable.
        Only the enqueue is waited on; the copy itself stays a GPU-side
        dependency of the consuming stream."""
        self.enqueued.wait()
        if self.error is not None:
            raise self.error


class _CpuSampledRelay:
    """Carries the PP sampled-token broadcast over gloo instead of NCCL.

    A NCCL broadcast leaves one CTA resident on an SM until the peer produces
    the tokens, which under PP decode is most of a step. A kernel that needs
    every SM at once -- MegaMoE's `grid_sync` over `num_sms` CTAs at one CTA per
    SM -- cannot become resident while that SM is held, so the two pipeline
    microbatches serialize. Gloo occupies no SM at all, and the payload is a few
    KB that is only consumed `pp_size` steps later, so a worker thread hides its
    latency and the enqueue stays off the calling thread.
    """

    def __init__(
        self,
        group,
        src_rank: int,
        device: torch.device,
        max_num_reqs: int,
        max_sample_len: int,
        pool_depth: int,
    ) -> None:
        self.group = group
        self.src_rank = src_rank
        self.device = device
        self.stream = torch.cuda.Stream(device)
        self.max_bytes = self._nbytes(max_num_reqs, max_sample_len)
        self._free = deque(
            torch.empty(self.max_bytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(max(2, pool_depth))
        )
        self._free_lock = threading.Condition()
        # A PP rank either only sends (the last stage) or only receives, so one
        # worker thread keeps the collectives on `group` strictly ordered.
        self.tasks: queue.Queue = queue.Queue()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    @staticmethod
    def _nbytes(num_reqs: int, sample_len: int) -> int:
        return num_reqs * sample_len * 8 + 2 * num_reqs * 4

    def _pack(self, buf: torch.Tensor, num_reqs: int, sample_len: int):
        """Split `buf` into the three fields, laid out back to back. Both sides
        pack identically, which is what lets them agree on the broadcast length
        without exchanging it -- as the NCCL path already relies on."""
        end = self._nbytes(num_reqs, sample_len)
        sampled = buf[: num_reqs * sample_len * 8].view(torch.int64)
        rest = buf[num_reqs * sample_len * 8 : end].view(torch.int32)
        return (
            sampled.view(num_reqs, sample_len),
            rest[:num_reqs],
            rest[num_reqs:],
            end,
        )

    def _acquire(self) -> torch.Tensor:
        with self._free_lock:
            while not self._free:
                self._free_lock.wait(1.0)
                if self.error is not None:
                    raise self.error
            return self._free.popleft()

    def _release(self, buf: torch.Tensor) -> None:
        with self._free_lock:
            self._free.append(buf)
            self._free_lock.notify()

    def _serve(self) -> None:
        # Stream and device selection are thread-local.
        torch.accelerator.set_device_index(self.device.index)
        while True:
            task = self.tasks.get()
            if task is None:
                return
            try:
                # The caller allocates the device buffers under inference mode,
                # so writing them from this thread needs it too.
                with torch.inference_mode():
                    task()
            except BaseException as e:  # noqa: BLE001 - surfaced at consume
                self.error = e

    def post_send(
        self,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        main_stream: torch.cuda.Stream,
    ) -> None:
        if self.error is not None:
            raise self.error
        num_reqs, sample_len = sampled_tokens.shape
        assert sampled_tokens.dtype == torch.int64
        assert num_sampled.dtype == num_rejected.dtype == torch.int32
        buf = self._acquire()
        dst_sampled, dst_sampled_n, dst_rejected_n, nbytes = self._pack(
            buf, num_reqs, sample_len
        )
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            dst_sampled.copy_(sampled_tokens, non_blocking=True)
            dst_sampled_n.copy_(num_sampled, non_blocking=True)
            dst_rejected_n.copy_(num_rejected, non_blocking=True)
            ready = self.stream.record_event()
        for tensor in (sampled_tokens, num_sampled, num_rejected):
            tensor.record_stream(self.stream)

        def send() -> None:
            ready.synchronize()
            try:
                torch.distributed.broadcast(
                    buf[:nbytes], src=self.src_rank, group=self.group
                )
            finally:
                self._release(buf)

        self.tasks.put(send)

    def post_recv(
        self,
        sampled_tokens: torch.Tensor,
        combined: torch.Tensor,
    ) -> _CpuRecv:
        if self.error is not None:
            raise self.error
        num_reqs, sample_len = sampled_tokens.shape
        buf = self._acquire()
        handle = _CpuRecv()
        # Written on the relay stream, read on the main stream.
        sampled_tokens.record_stream(self.stream)
        combined.record_stream(self.stream)

        def recv() -> None:
            try:
                src_sampled, src_sampled_n, src_rejected_n, nbytes = self._pack(
                    buf, num_reqs, sample_len
                )
                torch.distributed.broadcast(
                    buf[:nbytes], src=self.src_rank, group=self.group
                )
                with torch.cuda.stream(self.stream):
                    sampled_tokens.copy_(src_sampled, non_blocking=True)
                    combined[0].copy_(src_sampled_n, non_blocking=True)
                    combined[1].copy_(src_rejected_n, non_blocking=True)
                    handle.event.record(self.stream)
                handle.enqueued.set()
            except BaseException as e:  # noqa: BLE001
                handle.error = e
                handle.enqueued.set()
                self._release(buf)
                return
            # The pinned source must outlive the async copy above.
            handle.event.synchronize()
            self._release(buf)

        self.tasks.put(recv)
        return handle


def compute_need_sampled_mask(input_batch: InputBatch) -> np.ndarray | None:
    """Return a bool array of shape `[input_batch.num_reqs]` marking requests
    with outputs that might be needed in a subsequent (decode) step.
    Returns None if no sampled outputs are needed in the requests' next step."""
    old_computed = input_batch.num_computed_tokens_np
    prefill_len = input_batch.prefill_len_np
    # Exclude non-final prefill chunks (they don't produce a sample).
    need_sampled_mask = old_computed + input_batch.num_scheduled_tokens >= prefill_len
    if input_batch.max_seq_len_np is not None:
        # Also exclude final prefill chunks whose single sampled token reaches
        # the request's length cap.
        finished_prefill = prefill_len + 1 >= input_batch.max_seq_len_np
        finished_prefill &= input_batch.is_prefilling_np
        need_sampled_mask &= ~finished_prefill
    return need_sampled_mask if need_sampled_mask.any() else None


class PPHandler:
    """Runs the PP sampled-token broadcast/recv on a side stream so the
    default stream isn't gated by the matching peer call. Step T's recv is
    consumed at step T+pp_size via `get_prev_sampled_outputs`.

    Uses a dedicated NCCL communicator (sibling of the PP `device_group`)
    for the broadcast so it does not serialize on the wire with the
    inter-stage hidden-state p2p send/recv ops.
    """

    def __init__(
        self, max_num_reqs: int, num_speculative_steps: int, device: torch.device
    ):
        self.is_last_rank = get_pp_group().is_last_rank
        self.last_rank = get_pp_group().last_rank
        self.max_sample_len = num_speculative_steps + 1
        self.num_speculative_steps = num_speculative_steps
        self.device = device
        self.main_stream = torch.cuda.current_stream(device)
        self.broadcast_stream = torch.cuda.Stream(device)

        # On non-last ranks, a FIFO with one entry per in-flight step: the entry
        # pushed by step T's `receive` is consumed pp_size steps later. Pre-seeded
        # with pp_size None placeholders so the first pp_size consumes are no-ops.
        # None means no postprocess is pending for that step (broadcast skipped).
        # Only XPU can disable microbatching via VLLM_XPU_PP_MICROBATCH.
        ring_depth = get_pp_group().world_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            ring_depth = 1
        self.queue: deque[PendingRecv | None] = (
            deque() if self.is_last_rank else deque([None] * ring_depth)
        )

        # Per req-index generation counter, incremented every time a request
        # index is freed in RequestStats. Used for invalidating freed req data
        # between PP decodes.
        self.req_idx_gen_np = np.zeros(max_num_reqs, dtype=np.int32)

        # Dedicated subgroup for the sampled-token broadcast.
        self.broadcast_group = get_pp_group().make_sibling_device_group(
            group_desc="pp_broadcast"
        )
        # Carry the broadcast over gloo instead. Gated on the static
        # spec-decode width so every rank reaches the same decision without
        # exchanging anything; the draft broadcast has no CPU path yet.
        self.cpu_relay: _CpuSampledRelay | None = None
        if envs.VLLM_PP_SAMPLED_BROADCAST_CPU:
            if num_speculative_steps:
                logger.warning_once(
                    "VLLM_PP_SAMPLED_BROADCAST_CPU=1 is ignored with %d "
                    "speculative steps: the draft-token broadcast has no CPU "
                    "path, so falling back to NCCL.",
                    num_speculative_steps,
                )
            else:
                pp_group = get_pp_group()
                self.cpu_relay = _CpuSampledRelay(
                    # Its own gloo communicator: the relay thread runs
                    # concurrently with the metadata traffic on `cpu_group`,
                    # and interleaved collectives on one group can mismatch.
                    pp_group.make_sibling_cpu_group(group_desc="pp_broadcast_cpu"),
                    pp_group.last_rank,
                    device,
                    max_num_reqs,
                    self.max_sample_len,
                    ring_depth + 2,
                )
                logger.info_once(
                    "PP sampled-token broadcast runs over gloo (%d bytes/step, "
                    "pool depth %d); no SM is held while waiting on the peer.",
                    self.cpu_relay.max_bytes,
                    ring_depth + 2,
                )
        # Whether sampled tokens were broadcast this step.
        self.sampled_tokens_broadcast = False
        # Aux hidden states taken by earlier stages, and by this non-last stage.
        self.upstream_aux_keys: tuple[str, ...] = ()
        self.local_aux_keys: tuple[str, ...] = ()
        self.num_aux_hidden_states = 0
        # Whether positions depend on encoder outputs, which only the first
        # stage has, so later stages use the first stage's positions.
        self.relay_positions = False

    def on_req_idx_freed(self, req_idx: int) -> None:
        self.req_idx_gen_np[req_idx] += 1

    def _sample_len(self, input_batch: InputBatch) -> int:
        # Width of the sampled-token broadcast. Must be the same on all ranks.
        return self.max_sample_len if input_batch.num_draft_tokens > 0 else 1

    def configure_aux_hidden_state_relay(self, model: torch.nn.Module) -> None:
        from vllm.model_executor.models.interfaces import get_eagle_decoder

        decoder = get_eagle_decoder(model)
        assert decoder is not None
        self.upstream_aux_keys, self.local_aux_keys = (
            decoder.aux_hidden_state_slot_keys()
        )
        self.num_aux_hidden_states = len(decoder.aux_hidden_state_layers)

    def relay_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        output_intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        """Forward earlier stages' aux hidden states next to this stage's."""
        missing = [
            key
            for key in self.local_aux_keys
            if key not in output_intermediate_tensors.tensors
        ]
        if missing:
            raise RuntimeError(
                f"The model did not send aux hidden states {missing} to the next "
                "PP stage; its forward must add pack_local_aux_hidden_states() "
                "to the IntermediateTensors it returns."
            )
        if not self.upstream_aux_keys:
            return output_intermediate_tensors
        assert intermediate_tensors is not None
        return IntermediateTensors(
            output_intermediate_tensors.tensors
            | {key: intermediate_tensors[key] for key in self.upstream_aux_keys}
        )

    def add_positions_buffer(
        self,
        intermediate_tensors: IntermediateTensors,
        max_num_tokens: int,
        num_dims: int,
    ) -> None:
        """Add the relayed positions to the persistent intermediate tensors,
        which every PP transport checks received tensors against."""
        if not self.relay_positions:
            return
        intermediate_tensors[PP_POSITIONS_KEY] = torch.zeros(
            (max_num_tokens, num_dims), dtype=torch.int64, device=self.device
        )

    def send_positions(
        self, output_intermediate_tensors: IntermediateTensors, positions: torch.Tensor
    ) -> IntermediateTensors:
        """Add this step's positions to the tensors sent to the next stage."""
        if not self.relay_positions:
            return output_intermediate_tensors
        # Token-major, since IntermediateTensors are sliced along dim 0.
        token_major = positions.movedim(-1, 0).contiguous()
        return IntermediateTensors(
            output_intermediate_tensors.tensors | {PP_POSITIONS_KEY: token_major}
        )

    def receive_positions(
        self,
        intermediate_tensors: IntermediateTensors,
        positions: torch.Tensor,
        num_tokens: int,
    ) -> None:
        """Overwrite the locally prepared positions with the first stage's."""
        if not self.relay_positions:
            return
        received = intermediate_tensors[PP_POSITIONS_KEY][:num_tokens]
        positions[..., :num_tokens].copy_(received.movedim(0, -1))

    def add_upstream_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        model_output: torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Turn the last stage's model output, which carries only the aux hidden
        states this stage took, into the full list the speculator reads. Call it
        once per forward."""
        if isinstance(model_output, tuple):
            hidden_states, aux_hidden_states = model_output
        else:
            hidden_states, aux_hidden_states = model_output, []
        if self.upstream_aux_keys:
            assert intermediate_tensors is not None
            aux_hidden_states = [
                intermediate_tensors[key] for key in self.upstream_aux_keys
            ] + aux_hidden_states
        if len(aux_hidden_states) != self.num_aux_hidden_states:
            raise RuntimeError(
                f"The last PP stage has {len(aux_hidden_states)} aux hidden states "
                f"for {self.num_aux_hidden_states} requested layers; the model's "
                "forward must take them at global layer indices."
            )
        return hidden_states, aux_hidden_states

    def get_prev_sampled_outputs(self) -> dict[str, torch.Tensor | None] | None:
        """Consume the entry from pp_size steps ago and wait for its recv event,
        then filter out entries whose request was freed since `receive`.
        """
        if not self.queue:
            return None
        slot = self.queue.popleft()
        # Reserve this step's slot; `receive` overwrites it if applicable.
        self.queue.append(None)
        if slot is None:
            return None
        if slot.cpu_recv is not None:
            # Host-side wait only for the enqueue; the copy itself stays a
            # GPU-side dependency of the main stream.
            slot.cpu_recv.wait_enqueued()
            self.main_stream.wait_event(slot.cpu_recv.event)

        # Skip requests which did not need sampled output and/or those already
        # finished. The post_update kernel skips the -1 entries.
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        idx_mapping = slot.idx_mapping
        if exclude_mask.any():
            if exclude_mask.all():
                # No states require update anymore.
                return None
            # Filter excluded request indices.
            idx_mapping_np = np.where(exclude_mask, -1, slot.idx_mapping_np)
            idx_mapping = async_tensor_h2d(idx_mapping_np, device=self.device)

        if slot.event is not None:
            self.main_stream.wait_event(slot.event)
        return dict(
            sampled_tokens=slot.sampled_tokens,
            num_sampled=slot.num_sampled,
            num_rejected=slot.num_rejected,
            idx_mapping=idx_mapping,
            draft_tokens=slot.draft_tokens,
        )

    def broadcast_drafts(self, draft_tokens: torch.Tensor) -> None:
        """Broadcast draft proposals so non-last ranks can embed real token ids."""
        assert self.is_last_rank
        if self.sampled_tokens_broadcast:
            with torch.cuda.stream(self.broadcast_stream):
                self.broadcast_stream.wait_stream(self.main_stream)
                torch.distributed.broadcast(
                    draft_tokens, src=self.last_rank, group=self.broadcast_group
                )
                draft_tokens.record_stream(self.broadcast_stream)

    def receive(self, input_batch: InputBatch, recv_drafts: bool) -> bool:
        """Returns True iff sampled tokens need to be gathered from *all*
        requests in the batch. `recv_drafts` must match whether the last rank
        calls `broadcast_drafts` for this step."""
        assert not self.is_last_rank
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:
            # Leave this step's reserved slot as None.
            return False

        # Snapshot the per-slot generation counter so a later free of any of
        # these RequestStates request indices is detectable at consume time.
        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]

        num_reqs = input_batch.num_reqs
        if self.cpu_relay is not None:
            # The relay is only built without spec decode, so `_sample_len` is
            # the static width and there are no drafts to carry.
            assert not recv_drafts
            sampled_tokens = torch.empty(
                num_reqs,
                self._sample_len(input_batch),
                dtype=torch.int64,
                device=self.device,
            )
            combined = torch.empty(2, num_reqs, dtype=torch.int32, device=self.device)
            cpu_recv = self.cpu_relay.post_recv(sampled_tokens, combined)
            num_sampled, num_rejected = combined.unbind(dim=0)
            self.queue[-1] = PendingRecv(
                None,
                sampled_tokens,
                num_sampled,
                num_rejected,
                input_batch.idx_mapping,
                input_batch.idx_mapping_np,
                need_sampled_mask,
                gen_at_receive_np,
                None,
                cpu_recv,
            )
            return bool(need_sampled_mask.all())

        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            sample_len = self._sample_len(input_batch)
            sampled_tokens = torch.empty(
                num_reqs, sample_len, dtype=torch.int64, device=self.device
            )
            combined = torch.empty(2, num_reqs, dtype=torch.int32, device=self.device)
            torch.distributed.broadcast(
                sampled_tokens, src=self.last_rank, group=self.broadcast_group
            )
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            draft_tokens = None
            if recv_drafts:
                draft_tokens = sampled_tokens.new_empty(
                    num_reqs, self.num_speculative_steps
                )
                torch.distributed.broadcast(
                    draft_tokens, src=self.last_rank, group=self.broadcast_group
                )
            event = self.broadcast_stream.record_event()
            num_sampled, num_rejected = combined.unbind(dim=0)
            # Must record_stream since these were allocated on broadcast stream but
            # later used on the main stream.
            sampled_tokens.record_stream(self.main_stream)
            combined.record_stream(self.main_stream)
            if draft_tokens is not None:
                draft_tokens.record_stream(self.main_stream)
        self.queue[-1] = PendingRecv(
            event,
            sampled_tokens,
            num_sampled,
            num_rejected,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
            draft_tokens,
        )
        return bool(need_sampled_mask.all())

    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
    ) -> None:
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            # No request needs sampled outputs for a subsequent decode step.
            self.sampled_tokens_broadcast = False
            return

        assert sampled_token_ids.dtype == torch.int64
        self.sampled_tokens_broadcast = True

        if self.cpu_relay is not None:
            # receive() allocates the same width on the other ranks.
            assert sampled_token_ids.shape[-1] == self._sample_len(input_batch)
            self.cpu_relay.post_send(
                sampled_token_ids.contiguous(),
                num_sampled,
                num_rejected,
                self.main_stream,
            )
            return

        if current_platform.is_xpu():
            self.main_stream.synchronize()

        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            # receive() allocates the same width on the other ranks.
            assert sampled_token_ids.shape[-1] == self._sample_len(input_batch)
            torch.distributed.broadcast(
                sampled_token_ids.contiguous(),
                src=self.last_rank,
                group=self.broadcast_group,
            )
            combined = torch.stack((num_sampled, num_rejected), dim=0)
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            for tensor in (sampled_token_ids, num_sampled, num_rejected):
                tensor.record_stream(self.broadcast_stream)
