# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA kernels metadata preparation utilities."""

import bisect
from dataclasses import dataclass, field

import numpy as np
import torch

_CPU_NUMPY_THRESHOLD = 256
_HOST_STAGING_SLOTS = 4


class _HostMetaStaging:
    """Ring buffer of host staging tensors for race-free async H2D uploads."""

    def __init__(self, max_tokens: int, max_loras: int, is_cuda: bool) -> None:
        self.is_cuda = is_cuda
        self.slot = 0
        self.max_loras = max_loras
        self.tail_len = 3 * (max_loras + 1) + 1
        self.off_ord = max_tokens
        self.off_tail = 2 * max_tokens
        total = self.off_tail + self.tail_len
        self.slots = _HOST_STAGING_SLOTS if is_cuda else 1
        self.bufs = [
            torch.empty(total, dtype=torch.int32, pin_memory=is_cuda)
            for _ in range(self.slots)
        ]
        self.nps = [b.numpy() for b in self.bufs]
        self.events: list[torch.cuda.Event | None] = [None] * self.slots

    def acquire(self) -> tuple[int, torch.Tensor, np.ndarray]:
        s = self.slot
        if self.is_cuda:
            ev = self.events[s]
            if ev is not None and not ev.query():
                ev.synchronize()
        return s, self.bufs[s], self.nps[s]

    def release(self, s: int) -> None:
        if self.is_cuda:
            ev = self.events[s]
            if ev is None:
                ev = torch.cuda.Event()
                self.events[s] = ev
            ev.record()
        self.slot = (s + 1) % self.slots


@dataclass(slots=True)
class LoRAKernelMeta:
    token_lora_mapping: torch.Tensor
    token_indices_sorted_by_lora_ids: torch.Tensor
    active_lora_ids: torch.Tensor
    num_tokens_per_lora: torch.Tensor
    lora_token_start_loc: torch.Tensor

    # The V1 architecture uses the traced torch.compile graphs to execute
    # a forward pass. Things to note about this process,
    # 1. The tracing infers all python scalar datatype objects into a constant
    # value.
    # 2. The tracing cannot handle dynamic control flow. (dynamic control flow
    # is an experimental feature in pytorch)
    # 3. The internals of torch.ops functions are not traced.
    # We disguise the "no_lora" flag as a cpu tensor and leverage point number 3
    # to early exit from inside the lora_expand / lora_shrink torch operation.
    no_lora_flag_cpu: torch.Tensor

    # Number of active LoRAs (unique non-(-1) values in token_lora_mapping).
    # Stored as a CPU tensor (not a Python int) so that torch.compile treats
    # it as a dynamic value rather than baking it as a constant at trace time.
    # This follows the same pattern as no_lora_flag_cpu above.
    num_active_loras_cpu: torch.Tensor

    # Default num_active_loras value (max_loras + 1) as a CPU tensor,
    # used when specialize_active_lora is False to avoid allocating a
    # new tensor on every meta_args() call.
    default_num_active_loras_cpu: torch.Tensor

    # Captured LoRA counts for cudagraph specialization (sorted list).
    # When specialize_active_lora is enabled, num_active_loras is rounded up
    # to the nearest value in this list to match cudagraph capture keys.
    # Empty list means no specialization (use actual count).
    captured_lora_counts: list[int] = field(default_factory=list)

    # Contiguous device buffer backing active_lora_ids, num_tokens_per_lora,
    # and lora_token_start_loc so all three can be updated with a single H2D
    # copy without changing their tensor addresses.
    _tail_buf: torch.Tensor | None = None
    _host_staging: _HostMetaStaging | None = None

    @staticmethod
    def make(
        max_loras: int,
        max_num_tokens: int,
        device: torch.device | str,
        captured_lora_counts: list[int] | None = None,
    ) -> "LoRAKernelMeta":
        token_lora_mapping = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )

        token_indices_sorted_by_lora_ids = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )

        # +1 because "no-lora" is also a possibility
        # example: let max_loras be 3, active_lora_ids of [-1, 0, 2, 1]
        # is a possibility.
        # +2 for lora_token_start_loc because the first index is always 0.
        l1 = max_loras + 1
        tail_buf = torch.zeros(3 * l1 + 1, dtype=torch.int32, device=device)
        active_lora_ids = tail_buf[:l1]
        num_tokens_per_lora = tail_buf[l1 : 2 * l1]
        lora_token_start_loc = tail_buf[2 * l1 : 3 * l1 + 1]

        no_lora_flag_cpu = torch.tensor([False], dtype=torch.bool, device="cpu")

        num_active_loras_cpu = torch.tensor([0], dtype=torch.int32, device="cpu")
        default_num_active_loras_cpu = torch.tensor(
            [max_loras + 1], dtype=torch.int32, device="cpu"
        )

        return LoRAKernelMeta(
            token_lora_mapping=token_lora_mapping,
            token_indices_sorted_by_lora_ids=token_indices_sorted_by_lora_ids,
            active_lora_ids=active_lora_ids,
            num_tokens_per_lora=num_tokens_per_lora,
            lora_token_start_loc=lora_token_start_loc,
            no_lora_flag_cpu=no_lora_flag_cpu,
            num_active_loras_cpu=num_active_loras_cpu,
            default_num_active_loras_cpu=default_num_active_loras_cpu,
            captured_lora_counts=sorted(captured_lora_counts)
            if captured_lora_counts
            else [],
            _tail_buf=tail_buf,
        )

    def _round_active_loras(self, num_active_loras: int) -> int:
        # Round up num_active_loras to match cudagraph capture keys.
        # This ensures the kernel grid dimension matches the captured graph.
        if self.captured_lora_counts and num_active_loras > 0:
            idx = bisect.bisect_left(self.captured_lora_counts, num_active_loras)
            if idx < len(self.captured_lora_counts):
                num_active_loras = self.captured_lora_counts[idx]
        return num_active_loras

    def _reset(self):
        self.active_lora_ids.fill_(-1)
        self.num_tokens_per_lora.fill_(0)
        self.lora_token_start_loc.fill_(0)
        self.no_lora_flag_cpu.fill_(False)
        self.num_active_loras_cpu.fill_(0)

    def prepare_tensors_from_cpu(self, mapped_ids: list[int]) -> None:
        """Prepare kernel metadata directly from CPU LoRA indices with no GPU sync.

        Args:
            mapped_ids: Per-token or per-prompt LoRA slot indices on CPU, with
                values in ``[-1, max_loras - 1]`` (``-1`` means no LoRA).

        """
        n = len(mapped_ids)
        max_tokens = self.token_lora_mapping.size(0)
        if n > max_tokens:
            raise ValueError(
                f"mapped_ids length {n} exceeds buffer capacity {max_tokens}"
            )
        l1 = self.active_lora_ids.size(0)
        max_loras = l1 - 1
        is_cuda = self.token_lora_mapping.device.type == "cuda"

        if self._host_staging is None:
            self._host_staging = _HostMetaStaging(max_tokens, max_loras, is_cuda)
        staging = self._host_staging
        slot, host_buf, arr = staging.acquire()

        off_ord = staging.off_ord
        off_tail = staging.off_tail
        off_cnt = off_tail + l1
        off_sta = off_cnt + l1

        # Reset packed tail defaults: active=-1, counts=0, start_loc=0
        arr[off_tail:off_cnt] = -1
        arr[off_cnt : off_sta + l1 + 1] = 0

        if n == 0:
            no_lora = True
            num_active_loras = 0
        elif n <= _CPU_NUMPY_THRESHOLD:
            buckets: list[list[int]] = [[] for _ in range(l1)]
            for pos, lid in enumerate(mapped_ids):
                buckets[lid + 1].append(pos)
            na = 0
            order: list[int] = []
            running = 0
            for b, ps in enumerate(buckets):
                if ps:
                    cnt = len(ps)
                    arr[off_tail + na] = b - 1
                    arr[off_cnt + na] = cnt
                    running += cnt
                    arr[off_sta + 1 + na] = running
                    order.extend(ps)
                    na += 1
            no_lora = na == 1 and arr[off_tail] == -1
            arr[:n] = mapped_ids
            if no_lora:
                arr[off_tail:off_cnt] = -1
                arr[off_cnt : off_sta + l1 + 1] = 0
            else:
                arr[off_ord : off_ord + n] = order
            num_active_loras = 0 if no_lora else na
        else:
            a = np.asarray(mapped_ids, dtype=np.int32)
            arr[:n] = a
            counts_all = np.bincount(a + 1, minlength=l1)
            nz = np.flatnonzero(counts_all)
            if nz.size == 1 and nz[0] == 0:
                no_lora = True
                num_active_loras = 0
            else:
                no_lora = False
                na = int(nz.size)
                cnt_arr = counts_all[nz]
                arr[off_ord : off_ord + n] = np.argsort(a, kind="stable")
                arr[off_tail : off_tail + na] = nz - 1
                arr[off_cnt : off_cnt + na] = cnt_arr
                np.cumsum(cnt_arr, out=arr[off_sta + 1 : off_sta + 1 + na])
                num_active_loras = na

        if no_lora:
            self.no_lora_flag_cpu[0] = True
            self.num_active_loras_cpu[0] = 0
        else:
            self.no_lora_flag_cpu[0] = False
            self.num_active_loras_cpu[0] = self._round_active_loras(num_active_loras)

        if n > 0:
            self.token_lora_mapping[:n].copy_(host_buf[:n], non_blocking=True)
            if not no_lora:
                self.token_indices_sorted_by_lora_ids[:n].copy_(
                    host_buf[off_ord : off_ord + n], non_blocking=True
                )
        tail_host = host_buf[off_tail : off_tail + staging.tail_len]
        if self._tail_buf is not None:
            self._tail_buf.copy_(tail_host, non_blocking=True)
        else:
            self.active_lora_ids.copy_(tail_host[:l1], non_blocking=True)
            self.num_tokens_per_lora.copy_(tail_host[l1 : 2 * l1], non_blocking=True)
            self.lora_token_start_loc.copy_(
                tail_host[2 * l1 : 3 * l1 + 1], non_blocking=True
            )
        staging.release(slot)

    def prepare_tensors(self, token_lora_mapping: torch.Tensor) -> None:
        """Prepare kernel metadata tensors for the current forward pass.

        Args:
            token_lora_mapping (torch.Tensor): Tensor containing lora indices
                for each input token.

        """
        self._reset()

        # Check and record no-lora case.
        no_lora = torch.all(token_lora_mapping == -1)
        self.no_lora_flag_cpu[0] = no_lora

        num_tokens = token_lora_mapping.size(0)

        # copy token lora mapping
        self.token_lora_mapping[:num_tokens].copy_(
            token_lora_mapping, non_blocking=True
        )

        if no_lora:
            # Early exit. LoRA kernels will not be run.
            return

        # token_indices_sorted_by_lora_ids
        _, token_indices_sorted_by_lora_ids = torch.sort(
            token_lora_mapping, stable=True
        )
        # start gpu transfer
        self.token_indices_sorted_by_lora_ids[:num_tokens].copy_(
            token_indices_sorted_by_lora_ids, non_blocking=True
        )

        # active_lora_ids, num_tokens_per_lora
        lora_ids, num_tokens_per_lora = torch.unique(
            token_lora_mapping, sorted=True, return_counts=True
        )
        self.active_lora_ids[: lora_ids.size(0)].copy_(lora_ids, non_blocking=True)
        self.num_tokens_per_lora[: num_tokens_per_lora.size(0)].copy_(
            num_tokens_per_lora, non_blocking=True
        )

        num_active_loras = self._round_active_loras(lora_ids.size(0))
        self.num_active_loras_cpu[0] = num_active_loras

        # lora_token_start_loc
        lora_token_start_loc = torch.cumsum(num_tokens_per_lora, dim=0)
        self.lora_token_start_loc[1 : 1 + lora_token_start_loc.size(0)].copy_(
            lora_token_start_loc, non_blocking=True
        )

    def meta_args(
        self,
        token_nums: int | None,
        specialize_active_lora: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """This function returns the kernel metadata required for the current
        forward pass execution of the kernel. The function returns all the
        metadata required by the kernel, in order, as a tuple, so it can be
        unpacked directly during the lora_shrink/lora_expand function call.

        Args:
            token_nums (int | None): Number of input tokens in the current forward
                pass. Use `None` to return the full token buffers for kernels
                that check token bounds themselves.
            specialize_active_lora (bool): If True, report the actual active
                LoRA count; otherwise report the padded default, which keeps
                the kernel launch shape stable.

        """
        if specialize_active_lora:
            num_active_loras = self.num_active_loras_cpu
        else:
            num_active_loras = self.default_num_active_loras_cpu
        return (
            self.token_lora_mapping[:token_nums],
            self.token_indices_sorted_by_lora_ids[:token_nums],
            self.num_tokens_per_lora,
            self.lora_token_start_loc,
            self.active_lora_ids,
            self.no_lora_flag_cpu,
            num_active_loras,
        )
