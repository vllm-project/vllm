# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA kernels metadata preparation utilities."""

import bisect
from dataclasses import dataclass, field

import torch

from vllm.utils.torch_utils import async_tensor_h2d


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
        active_lora_ids = torch.empty(max_loras + 1, dtype=torch.int32, device=device)

        # using running example, [3, 10, 5, 2] is a possibility.
        num_tokens_per_lora = torch.zeros(
            max_loras + 1, dtype=torch.int32, device=device
        )

        # +2 for this because, the first index is always 0.
        # using running example, lora_token_start_loc
        # is [0, 3, 13, 18, 20].
        lora_token_start_loc = torch.zeros(
            max_loras + 2, dtype=torch.int32, device=device
        )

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
        )

    @classmethod
    def make_fixed_slots(
        cls, max_loras: int, max_num_tokens: int, device: torch.device
    ) -> "LoRAKernelMeta":
        """Keep one launch shape for every adapter mix, including padding."""
        meta = cls.make(max_loras, max_num_tokens, device)
        torch.arange(-1, max_loras, out=meta.active_lora_ids)
        meta.num_active_loras_cpu.copy_(meta.default_num_active_loras_cpu)
        return meta

    def prepare_replay(
        self, mapping: torch.Tensor | None, rows: torch.Tensor, num_tokens: int
    ) -> None:
        """Gather token slots and regroup them without reading GPU data on the host."""
        slots = self.token_lora_mapping[:num_tokens]
        num_rows = rows.numel() if mapping is not None else 0
        # mapping is the full batch's token-row to lora slow tensor (before trimming)
        if mapping is not None:
            torch.index_select(mapping, 0, rows, out=slots[:num_rows])
        slots[num_rows:].fill_(-1)

        self._group_tokens(slots, self.active_lora_ids.numel())

    def _group_tokens(self, slots: torch.Tensor, num_slots: int) -> None:
        sorted_slots, order = torch.sort(slots, stable=True)
        self.token_indices_sorted_by_lora_ids[: slots.numel()].copy_(order)
        starts = self.lora_token_start_loc[: num_slots + 1]
        torch.searchsorted(
            sorted_slots,
            self.active_lora_ids[:num_slots],
            out_int32=True,
            out=starts[:-1],
        )
        starts[-1:].fill_(slots.numel())
        torch.sub(starts[1:], starts[:-1], out=self.num_tokens_per_lora[:num_slots])

    def _reset(self):
        self.active_lora_ids.fill_(-1)
        self.num_tokens_per_lora.fill_(0)
        self.lora_token_start_loc.fill_(0)
        self.no_lora_flag_cpu.fill_(False)
        self.num_active_loras_cpu.fill_(0)

    def prepare_tensors(
        self,
        token_lora_mapping: torch.Tensor,
        *,
        active_slots: list[int] | None = None,
    ) -> None:
        """Prepare kernel metadata tensors for the current forward pass.

        Args:
            token_lora_mapping (torch.Tensor): Tensor containing lora indices
                for each input token.
            active_slots: Sorted distinct token slots, when known on the host.

        """
        self._reset()

        no_lora = (
            bool(torch.all(token_lora_mapping == -1))
            if active_slots is None
            else not active_slots or active_slots == [-1]
        )
        self.no_lora_flag_cpu.fill_(no_lora)

        num_tokens = token_lora_mapping.size(0)

        # copy token lora mapping
        self.token_lora_mapping[:num_tokens].copy_(
            token_lora_mapping, non_blocking=True
        )

        if no_lora:
            # Early exit. LoRA kernels will not be run.
            return

        if active_slots is None:
            # Callers that only have a device mapping need to discover its slots.
            _, order = torch.sort(token_lora_mapping, stable=True)
            self.token_indices_sorted_by_lora_ids[:num_tokens].copy_(order)
            lora_ids, counts = torch.unique(
                token_lora_mapping, sorted=True, return_counts=True
            )
            num_active_loras = lora_ids.numel()
            self.active_lora_ids[:num_active_loras].copy_(lora_ids)
            self.num_tokens_per_lora[:num_active_loras].copy_(counts)
            self.lora_token_start_loc[1 : num_active_loras + 1].copy_(
                torch.cumsum(counts, dim=0)
            )
        else:
            num_active_loras = len(active_slots)
            async_tensor_h2d(active_slots, out=self.active_lora_ids[:num_active_loras])
            self._group_tokens(self.token_lora_mapping[:num_tokens], num_active_loras)

        # Round up num_active_loras to match cudagraph capture keys.
        # This ensures the kernel grid dimension matches the captured graph.
        if self.captured_lora_counts and num_active_loras > 0:
            idx = bisect.bisect_left(self.captured_lora_counts, num_active_loras)
            if idx < len(self.captured_lora_counts):
                num_active_loras = self.captured_lora_counts[idx]

        self.num_active_loras_cpu[0] = num_active_loras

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
