# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from b12x.comm.pcie.pcie_dma import SUPPORTED_DTYPES, PCIeDmaAllReduce


class GeneralOwnerMappedDmaAllReduce(PCIeDmaAllReduce):
    """Reduce one contiguous slice of each rank's row interval into `out`."""

    def _run_owner_piece_prepared(self, inp, *, out, state, owner_piece, owner_parts):
        if owner_parts not in (1, 2, 4, 8) or not 0 <= owner_piece < owner_parts:
            raise ValueError("Invalid owner partition")
        if (
            self.world_size != 4
            or self._fp8
            or inp.ndim != 2
            or inp.shape[1] != 5120
            or inp.shape[0] == 0
            or inp.shape[0] % (4 * owner_parts * 64)
            or inp.dtype != torch.bfloat16
            or inp.device != self.device
            or not inp.is_contiguous()
        ):
            raise ValueError("Owner-MHC requires aligned BF16 TP4 input")

        shape = (inp.shape[0] // owner_parts, inp.shape[1])
        if tuple(state.query.call["shape"]) != shape:
            raise ValueError("Prepared compact shape does not match owner partition")
        state.require_runtime(self)
        if (
            out.shape != shape
            or out.dtype != inp.dtype
            or out.device != self.device
            or not out.is_contiguous()
            or not self.should_allreduce(out)
        ):
            raise ValueError("Invalid owner-MHC output buffer")

        torch.accelerator.set_device_index(self.device)
        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        next_rank = (rank + 1) % world
        previous_rank = (rank - 1) % world
        dtype_code = SUPPORTED_DTYPES[inp.dtype]
        row_bytes = inp.shape[1] * inp.element_size()
        owner_rows = inp.shape[0] // world
        shard_elems = out.numel() // world
        shard_bytes = shard_elems * inp.element_size()
        pieces = self._pick_pieces(shard_elems, shard_bytes)
        piece_elems = shard_elems // pieces
        piece_bytes = piece_elems * inp.element_size()
        input_address = inp.data_ptr()
        output_address = out.data_ptr()
        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        flag_stream.wait_event(self._input_ready)

        def input_ptr(chunk, piece):
            row = chunk * owner_rows + owner_piece * (owner_rows // owner_parts)
            return input_address + row * row_bytes + piece * piece_bytes

        def output_ptr(chunk, piece):
            return output_address + chunk * shard_bytes + piece * piece_bytes

        local_events = self._piece_events
        steps = 2 * (world - 1)
        for step in range(steps):
            reducing = step < world - 1
            if reducing:
                send_chunk = (rank - step) % world
                recv_chunk = (rank - step - 1) % world
            else:
                gather_step = step - (world - 1)
                send_chunk = (rank + 1 - gather_step) % world
                recv_chunk = (rank - gather_step) % world
            peer_base = self._scratch_ptr(next_rank, step)
            local_base = self._scratch_ptr(rank, step)
            for piece in range(pieces):
                slot = step * pieces + piece
                source = (
                    input_ptr(send_chunk, piece)
                    if step == 0
                    else output_ptr(send_chunk, piece)
                )
                offset = piece * piece_bytes
                with torch.cuda.stream(copy_stream):
                    if step:
                        copy_stream.wait_event(local_events[piece])
                    kernels.dma_copy(peer_base + offset, source, piece_bytes)
                    self._copied_events[slot].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(self._copied_events[slot])
                    kernels.dma_set_flag(
                        self._flag_ptr(next_rank, slot),
                        self._counter_ptr(self._send_counters, slot),
                    )
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._counter_ptr(self._wait_counters, slot),
                )
                destination = output_ptr(recv_chunk, piece)
                if reducing:
                    kernels.dma_add(
                        destination,
                        input_ptr(recv_chunk, piece),
                        local_base + offset,
                        piece_elems,
                        dtype_code,
                    )
                else:
                    kernels.dma_copy(destination, local_base + offset, piece_bytes)
                local_events[piece].record(main)

        main.wait_stream(copy_stream)
        main.wait_stream(flag_stream)
        slot = steps * pieces
        kernels.dma_set_flag(
            self._flag_ptr(previous_rank, slot),
            self._counter_ptr(self._send_counters, slot),
        )
        kernels.dma_wait_flag(
            self._flag_ptr(rank, slot),
            self._counter_ptr(self._wait_counters, slot),
        )
        return out
