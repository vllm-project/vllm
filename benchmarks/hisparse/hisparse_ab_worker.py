# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker hooks for matching GPU allocations and counting planned KV copies."""

from functools import wraps
from pathlib import Path

import torch

from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
from vllm.v1.hisparse.runtime import HiSparseRuntime
from vllm.v1.hisparse.whole_layer import LayerHotCache, LayerLruWorkspace


def _layout(buffers):
    return {
        name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype).split(".")[-1]}
        for name, tensor in buffers.items()
    }


def _bytes(buffers):
    return sum(tensor.numel() * tensor.element_size() for tensor in buffers.values())


class Extension:
    def reserve_ab_workspace(self, shared, expected_library):
        import vllm._C_stable_libtorch as extension

        library = Path(extension.__file__).resolve()
        if library != Path(expected_library).resolve():
            raise RuntimeError(
                f"Unexpected CUDA extension in benchmark worker: {library}"
            )
        worker = get_kv_transfer_group().connector_worker
        runtimes = worker.leader_runtimes
        state = worker.layer_hot_cache
        max_num_seqs = worker.vllm_config.scheduler_config.max_num_seqs
        if not runtimes or (state is not None) != shared:
            raise RuntimeError(
                "The worker did not select the requested HiSparse policy."
            )

        if shared:
            buffers = [
                self._ab_layer_buffers(
                    worker.request_state_indices, max_num_seqs, runtime
                )
                for runtime in runtimes
            ]
        else:
            # Keep the same extra GPU allocations live in the native control.
            if not hasattr(self, "_ab_workspace_hold"):
                self._ab_workspace_hold = [
                    self._ab_layer_buffers(worker.request_state_indices, max_num_seqs)
                    for _ in runtimes
                ]
                self._ab_state_hold = LayerHotCache(
                    worker.host_num_blocks, max_num_seqs, runtimes[0].device
                )
            buffers = self._ab_workspace_hold
            state = self._ab_state_hold

        gpu_state = {
            "host_epoch": state.host_epoch,
            "leases": state.leases,
            "step_error": state.step_error,
        }
        torch.accelerator.synchronize(runtimes[0].device)
        return {
            "rank": self.rank,
            "workspace_bytes": sum(map(_bytes, buffers)) + _bytes(gpu_state),
            "workspace_per_layer": [_layout(layer) for layer in buffers],
            "worker_state": _layout(gpu_state),
            "hot_backing_bytes": runtimes[0].hot_backing.untyped_storage().nbytes(),
            "gpu_blocks": worker.kv_cache_config.num_blocks,
            "host_blocks": worker.host_num_blocks,
        }

    def _ab_layer_buffers(self, anchor, max_num_seqs, runtime=None):
        if runtime is None:
            workspace = LayerLruWorkspace(anchor, max_num_seqs)
            owners = torch.zeros(
                (max_num_seqs, 3), dtype=torch.int32, device=anchor.device
            )
        else:
            with runtime.index_group.copy_stream:
                if runtime._layer_workspace is None:
                    runtime._layer_workspace = LayerLruWorkspace(anchor, max_num_seqs)
                if runtime._layer_owners is None:
                    runtime._layer_owners = torch.zeros(
                        (max_num_seqs, 3), dtype=torch.int32, device=anchor.device
                    )
                workspace, owners = runtime._layer_workspace, runtime._layer_owners
        return dict(vars(workspace), owners=owners)

    def start_ab_counter(self):
        self._ab_counts = {}
        self._ab_original_swap = HiSparseRuntime._swap_rows

        @wraps(self._ab_original_swap)
        def swap_rows(runtime, shared_rows):
            result = self._ab_original_swap(runtime, shared_rows)
            plan = runtime._layer_pool_plan
            counts = (
                plan[2]
                if plan is not None
                else runtime.index_group.shared_topk.swap_counts[shared_rows]
            )
            if runtime not in self._ab_counts:
                self._ab_counts[runtime] = (
                    torch.zeros((), dtype=torch.int64, device=counts.device),
                    0,
                )
            counter, shared_calls = self._ab_counts[runtime]
            counter.add_(counts.sum())
            self._ab_counts[runtime] = counter, shared_calls + int(plan is not None)
            return result

        HiSparseRuntime._swap_rows = swap_rows
        return self.rank

    def stop_ab_counter(self):
        HiSparseRuntime._swap_rows = self._ab_original_swap
        torch.accelerator.synchronize()
        rows = payload = calls = 0
        for runtime, (counter, shared_calls) in self._ab_counts.items():
            copies = int(counter.item())
            rows += copies
            payload += copies * runtime.row_width * runtime.kv_dtype.itemsize
            calls += shared_calls
        self._ab_counts.clear()
        return {
            "rank": self.rank,
            "decode_kv_h2d_rows": rows,
            "decode_kv_h2d_bytes": payload,
            "shared_calls": calls,
        }
