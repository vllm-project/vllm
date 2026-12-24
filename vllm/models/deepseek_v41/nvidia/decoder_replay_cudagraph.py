# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graphs of the decoder replay layers on a step's replay batch."""

from collections.abc import Callable
from copy import copy
from dataclasses import replace

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.kernel import NATIVE_MEGA_MOE_BACKENDS
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)


class DecoderReplayCudaGraphManager(CudaGraphManager):
    """Breakable PIECEWISE graphs of the replay layers keyed by the replay batch's
    padded size. They read the layer inputs from static buffers."""

    def __init__(self, vllm_config: VllmConfig, device, layers: DecoderReplayLayers):
        compilation = copy(vllm_config.compilation_config)
        scheduler = vllm_config.scheduler_config
        sizes = compilation.decoder_replay_cudagraph_capture_sizes
        if not sizes:
            bound = min(
                compilation.max_cudagraph_capture_size,
                scheduler.max_num_seqs * layers.window,
            )
            # Step by window, or by 1/8 of the power-of-two interval once wider
            # (256 in [2048, 4096)).
            sizes, s = [bound], layers.window
            while s < bound:
                sizes.append(s)
                s += max(layers.window, 1 << max(s.bit_length() - 4, 0))
            # Prefill chunks far from their prompt's end replay one row each.
            small = min(layers.window, bound)
            sizes += [1 << i for i in range(small.bit_length()) if 1 << i < small]
        sizes = sorted(set(sizes))
        if max(sizes) > scheduler.max_num_batched_tokens:
            raise ValueError(
                "decoder_replay_cudagraph_capture_sizes must not exceed "
                "max_num_batched_tokens"
            )
        compilation.cudagraph_capture_sizes = sizes
        compilation.max_cudagraph_capture_size = max(sizes)
        compilation.prefill_cudagraph_capture_token_sizes = sizes
        replay_config = copy(vllm_config)
        replay_config.compilation_config = compilation
        super().__init__(
            replay_config, device, CUDAGraphMode.PIECEWISE, {1: scheduler.max_num_seqs}
        )
        self.layers = layers
        self.breakable_cg_runner: BreakableCUDAGraphWrapper = BreakableCUDAGraphWrapper(
            layers.run_layers, replay_config, runtime_mode=CUDAGraphMode.PIECEWISE
        )
        config, act = vllm_config.model_config.hf_config, vllm_config.model_config.dtype
        assert isinstance(act, torch.dtype)
        hc, h, f32 = config.hc_mult, config.hidden_size, torch.float32
        # DeepseekV4Model.forward casts input_ids to int64 for native MegaMoE only.
        native = vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS
        ids = torch.int64 if native else torch.int32
        # hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual
        shapes = [(h,), (), (), (hc,), (hc, 1), (hc, hc), (hc, h)]
        dtypes = [act, torch.int64, ids, f32, f32, f32, act]
        n = compilation.max_cudagraph_capture_size
        self.input_buffers = [
            torch.zeros(n, *s, dtype=d, device=device) for s, d in zip(shapes, dtypes)
        ]

    def capture_replay_graphs(
        self,
        prepare: Callable[[BatchExecutionDescriptor], None],
        stream: torch.cuda.Stream | None = None,
        *,
        row_counts: set[int] | None = None,
    ) -> None:
        """Capture all sizes, or just the graphs serving `row_counts` in a fresh pool.

        On the model graphs' `stream` they share its free blocks of the graph
        pool: a replay graph runs in a model graph's eager break, after it has
        gathered its inputs into `input_buffers` and before the model graph
        reads its outputs from the break's own buffers, so no model graph
        tensor in the pool is live while it runs. Aux hidden states captured
        before the replay layers would be, so with those it keeps its own.
        """
        if self.layers.has_early_aux():
            stream = None

        def create_forward_fn(desc: BatchExecutionDescriptor):
            prepare(desc)
            assert self.layers.replay_batch is not None
            context = self.layers.replay_batch.forward_context
            inputs = [buf[: desc.num_tokens] for buf in self.input_buffers]

            def forward_fn(cg_mode: CUDAGraphMode) -> None:
                with override_forward_context(
                    replace(context, cudagraph_runtime_mode=cg_mode)
                ):
                    self.breakable_cg_runner(*inputs)

            return forward_fn

        previous_pool = self.pool
        subset = None
        if row_counts is not None:
            selected = set()
            for rows in row_counts:
                selected.update(self._candidates.get((rows, 0), ()))
            if not selected:
                return
            descs = sorted(selected, key=lambda d: d.num_tokens, reverse=True)
            subset = {CUDAGraphMode.PIECEWISE: descs}
            self.pool = current_platform.graph_pool_handle()

        try:
            self.capture(
                create_forward_fn,
                "Capturing decoder replay CUDA graphs",
                stream,
                capture_descs=subset,
            )
            if subset is not None:
                assert self.capture_stream is not None
                torch.cuda.current_stream().wait_stream(self.capture_stream)
        finally:
            self.pool = previous_pool
            self.layers.replay_batch = None

    def run(self, rows: torch.Tensor, inputs: tuple) -> tuple[torch.Tensor, ...]:
        """Replay the forward context's graph on `rows` of `inputs`."""
        num_rows = rows.shape[0]
        for buf, t in zip(self.input_buffers, inputs):
            torch.index_select(t, 0, rows, out=buf[:num_rows])
        batch_descriptor = get_forward_context().batch_descriptor
        assert batch_descriptor is not None
        num_tokens = batch_descriptor.num_tokens
        outputs = self.breakable_cg_runner(
            *(buf[:num_tokens] for buf in self.input_buffers)
        )
        return tuple(out[:num_rows] for out in outputs)
