# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import torch
from b12x._lib.compile_plan import compile_only_launches
from b12x.comm.pcie._dma_preparation import plan, prepared_call, query_from_metadata
from b12x.norm.mhc import _kernels as k
from b12x.preparation import require_prepared

from . import owner_mhc_kernels as owner_kernels
from .owner_mhc_dma import GeneralOwnerMappedDmaAllReduce as OwnerMappedDmaAllReduce

if TYPE_CHECKING:
    from .owner_mhc_replay import SharedEagerDmaReplay

H = 5120


class FinalizeParams(TypedDict):
    hidden_size: int
    split_k: int
    rms_eps: float
    hc_eps: float
    sinkhorn_iters: int
    norm_eps: float
    fuse_norm: bool
    compact_partials: bool
    compact_projection_splits: int
    lagged_mix: bool
    lagged_prepared: bool


class ProjectionParams(TypedDict):
    hidden_size: int
    split_k: int
    tile_m: int
    tile_n: int
    tile_k: int
    num_stages: int
    num_m_warps: int
    num_n_warps: int
    k_splits: int
    split_fp32_fn: bool


def bf(t):
    return k._to_kernel_tensor(t, k.cutlass.BFloat16, dynamic_layout=True)


def fp(t, static=False):
    return k._to_kernel_tensor(
        t, k.cutlass.Float32, assumed_align=4, dynamic_layout=not static
    )


def arguments(
    packed,
    residual,
    previous_post,
    previous_comb,
    fn,
    scale,
    base,
    norm,
    pre,
    fields,
    partials,
    *,
    tokens,
):
    return [
        (
            bf(packed),
            bf(residual),
            fp(previous_post),
            fp(previous_comb),
            fp(partials),
            bf(fields["residual_out"]),
        ),
        (bf(fields["residual_out"].view(tokens, 4 * H)), fp(fn, True), fp(partials)),
        (
            bf(fields["residual_out"]),
            fp(partials),
            fp(scale, True),
            fp(base, True),
            bf(fields["y"]),
            fp(fields["post"]),
            fp(fields["comb"]),
            bf(norm),
            fp(pre),
            fp(fields["pre_out"]),
        ),
    ]


class GeneralOwnerPool:
    def __init__(self, runtime, *, rms_eps, hc_eps, iterations, device, geometry):
        self.tokens = geometry.tokens
        self.parts = geometry.parts
        self.rows = geometry.rows
        assert self.tokens % (4 * self.parts * 64) == 0
        assert not torch.cuda.is_current_stream_capturing()
        self.runtime = runtime
        self.device = torch.device(device)
        assert (
            runtime.world_size == 4
            and not runtime._fp8
            and (runtime.max_bytes >= self.tokens * H * 2)
        )
        assert runtime.device == self.device
        self.numeric: FinalizeParams = dict(
            hidden_size=H,
            split_k=80,
            rms_eps=float(rms_eps),
            hc_eps=float(hc_eps),
            sinkhorn_iters=int(iterations),
            norm_eps=float(rms_eps),
            fuse_norm=True,
            compact_partials=True,
            compact_projection_splits=4,
            lagged_mix=True,
            lagged_prepared=False,
        )
        self.projection: ProjectionParams = dict(
            hidden_size=H,
            split_k=80,
            tile_m=64,
            tile_n=24,
            tile_k=64,
            num_stages=2,
            num_m_warps=4,
            num_n_warps=1,
            k_splits=4,
            split_fp32_fn=True,
        )
        q = query_from_metadata(runtime, shape=(self.rows, H), dtype=torch.bfloat16)
        self.plan = plan(q, runtime=runtime)
        self.stream = torch.cuda.Stream(device=self.device)
        self.input_ready = torch.cuda.Event()
        self.ready = [torch.cuda.Event() for _ in range(self.parts)]
        main = torch.cuda.current_stream(self.device)
        self.input_ready.record(main)
        self.stream.wait_event(self.input_ready)
        for event in self.ready:
            event.record(self.stream)
        main.wait_stream(self.stream)
        torch.accelerator.synchronize(self.device)
        self.programs = None
        self.calls = 0
        self.eager_replayer: SharedEagerDmaReplay | None = None

    def compile(self):
        if self.programs is not None:
            return
        assert not torch.cuda.is_current_stream_capturing()
        from torch._subclasses.fake_tensor import FakeTensorMode

        fingerprint = tuple(
            (p.name, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in [
                Path(__file__),
                Path(__file__).with_name("owner_mhc_kernels.py"),
            ]
        )
        programs = []
        with FakeTensorMode(), compile_only_launches():

            def empty(shape, dtype=torch.bfloat16):
                return torch.empty(shape, device=self.device, dtype=dtype)

            packed = empty((self.rows, H))
            residual = empty((self.tokens, 4, H))
            previous_post = empty((self.tokens, 4), torch.float32)
            previous_comb = empty((self.tokens, 4, 4), torch.float32)
            fn = empty((24, 4 * H), torch.float32)
            scale = empty((3,), torch.float32)
            base = empty((24,), torch.float32)
            norm = empty((H,))
            pre = empty((self.tokens, 4), torch.float32)
            fields = dict(
                residual_out=empty((self.tokens, 4, H)),
                y=empty((self.tokens, H)),
                post=empty((self.tokens, 4), torch.float32),
                comb=empty((self.tokens, 4, 4), torch.float32),
                pre_out=empty((self.tokens, 4), torch.float32),
            )
            partials = empty((self.rows, 5, 25), torch.float32)
            args = arguments(
                packed,
                residual,
                previous_post,
                previous_comb,
                fn,
                scale,
                base,
                norm,
                pre,
                fields,
                partials,
                tokens=self.tokens,
            )
            for piece in range(self.parts):
                owner = dict(
                    owner_parts=self.parts,
                    owner_piece=piece,
                    owner_rows=self.tokens // 4,
                )
                kernels = [
                    owner_kernels.GeneralOwnerMappedMHCPostPrePrefillGramKernel(
                        hidden_size=H, split_k=80, **owner
                    ),
                    owner_kernels.GeneralOwnerMappedMHCPrefillTf32ProjectTmaKernel(
                        **self.projection, **owner
                    ),
                    owner_kernels.GeneralOwnerMappedMHCFinalizeGramKernel(
                        **self.numeric, **owner
                    ),
                ]
                stages = []
                for role, kernel, operands in zip(
                    ["gram", "project", "finalize"], kernels, args
                ):
                    key = (
                        ("parts", self.parts),
                        ("piece", piece),
                        ("partial_rows", 5),
                        ("source", fingerprint),
                        ("projection", tuple(sorted(self.projection.items()))),
                        ("numeric", tuple(sorted(self.numeric.items()))),
                        ("tokens", self.tokens),
                        ("owner_rows", self.tokens // 4),
                    )
                    spec = k.KernelCompileSpec.from_key(
                        "bprsi.native.owner_mhc.general.v3." + role, 1, key
                    )
                    runtime_args = (
                        *operands,
                        k.Int32(self.rows),
                        k.current_cuda_stream(),
                    )
                    stages.append(
                        k._compile_mhc_entry(
                            kernel,
                            compile_spec=spec,
                            compile_args=runtime_args,
                            runtime_args=runtime_args,
                        )
                    )
                programs.append(stages)
        self.programs = programs
        print(
            "Prepared geometry-specific Owner-MHC kernels",
            flush=True,
        )

    def request(self):

        def prepare(state):
            state.require_runtime(self.runtime)
            self.compile()
            source = torch.zeros(
                (self.rows, H), device=self.device, dtype=torch.bfloat16
            )
            output = torch.empty_like(source)
            return prepared_call(state, inp=source, out=output)

        return self.plan.request(
            name="bprsi.owner_mhc.general.v3", prepare_call=prepare
        )

    def run(
        self,
        x,
        residual,
        previous_post,
        previous_comb,
        fn,
        scale,
        base,
        norm,
        pre,
        fields,
        packed,
        partials,
    ):
        assert self.programs is not None, "Owner MHC programs were not prepared"
        state = require_prepared(self.plan, "comm.pcie", self.device)
        state.require_runtime(self.runtime)
        assert (
            x.numel() == self.tokens * H
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )
        assert (
            residual.shape == (self.tokens, 4, H)
            and partials.shape == (self.rows, 5, 25)
            and (len(packed) == self.parts)
        )
        assert all(t.shape == (self.rows, H) and t.is_contiguous() for t in packed)
        replay = self.eager_replayer
        if replay is not None and (
            not replay.enabled or torch.cuda.is_current_stream_capturing()
        ):
            replay = None
        context = replay.stage(x) if replay is not None else nullcontext(x)
        with context as staged_x:
            x = staged_x
            x = x.view(self.tokens, H)
            main = torch.cuda.current_stream(self.device)
            self.input_ready.record(main)
            self.stream.wait_event(self.input_ready)
            with torch.cuda.stream(self.stream):
                for piece in range(self.parts):
                    if replay is not None:
                        replay.graphs[(self.tokens, piece)].replay()
                    else:
                        OwnerMappedDmaAllReduce._run_owner_piece_prepared(
                            self.runtime,
                            x,
                            out=packed[piece],
                            state=state,
                            owner_parts=self.parts,
                            owner_piece=piece,
                        )
                    self.ready[piece].record(self.stream)
            for piece in range(self.parts):
                main.wait_event(self.ready[piece])
                args = arguments(
                    packed[piece],
                    residual,
                    previous_post,
                    previous_comb,
                    fn,
                    scale,
                    base,
                    norm,
                    pre,
                    fields,
                    partials,
                    tokens=self.tokens,
                )
                for program, operands in zip(self.programs[piece], args):
                    k.run_compiled(
                        program,
                        (*operands, k.Int32(self.rows), k.current_cuda_stream()),
                    )
            main.wait_stream(self.stream)
            self.calls += 1
