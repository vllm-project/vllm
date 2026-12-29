# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 MonoRunner: manages scratch memory, monotonic barrier state, and JIT cache."""

from __future__ import annotations

from dataclasses import dataclass

import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Int32, Int64

from .config import DEFAULT_DEADLINE_NS, MAX_T
from .kernel import build_mono_launcher
from .layout import compute_scratch_layout
from .sync import SYNC_STATE_U64S


@dataclass(frozen=True)
class LaunchKey:
    nreq: int
    ntok: int
    lead_moe: bool
    lead_combine: bool
    trail_mix: bool
    final_mix: bool
    conv_slot_stride: int
    conv_ch_stride: int
    conv_win_stride: int
    ssm_slot_stride: int
    sidx_row_stride: int
    ssm_bf16: bool
    gate_sigmoid: bool
    tp_size: int = 1
    fp8_mode: int = 0
    lead_qsa_o: bool = False
    lead_unit_inj: bool = False
    trail_qsa_qkv: bool = False
    qsa_qkv_dim: int = 0
    has_gdn: bool = True


_COMPILE_CACHE: dict[tuple[int, int, LaunchKey], object] = {}


class SM90MonoRunner:
    """Compiles and dispatches persistent SM90 monokernel launches on one GPU."""

    def __init__(
        self,
        device: torch.device,
        *,
        ctas_per_sm: int = 2,
        deadline_ns: int = DEFAULT_DEADLINE_NS,
    ) -> None:
        self.device = torch.device(device)
        props = torch.cuda.get_device_properties(self.device)
        self.num_sms = props.multi_processor_count
        self.ctas_per_sm = ctas_per_sm
        self.num_blocks = self.num_sms * ctas_per_sm

        self.scratch = torch.empty(
            compute_scratch_layout(MAX_T).total_bytes,
            dtype=torch.uint8,
            device=self.device,
        )
        self.sync_state = torch.zeros(
            SYNC_STATE_U64S, dtype=torch.int64, device=self.device
        )
        self.sync_state[3] = deadline_ns
        # Dummy zero buffer for unused optional pointers
        self._dummy = torch.zeros(16, dtype=torch.int32, device=self.device)

    def _cur_stream(self) -> CUstream:
        return CUstream(torch.cuda.current_stream(self.device).cuda_stream)

    def get_compiled(self, key: LaunchKey):
        cache_key = (self.num_blocks, self.ctas_per_sm, key)
        fn = _COMPILE_CACHE.get(cache_key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"SM90 monokernel compile requested during graph capture: {key}"
                )
            launcher = build_mono_launcher(
                nreq=key.nreq,
                ntok=key.ntok,
                num_blocks=self.num_blocks,
                min_blocks_per_mp=self.ctas_per_sm,
                lead_moe=key.lead_moe,
                lead_combine=key.lead_combine,
                trail_mix=key.trail_mix,
                final_mix=key.final_mix,
                conv_slot_stride=key.conv_slot_stride,
                conv_ch_stride=key.conv_ch_stride,
                conv_win_stride=key.conv_win_stride,
                ssm_slot_stride=key.ssm_slot_stride,
                sidx_row_stride=key.sidx_row_stride,
                ssm_bf16=key.ssm_bf16,
                gate_sigmoid=key.gate_sigmoid,
                tp_size=key.tp_size,
                fp8_mode=key.fp8_mode,
                lead_qsa_o=key.lead_qsa_o,
                lead_unit_inj=key.lead_unit_inj,
                trail_qsa_qkv=key.trail_qsa_qkv,
                qsa_qkv_dim=key.qsa_qkv_dim,
                has_gdn=key.has_gdn,
            )
            z = Int64(self._dummy.data_ptr())
            fn = cute.compile(
                launcher,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                Int32(0),
                z,
                z,
                Int64(self.scratch.data_ptr()),
                Int64(self.sync_state.data_ptr()),
                z,
                Int32(0),
                self._cur_stream(),
            )
            _COMPILE_CACHE[cache_key] = fn
        return fn

    def launch(
        self,
        key: LaunchKey,
        *,
        h_in: torch.Tensor,
        h_out: torch.Tensor,
        ptrs: torch.Tensor,
        n_gdn: int,
        sidx: torch.Tensor | None,
        nacc: torch.Tensor | None,
        blk_in_ext: torch.Tensor | None = None,
        inj_in_ext: torch.Tensor | None = None,
        blk_out_ext: torch.Tensor | None = None,
        inj_out_ext: torch.Tensor | None = None,
        peer_bases: torch.Tensor | None = None,
        tp_rank: int = 0,
    ) -> None:
        fn = self.get_compiled(key)
        dummy_ptr = self._dummy.data_ptr()
        fn(
            Int64(h_in.data_ptr()),
            Int64(h_out.data_ptr()),
            Int64(blk_in_ext.data_ptr() if blk_in_ext is not None else dummy_ptr),
            Int64(inj_in_ext.data_ptr() if inj_in_ext is not None else dummy_ptr),
            Int64(blk_out_ext.data_ptr() if blk_out_ext is not None else dummy_ptr),
            Int64(inj_out_ext.data_ptr() if inj_out_ext is not None else dummy_ptr),
            Int64(ptrs.data_ptr()),
            Int32(n_gdn),
            Int64(sidx.data_ptr() if sidx is not None else dummy_ptr),
            Int64(nacc.data_ptr() if nacc is not None else dummy_ptr),
            Int64(self.scratch.data_ptr()),
            Int64(self.sync_state.data_ptr()),
            Int64(peer_bases.data_ptr() if peer_bases is not None else dummy_ptr),
            Int32(tp_rank),
            self._cur_stream(),
        )
