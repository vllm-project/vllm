# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted for vLLM. Allocation and specialization live in Tail.
import torch
import cuda.bindings.driver as _cuda
from cutlass import Int32,Int64
from cutlass.cute.runtime import from_dlpack
from . import moe_tail_lamport_copy as _lcopy
_HIDDEN_DIM=7168
_LCOPY_CTAS=148
_LCOPY_THREADS=256
class TailLaunch:
    def push_only_shard8_t3b(
        self,
        w_up_shard: torch.Tensor,
        shared_col_stride7168: torch.Tensor,
        *,
        slot: int,
        m_group: int,
    ) -> torch.Tensor:
        """128-CTA tail after T3BTopkReduceDirectMcast: 128-CTA zero-clear LatentPollFast +
        single-mbarrier T3BShadowCleanSplitKGemm (idle Warp 3 re-arms lat_uc[dirty] in MMA shadow)."""
        if not self._t3b_ready:
            self.ensure_t3b()
        bi = slot & 3
        dirty = (slot + 2) & 3
        stream = _cuda.CUstream(torch.cuda.current_stream(w_up_shard.device).cuda_stream)
        self._t3b_poll_fast(
            Int64(int(self._lat_uc[bi].data_ptr())),
            Int64(int(self._y_grp_buf.data_ptr())),
            Int32(m_group),
            stream,
        )
        cfn = self._t3b_shadow_b64 if m_group <= 64 else (self._t3b_shadow_b256 if m_group > 128 else self._t3b_shadow_b128)
        mc_col = self._mb_mc[bi] + self.tp_rank * 896 * 2
        cfn(
            from_dlpack(w_up_shard.detach(), assumed_align=32),
            from_dlpack(self._lat_uc[bi][0, :m_group].detach(), assumed_align=32).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1)
            ),
            from_dlpack(shared_col_stride7168.detach(), assumed_align=32),
            Int32(m_group),
            Int64(mc_col),
            Int64(int(self._lat_uc[dirty].data_ptr())),
            Int64(int(self._lat_slot_m.data_ptr())),
            Int32(bi),
            Int32(dirty),
            stream,
        )
        return self._mb_uc[bi][0, :m_group, :]
    def drain_mailbox(self, *, slot: int, m_group: int) -> torch.Tensor:
        """Fallback drain via LamportCopy (used on capture/last layer where mailbox AttnRes cannot run)."""
        bi = slot & 3
        out_3d = torch.empty((1, m_group, _HIDDEN_DIM), dtype=torch.bfloat16, device=self.device)
        _lcopy.launch(
            self._mb_uc[bi],
            out_3d,
            m=m_group,
            hidden_dim=_HIDDEN_DIM,
            max_m=self.max_rows,
            ctas=_LCOPY_CTAS,
            threads=_LCOPY_THREADS,
        )
        return out_3d.view(m_group, _HIDDEN_DIM)
