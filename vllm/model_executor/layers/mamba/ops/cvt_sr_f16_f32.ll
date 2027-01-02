; SPDX-License-Identifier: Apache-2.0
; SPDX-FileCopyrightText: Copyright contributors to the vLLM project
;
; convert_rs_fp16x2 in mamba_ssm.py calls this function on ROCm. Unlike inline
; asm, the intrinsic lets LLVM insert the waits it needs after a tl.dot.
define half @vllm_cvt_sr_f16_f32(float %x, i32 %rand) {
  %v = call <2 x half> @llvm.amdgcn.cvt.sr.f16.f32(<2 x half> poison, float %x, i32 %rand, i1 false)
  %h = extractelement <2 x half> %v, i64 0
  ret half %h
}
declare <2 x half> @llvm.amdgcn.cvt.sr.f16.f32(<2 x half>, float, i32, i1)
