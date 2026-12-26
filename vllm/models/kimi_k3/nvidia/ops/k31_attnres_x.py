# SPDX-License-Identifier: Apache-2.0
"""DEC-K2 (opt-in K31_DECK2_R2DX, R2d decode pools): Kimi K3 AttnRes with R2d's node exchanges fused in.

k31_attnres_x.cu = PF-K2's k31_attnres_q.cu (the served native AttnRes kernel source + the FlashInfer MXFP8
quantizer's arithmetic in its output-norm store loop, bitwise by construction) with two node-exchange modes:
  - `attn_res_pub`: the pre-attention AttnRes of an R2d KDA layer. Its E4M3 codes + UE8M0 scale bytes are peer-stored
    straight into every node member's shard-GEMM operand (row member * T + token), then one release.sys arrival per
    token on every member's counter. Replaces node_x PublishRows + GatherQuantRows (BF16 rows over NVLink, quantized
    by the reader) with half the bytes and one kernel less. BF16 -0.0 becomes +0.0 before the quantizer, as
    PublishRows' no_neg_zero does, so the codes are bitwise today's R2d codes.
  - `attn_res_mbx`: the post-attention AttnRes of an R2d KDA layer. The attention output is read from the R2d reduce
    mailbox (node_x ScatterRowsToOwner's Lamport slots): FP32 member-order sum, one BF16 rounding (GatherSum's
    arithmetic), then the stock delta add / block-write prefix. Replaces GatherSum + the AttnRes' TMA of its output.
Compiled with load_inline and the same flags as PF-K2's module (--use_fast_math is part of the served kernel's
numerics); separate module name, so PF-K2's prefill path is untouched.
"""
import functools
import os

import torch

H = 7168
SF_COLS = H // 32  # 224

_CPP = (
    "void k31_attn_res_pub(torch::Tensor prefix, c10::optional<torch::Tensor> delta, torch::Tensor blocks, "
    "torch::Tensor norm_weight, torch::Tensor qk_weight, torch::Tensor output_norm_weight, torch::Tensor pub, "
    "int64_t num_blocks, int64_t block_write_idx, double eps, double output_norm_eps, int64_t row_base);\n"
    "void k31_attn_res_publ(torch::Tensor prefix, c10::optional<torch::Tensor> delta, torch::Tensor blocks, "
    "torch::Tensor norm_weight, torch::Tensor qk_weight, torch::Tensor output_norm_weight, torch::Tensor pub, "
    "int64_t num_blocks, int64_t block_write_idx, double eps, double output_norm_eps, int64_t row_base);\n"
    "void k31_attn_res_mbx(torch::Tensor prefix, torch::Tensor blocks, torch::Tensor norm_weight, "
    "torch::Tensor qk_weight, torch::Tensor output_norm_weight, torch::Tensor output, torch::Tensor box, "
    "int64_t cap, int64_t num_blocks, double eps, double output_norm_eps, int64_t block_write);\n"
)


_MBX_NOTE = [bool(os.environ.get("K31_AB_CTL"))]  # K31_AB on (same test as k31_ab.ENABLED)


def _mbx1_flag() -> bool:
    """K31_MBX_ONEROUND of the current K31_AB arm (capture time / this step), else the env."""
    from vllm.v1.worker.gpu import k31_ab

    return k31_ab.env("K31_MBX_ONEROUND", "1") == "1"


def module(mbx1: bool | None = None):
    """The JIT module for this arm's K31_MBX_ONEROUND (default: the env / K31_AB arm). Under K31_AB every
    variant's module is built and loaded on the first call (outside any graph capture), so a variant
    capture never compiles or loads a module."""
    if mbx1 is None and not _MBX_NOTE[0]:  # served path (K31_AB off): the env switch, as before
        return _module_for(os.environ.get("K31_MBX_ONEROUND", "1") == "1")
    from vllm.v1.worker.gpu import k31_ab

    if mbx1 is None:
        if k31_ab.ENABLED:
            for v in k31_ab.values("K31_MBX_ONEROUND", "1"):
                _module_for(v == "1")
        mbx1 = _mbx1_flag()
    return _module_for(bool(mbx1))


@functools.cache
def _module_for(mbx1: bool):
    from torch.utils.cpp_extension import load_inline

    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "k31_attnres_x.cu")).read()
    major, minor = torch.cuda.get_device_capability()
    old = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    try:
        pubc = os.environ.get("K31_DECK2_R2DX", "0") in ("1c", "pubc")
        # K31_MBX_ONEROUND (default 1; =0 opts out): the KDA-post mailbox read polls all members in one hoisted round
        # (glue_mbx form (i); bitwise: same loads, same FP32 member-order sum, only issue order changes).
        if mbx1:
            from vllm.logger import init_logger

            init_logger(__name__).info("K31_MBX_ONEROUND engaged: k31_attnres_x built with -DK31_MBX_ONEROUND")
        return load_inline(
            name="k31_attnres_x_v2" + ("c" if pubc else "") + ("_mbx1" if mbx1 else ""),
            cpp_sources=_CPP,
            cuda_sources=src,
            functions=["k31_attn_res_pub", "k31_attn_res_publ", "k31_attn_res_mbx"],
            extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math",
                               "-gencode=arch=compute_100f,code=sm_100f"] + (["-DK2_PUBC"] if pubc else [])
                              + (["-DK31_MBX_ONEROUND"] if mbx1 else []),
            verbose=False,
        )
    finally:
        if old is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old


_module = module  # bin/startup/ext_prebuild.py builds it next to the weight load (K31_DECK2_R2DX set)


def attn_res_pub(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, pub, num_blocks: int,
                 block_write_idx: int, eps: float, output_norm_eps: float, row_base: int) -> None:
    """kimi_k3_attn_res(...) side effects (prefix += delta in place, block write); the normalized output goes to the
    node members' shard-GEMM operands as MXFP8 (pub: int64 [12] device table, see the .cu)."""
    module().k31_attn_res_pub(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, pub,
                              int(num_blocks), int(block_write_idx), float(eps), float(output_norm_eps),
                              int(row_base))


def attn_res_publ(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, pub, num_blocks: int,
                  block_write_idx: int, eps: float, output_norm_eps: float, row_base: int) -> None:
    """attn_res_pub into the members' Lamport codes mailboxes (pub: int64 [4] slot bases; row_base = member * cap;
    read by cutedsl/common/node_xl.GatherCodes)."""
    module().k31_attn_res_publ(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, pub,
                               int(num_blocks), int(block_write_idx), float(eps), float(output_norm_eps),
                               int(row_base))


def attn_res_mbx(prefix, blocks, norm_weight, qk_weight, output_norm_weight, output, box, cap: int,
                 num_blocks: int, eps: float, output_norm_eps: float, block_write: bool) -> torch.Tensor:
    """The post-attention AttnRes whose attention output is the reduce mailbox `box` ([4 * cap, 7168]) sum:
    block_write False: prefix += sum (in place); True: prefix (the attention-output buffer) := sum. Returns output."""
    m = module()
    if _MBX_NOTE[0] and _mbx1_flag():
        from vllm.v1.worker.gpu import k31_ab

        k31_ab.note("mbx1")
    m.k31_attn_res_mbx(prefix, blocks, norm_weight, qk_weight, output_norm_weight, output, box, int(cap),
                       int(num_blocks), float(eps), float(output_norm_eps), int(bool(block_write)))
    return output
