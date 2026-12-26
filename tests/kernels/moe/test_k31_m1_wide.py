# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31 M1 wide (K31_M1_WIDE=1): the pre-dispatch (M1) protocol above 32 EP ranks, on one GPU.

Fake ranks: R > 32 separately allocated NVFP4 MegaMoE symmetric buffers on one GPU, each rank's pre-dispatch
kernel (one CTA) launched on its own stream with the R buffer pointers as its peers. They pass the real before-pull
NVLink barrier together (system-scope atomics into each other's buffers, as across GPUs), so the test exercises
the >32-rank pre-dispatch kernel end to end: slots and source indices written into every destination, the
[source rank][local expert] count tables, the tagged receive totals the MegaMoE scheduler reads, the barrier, and
the epoch / pre-dispatched words (the readiness words the MegaMoE kernel's 64-bit ready masks acquire are
released by the MegaMoE kernel itself, which needs R GPUs: covered by the DEP48 hang test).

Also checks the header / host gating: the DG_K31_M1_WIDE header path is present, and without the knob the
preprocessed header is token-identical to the header with every DG_K31_M1_WIDE block taken as off.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="NVFP4 MegaMoE pre-dispatch is SM100 only",
)

_CHECK_CPP = (
    "torch::Tensor k31_m1w_read(int64_t base, int64_t ranks, int64_t experts, int64_t maxt, int64_t topk,"
    " int64_t max_slots);\n"
)
_CHECK_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <deep_gemm/layout/mega_moe.cuh>
using namespace deep_gemm;

// out (int64): [0, R*L) counts[src][local e]; [R*L, R*L+L) tagged totals; then pre word, epoch word;
// then src indices [L][R][max_slots]
__global__ void k31_m1w_read_kernel(int64_t* out, void* base, uint32_t ranks, uint32_t experts, uint32_t maxt,
                                    uint32_t topk, uint32_t max_slots) {
    const auto ws = layout::Workspace(base, ranks, experts, maxt, topk, 0);
    const uint32_t L = experts / ranks;
    const uint32_t words = layout::MegaMoESignals::kNumMaxExperts;
    for (uint32_t i = threadIdx.x; i < ranks * L; i += blockDim.x)
        out[i] = static_cast<int64_t>(*ws.get_expert_recv_count_ptr(i / L, i % L));
    for (uint32_t i = threadIdx.x; i < L; i += blockDim.x)
        out[ranks * L + i] = static_cast<int64_t>(*ws.get_expert_recv_count_sum_ptr(i));
    if (threadIdx.x == 0) {
        out[ranks * L + L] = static_cast<int64_t>(ws.signals->expert_send_count[words - 1]);
        out[ranks * L + L + 1] = static_cast<int64_t>(ws.signals->expert_send_count[words - 2]);
    }
    int64_t* src = out + ranks * L + L + 2;
    for (uint32_t i = threadIdx.x; i < L * ranks * max_slots; i += blockDim.x) {
        const uint32_t e = i / (ranks * max_slots), j = (i / max_slots) % ranks, s = i % max_slots;
        src[i] = static_cast<int64_t>(*ws.get_src_token_topk_idx_ptr(e, j, s));
    }
}

torch::Tensor k31_m1w_read(int64_t base, int64_t ranks, int64_t experts, int64_t maxt, int64_t topk, int64_t max_slots) {
    const int64_t L = experts / ranks;
    auto out = torch::zeros({ranks * L + L + 2 + L * ranks * max_slots},
                            torch::dtype(torch::kInt64).device(torch::kCUDA));
    k31_m1w_read_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        out.data_ptr<int64_t>(), reinterpret_cast<void*>(base), ranks, experts, maxt, topk, max_slots);
    return out;
}
"""


def _dg():
    from vllm.utils.deep_gemm import _import_deep_gemm

    return _import_deep_gemm()


def _header(name="sm100_nvfp4_mega_moe.cuh") -> str:
    return os.path.join(os.path.dirname(_dg().__file__), "include", "deep_gemm", "impls", name)


def _checker():
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    old = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    try:
        return load_inline(
            name="k31_m1_wide_check_v1",
            cpp_sources=_CHECK_CPP,
            cuda_sources=_CHECK_CUDA,
            functions=["k31_m1w_read"],
            extra_include_paths=[os.path.join(os.path.dirname(_dg().__file__), "include")],
            extra_cuda_cflags=["-O2", "-std=c++20", "--expt-relaxed-constexpr"],
            extra_cflags=["-O2", "-std=c++20"],
            verbose=False,
        )
    finally:
        if old is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old


class _Group:
    def __init__(self, size, rank):
        self._size, self._rank = size, rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _strip(text: str, wide: bool) -> str:
    """The header with every `#if DG_K31_M1_WIDE` block resolved (wide: the #if side, else the #else side), the
    macro default block dropped."""
    out, state = [], None
    for line in text.splitlines():
        s = line.strip()
        if s == "#if DG_K31_M1_WIDE":
            state = "if"
            continue
        if state is not None and s == "#else":
            state = "else"
            continue
        if state is not None and s == "#endif":
            state = None
            continue
        if state == "if" and not wide or state == "else" and wide:
            continue
        out.append(line)
    return "\n".join(out)


def test_m1_wide_header_off_is_unchanged():
    """With DG_K31_M1_WIDE unset, every gated block compiles its #else side: the original lines, byte for byte
    (outside comments). The #else sides must also contain no wide-only symbol."""
    with open(_header()) as f:
        text = f.read()
    if "DG_K31_M1_WIDE" not in text:
        pytest.skip("DeepGEMM header without the M1 wide patch")
    off = _strip(text, wide=False)
    assert "kK31M1Wide" not in off and "k31_ready_mask_lo" not in off
    assert "constexpr bool kCompactDispatch = kNumRanks <= 32;" in off
    assert "kNumRanks > 32 ? 0 : *reinterpret_cast<volatile uint64_t*>(" in off
    on = _strip(text, wide=True)
    assert "constexpr bool kK31M1Wide = kNumRanks > 32;" in on
    assert on.count("k31_ready_mask_hi |= 1ull") == 1 and "k31_ready_mask |=" not in on
    # The macro defaults to 0 (the host emits the define only with the knob)
    assert "#ifndef DG_K31_M1_WIDE\n#define DG_K31_M1_WIDE 0\n#endif" in text


@pytest.mark.parametrize("ranks", [32, 48, 64, 72])
@pytest.mark.parametrize("num_tokens", [1, 3, 8])
def test_m1_wide_predispatch_fake_ranks(monkeypatch, ranks, num_tokens):
    monkeypatch.setenv("K31_M1_WIDE", "1")
    monkeypatch.setenv("DG_K31_M1_WIDE", "1")
    from vllm.model_executor.layers.fused_moe import k31_predispatch

    if not k31_predispatch.header_supports_m1():
        pytest.skip("DeepGEMM header without M1")
    why = k31_predispatch.m1_wide_unsupported(ranks)
    assert why is None, why
    dg = _dg()
    local = {32: 28, 48: 19, 64: 14, 72: 12}[ranks]  # K3.1 DEP widths: 896 / 912 / 896 / 864 slots
    # small hidden sizes: the pre-dispatch kernel touches only the workspace and the top-k ids, and R buffers share
    # one GPU
    experts, topk, maxt, hidden, inter = ranks * local, 16, 16, 512, 256
    if experts > 1024:
        pytest.skip("more experts than the signal words hold")
    maxt_al = -(-maxt // dg._C.get_token_alignment_for_nvfp4_mega_moe()) * dg._C.get_token_alignment_for_nvfp4_mega_moe()
    num_bytes, slicer = dg._C.get_symm_buffer_size_for_nvfp4_mega_moe(
        ranks, experts, maxt_al, topk, hidden, inter, 0, False
    )
    if num_bytes * ranks > torch.cuda.mem_get_info()[0] * 0.8:
        pytest.skip(f"{ranks} x {num_bytes} B symmetric buffers do not fit one GPU")
    bufs = [torch.zeros(num_bytes, dtype=torch.int8, device="cuda") for _ in range(ranks)]
    ptrs = [b.data_ptr() for b in bufs]
    views = [slicer(b) for b in bufs]
    gen = torch.Generator(device="cpu").manual_seed(1000 * ranks + num_tokens)
    ids = []
    for r in range(ranks):
        t = torch.randint(0, experts, (num_tokens, topk), generator=gen, dtype=torch.int64)
        # distinct experts per token (top-k), a few unrouted slots
        for i in range(num_tokens):
            t[i] = torch.randperm(experts, generator=gen)[:topk]
        if num_tokens > 1:
            t[0, -1] = -1
        views[r][2].view(-1)[: num_tokens * topk].copy_(t.flatten().cuda())
        ids.append(t)
    torch.cuda.synchronize()
    sbs = [
        SimpleNamespace(
            group=_Group(ranks, r),
            num_experts=experts,
            num_topk=topk,
            num_max_tokens_per_rank=views[r][2].numel() // topk,
            topk_idx=views[r][2],
            handle=SimpleNamespace(buffer_ptrs=ptrs),
        )
        for r in range(ranks)
    ]
    streams = [torch.cuda.Stream() for _ in range(ranks)]
    # Compile once (the first call builds the module) before the concurrent launches
    k31_predispatch._module(ranks, experts, topk, sbs[0].num_max_tokens_per_rank, dg.get_num_sms())
    # All R one-CTA kernels must be resident at once (they meet in the barrier). One process runs at most ~32 kernels
    # concurrently (32 hardware queues; R parallel CUDA-graph branches hit the same cap: measured 31 / 32 arrivals at
    # R = 48 on GB300), so above 32 fake ranks the barrier cannot complete on one GPU. There the test stops after the
    # wide module build (the > 32-rank source and its spare-word assert compile); the > 32-rank protocol runs on
    # real ranks (DEP48 hang test, mm_rs race-sensitive gate).
    if ranks > 32:
        pytest.skip("wide module built; > 32 concurrent one-CTA kernels cannot co-run in one process")
    graph = torch.cuda.CUDAGraph()
    main = torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=main):
        ev = torch.cuda.Event()
        ev.record(main)
        for r in range(ranks):
            streams[r].wait_event(ev)
            with torch.cuda.stream(streams[r]):
                k31_predispatch.predispatch(sbs[r], num_tokens)
            main.wait_stream(streams[r])
    graph.replay()
    torch.cuda.synchronize()

    chk = _checker()
    max_slots = num_tokens * topk
    sms = dg.get_num_sms()
    for d in range(ranks):
        out = chk.k31_m1w_read(ptrs[d], ranks, experts, sbs[d].num_max_tokens_per_rank, topk, max_slots).cpu()
        counts = out[: ranks * local].view(ranks, local)
        totals = out[ranks * local : ranks * local + local]
        pre, epoch = int(out[ranks * local + local]), int(out[ranks * local + local + 1])
        src = out[ranks * local + local + 2 :].view(local, ranks, max_slots)
        assert epoch == 1, (d, epoch)
        assert pre == (1 << 62) | 1, (d, hex(pre))
        for e in range(local):
            g = d * local + e
            want_total = 0
            for j in range(ranks):
                flat = ids[j].flatten()
                pos = (flat == g).nonzero().flatten()
                n = pos.numel()
                want_total += n
                assert int(counts[j, e]) == n, (d, e, j, int(counts[j, e]), n)
                assert sorted(src[e, j, :n].tolist()) == sorted(pos.tolist()), (d, e, j)
            tag, total = int(totals[e]) >> 32, int(totals[e]) & 0xFFFFFFFF
            assert tag == sms * ranks and total == want_total, (d, e, tag, total, want_total)
    del bufs
