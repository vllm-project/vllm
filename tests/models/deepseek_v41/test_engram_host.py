# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import errno
import gc
import mmap
import os
import sys
import weakref
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import EngramConfig
from vllm.models.deepseek_v41.common import engram as engram_ops
from vllm.models.deepseek_v41.common.engram import (
    Engram,
    EngramLayout,
    ParallelEngramEmbedding,
    _allocate_hugetlb_storage,
    _allocate_thp_storage,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.utils import host_memory
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.simple_kv_offload.host_buffer import HUGEPAGE_SIZES, alloc_host_buffer


@pytest.mark.skipif(sys.platform != "linux", reason="THP requires Linux")
def test_engram_thp_propagates_unexpected_runtime_errors(monkeypatch):
    def fail(owner):
        raise RuntimeError("tensor construction failed")

    monkeypatch.setattr(torch, "from_numpy", fail)
    with pytest.raises(RuntimeError, match="tensor construction failed"):
        _allocate_thp_storage(mmap.PAGESIZE)


@pytest.mark.parametrize(("size", "mib"), [("2MB", 2), ("1GB", 1024)])
def test_engram_hugetlb_exhaustion_never_falls_back(monkeypatch, size, mib):
    def exhausted(fd, length, *, flags):
        assert length == 2 * (mib << 20)
        raise OSError(errno.ENOMEM, "HugeTLB pool exhausted")

    with monkeypatch.context() as patch:
        patch.setattr(mmap, "mmap", exhausted)
        with pytest.raises(RuntimeError, match=rf"Cannot map .* of {mib} MiB HugeTLB"):
            _allocate_hugetlb_storage((mib << 20) + 1, size)


@pytest.fixture(scope="module", params=["2MB", "1GB"])
def engram_hugepage(request):
    # Dedicated CI jobs must exercise the real allocation even on a misconfigured pod.
    if os.environ.get("ENGRAM_REQUIRE_HUGETLB") == "1":
        assert current_platform.is_cuda() and torch.cuda.is_available()
        assert is_uva_available()
        return request.param
    if (
        sys.platform != "linux"
        or not current_platform.is_cuda()
        or not torch.cuda.is_available()
        or not is_uva_available()
    ):
        pytest.skip("requires CUDA with UVA")
    size = request.param
    page = HUGEPAGE_SIZES[size]
    if not Path(f"/sys/kernel/mm/hugepages/hugepages-{page >> 10}kB").exists():
        pytest.skip(f"kernel lacks {size} HugeTLB support")
    # Node-wide free counts can include pages unavailable to this container.
    try:
        alloc_host_buffer(1, page)
    except RuntimeError as exc:
        cause = exc.__cause__
        if isinstance(cause, OSError) and cause.errno in (
            errno.ENOMEM,
            errno.EPERM,
            errno.EACCES,
            errno.ENOSPC,
            errno.ENODEV,
        ):
            pytest.skip(f"no usable {size} HugeTLB page: {cause}")
        raise
    return size


def test_engram_hugetlb_registration_failure(engram_hugepage, monkeypatch):
    def reject(ptr, length, flags):
        assert length == HUGEPAGE_SIZES[engram_hugepage]
        return 1

    runtime = host_memory._cudart()
    unregister = Mock(return_value=0)
    monkeypatch.setattr(runtime, "cudaHostRegister", reject)
    monkeypatch.setattr(runtime, "cudaHostUnregister", unregister)
    with pytest.raises(RuntimeError, match="cudaHostRegister failed"):
        _allocate_hugetlb_storage(1, engram_hugepage)
    unregister.assert_not_called()


@pytest.mark.skip_global_cleanup
def test_engram_unrecognized_registration_unregisters_once(monkeypatch):
    backing = torch.empty(16, dtype=torch.uint8, device="cpu")
    owner = backing.numpy()
    runtime = Mock()
    runtime.cudaHostRegister.return_value = 0
    runtime.cudaHostUnregister.return_value = 0
    monkeypatch.setattr(host_memory, "_cudart", lambda: runtime)

    with pytest.raises(engram_ops._HostRegistrationError, match="did not recognize"):
        engram_ops._register_private_storage(owner, backing)
    runtime.cudaHostRegister.assert_called_once_with(
        backing.data_ptr(), backing.nbytes, 0
    )
    runtime.cudaHostUnregister.assert_called_once_with(backing.data_ptr())
    owner_ref = weakref.ref(owner)
    del owner
    gc.collect()
    assert owner_ref() is None
    runtime.cudaHostUnregister.assert_called_once_with(backing.data_ptr())


def _assert_hugetlb_mapping(ptr: int, page_size: int) -> None:
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            header = line.split()[0]
            if "-" not in header:
                continue
            start, end = (int(addr, 16) for addr in header.split("-"))
            if start <= ptr < end:
                break
        else:
            pytest.fail(f"No mapping for {ptr:#x}")

        # Adjacent allocations may share a VMA.
        assert ptr + page_size <= end
        fields = {}
        for line in smaps:
            key, _, value = line.partition(":")
            if "-" in key:
                break
            fields[key] = value.split()
            if key == "VmFlags":
                break
    assert "ht" in fields["VmFlags"]
    assert int(fields["KernelPageSize"][0]) * 1024 == page_size
    accounted = sum(
        int(fields[key][0]) for key in ("Private_Hugetlb", "Shared_Hugetlb")
    )
    assert accounted * 1024 >= page_size


@pytest.mark.parametrize("packed_fp4", [False, True])
@override_parallel_groups(SingleRankGroup())
def test_engram_hugetlb_lookup(
    engram_hugepage, default_vllm_config, packed_fp4, monkeypatch
):
    runtime = host_memory._cudart()
    unregister = runtime.cudaHostUnregister
    released = []

    def track_unregister(ptr):
        code = unregister(ptr)
        released.append((ptr, code))
        return code

    monkeypatch.setattr(runtime, "cudaHostUnregister", track_unregister)
    default_vllm_config.engram_config = EngramConfig(
        host_memory_backend="hugetlb", hugetlb_page_size=engram_hugepage
    )
    config = DeepseekV41Config(
        hidden_size=16,
        hc_mult=1,
        rms_norm_eps=1e-6,
        engram_layer_ids=[1],
        engram_num_embeddings=[17],
        engram_max_ngram_size=2,
        engram_n_heads=1,
        engram_head_dim=64,
        engram_compressed_vocab_size=32,
        engram_pad_token_id=0,
        engram_vocab_size=17,
        quantization_config={"engram_embed_quant": "mxfp4" if packed_fp4 else "fp8"},
    )
    layout = EngramLayout(config)
    with torch.device("cuda"):
        layer = Engram(config, None, layout, 0, False, "engram").embed_tokens
    weight, scales = layer.weight, layer.weight_scale_inv
    ptr = weight.data_ptr()
    assert weight.dtype == (torch.uint8 if packed_fp4 else torch.float8_e4m3fn)
    assert scales.dtype == torch.uint8
    assert weight.is_pinned() and scales.is_pinned()
    assert weight.shape == (17, 32 if packed_fp4 else 64)
    assert scales.shape == (17, 2)
    assert weight.untyped_storage().nbytes() == HUGEPAGE_SIZES[engram_hugepage]
    assert scales.data_ptr() == weight.data_ptr() + weight.nbytes
    weight.fill_(0x44 if packed_fp4 else 2)
    scales.fill_(127)
    _assert_hugetlb_mapping(ptr, HUGEPAGE_SIZES[engram_hugepage])
    ids = torch.tensor([[0], [16], [-1], [17]], device="cuda", dtype=torch.int32)
    out = torch.empty(4, 1, 64, device="cuda", dtype=torch.bfloat16)
    expected = torch.zeros_like(out)
    expected[:2] = 2
    layer.lookup(ids, out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    # The cached UVA tensor must retain the registration after the layer is gone.
    gpu_scales = layer._storage()[1]
    alias = scales.detach()[16]
    del layer, weight, scales
    alias.fill_(128)
    del alias
    assert not released
    assert (gpu_scales[16].int() + 1).tolist() == [129, 129]
    del gpu_scales
    assert released == [(ptr, 0)]


@pytest.mark.parametrize(
    "cpu_offload,use_thp,dp_shared_memory",
    [(True, True, False), (True, False, True), (False, False, False)],
)
def test_engram_rejects_conflicting_hugetlb_options(
    cpu_offload, use_thp, dp_shared_memory
):
    with pytest.raises(ValueError, match="hugetlb_page_size requires"):
        ParallelEngramEmbedding(
            17,
            64,
            (17,),
            cpu_offload=cpu_offload,
            use_thp=use_thp,
            dp_shared_memory=dp_shared_memory,
            hugetlb_page_size="1GB",
        )
