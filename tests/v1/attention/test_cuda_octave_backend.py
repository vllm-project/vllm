# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA_OCTAVE attention backend against the PyTorch reference
(vllm/v1/attention/ops/rocm_octave.py). Tolerances: relative L2 <= 1e-2 and
cosine >= 0.999 against the dequantized reference.
"""

import pytest
import torch

from tests.v1.attention.utils import create_local_vllm_config
from vllm.config import set_current_vllm_config
from vllm.platforms import current_platform
from vllm.v1.attention.ops import cuda_octave as co
from vllm.v1.attention.ops import rocm_octave as sq

GPU_OK = (
    current_platform.is_cuda()
    and tuple(torch.cuda.get_device_capability()) in co.SUPPORTED_CAPABILITIES
)
gpu = pytest.mark.skipif(
    not GPU_OK, reason="needs a GPU in cuda_octave.SUPPORTED_CAPABILITIES"
)
FMTS = ["octave_k3v3_compact", "octave_k3v3", "octave_k3v4"]
D, HQ, HKV = 256, 16, 2


def _close(got, ref):
    got, ref = got.float().flatten(), ref.float().flatten()
    rel = ((got - ref).norm() / ref.norm()).item()
    cos = torch.nn.functional.cosine_similarity(got, ref, dim=0).item()
    return rel, cos


def test_registry_and_guards():
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    cls = AttentionBackendEnum.CUDA_OCTAVE.get_class()
    assert cls.get_name() == "CUDA_OCTAVE"
    assert set(cls.supported_kv_cache_dtypes) == set(FMTS)
    if current_platform.is_cuda():
        assert cls.supports_compute_capability(DeviceCapability(8, 6))
        assert cls.supports_compute_capability(DeviceCapability(8, 9))
        assert not cls.supports_compute_capability(DeviceCapability(9, 0))
        # The ROCm backend stays ROCm-only.
        rocm = AttentionBackendEnum.ROCM_OCTAVE.get_class()
        assert not rocm.supports_compute_capability(DeviceCapability(8, 6))


@pytest.mark.parametrize("dtype,slot", [(FMTS[0], 196), (FMTS[1], 216), (FMTS[2], 248)])
def test_page_size(dtype, slot):
    from vllm.v1.attention.backends.cuda_octave_attn import CudaOctaveAttentionBackend
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    sq.register_rope_dim(D, 64)
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=HKV,
        head_size=D,
        dtype=torch.uint8,
        kv_quant_mode=get_kv_quant_mode(dtype),
    )
    assert (
        CudaOctaveAttentionBackend.customize_spec(spec).page_size_bytes
        == 16 * HKV * slot
    )


@gpu
def test_rejects_wrong_shape(tmp_path):
    from vllm.v1.attention.backends.cuda_octave_attn import CudaOctaveAttentionImpl

    cfg = create_local_vllm_config(tmp_path, D, HQ, HKV, partial_rotary_factor=1.0)
    with (
        set_current_vllm_config(cfg),
        pytest.raises(NotImplementedError, match="64 rotary dims"),
    ):
        CudaOctaveAttentionImpl(HQ, D, D**-0.5, HKV, kv_cache_dtype=FMTS[0])


@gpu
@pytest.mark.parametrize("dtype", FMTS)
@pytest.mark.parametrize(
    "q_lens", [(1, 1), (8, 5), (200, 300)], ids=["decode", "verify", "prefill"]
)
def test_backend_matches_oracle(tmp_path, dtype, q_lens):
    from vllm.v1.attention.backends.cuda_octave_attn import CudaOctaveAttentionImpl
    from vllm.v1.attention.backends.rocm_octave_attn import (
        RocmOctaveMetadata,
        RocmOctaveMetadataBuilder,
    )

    cfg = create_local_vllm_config(tmp_path, D, HQ, HKV, partial_rotary_factor=0.25)
    with set_current_vllm_config(cfg):
        impl = CudaOctaveAttentionImpl(HQ, D, D**-0.5, HKV, kv_cache_dtype=dtype)
    dev, bs = "cuda", 16
    gen = torch.Generator(device="cpu").manual_seed(0)
    seq_lens = [300, 517]
    nblk = [(s + bs - 1) // bs for s in seq_lens]
    perm = torch.randperm(sum(nblk) + 3, generator=gen).int()
    table = torch.full((2, max(nblk)), -1, dtype=torch.int32)
    table[0, : nblk[0]] = perm[: nblk[0]]
    table[1, : nblk[1]] = perm[nblk[0] : nblk[0] + nblk[1]]
    table = table.to(dev)
    cache = torch.zeros(
        sum(nblk) + 3, HKV, bs, impl.fmt.slot_bytes, dtype=torch.uint8, device=dev
    )
    # Write every context token through the backend's store.
    for r, s in enumerate(seq_lens):
        k = torch.randn(s, HKV, D, generator=gen).to(dev, torch.bfloat16)
        v = torch.randn(s, HKV, D, generator=gen).to(dev, torch.bfloat16)
        pos = torch.arange(s, device=dev)
        slots = (table[r, pos // bs].long() * bs + pos % bs).contiguous()
        impl.do_kv_cache_update(None, k, v, cache, slots)
    n = sum(q_lens)
    q = torch.randn(n, HQ * D, generator=gen).to(dev, torch.bfloat16)
    qsl = torch.tensor([0, q_lens[0], n], dtype=torch.int32, device=dev)
    nd = sum(1 for x in q_lens if x == 1)
    md = RocmOctaveMetadata(
        num_actual_tokens=n,
        max_query_len=max(q_lens),
        query_start_loc=qsl,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=dev),
        block_table=table,
        slot_mapping=torch.empty(0, device=dev),
        num_decodes=nd,
        num_decode_tokens=nd,
        q_to_req=torch.empty(n, dtype=torch.int32, device=dev),
        q_to_klen=torch.empty(n, dtype=torch.int32, device=dev),
    )
    RocmOctaveMetadataBuilder._fill_query_maps(md)
    out = torch.full((n, HQ * D), float("nan"), dtype=torch.bfloat16, device=dev)
    impl.forward(None, q, None, None, cache, md, output=out)
    ref = sq.reference_attention(
        q.view(n, HQ, D), cache, table, md.q_to_req, md.q_to_klen, impl.fmt, impl.scale
    )
    assert torch.isfinite(out).all()
    rel, cos = _close(out.view(n, HQ, D), ref)
    assert rel <= 1e-2 and cos >= 0.999
