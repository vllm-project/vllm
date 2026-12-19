# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`chunk_kda` with chunk metadata precomputed on the CPU (as the GDN metadata
builder does) against its own fallback that derives it from `cu_seqlens`.

Same inputs and initial state, ragged lengths including sequences that cross
the 64-token chunk boundary: the output and `final_state` must match, and with
precomputed metadata no FLA op may derive chunk indices or offsets itself (that
path needs a device->host sync, which graph capture rejects).
"""

import sys

import pytest
import torch

from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import index as fla_index
from vllm.third_party.flash_linear_attention.ops.kda import chunk_kda
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs a GPU or XPU",
)

FLA_OPS = "vllm.third_party.flash_linear_attention.ops."


def _spy_chunk_metadata_helpers(monkeypatch) -> list[str]:
    """Count calls of prepare_chunk_indices/offsets wherever an FLA op imported them."""
    calls: list[str] = []
    for mod_name, mod in list(sys.modules.items()):
        if not mod_name.startswith(FLA_OPS) or mod is None:
            continue
        for fn_name in ("prepare_chunk_indices", "prepare_chunk_offsets"):
            fn = getattr(mod, fn_name, None)
            if fn is None:
                continue

            def spy(*args, _fn=fn, _name=f"{mod_name}.{fn_name}", **kwargs):
                calls.append(_name)
                return _fn(*args, **kwargs)

            monkeypatch.setattr(mod, fn_name, spy)
    return calls


@pytest.mark.parametrize("seq_lens", [[1, 7, 64, 65, 130], [200, 3, 64, 1]])
@torch.inference_mode()
def test_chunk_kda_precomputed_metadata_matches_fallback(monkeypatch, seq_lens):
    assert FLA_CHUNK_SIZE == 64
    device = torch.device(current_platform.device_type)
    gen = torch.Generator(device="cpu").manual_seed(0)
    H, K, V = 4, 64, 64
    T, N = sum(seq_lens), len(seq_lens)

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * scale).to(
            device=device, dtype=dtype
        )

    q = randn(1, T, H, K)
    k = randn(1, T, H, K)
    v = randn(1, T, H, V)
    g = (
        -torch.rand(1, T, H, K, generator=gen)
        .mul(0.5)
        .to(device=device, dtype=torch.float32)
    )
    beta = torch.rand(1, T, H, generator=gen).to(device=device, dtype=torch.bfloat16)
    h0 = randn(N, H, K, V, scale=0.1, dtype=torch.float32)

    cu_cpu = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    # What the builder ships: computed on the CPU, then copied to the device.
    chunk_indices = fla_index.prepare_chunk_indices(cu_cpu, FLA_CHUNK_SIZE).to(device)
    chunk_offsets = fla_index.prepare_chunk_offsets(cu_cpu, FLA_CHUNK_SIZE).to(device)

    def run(**meta):
        cu = cu_cpu.to(device)  # fresh tensor: no cached metadata from an earlier call
        return chunk_kda(
            q=q.clone(),
            k=k.clone(),
            v=v.clone(),
            g=g.clone(),
            beta=beta.clone(),
            initial_state=h0.clone(),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            **meta,
        )

    calls = _spy_chunk_metadata_helpers(monkeypatch)
    assert calls == []
    o_pre, ht_pre = run(chunk_indices=chunk_indices, chunk_offsets=chunk_offsets)
    assert calls == [], f"precomputed metadata, yet the fallback ran: {calls}"
    o_ref, ht_ref = run()
    assert any(c.endswith("prepare_chunk_indices") for c in calls), calls

    assert o_pre.shape == (1, T, H, V) and ht_pre.shape == (N, H, K, V)
    torch.testing.assert_close(o_pre, o_ref, rtol=0, atol=0)
    torch.testing.assert_close(ht_pre, ht_ref, rtol=0, atol=0)
