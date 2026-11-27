# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the model's ShardQ attention entry point against dense fp32 math."""
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from amd_kernels.attention.dcp8_context_gather_mla_idx import DcpContextGather
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import ROCMAiterMLASparseImpl
from vllm.v1.attention.ops import shardq as op


def main():
    rank = int(os.environ["LOCAL_RANK"])
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    dist.init_process_group("gloo")
    fp8_q = os.getenv("TEST_FP8_Q") == "1"
    qdtype = torch.float8_e4m3fn if fp8_q else torch.bfloat16
    qscale = .037
    layer = SimpleNamespace(_q_scale=torch.tensor(qscale, device=dev),
                            _q_scale_float=qscale, _k_scale_float=.23)
    strided = None
    if os.getenv("ALIGNMENT_STRIDED") == "1":
        from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla import (
            flydsl_sparse_mla_fp8ds_fwd, flydsl_sparse_mla_fp8ds_supported,
            warmup_shardq_strided_mla,
        )
        assert warmup_shardq_strided_mla(96, 2048, rank, q_fp8=fp8_q, kv_per_tensor=True)
        strided = (flydsl_sparse_mla_fp8ds_supported, flydsl_sparse_mla_fp8ds_fwd)
    valid_keys = int(os.getenv('VALID_KEYS', '2048'))
    if not 1 <= valid_keys <= 2048:
        raise ValueError('VALID_KEYS must be in [1, 2048]')
    pages = (valid_keys + 63) // 64
    context_rows = pages * 64
    n, lead, dim = int(os.getenv("ATTENTION_ROWS", "33")), 2, 576
    boundary = min(12, n - 1)
    split = op.make_shardq_split(np.array([0, boundary, n]), 8, rank, dev)
    req = (torch.arange(n, device=dev) >= boundary).int()
    table = torch.stack((torch.arange(pages, 2*pages, device=dev), torch.arange(pages, device=dev))).int()
    mla_bytes = 2 * context_rows * 576
    nbytes = max(mla_bytes + max(split.counts) * 96 * dim * (1 if fp8_q else 2),
                 (n+lead)*12*512*2)
    comm = DcpContextGather(nbytes, dist.group.WORLD, rank, dev)
    cache = comm.data[:mla_bytes].view(2 * pages, 64, 576)
    qb = op._SymmBuffer(comm.data[mla_bytes:].view(qdtype), comm, comm.data_ptrs + mla_bytes)
    ob = op._SymmBuffer(comm.data.view(torch.bfloat16), comm, comm.data_ptrs)
    ctx = SimpleNamespace(block_size=64, mla_view=lambda _: cache, block_table=table,
                          peer_exchange_buffers=lambda _: (qb, ob))
    md = SimpleNamespace(shardq=SimpleNamespace(gathered_context=ctx, split=split,
                         num_decode_tokens=lead, req_id_per_token=req[split.local_idx]),
                         topk_tokens=2048, attn_out_dtype=torch.bfloat16)
    for epoch in (0, 1):
        torch.manual_seed(9941 + epoch)
        raw = (torch.randn(2 * context_rows, 576) * .4).to(torch.float8_e4m3fn)
        cache.copy_(raw.view(torch.uint8).view_as(cache))
        k = raw.float().to(dev) * layer._k_scale_float
        kv = k[:, :512]
        torch.manual_seed(1443 + rank + epoch)
        q = torch.randn(n + lead, 12, dim, device=dev, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(context_rows)[:valid_keys] for _ in range(n)]).to(dev).int()
        # IDs must match globally across the token owners.
        dist.broadcast_object_list(obj := [ids.cpu() if rank == 0 else None], src=0)
        ids = obj[0].to(dev)
        buf = torch.full((lead + split.num_local, 2048), -1, device=dev, dtype=torch.int32)
        buf[lead:, :valid_keys] = ids[split.local_idx]
        impl = SimpleNamespace(kv_per_tensor=True, kv_cache_dtype="fp8_e4m3", sinks=None, scale=dim**-.5,
                               kv_lora_rank=512, qk_rope_head_dim=64, topk_indices_buffer=buf,
                               _shardq_strided_mla=strided, shardq_fp8_q=fp8_q)
        original_q = q.clone()
        query = q if epoch == 0 else (q[..., :512], q[..., 512:])
        with patch.object(op, "get_tp_group", return_value=SimpleNamespace(device_group=dist.group.WORLD)):
            result = ROCMAiterMLASparseImpl.forward_mqa_shardq(impl, query, cache, md, layer)[lead:]
        torch.testing.assert_close(q, original_q, atol=0, rtol=0)
        physical = (table[req.long()[:, None], (ids // 64).long()] * 64 + ids % 64).long()
        qref = q[lead:].float()
        if fp8_q:
            qref = (qref / layer._q_scale).clamp(-448, 448).to(qdtype).float() * layer._q_scale
        scores = torch.einsum("thd,tkd->thk", qref, k[physical]) * impl.scale
        expected = torch.einsum("thk,tkv->thv", scores.softmax(-1), kv[physical])
        error = (result.float() - expected).abs().max().item()
        torch.testing.assert_close(result.float(), expected, atol=.009, rtol=.015)
        errors = [None]*8
        dist.all_gather_object(errors, error)
        if rank == 0:
            print("PEER_ATTENTION_REFERENCE", epoch, "fp8_q", fp8_q,
                  "valid_keys", valid_keys, "max_abs", max(errors), flush=True)
        dist.barrier()
    comm.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
