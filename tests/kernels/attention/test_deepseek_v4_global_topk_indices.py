# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The kernels that map decode tokens' local top-k indices to KV slots must not
map a padding token's top-k row: it can hold invalid indices, and indexing the
block table with them can fault. Real tokens still map through the block table."""

import importlib

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda_alike():
    pytest.skip("Triton kernels require a GPU", allow_module_level=True)

pytest.importorskip("triton")

MODULES = [
    "vllm.models.deepseek_v4.common.ops.cache_utils",
    "vllm.models.deepseek_v41.common.ops.cache_utils",
]
# Compressed entries per KV-cache block (block size 128, compress ratio 2).
BLOCK_SIZE = 64
MAX_BLOCKS = 16
TOPK = 512
SWA_WIDTH = 8


def _inputs(topk_width=TOPK, all_padding=False):
    gen = torch.Generator().manual_seed(0)
    token_to_req = torch.tensor([0, 0, 1, 2, 2], dtype=torch.int32, device="cuda")
    # The block table is a view at the start of a larger allocation, so an
    # invalid index lands inside it and a kernel that reads it returns a slot
    # rather than faulting.
    backing = torch.arange(64 * MAX_BLOCKS, dtype=torch.int32, device="cuda")
    block_table = backing.view(64, MAX_BLOCKS)[:3]
    topk = torch.full((5, topk_width), -1, dtype=torch.int32)
    # Row 0 is full, so a width above the kernel's 1024-wide block takes two
    # loop passes.
    for row, n in enumerate((topk_width, 7, 300, 1, 64)):
        topk[row, :n] = torch.randint(0, MAX_BLOCKS * BLOCK_SIZE, (n,), generator=gen)
    topk = topk.cuda()
    topk[1, :4] = (10 * MAX_BLOCKS + 3) * BLOCK_SIZE
    is_valid_token = torch.tensor([True, False, True, True, True], device="cuda")
    if all_padding:
        is_valid_token[:] = False
    return topk, token_to_req, block_table, is_valid_token


def _expected(topk, token_to_req, block_table, is_valid_token):
    local = topk[is_valid_token].long()
    req = token_to_req[is_valid_token].long()[:, None]
    blocks = block_table[req, local.clamp(min=0) // BLOCK_SIZE]
    slots = torch.where(local >= 0, blocks * BLOCK_SIZE + local % BLOCK_SIZE, -1)
    return slots.to(torch.int32), (local >= 0).sum(-1).to(torch.int32)


@pytest.mark.parametrize("module_name", MODULES)
@pytest.mark.parametrize(
    "topk_width,all_padding", [(TOPK, False), (2048, False), (TOPK, True)]
)
def test_skips_padding_rows(module_name: str, topk_width: int, all_padding: bool):
    fn = importlib.import_module(module_name).compute_global_topk_indices_and_lens
    topk, token_to_req, block_table, is_valid_token = _inputs(topk_width, all_padding)

    slots, lens = fn(topk, token_to_req, block_table, BLOCK_SIZE, is_valid_token)

    assert (slots[~is_valid_token] == -1).all() and (lens[~is_valid_token] == 0).all()
    want_slots, want_lens = _expected(topk, token_to_req, block_table, is_valid_token)
    torch.testing.assert_close(slots[is_valid_token], want_slots, rtol=0, atol=0)
    torch.testing.assert_close(lens[is_valid_token], want_lens)


def _mixed_kwargs(module_name, topk, token_to_req, block_table, is_valid_token):
    kwargs = dict(
        decode_swa_indices=torch.full(
            (5, SWA_WIDTH), -1, dtype=torch.int32, device="cuda"
        ),
        decode_compressed_indices=topk,
        decode_compressed_topk_lens=None,
        prefill_topk_indices=torch.empty((0, TOPK), dtype=torch.int32, device="cuda"),
        query_start_loc=torch.zeros(4, dtype=torch.int32, device="cuda"),
        seq_lens=torch.zeros(3, dtype=torch.int32, device="cuda"),
        token_to_req_indices=token_to_req,
        swa_block_table=block_table,
        swa_block_size=BLOCK_SIZE,
        compressed_block_table=block_table,
        compressed_block_size=BLOCK_SIZE,
        window_size=SWA_WIDTH,
        compress_ratio=2,
        topk=TOPK,
        decode_compressed_indices_are_local=True,
        decode_is_valid_token=is_valid_token,
    )
    if module_name == MODULES[1]:  # DSv4.1 also takes the SWA replay starts.
        kwargs["replay_start"] = torch.zeros(3, dtype=torch.int32, device="cuda")
    return kwargs


@pytest.mark.parametrize("module_name", MODULES)
@pytest.mark.parametrize("all_padding", [False, True])
def test_flashinfer_mixed_skips_padding_rows(module_name: str, all_padding: bool):
    fn = importlib.import_module(module_name).build_flashinfer_mixed_sparse_indices
    topk, token_to_req, block_table, is_valid_token = _inputs(all_padding=all_padding)

    indices, lens = fn(
        **_mixed_kwargs(module_name, topk, token_to_req, block_table, is_valid_token)
    )

    slots = indices[:, SWA_WIDTH:]
    assert (slots[~is_valid_token] == -1).all()
    assert (lens[~is_valid_token] == SWA_WIDTH).all()
    want_slots, want_lens = _expected(topk, token_to_req, block_table, is_valid_token)
    torch.testing.assert_close(slots[is_valid_token], want_slots, rtol=0, atol=0)
    torch.testing.assert_close(lens[is_valid_token], want_lens + SWA_WIDTH)


@pytest.mark.parametrize("module_name", MODULES)
def test_flashinfer_mixed_local_flag_without_compressed_indices(module_name: str):
    """With no compressed indices the wrapper passes token_to_req_indices (int32)
    as the validity buffer; the kernel must still compile and map nothing."""
    fn = importlib.import_module(module_name).build_flashinfer_mixed_sparse_indices
    topk, token_to_req, block_table, is_valid_token = _inputs()
    kwargs = _mixed_kwargs(module_name, topk, token_to_req, block_table, is_valid_token)
    kwargs.update(decode_compressed_indices=None, decode_is_valid_token=None)

    indices, lens = fn(**kwargs)

    assert (indices[:, SWA_WIDTH:] == -1).all() and (lens == SWA_WIDTH).all()
