# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from safetensors.torch import save_file


def test_sparse_head_refresh_preserves_storage(tmp_path):
    from vllm.model_executor.layers.dflash_sparse_head import SparseNvfp4Head

    rng = torch.Generator().manual_seed(11)
    table = tmp_path / "sph4.safetensors"
    save_file(
        {
            "P": torch.randn(128, 16, generator=rng),
            "V": torch.randn(128, 16, generator=rng),
            "static": torch.arange(7),
        },
        table,
    )
    weight = torch.randn(129, 128, generator=rng).bfloat16()
    new_weight = 2 * torch.randn(129, 128, generator=rng).bfloat16()
    head = SparseNvfp4Head(weight, table)
    names = ("packed", "block_scales", "dynamic_projection", "global_scale")
    previous = [
        (getattr(head, name).clone(), getattr(head, name).data_ptr()) for name in names
    ]

    head.refresh_weights(new_weight)
    fresh = SparseNvfp4Head(new_weight, table)
    for name, (values, address) in zip(names, previous, strict=True):
        current = getattr(head, name)
        assert current.data_ptr() == address
        assert torch.equal(current, getattr(fresh, name))
        assert not torch.equal(current, values)
    head.refresh_weights(torch.zeros_like(weight))
    assert head.global_scale > 0
    assert torch.count_nonzero(head.packed) == 0
    ids, scores = head.top_k(weight[:2], 4)
    assert ids.shape == (2, 4)
    assert torch.count_nonzero(scores) == 0
    ids, scores = head.top_k(weight[:0], 4)
    assert ids.shape == scores.shape == (0, 4)


def test_sparse_head_selects_and_scores_partial_groups(tmp_path):
    from vllm.model_executor.layers.dflash_sparse_head import SparseNvfp4Head
    from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
        ref_nvfp4_quant,
    )

    # The low-rank selector sees only coordinate 0. The full logits also see
    # coordinate 1, on which the discarded candidate with ID 2 scores highest.
    weight = torch.zeros(9, 32, dtype=torch.bfloat16)
    weight[:, 0] = torch.arange(1, 10)
    weight[:, 1] = torch.tensor([0, 0, 60, 5, 9, 1, 2, 0, 1])
    proj = torch.eye(32, 16)
    proj[1] = 0
    path = tmp_path / "calibration.safetensors"
    save_file({"P": proj, "V": proj.clone(), "static": torch.tensor([4, 0])}, path)
    head = SparseNvfp4Head(weight, path, group=3)

    queries = torch.zeros(2, 32, dtype=torch.bfloat16)
    queries[:, 0] = 1
    queries[1, 1] = 2
    # Remaining IDs form groups [1,2,3], [5,6,7], [8].
    candidates = torch.tensor([0, 4, 3, 7, 8])
    encode_scale = (448.0 * 6) / weight.abs().max().float()
    values, scales = ref_nvfp4_quant(weight, encode_scale, 16)
    decoded = values.reshape(9, 2, 16) * (scales / encode_scale).unsqueeze(-1)
    reference = queries.float() @ decoded.reshape_as(weight).bfloat16().float().T

    ids, scores = head.top_k(queries, 4)
    expected_scores, offsets = reference[:, candidates].topk(4)
    torch.testing.assert_close(ids, candidates[offsets])
    torch.testing.assert_close(scores, expected_scores)
    assert scores.dtype == torch.float32 and ids.dtype == torch.int64
    many_ids, many_scores = head.top_k(queries[:1].expand(65, -1), 4)
    torch.testing.assert_close(many_ids, ids[:1].expand_as(many_ids))
    torch.testing.assert_close(many_scores, scores[:1].expand_as(many_scores))
    with pytest.raises(ValueError, match="candidate set"):
        head.top_k(queries, head.n_static + head.n_dyn + 1)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires a CUDA GPU",
)
def test_sparse_head_graph_replay_after_weight_reload(tmp_path):
    from vllm.model_executor.layers.dflash_sparse_head import SparseNvfp4Head

    rng = torch.Generator().manual_seed(41)
    path = tmp_path / "factors.safetensors"
    save_file(
        {
            "P": torch.randn(128, 16, generator=rng),
            "V": torch.randn(128, 16, generator=rng),
            "static": torch.arange(8),
        },
        path,
    )
    weight = torch.randn(128, 128, generator=rng).to(
        device="cuda", dtype=torch.bfloat16
    )
    query = weight[:4].clone()
    head = SparseNvfp4Head(weight, path)
    original_ids, original_scores = head.top_k(query, 4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids, scores = head.top_k(query, 4)

    graph.replay()
    torch.testing.assert_close(ids, original_ids)
    torch.testing.assert_close(scores, original_scores)
    head.refresh_weights(-weight)
    expected_ids, expected_scores = head.top_k(query, 4)
    graph.replay()
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(scores, expected_scores)
    assert not torch.equal(ids, original_ids)
