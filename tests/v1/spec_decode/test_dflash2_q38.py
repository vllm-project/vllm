# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm.config import SpeculativeConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.config import (
    DFlash2SpeculatorConfig,
    DFlash2TreeSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.dspine.config import DSpineSpeculatorConfig


@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_dflash2_tree_queries_and_lookahead(monkeypatch, width):
    spec = SimpleNamespace(
        method="dflash",
        draft_model_config=None,
        num_speculative_tokens=width - 1,
        prefill_context_kv_only=False,
        speculative_token_tree=f"dynamic:{width - 1}:7:1",
    )
    get_config = SpeculativeConfig.speculator_config.fget
    monkeypatch.setattr(
        "vllm.config.speculative.get_speculator_config_class",
        lambda _: DFlash2SpeculatorConfig,
    )
    tree = get_config(spec)
    assert type(tree) is DFlash2TreeSpeculatorConfig
    assert tree.num_query_tokens == 8
    assert tree.num_lookahead_tokens == width
    spec.prefill_context_kv_only = True
    assert tree.num_lookahead_tokens == 0
    spec.speculative_token_tree = None
    assert type(get_config(spec)) is DFlash2SpeculatorConfig
    monkeypatch.setattr(
        "vllm.config.speculative.get_speculator_config_class",
        lambda _: DSpineSpeculatorConfig,
    )
    spec.speculative_token_tree = "dynamic:7:7:1"
    assert type(get_config(spec)) is DSpineSpeculatorConfig


def test_sparse_head_refresh_preserves_storage(tmp_path):
    from vllm.q38_sparse_head4 import SparseNvfp4Head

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
    names = ("st_q", "st_s", "ns_q", "ns_s", "u", "us", "g_inv")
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
    assert head.g_inv > 0
    assert torch.all(head.st_q == 0) and torch.all(head.ns_q == 0)
    ids, scores = head.top_k(weight[:0], 4)
    assert ids.shape == scores.shape == (0, 4)
