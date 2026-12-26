# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.model_loader.reload import record_metadata_for_reloading
from vllm.model_executor.model_loader.reload.inplace import (
    reload_weights_from_iterator,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.offloader.base import set_offloader
from vllm.model_executor.offloader.prefetch import (
    PrefetchOffloader,
    _get_next_prefetch_index,
)

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    ("module_count", "prefetch_step", "expected_targets"),
    [
        (3, 1, [1, 2, 0]),
        (3, 2, [2, 1, 0]),
        (4, 2, [2, 3, 0, 1]),
        (5, 2, [2, 3, 4, 1, 0]),
        (3, 3, [0, 1, 2]),
        (3, 4, [1, 2, 0]),
    ],
)
def test_next_prefetch_index_preserves_slot_ownership(
    module_count: int,
    prefetch_step: int,
    expected_targets: list[int],
) -> None:
    targets = [
        _get_next_prefetch_index(index, prefetch_step, module_count)
        for index in range(module_count)
    ]

    assert targets == expected_targets
    if prefetch_step < module_count:
        assert all(
            target % prefetch_step == index % prefetch_step
            for index, target in enumerate(targets)
        )


class _OffloadedToyModel(torch.nn.Module):
    def __init__(self, offloader: "PrefetchOffloader", num_layers: int = 4) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            offloader.wrap_modules(
                torch.nn.Linear(8, 8, bias=False) for _ in range(num_layers)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, weight in weights:
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, weight)
            loaded.add(name)
        return loaded


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="PrefetchOffloader needs CUDA"
)
@pytest.mark.parametrize("is_checkpoint_format", [True, False])
def test_prefetch_offloader_reload_updates_cpu_storage_and_prefetched_slots(
    monkeypatch: pytest.MonkeyPatch,
    is_checkpoint_format: bool,
) -> None:
    monkeypatch.setenv("VLLM_RELOAD_MODE", "layerwise")
    device = torch.device("cuda")
    model_config = SimpleNamespace(
        word_embeddings_untied_by_checkpoint=False,
        quantization=None,
        dtype=torch.float32,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        load_config=SimpleNamespace(device="cuda"),
        device_config=SimpleNamespace(device="cuda"),
        lora_config=None,
    )

    offloader = PrefetchOffloader(group_size=2, num_in_group=1, prefetch_step=1)
    set_offloader(offloader)
    try:
        with device:
            model = _OffloadedToyModel(offloader, num_layers=6).requires_grad_(False)
        record_metadata_for_reloading(model)
        initial_weights = {
            f"layers.{i}.weight": torch.eye(8, device=device) * float(i + 1)
            for i in range(6)
        }
        model.load_weights(initial_weights.items())
        offloader.post_init()

        # Offloaded layers (indices 1, 3, 5) all share 1 GPU buffer slot.
        assert len(offloader.module_offloaders) == 3
        gpu_ptrs_before = {name: p.data_ptr() for name, p in model.named_parameters()}
        cpu_ptrs_before = [
            mo._param_offloaders["weight"]._cpu_storage.data_ptr()
            for mo in offloader.module_offloaders
        ]

        x = torch.ones(2, 8, device=device)
        # Product of diagonal scales 1 * 2 * 3 * 4 * 5 * 6 = 720.
        torch.testing.assert_close(model(x), torch.full_like(x, 720.0))

        # Reload with new weights: scales [2, 3, 1, 2, 1, 2] -> product = 24.
        new_scales = [2.0, 3.0, 1.0, 2.0, 1.0, 2.0]
        new_weights = {
            f"layers.{i}.weight": torch.eye(8, device=device) * scale
            for i, scale in enumerate(new_scales)
        }
        reload_weights_from_iterator(
            vllm_config,
            model,
            new_weights.items(),
            is_checkpoint_format=is_checkpoint_format,
        )

        # Static GPU buffer and pinned CPU storage pointers stay stable for CUDA graphs.
        assert {
            name: p.data_ptr() for name, p in model.named_parameters()
        } == gpu_ptrs_before
        assert [
            mo._param_offloaders["weight"]._cpu_storage.data_ptr()
            for mo in offloader.module_offloaders
        ] == cpu_ptrs_before

        # Both the immediate first forward pass (using prefetched slot 0) and
        # subsequent passes (streaming from _cpu_storage) must reflect new weights.
        expected = torch.full_like(x, 24.0)
        torch.testing.assert_close(model(x), expected)
        torch.testing.assert_close(model(x), expected)
    finally:
        set_offloader(None)
