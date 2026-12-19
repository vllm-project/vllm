# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default dense LoRA shrink / expand configs (no tuned files); runs on CPU."""

from types import SimpleNamespace

import pytest

import vllm.lora.ops.triton_ops.utils as lora_utils

pytestmark = pytest.mark.skip_global_cleanup


def fake_platform(capability: int) -> SimpleNamespace:
    return SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability=lambda c, device_id=0: c == capability,
        is_device_capability_family=lambda c, device_id=0: c // 10 == capability // 10,
    )


@pytest.fixture
def configs(monkeypatch):
    monkeypatch.delenv("VLLM_TUNED_CONFIG_FOLDER", raising=False)
    monkeypatch.setattr(lora_utils.envs, "VLLM_TUNED_CONFIG_FOLDER", None)
    monkeypatch.setattr(lora_utils, "is_batch_invariant", False)

    def get(capability, op, batch, hidden, rank, slices, max_loras=2):
        monkeypatch.setattr(lora_utils, "current_platform", fake_platform(capability))
        lora_utils.load_lora_op_config.cache_clear()
        lora_utils.get_lora_op_configs.cache_clear()
        cfg = lora_utils.get_lora_op_configs(
            op, max_loras, batch, hidden, rank, slices, add_inputs=True
        )
        lora_utils.get_lora_op_configs.cache_clear()
        return cfg

    return get


def tiles(cfg, *keys):
    return tuple(cfg[k] for k in keys)


SHRINK = ("block_m", "block_n", "block_k", "split_k")
EXPAND = ("block_m", "block_n", "block_k")


@pytest.mark.parametrize(
    "batch, hidden, rank, slices, max_loras, expected",
    [
        (1, 4096, 16, 1, 2, (16, 16, 128, 128)),
        (1, 4096, 8, 3, 2, (16, 16, 64, 128)),
        (16, 4096, 16, 3, 2, (16, 16, 64, 32)),
        (64, 12288, 16, 1, 2, (32, 16, 256, 128)),
        # Few rows per adapter: 32-row blocks.
        (32, 4096, 16, 1, 5, (16, 16, 128, 128)),
        (32, 4096, 16, 1, 9, (32, 16, 128, 128)),
        # Last batch with the small-rank tiles.
        (240, 4096, 16, 3, 2, (32, 16, 64, 32)),
    ],
)
@pytest.mark.parametrize("capability", [90, 100, 103])
def test_small_rank_shrink(
    configs, capability, batch, hidden, rank, slices, max_loras, expected
):
    cfg = configs(capability, "shrink", batch, hidden, rank, slices, max_loras)
    assert tiles(cfg, *SHRINK) == expected


@pytest.mark.parametrize(
    "batch, slices, expected",
    [
        (1, 3, (16, 128, 16)),
        (64, 1, (32, 128, 16)),
        (64, 3, (32, 128, 16)),
        (200, 3, (64, 128, 16)),
    ],
)
def test_small_rank_expand(configs, batch, slices, expected):
    assert tiles(configs(90, "expand", batch, 4096, 16, slices), *EXPAND) == expected


@pytest.mark.parametrize("op", ["shrink", "expand"])
@pytest.mark.parametrize("batch", [1, 32, 128, 241, 256, 4096])
@pytest.mark.parametrize("slices", [1, 3])
def test_generic_tiles_kept(configs, op, batch, slices):
    """Rank 32, other GPUs and shrink above batch 240 keep the generic tiles."""
    generic = configs(80, op, batch, 4096, 16, slices)
    assert configs(90, op, batch, 4096, 32, slices) == configs(
        80, op, batch, 4096, 32, slices
    )
    assert generic == configs(120, op, batch, 4096, 16, slices)
    if op == "shrink" and batch > 240:
        assert configs(90, op, batch, 4096, 16, slices) == generic
    assert tiles(generic, "block_m", "block_k") == (
        (32, 256 if batch < 128 else 32) if op == "shrink" else (64, 32)
    )


def test_batch_invariant_split_k(configs, monkeypatch):
    monkeypatch.setattr(lora_utils, "is_batch_invariant", True)
    for batch in (1, 16, 64, 240):
        assert configs(90, "shrink", batch, 4096, 16, 3)["split_k"] == 1
