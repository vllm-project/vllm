# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packaged dense LoRA shrink / expand configs: lookup and fallbacks."""

import json

import pytest
import torch

import vllm.lora.ops.triton_ops.lora_expand_fp8_op as expand_fp8_op
import vllm.lora.ops.triton_ops.lora_expand_op as expand_op
import vllm.lora.ops.triton_ops.lora_shrink_fp8_op as shrink_fp8_op
import vllm.lora.ops.triton_ops.lora_shrink_op as shrink_op
import vllm.lora.ops.triton_ops.utils as lora_utils
from vllm import envs

GPU = "NVIDIA H100 80GB HBM3"
TUNED = {
    "block_m": 16,
    "block_n": 16,
    "block_k": 64,
    "split_k": 128,
    "num_warps": 2,
    "num_ctas": 1,
    "group_size_m": 8,
    "num_stages": 1,
    "max_nreg": None,
}
# One config per (max_loras key, m key), so a wrong nearest-key pick shows.
NL2_M64 = dict(TUNED, block_k=32)
NL5_M1 = dict(TUNED, num_warps=4)
NL5_M64 = dict(TUNED, block_k=32, num_warps=4)


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    # Config lookup only: no GPU state to clean up.
    return False


def _clear():
    lora_utils.load_lora_op_config.cache_clear()
    lora_utils._load_packaged_lora_op_config.cache_clear()
    lora_utils.get_lora_op_configs.cache_clear()


@pytest.fixture
def packaged(monkeypatch, tmp_path):
    # config_data[max_loras][num_slices][m][k][n]
    data = {
        "2": {"3": {"1": {"4096": {"16": TUNED}}, "64": {"4096": {"16": NL2_M64}}}},
        "5": {"3": {"1": {"4096": {"16": NL5_M1}}, "64": {"4096": {"16": NL5_M64}}}},
    }
    (tmp_path / "NVIDIA_H100_80GB_HBM3_SHRINK.json").write_text(json.dumps(data))
    monkeypatch.setattr(lora_utils, "_PACKAGED_LORA_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(
        lora_utils.current_platform, "get_device_name", lambda *a, **k: GPU
    )
    monkeypatch.delenv("VLLM_TUNED_CONFIG_FOLDER", raising=False)
    monkeypatch.setattr(envs, "VLLM_TUNED_CONFIG_FOLDER", None, raising=False)
    monkeypatch.setattr(lora_utils, "is_batch_invariant", False)
    _clear()
    yield tmp_path
    _clear()


def _shrink(max_loras=2, batch=1, hidden_size=4096, rank=16, num_slices=3):
    return lora_utils.get_lora_op_configs(
        "shrink",
        max_loras=max_loras,
        batch=batch,
        hidden_size=hidden_size,
        rank=rank,
        num_slices=num_slices,
    )


def _default(**kw):
    # The built-in default: what the lookup returns with no packaged file.
    lora_utils._load_packaged_lora_op_config.cache_clear()
    lora_utils.get_lora_op_configs.cache_clear()
    saved = lora_utils._PACKAGED_LORA_CONFIG_DIR
    lora_utils._PACKAGED_LORA_CONFIG_DIR = saved / "missing"
    try:
        return _shrink(**kw)
    finally:
        lora_utils._PACKAGED_LORA_CONFIG_DIR = saved
        _clear()


def test_exact_shape_uses_packaged_config(packaged):
    assert _shrink() == TUNED
    assert _shrink(batch=64) == NL2_M64
    assert _shrink(max_loras=5) == NL5_M1
    assert _shrink(max_loras=5, batch=64) == NL5_M64


@pytest.mark.parametrize(
    "max_loras,batch,expected",
    [
        (2, 8, TUNED),  # m 8 is nearer to 1 than to 64
        (2, 48, NL2_M64),  # m 48 is nearer to 64
        (3, 1, TUNED),  # max_loras 3 is nearer to 2 than to 5
        (4, 1, NL5_M1),  # max_loras 4 is nearer to 5
        (4, 48, NL5_M64),
        (9, 40, NL5_M64),  # above both: the largest keys
    ],
)
def test_nearest_key(packaged, max_loras, batch, expected):
    # m and max_loras use the nearest tuned key, as user configs do.
    assert _shrink(max_loras=max_loras, batch=batch) == expected


@pytest.mark.parametrize(
    "kw",
    [dict(hidden_size=5120), dict(rank=32), dict(num_slices=2)],
    ids=["other-hidden-size", "other-rank", "other-num-slices"],
)
def test_untuned_shape_keeps_default(packaged, kw):
    got = _shrink(**kw)
    assert got != TUNED
    assert got == _default(**kw)


def test_batch_invariant_keeps_default(packaged, monkeypatch):
    monkeypatch.setattr(lora_utils, "is_batch_invariant", True)
    _clear()
    assert _shrink() != TUNED


def test_user_folder_takes_precedence(packaged, monkeypatch, tmp_path_factory):
    user = tmp_path_factory.mktemp("user")
    mine = dict(TUNED, block_k=256, split_k=8)
    data = {"2": {"3": {"1": {"4096": {"16": mine}}}}}
    (user / "NVIDIA_H100_80GB_HBM3_SHRINK.json").write_text(json.dumps(data))
    monkeypatch.setattr(envs, "VLLM_TUNED_CONFIG_FOLDER", str(user), raising=False)
    _clear()
    assert _shrink() == mine


def test_no_packaged_file_keeps_default(packaged, monkeypatch):
    monkeypatch.setattr(
        lora_utils.current_platform, "get_device_name", lambda *a, **k: "Other GPU"
    )
    _clear()
    assert _shrink() != TUNED


def test_batch_above_tuned_range_uses_largest_entry(packaged):
    # Prefill batches above the largest tuned m reuse that entry (compiled by
    # CUDA graph capture), instead of a default variant compiled on first use.
    assert _shrink(batch=8192) == NL2_M64
    assert _shrink(batch=8192, max_loras=5) == NL5_M64


def test_expand_uses_the_expand_true_file(packaged):
    # Expand reads <GPU>_EXPAND_<ADD_INPUTS>.json; k = rank, n = output size.
    mine = dict(TUNED, block_k=16, split_k=1)
    data = {"2": {"3": {"1": {"16": {"4096": mine}}}}}
    (packaged / "NVIDIA_H100_80GB_HBM3_EXPAND_TRUE.json").write_text(json.dumps(data))
    _clear()

    def expand(add_inputs):
        return lora_utils.get_lora_op_configs(
            "expand",
            max_loras=2,
            batch=1,
            hidden_size=4096,
            rank=16,
            num_slices=3,
            add_inputs=add_inputs,
        )

    assert expand(True) == mine
    # No EXPAND_FALSE file: the built-in default.
    assert expand(False) == lora_utils.get_default_lora_op_config("expand", 1, 16, 3)


def test_allow_packaged_false_keeps_default(packaged):
    got = lora_utils.get_lora_op_configs(
        "shrink",
        max_loras=2,
        batch=1,
        hidden_size=4096,
        rank=16,
        num_slices=3,
        allow_packaged=False,
    )
    assert got == lora_utils.get_default_lora_op_config("shrink", 1, 16, 3)
    assert got != TUNED


def test_user_folder_without_file_uses_packaged(
    packaged, monkeypatch, tmp_path_factory
):
    # A user folder with no file for this GPU falls through to the packaged one.
    user = tmp_path_factory.mktemp("empty_user")
    monkeypatch.setattr(envs, "VLLM_TUNED_CONFIG_FOLDER", str(user), raising=False)
    _clear()
    assert _shrink() == TUNED


def test_empty_m_map_keeps_default(packaged):
    data = {"2": {"3": {}}}
    (packaged / "NVIDIA_H100_80GB_HBM3_SHRINK.json").write_text(json.dumps(data))
    _clear()
    assert _shrink() == lora_utils.get_default_lora_op_config("shrink", 1, 16, 3)


class _Stop(Exception):
    pass


def _spy(monkeypatch, module) -> dict:
    """Record the kwargs an op passes to get_lora_op_configs, then stop."""
    seen: dict = {}

    def fake(*args, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(module, "get_lora_op_configs", fake)
    return seen


def _meta(m: int, device: str) -> dict:
    # One adapter (id 0) for all m tokens; max_loras + 1 = 2 slots.
    return dict(
        token_lora_mapping=torch.zeros(m, dtype=torch.int32, device=device),
        token_indices_sorted_by_lora_ids=torch.arange(
            m, dtype=torch.int32, device=device
        ),
        num_tokens_per_lora=torch.tensor([m, 0], dtype=torch.int32, device=device),
        lora_token_start_loc=torch.tensor([0, m, m], dtype=torch.int32, device=device),
        lora_ids=torch.tensor([0, -1], dtype=torch.int32, device=device),
        no_lora_flag_cpu=torch.tensor([False]),
        num_active_loras=torch.tensor([1]),
    )


def _shrink_args(m=4, k=256, r=16, slices=3, device="cuda"):
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    a = [torch.randn(1, r, k, dtype=torch.bfloat16, device=device)] * slices
    out = torch.zeros(slices, m, r, dtype=torch.float32, device=device)
    return x, a, out


def _expand_args(m=4, n=256, r=16, slices=3, in_dtype=torch.float32, device="cuda"):
    x = torch.randn(slices, m, r, dtype=in_dtype, device=device)
    b = [torch.randn(1, n, r, dtype=torch.bfloat16, device=device)] * slices
    out = torch.zeros(m, n * slices, dtype=torch.bfloat16, device=device)
    return x, b, out


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda_only
@pytest.mark.parametrize("reduction,allowed", [("atomic", True), ("kernel", False)])
def test_shrink_packaged_only_for_atomic_reduction(
    packaged, monkeypatch, reduction, allowed
):
    seen = _spy(monkeypatch, shrink_op)
    x, a, out = _shrink_args()
    with pytest.raises(_Stop):
        shrink_op._lora_shrink(
            x,
            a,
            out,
            **_meta(x.size(0), "cuda"),
            scaling=1.0,
            split_k_reduction=reduction,
        )
    assert seen["allow_packaged"] is allowed


@cuda_only
@pytest.mark.parametrize(
    "in_dtype,allowed", [(torch.float32, True), (torch.bfloat16, False)]
)
def test_expand_packaged_only_for_fp32_input(packaged, monkeypatch, in_dtype, allowed):
    seen = _spy(monkeypatch, expand_op)
    x, b, out = _expand_args(in_dtype=in_dtype)
    with pytest.raises(_Stop):
        expand_op._lora_expand(x, b, out, **_meta(x.size(1), "cuda"))
    assert seen["allow_packaged"] is allowed


@cuda_only
def test_fp8_shrink_never_uses_packaged(packaged, monkeypatch):
    seen = _spy(monkeypatch, shrink_fp8_op)
    x, a, out = _shrink_args()
    with pytest.raises(_Stop):
        shrink_fp8_op._lora_shrink_fp8(
            x, a, out, **_meta(x.size(0), "cuda"), scaling=1.0, b_scale=None
        )
    assert seen["allow_packaged"] is False


@cuda_only
def test_fp8_expand_never_uses_packaged(packaged, monkeypatch):
    # Even with the fp32 input that the dense expand would accept.
    seen = _spy(monkeypatch, expand_fp8_op)
    x, b, out = _expand_args()
    with pytest.raises(_Stop):
        expand_fp8_op._lora_expand_fp8(
            x, b, out, **_meta(x.size(1), "cuda"), b_scale=None
        )
    assert seen["allow_packaged"] is False


# The files shipped with vLLM. A missing file fails here instead of silently
# collecting zero parametrized cases.
SHIPPED = [
    "NVIDIA_H100_80GB_HBM3_SHRINK.json",
    "NVIDIA_H100_80GB_HBM3_EXPAND_TRUE.json",
]


@pytest.mark.parametrize("name", SHIPPED)
def test_shipped_files_are_well_formed(name):
    path = lora_utils._PACKAGED_LORA_CONFIG_DIR / name
    assert path.is_file(), f"missing packaged config {path}"
    required = {"block_m", "block_n", "block_k", "num_warps", "num_ctas", "num_stages"}
    data = json.loads(path.read_text())
    n_entries = 0
    for by_slices in data.values():
        for by_m in by_slices.values():
            for by_k in by_m.values():
                for by_n in by_k.values():
                    for cfg in by_n.values():
                        assert required <= cfg.keys(), cfg
                        if "SHRINK" in name:
                            assert cfg["split_k"] >= 1
                        n_entries += 1
    assert n_entries > 0


def test_no_unlisted_shipped_files():
    on_disk = sorted(
        p.name for p in lora_utils._PACKAGED_LORA_CONFIG_DIR.glob("*.json")
    )
    assert on_disk == sorted(SHIPPED)
