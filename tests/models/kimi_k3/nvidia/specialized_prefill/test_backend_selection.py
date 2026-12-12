# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `sm107_specialized` prefill backend's selection and core hooks (CPU).

- `prefill_backend=sm107_specialized` imports the Kimi K3 prefill plugin, which
  fills the prefill slots (FlashInferMLASparseBackend's KV insert and sparse MLA,
  MLAAttention's fused W_UK query, SparseAttnIndexer's prefill step); nothing
  selected imports and registers nothing.
- The slot implementation's per-layer policy and the DCP prefill-worker gate.
- `prefill_glue.selected` and Kimi K3's GEMM-RS policy read the backend selection.
"""

from types import SimpleNamespace

import pytest

from vllm.v1.specialized_backend import selection, slots, startup

pytestmark = pytest.mark.cpu_test

PLUGIN_MODULE = "vllm.models.kimi_k3.nvidia.specialized_prefill.plugin"


def _cfg(extra=None, monokernel=False, kv_transfer_config=None):
    return SimpleNamespace(
        additional_config=extra if extra is not None else {},
        kernel_config=SimpleNamespace(monokernel=monokernel),
        kv_transfer_config=kv_transfer_config,
    )


def test_plugin_entry_is_a_module_path():
    assert selection._PLUGIN_MODULES["sm107_specialized"] == {"prefill": PLUGIN_MODULE}


PREFILL_SLOTS = (
    slots.FLASHINFER_MLA_SPARSE_PREFILL_KV_INSERT,
    slots.FLASHINFER_MLA_SPARSE_PREFILL,
    slots.MLA_FUSED_UK_QUERY,
    slots.SPARSE_INDEXER_PREFILL_STEP,
)


def test_prefill_selection_installs_prefill_hooks(monkeypatch):
    monkeypatch.setattr(startup, "_INSTALLED", ())
    for slot in PREFILL_SLOTS:
        slot.clear()
    try:
        # A decode-only selection has no prefill plugin.
        assert startup.install_worker_hooks(
            _cfg({"decode_backend": "sm107_specialized"})
        ) == ()
        assert all(slot.get() is None for slot in PREFILL_SLOTS)
        plugins = startup.install_worker_hooks(
            _cfg({"prefill_backend": "sm107_specialized"})
        )
        assert [p.name for p in plugins] == ["kimi_k3.sm107_specialized.prefill"]
        for slot in PREFILL_SLOTS:
            assert slot.get() is not None, slot.name
            assert slot.owner == "kimi_k3.sm107_specialized.prefill"
        # The KV insert, the prefill sparse MLA binding, the fused W_UK query and
        # the prefill indexer step; the DCP top-k exchange keeps its stock path.
        assert set(slots.registered_slots()) == {s.name for s in PREFILL_SLOTS}
    finally:
        for slot in PREFILL_SLOTS:
            slot.clear()


def test_slot_declines_uncovered_layers(monkeypatch):
    import torch

    from vllm.models.kimi_k3.nvidia.specialized_prefill import kv_insert

    monkeypatch.setattr(kv_insert, "prefill_dcp_supported", lambda *a: True)
    called = []
    monkeypatch.setattr(kv_insert, "insert", lambda *a: called.append(a))
    impl = kv_insert.make_slot_impl(_cfg())
    cache = torch.zeros(4, 64, 576, dtype=torch.uint8)
    kv_c = torch.zeros(3, 512, dtype=torch.bfloat16)
    k_pe = torch.zeros(3, 1, 64, dtype=torch.bfloat16)
    slots_map = torch.zeros(3, dtype=torch.int64)

    def layer(**kw):
        base = dict(
            use_prims_ts=False,
            dcp_world_size=1,
            use_shardq=False,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    # DCP 1, no ShardQ, no specialized sparse MLA: stock insert.
    plain = layer()
    assert impl(plain, kv_c, k_pe, cache, slots_map, "fp8", True) is None
    assert plain._k3_prefill_kv_insert is False
    # prims_ts keeps its own insert.
    assert impl(layer(use_prims_ts=True, dcp_world_size=8), kv_c, k_pe, cache,
                slots_map, "fp8", True) is None  # fmt: skip
    # Covered layer, but a call the kernel does not take (scale not skipped).
    dcp = layer(dcp_world_size=8)
    assert impl(dcp, kv_c, k_pe, cache, slots_map, "fp8", False) is None
    assert dcp._k3_prefill_kv_insert is True
    assert impl(dcp, kv_c, k_pe, cache, slots_map, "auto", True) is None
    assert called == []
    # Covered layer and call: the specialized insert runs.
    assert impl(dcp, kv_c, k_pe, cache, slots_map, "fp8", True) is True
    assert len(called) == 1
    # ShardQ layers and layers with the specialized prefill sparse MLA.
    assert impl(layer(use_shardq=True), kv_c, k_pe, cache, slots_map, "fp8",
                True) is True  # fmt: skip
    assert impl(layer(prefill_sparse_mla=object()), kv_c, k_pe, cache, slots_map,
                "fp8", True) is True  # fmt: skip


def test_prefill_dcp_supported_policy(monkeypatch):
    """Producer + per-tensor FP8 + D 512/64 + sm_107 only."""
    from vllm.models.kimi_k3.nvidia.specialized_prefill import kv_insert
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda c: c in (107, (10, 7))
    )

    def cfg(producer):
        kt = None if producer is None else SimpleNamespace(is_kv_producer=producer)
        return SimpleNamespace(kv_transfer_config=kt)

    assert kv_insert.prefill_dcp_supported(cfg(True), "fp8", 512, 64)
    assert kv_insert.prefill_dcp_supported(cfg(True), "fp8_e4m3", 512, 64)
    assert not kv_insert.prefill_dcp_supported(cfg(False), "fp8", 512, 64)
    assert not kv_insert.prefill_dcp_supported(cfg(None), "fp8", 512, 64)
    assert not kv_insert.prefill_dcp_supported(cfg(True), "auto", 512, 64)
    assert not kv_insert.prefill_dcp_supported(cfg(True), "fp8_ds_mla", 512, 64)
    assert not kv_insert.prefill_dcp_supported(cfg(True), "fp8", 256, 64)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda c: False)
    assert not kv_insert.prefill_dcp_supported(cfg(True), "fp8", 512, 64)


def test_prefill_glue_selected():
    from vllm.models.kimi_k3.nvidia.ops import prefill_glue

    assert not prefill_glue.selected(None)
    assert not prefill_glue.selected(_cfg())
    assert not prefill_glue.selected(_cfg({"decode_backend": "sm107_specialized"}))
    assert not prefill_glue.selected(_cfg({"prefill_backend": "auto"}))
    assert prefill_glue.selected(_cfg({"prefill_backend": "sm107_specialized"}))
    both = {
        "prefill_backend": "sm107_specialized",
        "decode_backend": "sm107_specialized",
    }
    assert prefill_glue.selected(_cfg(both))


@pytest.mark.parametrize(
    ("extra", "monokernel", "expected"),
    [
        ({}, False, False),
        ({"prefill_backend": "sm107_specialized"}, False, True),
        ({"prefill_backend": "sm107_specialized", "decode_backend": "auto"}, False,
         True),
        ({"prefill_backend": "sm107_specialized", "decode_backend": None}, False,
         True),
        ({"prefill_backend": "sm107_specialized",
          "decode_backend": "sm107_specialized"}, False, False),
        ({"prefill_backend": "sm107_specialized",
          "decode_backend": "latency_specialized"}, False, False),
        ({"prefill_backend": "sm107_specialized"}, True, False),
        ({"decode_backend": "sm107_specialized"}, False, False),
    ],
)  # fmt: skip
def test_gemm_rs_prefill_trigger_reads_selection(extra, monokernel, expected):
    """The GEMM-RS trigger: the `sm107_specialized` prefill backend without a
    specialized decode on the same instance, through the backend selection."""
    from vllm.models.kimi_k3.nvidia import model

    assert model._selects_sm107_specialized_prefill(_cfg(extra, monokernel)) is (
        expected
    )
