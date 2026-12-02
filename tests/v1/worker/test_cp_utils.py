# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.worker.cp_utils import should_skip_dcp_context_attention


def test_cp_checks_allow_a_replicated_draft_backend_without_dcp(monkeypatch):
    from vllm.v1.worker import cp_utils

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=4,
            cp_kv_cache_interleave_size=16,
        ),
        speculative_config=object(),
    )
    target = SimpleNamespace(
        impl=SimpleNamespace(
            dcp_world_size=4,
            supports_mtp_with_cp_non_trivial_interleave_size=True,
            need_to_return_lse_for_decode=True,
        )
    )
    draft = SimpleNamespace(
        impl=SimpleNamespace(
            dcp_world_size=1,
            supports_mtp_with_cp_non_trivial_interleave_size=False,
            need_to_return_lse_for_decode=False,
        )
    )
    layers = {"target": target, "draft": draft}
    monkeypatch.setattr(cp_utils, "get_layers_from_vllm_config", lambda *args: layers)
    cp_utils.check_attention_cp_compatibility(config, target_layer_names={"target"})
    with pytest.raises(AssertionError, match="MTP with cp_kv_cache_interleave_size"):
        cp_utils.check_attention_cp_compatibility(config)


@pytest.mark.parametrize(
    "kv_role,allowed",
    [(None, False), ("kv_consumer", False), ("kv_both", False), ("kv_producer", True)],
)
def test_cp_checks_allow_block_interleave_with_a_draft_on_a_kv_producer(
    monkeypatch, kv_role, allowed
):
    from vllm.v1.worker import cp_utils

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=1280,
        ),
        speculative_config=object(),
        kv_transfer_config=(
            None if kv_role is None else SimpleNamespace(kv_role=kv_role)
        ),
    )
    sparse_mla = SimpleNamespace(
        impl=SimpleNamespace(
            dcp_world_size=8,
            supports_mtp_with_cp_non_trivial_interleave_size=False,
            need_to_return_lse_for_decode=True,
        )
    )
    monkeypatch.setattr(
        cp_utils, "get_layers_from_vllm_config", lambda *args: {"mla": sparse_mla}
    )
    if allowed:
        cp_utils.check_attention_cp_compatibility(config)
    else:
        with pytest.raises(AssertionError, match="MTP with cp_kv_cache_interleave"):
            cp_utils.check_attention_cp_compatibility(config)
    # The producer exemption does not waive the DCP LSE requirement.
    sparse_mla.impl.need_to_return_lse_for_decode = False
    with pytest.raises(AssertionError):
        cp_utils.check_attention_cp_compatibility(config)


def _multi_connector(*children, kv_role="kv_both"):
    return SimpleNamespace(
        kv_connector="MultiConnector",
        kv_role=kv_role,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": name, "kv_role": role} for name, role in children
            ]
        },
    )


_MORIIO_P = ("MoRIIOConnector", "kv_producer")
_UMBP = ("UMBPStoreConnector", "kv_both")


@pytest.mark.parametrize(
    "kv_transfer_config,allowed",
    [
        # The P of a P/D pair that offloads its prefix KV to UMBP.
        (_multi_connector(_MORIIO_P, _UMBP), True),
        (_multi_connector(_UMBP, _MORIIO_P), True),
        (_multi_connector(("NixlConnector", "kv_producer"), _UMBP), True),
        (
            _multi_connector(
                ("MooncakeConnector", "kv_producer"),
                ("SimpleCPUOffloadConnector", "kv_both"),
            ),
            True,
        ),
        # A P/D child that is or may be a consumer can decode here.
        (_multi_connector(("MoRIIOConnector", "kv_consumer"), _UMBP), False),
        (_multi_connector(("MoRIIOConnector", "kv_both"), _UMBP), False),
        (_multi_connector(_MORIIO_P, ("MoRIIOConnector", "kv_consumer")), False),
        # Offload alone, or an offload child as a consumer, is no P/D producer.
        (_multi_connector(_UMBP), False),
        (_multi_connector(_MORIIO_P, ("UMBPStoreConnector", "kv_consumer")), False),
        # Unknown children may receive remote KV.
        (_multi_connector(_MORIIO_P, ("LMCacheConnectorV1", "kv_both")), False),
        (_multi_connector(_MORIIO_P, ("ExampleConnector", "kv_both")), False),
        (_multi_connector(), False),
        # A consumer engine stays a consumer whatever its children are.
        (_multi_connector(_MORIIO_P, _UMBP, kv_role="kv_consumer"), False),
        # Only a MultiConnector forwards the roles of its children.
        (
            SimpleNamespace(
                kv_connector="UMBPStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "connectors": [
                        {"kv_connector": "MoRIIOConnector", "kv_role": "kv_producer"}
                    ]
                },
            ),
            False,
        ),
    ],
)
def test_cp_checks_allow_block_interleave_on_a_multi_connector_producer(
    monkeypatch, kv_transfer_config, allowed
):
    from vllm.v1.worker import cp_utils

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=1152,
        ),
        speculative_config=object(),
        kv_transfer_config=kv_transfer_config,
    )
    sparse_mla = SimpleNamespace(
        impl=SimpleNamespace(
            dcp_world_size=8,
            supports_mtp_with_cp_non_trivial_interleave_size=False,
            need_to_return_lse_for_decode=True,
        )
    )
    monkeypatch.setattr(
        cp_utils, "get_layers_from_vllm_config", lambda *args: {"mla": sparse_mla}
    )
    if allowed:
        cp_utils.check_attention_cp_compatibility(config)
    else:
        with pytest.raises(AssertionError, match="MTP with cp_kv_cache_interleave"):
            cp_utils.check_attention_cp_compatibility(config)


def test_skip_gate_only_for_zero_context():
    assert should_skip_dcp_context_attention(torch.zeros(3, dtype=torch.int32))
    assert not should_skip_dcp_context_attention(
        torch.tensor([0, 5, 0], dtype=torch.int32)
    )


@pytest.mark.parametrize(
    "dcp_world_size,interleave_size,context_len",
    [(2, 16, 10), (4, 16, 10), (8, 16, 10), (4, 1, 2)],
)
def test_skip_gate_rank_invariant_with_divergent_local_context(
    dcp_world_size: int, interleave_size: int, context_len: int
):
    """Contexts shorter than a full interleave round land entirely on a
    subset of DCP ranks, so the per-rank local context lengths diverge:
    some ranks hold zero local context while others hold all of it. Ranks
    with zero local context must still take the collective (non-skip) path,
    otherwise the query all-gather in _forward_with_dcp deadlocks across
    ranks. The skip gate must therefore depend only on the rank-invariant
    global context lengths, never on get_dcp_local_seq_lens output.
    """
    context_kv_lens = torch.tensor([context_len], dtype=torch.int32)
    local_maxes = [
        int(
            get_dcp_local_seq_lens(
                context_kv_lens, dcp_world_size, rank, interleave_size
            ).max()
        )
        for rank in range(dcp_world_size)
    ]
    # Precondition: the local view diverges across ranks.
    assert 0 in local_maxes
    assert max(local_maxes) > 0
    # The batch still has context globally, so no rank may skip.
    assert not should_skip_dcp_context_attention(context_kv_lens)
