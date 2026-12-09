# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The runner side of the deferred RecoverSSM (`DeferredRecoverSSMState`) and how
the specialized decode installs it on `KimiK3ModelState` and the KDA attention
backends: CPU only, the hybrid state's base class mocked."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAAttentionBackend
from vllm.models.kimi_k3.nvidia.model_state import KimiK3ModelState
from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.state import (
    DeferredRecoverSSMState,
    install_model_state,
)
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState


def _kda_backend(use_recoverssm: bool = True) -> KimiK3KDAAttentionBackend:
    backend: Any = KimiK3KDAAttentionBackend.__new__(KimiK3KDAAttentionBackend)
    backend.use_recoverssm = use_recoverssm
    backend.recoverssm_commit_context = None
    backend.device = torch.device("cpu")
    backend.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=6)
    )
    return backend


class _Group:
    def __init__(self, backend) -> None:
        self.instances = [backend]


def _groups():
    deferring = [_kda_backend(), _kda_backend()]
    others = [SimpleNamespace(), _kda_backend(use_recoverssm=False)]
    groups = [
        [_Group(deferring[0]), _Group(others[0])],
        [_Group(deferring[1]), _Group(others[1])],
    ]
    return groups, deferring, others


def test_add_request_zeroes_the_pending_count() -> None:
    state = DeferredRecoverSSMState(4, torch.device("cpu"))
    assert isinstance(state, RecoverSSMState)
    assert state.pending.dtype == torch.int32 and state.pending.tolist() == [0] * 4
    state.pending.copy_(torch.tensor([3, 2, 4, 1], dtype=torch.int32))
    state.add_request(2)
    assert state.pending.tolist() == [3, 2, 0, 1]


def test_bind_installs_only_on_recoverssm_kda_backends() -> None:
    state = DeferredRecoverSSMState(4, torch.device("cpu"))
    groups, deferring, others = _groups()
    idx_mapping = torch.tensor([2, 0], dtype=torch.int32)
    state.bind(groups, idx_mapping)
    for backend in deferring:
        assert backend.recoverssm_pending is state.pending
        assert backend.recoverssm_request_slots is idx_mapping
        assert backend.recoverssm_record_rows.tolist() == [-1] * 6
        # Per-instance overrides; the class is unchanged.
        assert "prepare" in vars(backend)
        assert "_get_recoverssm_context" in vars(backend)
        assert type(backend) is KimiK3KDAAttentionBackend
    for other in others:
        assert not hasattr(other, "recoverssm_pending")
        assert not hasattr(other, "recoverssm_request_slots")
        assert "prepare" not in vars(other)

    # Capture / dummy batches own no request: no slots, the same pending buffer,
    # installed once.
    prepares = [backend.prepare for backend in deferring]
    state.bind(groups, None)
    for backend, prepare in zip(deferring, prepares):
        assert backend.recoverssm_pending is state.pending
        assert backend.recoverssm_request_slots is None
        assert backend.prepare is prepare


def _fake_base_init(use_recoverssm: bool):
    def init(self, vllm_config, model, encoder_cache, device):
        self.max_num_reqs = 8
        self.device = device
        self.recoverssm = RecoverSSMState() if use_recoverssm else None

    return init


def _make_state(use_recoverssm: bool, model=None) -> KimiK3ModelState:
    model = model or SimpleNamespace(specialized_decode_config=None)
    with patch.object(
        MambaHybridModelState, "__init__", _fake_base_init(use_recoverssm)
    ):
        return KimiK3ModelState(None, model, None, torch.device("cpu"))


def test_model_state_hands_itself_to_the_specialized_decode() -> None:
    bound: list = []
    decode = SimpleNamespace(bind_model_state=bound.append)
    model = SimpleNamespace(specialized_decode_config=object())
    model.build_specialized_decode = lambda: setattr(
        model, "specialized_decode", decode
    )
    state = _make_state(use_recoverssm=True, model=model)
    assert bound == [state]
    # Without the specialized decode the stock state is left as it is.
    assert type(_make_state(use_recoverssm=True).recoverssm) is RecoverSSMState


def test_install_model_state_only_with_recoverssm() -> None:
    state = _make_state(use_recoverssm=True)
    install_model_state(state)
    assert type(state.recoverssm) is DeferredRecoverSSMState
    assert state.recoverssm.pending.shape == (8,)
    plain = _make_state(use_recoverssm=False)
    install_model_state(plain)
    assert plain.recoverssm is None
    assert "add_request" not in vars(plain) and "prepare_attn" not in vars(plain)


def test_installed_add_request_resets_the_slot_after_the_base() -> None:
    calls = []

    def base_add_request(self, req_index, new_req_data):
        calls.append((req_index, self.recoverssm.pending[req_index].item()))

    with patch.object(MambaHybridModelState, "add_request", base_add_request):
        state = _make_state(use_recoverssm=True)
        install_model_state(state)
        assert isinstance(state.recoverssm, DeferredRecoverSSMState)
        state.recoverssm.pending.fill_(3)
        state.add_request(5, SimpleNamespace())
    assert calls == [(5, 3)]
    assert state.recoverssm.pending.tolist() == [3] * 5 + [0] + [3] * 2


def test_installed_prepare_attn_binds_before_the_backend_prepare() -> None:
    groups, deferring, _ = _groups()
    idx_mapping = torch.tensor([1, 4, 0], dtype=torch.int32)
    input_batch = SimpleNamespace(idx_mapping=idx_mapping)
    seen = []

    def base_prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        seen.append(
            [
                (
                    getattr(b, "recoverssm_pending", None) is self.recoverssm.pending,
                    b.recoverssm_request_slots,
                )
                for b in deferring
            ]
        )
        return {"for_capture": for_capture}

    with patch.object(MambaHybridModelState, "prepare_attn", base_prepare_attn):
        state = _make_state(use_recoverssm=True)
        install_model_state(state)
        out = state.prepare_attn(input_batch, None, (), None, groups, None)
        assert out == {"for_capture": False}
        assert seen[-1] == [(True, idx_mapping), (True, idx_mapping)]

        out = state.prepare_attn(
            input_batch, None, (), None, groups, None, for_capture=True
        )
        assert out == {"for_capture": True}
        assert seen[-1] == [(True, None), (True, None)]

    # Without the install (stock) nothing is bound.
    plain = _make_state(use_recoverssm=True)
    groups, deferring, _ = _groups()
    with patch.object(MambaHybridModelState, "prepare_attn", lambda self, *a, **k: {}):
        plain.prepare_attn(input_batch, None, (), None, groups, None)
    assert all(getattr(b, "recoverssm_pending", None) is None for b in deferring)
