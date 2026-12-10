# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The runner side of the deferred RecoverSSM (`DeferredRecoverSSMState`) and how
Kimi K3's runner hooks install it on the KDA metadata builders: CPU only, the
kind's default hooks mocked."""

from types import SimpleNamespace

import torch

from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadataBuilder
from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM
from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.state import (
    DeferredRecoverSSMState,
)
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState


def _kda_builder(use_recoverssm: bool = True) -> KimiK3KDAMetadataBuilder:
    builder = KimiK3KDAMetadataBuilder.__new__(KimiK3KDAMetadataBuilder)
    builder.use_recoverssm = use_recoverssm
    builder.recoverssm_context = None
    builder.device = torch.device("cpu")
    builder.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=6)
    )
    return builder


class _Group:
    def __init__(self, builder) -> None:
        self.builder = builder
        self.metadata_builders = [builder]

    def get_metadata_builder(self, ubatch_id: int = 0):
        assert ubatch_id == 0
        return self.builder


def _groups():
    deferring = [_kda_builder(), _kda_builder()]
    others = [SimpleNamespace(), _kda_builder(use_recoverssm=False)]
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


def test_bind_installs_only_on_recoverssm_kda_builders() -> None:
    state = DeferredRecoverSSMState(4, torch.device("cpu"))
    groups, deferring, others = _groups()
    idx_mapping = torch.tensor([2, 0], dtype=torch.int32)
    state.bind(groups, idx_mapping)
    for builder in deferring:
        assert builder.recoverssm_pending is state.pending
        assert builder.recoverssm_request_slots is idx_mapping
        assert builder.recoverssm_record_rows.tolist() == [-1] * 6
        # Per-instance overrides; the class is unchanged.
        assert "build" in vars(builder)
        assert "_get_recoverssm_context" in vars(builder)
        assert type(builder) is KimiK3KDAMetadataBuilder
    for other in others:
        assert not hasattr(other, "recoverssm_pending")
        assert not hasattr(other, "recoverssm_request_slots")
        assert "build" not in vars(other)

    # Capture / dummy batches own no request: no slots, the same pending buffer,
    # installed once.
    builds = [builder.build for builder in deferring]
    state.bind(groups, None)
    for builder, build in zip(deferring, builds):
        assert builder.recoverssm_pending is state.pending
        assert builder.recoverssm_request_slots is None
        assert builder.build is build


class _Kind:
    """The kind's default hooks, recording what the deferring builders saw."""

    def __init__(self, deferring=()) -> None:
        self.deferring = deferring
        self.calls: list = []

    def add_request(self, state, req_index, new_req_data) -> None:
        self.calls.append(("add_request", req_index))

    def prepare_attn(self, state, input_batch, *args) -> dict:
        for_capture = args[5] if len(args) > 5 else False
        self.calls.append(
            [
                (b.recoverssm_pending is not None, b.recoverssm_request_slots)
                for b in self.deferring
            ]
        )
        return {"for_capture": for_capture}


def _model(kind: _Kind, deferred: DeferredRecoverSSMState | None):
    model = object.__new__(KimiLinearForCausalLM)
    torch.nn.Module.__init__(model)
    model.__dict__["_core"] = (None, kind)
    model._deferred_recoverssm = deferred
    return model


def test_add_request_resets_the_slot_after_the_default() -> None:
    kind = _Kind()
    deferred = DeferredRecoverSSMState(8, torch.device("cpu"))
    deferred.pending.fill_(3)
    _model(kind, deferred).add_request(5, SimpleNamespace())
    assert kind.calls == [("add_request", 5)]
    assert deferred.pending.tolist() == [3] * 5 + [0] + [3] * 2


def test_prepare_attn_binds_before_the_metadata_build() -> None:
    groups, deferring, _ = _groups()
    for builder in deferring:
        builder.recoverssm_pending = None
    idx_mapping = torch.tensor([1, 4, 0], dtype=torch.int32)
    input_batch = SimpleNamespace(idx_mapping=idx_mapping)
    kind = _Kind(deferring)
    model = _model(kind, DeferredRecoverSSMState(8, torch.device("cpu")))

    out = model.prepare_attn(input_batch, None, (), None, groups, None)
    assert out == {"for_capture": False}
    assert kind.calls[-1] == [(True, idx_mapping), (True, idx_mapping)]
    out = model.prepare_attn(input_batch, None, (), None, groups, None, True)
    assert out == {"for_capture": True}
    assert kind.calls[-1] == [(True, None), (True, None)]

    # Without the specialized decode nothing is bound.
    groups, deferring, _ = _groups()
    _model(_Kind(), None).prepare_attn(input_batch, None, (), None, groups, None)
    assert all(getattr(b, "recoverssm_pending", None) is None for b in deferring)
