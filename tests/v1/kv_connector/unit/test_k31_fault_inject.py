# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TEST-ONLY fault injector (VLLM_K31_FAULT_FILE): off by default, parses the
fault file, filters by role/rank, starts and stops with the file."""

from __future__ import annotations

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1 import k31_fault_inject as fi
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_REG_NOTIF_PREFIX,
)


class _Inner:
    def __init__(self):
        self.calls = []

    def send_notif(self, agent, notif_msg):
        self.calls.append(("send_notif", agent, notif_msg))

    def transfer(self, h):
        self.calls.append(("transfer", h))
        return "OK"

    def check_xfer_state(self, h):
        return "DONE"

    def other(self):
        return 42


def _wrap(monkeypatch, path, role="decode", rank=0):
    monkeypatch.setattr(fi, "FAULT_FILE", str(path))
    monkeypatch.setattr(fi, "_RELOAD_S", 0.0)
    return fi.maybe_wrap_nixl(_Inner(), rank, role)


def test_off_by_default(monkeypatch):
    monkeypatch.setattr(fi, "FAULT_FILE", "")
    inner = _Inner()
    assert fi.maybe_wrap_nixl(inner, 0) is inner
    assert not fi.store_get_fails(0)


def test_rates_roles_ranks_and_stop(monkeypatch, tmp_path):
    path = tmp_path / "faults"
    w = _wrap(monkeypatch, path)
    w.send_notif("a", notif_msg=PUSH_REG_NOTIF_PREFIX + b"x")  # no file: no fault
    assert w.other() == 42
    path.write_text("reg=1, post=1\nroles=decode|prefill\nranks=0\n")
    with pytest.raises(Exception, match="NIXL_ERR_REMOTE_DISCONNECT"):
        w.send_notif("a", notif_msg=PUSH_REG_NOTIF_PREFIX + b"x")
    with pytest.raises(Exception):
        w.transfer(1)
    w.send_notif("a", notif_msg=b"HB:r1")  # hb rate 0
    assert w.check_xfer_state(1) == "DONE"
    path.unlink()
    assert w.transfer(1) == "OK"

    other_rank = _wrap(monkeypatch, path, rank=1)
    path.write_text("reg=1\nranks=0\n")
    other_rank.send_notif("a", notif_msg=PUSH_REG_NOTIF_PREFIX + b"x")
    other_role = _wrap(monkeypatch, path, role="prefill")
    path.write_text("reg=1\nroles=decode\n")
    other_role.send_notif("a", notif_msg=PUSH_REG_NOTIF_PREFIX + b"x")


def test_injected_error_is_a_remote_disconnect(monkeypatch, tmp_path):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

    path = tmp_path / "faults"
    path.write_text("poll=1")
    w = _wrap(monkeypatch, path)
    with pytest.raises(Exception) as ei:
        w.check_xfer_state(1)
    if base_worker.nixlRemoteDisconnectError is not None:
        assert base_worker._is_remote_disconnect(ei.value)
