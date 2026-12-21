# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform as platform
from vllm.platforms import interface

pytestmark = pytest.mark.skipif(not platform.is_rocm(), reason="ROCm device mapping")


@pytest.fixture
def rocr_mask(monkeypatch):
    from vllm.platforms.rocm import RocmPlatform

    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr(interface, "_assigned_physical_gpu_ids", None)
    monkeypatch.setattr(torch.cuda, "_raw_device_count_amdsmi", lambda: 8)
    RocmPlatform._rocr_device_ids.cache_clear()
    yield
    RocmPlatform._rocr_device_ids.cache_clear()


@pytest.mark.parametrize("mask", [None, "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"])
def test_rocr_device_ids(rocr_mask, monkeypatch, mask):
    if mask:
        monkeypatch.setenv(mask, "1,0")
    expected = [3, 2] if mask else [2, 3]
    assert [platform.device_id_to_physical_device_id(i) for i in range(2)] == expected
    assert [
        platform.visible_device_id_to_physical_device_id(i) for i in range(2)
    ] == expected

    assigned = EngineArgs(model="m", device_ids=[1])._resolve_device_ids()
    assert assigned == expected[1:]
    interface.set_assigned_physical_gpu_ids(assigned)
    assert platform.device_id_to_physical_device_id(0) == expected[1]
    assert platform.logical_device_id_to_visible_device_id(0) == 1
    assert platform.visible_device_id_to_physical_device_id(0) == expected[0]


@pytest.mark.parametrize("hip, expected", [(None, 2), ("1,0", 3)])
def test_dp_server_inherits_rocr_mask(rocr_mask, monkeypatch, hip, expected):
    from tests.v1.utils import server_device_env

    if hip:
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", hip)
    env = server_device_env(range(1))
    assert env["HIP_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"]
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert platform.device_count() == 1
    assert platform.device_id_to_physical_device_id(0) == expected


@pytest.mark.parametrize("uuid", ["GPU-ef01", "gpu-ef01", "  Gpu-Ef01 "])
def test_rocr_uuid(rocr_mask, monkeypatch, uuid):
    monkeypatch.setattr(torch.cuda, "_raw_device_uuid_amdsmi", lambda: ["abcd", "ef01"])
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", uuid)
    assert platform.device_id_to_physical_device_id(0) == 1
    assert platform.logical_device_id_to_visible_device_id(0) == 0


@pytest.mark.parametrize("mask, expected", [("2", 2), ("2,0", 2), ("0,2", 0)])
def test_hip_uuid_uses_first_rocr_match(rocr_mask, monkeypatch, mask, expected):
    monkeypatch.setattr(
        torch.cuda, "_raw_device_uuid_amdsmi", lambda: ["abcd0", "ef01", "abcd2"]
    )
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", mask)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "GPU-abcd")
    assert platform.device_id_to_physical_device_id(0) == expected
    assert platform.device_control_id_to_physical_device_id("GPU-abcd") == expected


@pytest.mark.parametrize("mask", ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"])
def test_hip_uuid_without_rocr(rocr_mask, monkeypatch, mask):
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES")
    monkeypatch.setattr(torch.cuda, "_raw_device_count_amdsmi", lambda: 3)
    monkeypatch.setattr(
        torch.cuda, "_raw_device_uuid_amdsmi", lambda: ["abcd0", "abcd1", "ef01"]
    )
    monkeypatch.setenv(mask, "GPU-abcd,0,GPU-EF01,1")
    assert platform.device_control_id_to_physical_device_id("GPU-abcd") == 0
    assert platform.device_count() == 1
    assert EngineArgs(model="m", device_ids=[0])._resolve_device_ids() == [0]
    with pytest.raises(ValueError, match="out of range"):
        EngineArgs(model="m", device_ids=[1])._resolve_device_ids()


def test_unmasked_amdsmi_failure(rocr_mask, monkeypatch):
    def unavailable():
        raise OSError("AMD SMI unavailable")

    monkeypatch.delenv("ROCR_VISIBLE_DEVICES")
    monkeypatch.setattr(torch.cuda, "_raw_device_count_amdsmi", unavailable)
    monkeypatch.setattr(torch._C, "_cuda_getDeviceCount", lambda: 2, raising=False)
    assert platform.device_count() == 2


def test_rocr_unknown_device_count(rocr_mask, monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,2")
    monkeypatch.setattr(torch.cuda, "_raw_device_count_amdsmi", lambda: -1)
    monkeypatch.setattr(torch._C, "_cuda_getDeviceCount", lambda: 1, raising=False)
    assert platform.device_count() == 1
    with pytest.raises(RuntimeError, match="AMD SMI"):
        EngineArgs(model="m", device_ids=[1])._resolve_device_ids()


@pytest.mark.parametrize("enumeration_error", [False, True])
def test_hip_ordinals_without_amdsmi(rocr_mask, monkeypatch, enumeration_error):
    from vllm.platforms import rocm

    def unavailable():
        if enumeration_error:
            # The optional AMD SMI bindings may be absent.
            error = getattr(rocm, "AmdSmiException", AttributeError)
            raise error("Cannot enumerate processor handles")
        return -1

    monkeypatch.delenv("ROCR_VISIBLE_DEVICES")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "5,5,1,9,0")
    monkeypatch.setattr(torch.cuda, "_raw_device_count_amdsmi", unavailable)
    monkeypatch.setattr(torch._C, "_cuda_getDeviceCount", lambda: 2, raising=False)
    assert platform.device_count() == 2
    assert EngineArgs(model="m", device_ids=[0, 1])._resolve_device_ids() == [5, 1]
    interface.set_assigned_physical_gpu_ids([1])
    assert platform.logical_device_id_to_visible_device_id(0) == 1


def test_rocr_rejects_ambiguous_uuid(rocr_mask, monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "_raw_device_uuid_amdsmi", lambda: ["abcd0", "abcd1"]
    )
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-abcd")
    assert platform.device_count() == 0  # ROCr requires a unique prefix.


@pytest.mark.parametrize("invalid", ["GPU-unknown", "GPU-abcd", "GPU-EF03"])
def test_invalid_hip_uuid_ends_mask(rocr_mask, monkeypatch, invalid):
    monkeypatch.setattr(
        torch.cuda, "_raw_device_uuid_amdsmi", lambda: ["abcd", "ef01", "ef02", "ef03"]
    )
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", f"0,{invalid},1")
    assert platform.device_count() == 1
    assert platform.device_id_to_physical_device_id(0) == 2
    with pytest.raises(ValueError):
        EngineArgs(model="m", device_ids=[invalid])._resolve_device_ids()


def test_duplicate_uuid_prefix_assignments(rocr_mask, monkeypatch):
    monkeypatch.setattr(torch.cuda, "_raw_device_uuid_amdsmi", lambda: ["abcd", "ef01"])
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")
    args = EngineArgs(model="m", device_ids=["GPU-abc", "GPU-abcd"])
    with pytest.raises(ValueError, match="duplicates"):
        args._resolve_device_ids()


@pytest.mark.parametrize(
    "mask, expected", [("0x2,0X3", [2, 3]), ("010,08,1", [8]), ("1,0b10", [1])]
)
def test_rocr_numeric_tokens(rocr_mask, monkeypatch, mask, expected):
    monkeypatch.setattr(torch.cuda, "_raw_device_count_amdsmi", lambda: 16)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", mask)
    assert platform.device_count() == len(expected)
    for i, physical in enumerate(expected):
        assert platform.visible_device_id_to_physical_device_id(i) == physical


def test_rocr_hidden_device(rocr_mask):
    with pytest.raises(ValueError, match="out of range"):
        EngineArgs(model="m", device_ids=[2])._resolve_device_ids()
    interface.set_assigned_physical_gpu_ids([0])
    with pytest.raises(RuntimeError, match="not visible"):
        platform.logical_device_id_to_visible_device_id(0)


@pytest.mark.parametrize("mask", ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"])
@pytest.mark.parametrize(
    "ids, expected",
    [("1", [3]), ("-1", []), ("2", []), ("0,-1", [2]), ("1,2", [3]), ("1,1,0", [3, 2])],
)
def test_hip_visible_prefix(rocr_mask, monkeypatch, mask, ids, expected):
    monkeypatch.setenv(mask, ids)
    assert platform.device_count() == len(expected)
    for i, physical in enumerate(expected):
        assert platform.device_id_to_physical_device_id(i) == physical
        assert platform.logical_device_id_to_visible_device_id(i) == i
    with pytest.raises(IndexError):
        platform.visible_device_id_to_physical_device_id(len(expected))


def test_empty_rocr_mask(rocr_mask, monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    assert platform.device_count() == 0
    with pytest.raises(ValueError, match="out of range"):
        EngineArgs(model="m", device_ids=[0])._resolve_device_ids()
    with pytest.raises(ValueError, match="out of range"):
        platform.device_control_id_to_physical_device_id("0")


def test_rocr_duplicate_ends_list(rocr_mask, monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "3,3,2")
    assert platform.device_count() == 1
    assert platform.visible_device_id_to_physical_device_id(0) == 3
    with pytest.raises(IndexError):
        platform.visible_device_id_to_physical_device_id(1)


def test_ray_assignment_uses_hip_ids(rocr_mask, monkeypatch):
    # Ray returns the HIP mask entry, not its position in the mask.
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,0")
    assigned = platform.device_control_id_to_physical_device_id("1")
    assert assigned == 3
    interface.set_assigned_physical_gpu_ids([assigned])
    assert platform.logical_device_id_to_visible_device_id(0) == 0


class DeviceProbe:
    def worker_devices(self):
        ordinal = torch.accelerator.current_device_index()
        uuid = str(torch.cuda.get_device_properties(ordinal).uuid)
        return interface.get_assigned_physical_gpu_ids(), ordinal, uuid


def test_worker_device_selection(vllm_runner, monkeypatch, num_gpus_available):
    if num_gpus_available < 2:
        pytest.skip("Requires two ROCm GPUs")
    # Record the first GPU before the spawned worker sees the reversed order.
    first_uuid = str(torch.cuda.get_device_properties(0).uuid)
    first, second = (
        platform.visible_device_id_to_physical_device_id(i) for i in range(2)
    )
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", f"{second},{first}")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")

    with vllm_runner(
        "facebook/opt-125m",
        device_ids=[1],
        enforce_eager=True,
        max_model_len=128,
        worker_extension_cls="tests.platforms.test_rocm_device_ids.DeviceProbe",
    ) as runner:
        [(assigned, ordinal, uuid)] = runner.llm.collective_rpc("worker_devices")
        assert assigned == [first]
        assert ordinal == 1
        assert uuid == first_uuid
