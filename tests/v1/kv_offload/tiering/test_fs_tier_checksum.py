# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the filesystem tier's opt-in block checksums."""

import errno
import os

import pytest
import torch

from tests.v1.kv_offload.tiering.test_fs_tier import (
    _BLOCK_ELEMENTS,
    _MOCK_OFFLOADING_SPEC,
    _NUM_BLOCKS,
    _page_aligned_rand_tensor,
    _page_aligned_zero_tensor,
    _parent_ctx,
    drain,
    key,
    make_job,
)
from vllm.v1.kv_offload.tiering.fs.checksum import (
    CHECKSUM_FAILURES,
    CHECKSUM_XATTR,
    crc32c,
    probe_xattr,
)
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager


@pytest.fixture
def fs_tier(tmp_path):
    tensor = _page_aligned_zero_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
    tier = FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=4,
        n_write_threads=4,
    )
    yield tier, tensor
    tier.shutdown()


@pytest.fixture
def fs_tier_with_checksums(tmp_path):
    if not probe_xattr(str(tmp_path)):
        pytest.skip("tmp_path does not support user extended attributes")
    tensor = _page_aligned_rand_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
    tier = FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=4,
        n_write_threads=4,
        checksum_blocks=True,
    )
    yield tier, tensor
    tier.shutdown()


def test_crc32c_matches_standard_check_value():
    assert crc32c(b"123456789") == 0xE3069283


@pytest.mark.parametrize("size", range(1, 13))
def test_c_crc32c_matches_python(tmp_path, size):
    """Sizes 1-12 cover the C path's 8-byte words and its byte tail."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    if not probe_xattr(str(tmp_path)):
        pytest.skip("tmp_path does not support user extended attributes")
    data = b"123456789abc"[:size]
    path = str(tmp_path / "block")
    io_mod.batch_store_block([path], memoryview(data), [0], size, False, True)
    recorded = os.getxattr(path, CHECKSUM_XATTR)
    assert int.from_bytes(recorded, "big") == crc32c(data)


@pytest.mark.parametrize("use_c_ext", [True, False])
def test_checksum_is_recorded_and_verified(
    fs_tier_with_checksums, monkeypatch, use_c_ext
):
    """Both I/O paths record the same CRC32C and load a block that matches it."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    tier, tensor = fs_tier_with_checksums
    expected = tensor[0].clone()

    tier.submit_store(make_job(1, [key(1)], [0]))
    assert all(r.success for r in drain(tier))
    path = tier.file_mapper.get_file_name(key(1))
    recorded = os.getxattr(path, CHECKSUM_XATTR)
    assert int.from_bytes(recorded, "big") == crc32c(expected.numpy().tobytes())

    tier.submit_load(make_job(2, [key(1)], [1], is_promotion=True))
    assert all(r.success for r in drain(tier))
    assert torch.equal(tensor[1], expected)


@pytest.mark.parametrize("bad_record", [None, "short", "long", "wrong"])
@pytest.mark.parametrize("use_c_ext", [True, False])
def test_checksum_mismatch_fails_load_and_removes_block(
    fs_tier_with_checksums, monkeypatch, use_c_ext, bad_record
):
    """A corrupt block or record is removed and counted; earlier blocks are kept."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    tier, _ = fs_tier_with_checksums
    keys = [key(1), key(2)]
    tier.submit_store(make_job(1, keys, [0, 1]))
    assert all(r.success for r in drain(tier))
    bad_path = tier.file_mapper.get_file_name(key(2))
    if bad_record == "short":
        os.setxattr(bad_path, CHECKSUM_XATTR, b"\x00\x01\x02")
    elif bad_record == "long":
        os.setxattr(bad_path, CHECKSUM_XATTR, b"\x00\x01\x02\x03\x04")
    elif bad_record == "wrong":
        crc = os.getxattr(bad_path, CHECKSUM_XATTR)
        os.setxattr(bad_path, CHECKSUM_XATTR, bytes(b ^ 0xFF for b in crc))
    else:
        # Same size, so the short-read check cannot catch it.
        with open(bad_path, "r+b") as f:
            f.write(b"\xff" * 16)

    tier.submit_load(make_job(2, keys, [2, 3], is_promotion=True))
    results = drain(tier)
    assert len(results) == 1 and not results[0].success
    assert tuple(results[0].successful_keys) == (key(1),)
    assert not os.path.exists(bad_path)

    stats = tier.get_stats()
    assert stats is not None
    assert stats.data["data"][CHECKSUM_FAILURES] == {(): 1}


@pytest.mark.parametrize("use_c_ext", [True, False])
def test_block_stored_without_checksum_still_loads(
    fs_tier, fs_tier_with_checksums, monkeypatch, use_c_ext
):
    """Enabling checksums on an existing cache must not invalidate it."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    legacy_tier, legacy_tensor = fs_tier
    tier, tensor = fs_tier_with_checksums
    legacy_tensor[0] = tensor[0]

    legacy_tier.submit_store(make_job(1, [key(1)], [0]))
    assert all(r.success for r in drain(legacy_tier))
    path = tier.file_mapper.get_file_name(key(1))
    with pytest.raises(OSError):
        os.getxattr(path, CHECKSUM_XATTR)

    tier.submit_load(make_job(2, [key(1)], [1], is_promotion=True))
    assert all(r.success for r in drain(tier))
    assert torch.equal(tensor[1], tensor[0])


def test_checksum_is_set_before_the_block_is_published(
    fs_tier_with_checksums, monkeypatch
):
    """The rename publishes the block, so the temp file must already be stamped."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", False)
    real_replace = os.replace
    seen = []

    def checking_replace(src, dst):
        seen.append(os.getxattr(src, CHECKSUM_XATTR))
        real_replace(src, dst)

    monkeypatch.setattr(io_mod.os, "replace", checking_replace)
    tier, _ = fs_tier_with_checksums
    tier.submit_store(make_job(1, [key(1)], [0]))
    assert all(r.success for r in drain(tier))
    assert len(seen) == 1 and len(seen[0]) == 4


def test_checksums_require_xattr_support(tmp_path, monkeypatch):
    import vllm.v1.kv_offload.tiering.fs.manager as mgr_mod

    monkeypatch.setattr(mgr_mod, "probe_xattr", lambda directory: False)
    tensor = _page_aligned_zero_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
    with pytest.raises(ValueError, match="extended attributes"):
        FileSystemTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
            tier_type="fs",
            root_dir=str(tmp_path),
            checksum_blocks=True,
        )


def test_checksum_failure_metric_is_defined_only_when_enabled():
    """Registered only when enabled, since only then can checksum_failed be set."""
    assert FileSystemTierManager.build_metric_definitions({}) == {}
    metrics = FileSystemTierManager.build_metric_definitions({"checksum_blocks": True})
    assert metrics[CHECKSUM_FAILURES].labelnames == ()


def test_ebadmsg_from_filesystem_is_not_a_checksum_failure(
    fs_tier_with_checksums, monkeypatch
):
    """ext4/xfs report metadata checksum errors as EBADMSG too."""
    import vllm.v1.kv_offload.tiering.fs.manager as mgr_mod

    def failing_load(*args, **kwargs):
        raise OSError(errno.EBADMSG, "Bad message")

    monkeypatch.setattr(mgr_mod, "batch_load_block", failing_load)
    tier, _ = fs_tier_with_checksums
    tier.submit_load(make_job(1, [key(1)], [0], is_promotion=True))
    results = drain(tier)
    assert len(results) == 1
    assert not any(r.success for r in results)
    assert tier.get_stats() is None
