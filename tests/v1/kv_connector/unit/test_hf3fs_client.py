# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HF3FS resource cleanup and shared-memory DMA with mocked filesystem calls."""

import ctypes
from contextlib import nullcontext
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs import hf3fs_client
from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.hf3fs_client import (
    Hf3fsClient,
)

if not torch.cuda.is_available():
    pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture(autouse=True)
def _optional_io_symbols(monkeypatch):
    """Allow patching the optional filesystem API without hf3fs_fuse installed."""
    if not hf3fs_client.HF3FS_AVAILABLE:
        for name in (
            "register_fd",
            "deregister_fd",
            "extract_mount_point",
            "make_ioring",
            "make_iovec",
        ):
            monkeypatch.setattr(hf3fs_client, name, None, raising=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeShm:
    """Shared-memory stub matching the multiprocessing.shared_memory.SharedMemory
    interface used by Hf3fsClient:

    Attributes accessed by the constructor:
      .buf      – memoryview / buffer-protocol object consumed by torch.frombuffer
    Methods called during normal lifetime:
      .unlink() – called right after the iovec is set up
      .close()  – called in _release_resources()
    """

    def __init__(self, size: int = 1024):
        self._data = bytearray(size)
        self.buf = memoryview(self._data)
        self.closed = False
        self.close_call_count = 0
        self.unlink_call_count = 0

    def close(self):
        self.closed = True
        self.close_call_count += 1

    def unlink(self):
        self.unlink_call_count += 1


# ===========================================================================
# TestHf3fsClientResourceManagement
# ===========================================================================


class TestHf3fsClientResourceManagement:
    """Tests for constructor failure cleanup and idempotent close()."""

    _MOD = "vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.hf3fs_client"

    # ------------------------------------------------------------------
    # Helper: build a minimal Hf3fsClient bypassing all real I/O so that
    # we can fully control its internal state.
    # ------------------------------------------------------------------

    def _make_client(self, tmp_path):
        """Return a fully-mocked Hf3fsClient with controllable internals."""
        fake_shm_r = _FakeShm()
        fake_shm_w = _FakeShm()

        patcher_list: list[Any] = [
            patch(f"{self._MOD}.HF3FS_AVAILABLE", True),
            patch(f"{self._MOD}.register_fd"),
            patch(f"{self._MOD}.deregister_fd"),
            patch(f"{self._MOD}.extract_mount_point", return_value="/mnt/hf3fs"),
            patch(f"{self._MOD}.make_ioring", return_value=MagicMock()),
            patch(f"{self._MOD}.make_iovec", return_value=MagicMock()),
            patch(
                "multiprocessing.shared_memory.SharedMemory",
                side_effect=[fake_shm_r, fake_shm_w],
            ),
            patch("os.open", return_value=99),
            patch("os.ftruncate"),
            patch("os.close"),
            patch("os.fsync"),
            patch("torch.cuda.Stream", return_value=MagicMock()),
            patch("torch.Stream", return_value=MagicMock()),
            patch("torch.frombuffer", return_value=MagicMock()),
            patch("torch.empty", return_value=MagicMock()),
        ]
        for p in patcher_list:
            p.start()

        try:
            client = Hf3fsClient(
                path=str(tmp_path / "test.bin"),
                size=1024,
                bytes_per_page=256,
                entries=4,
            )
        finally:
            for p in patcher_list:
                p.stop()

        # Manually point internal handles to our controllable fakes so that
        # assertions after close() can inspect them directly.
        client.shm_r = fake_shm_r
        client.shm_w = fake_shm_w
        client.file = 99
        return client, fake_shm_r, fake_shm_w

    # ------------------------------------------------------------------
    # close() idempotency
    # ------------------------------------------------------------------

    def test_close_idempotent_and_handles_cleared(self, tmp_path):
        """Multiple close() calls must not raise; deregister_fd called exactly
        once, all handles set to None, shm.close() invoked."""
        client, shm_r, shm_w = self._make_client(tmp_path)

        with (
            patch(f"{self._MOD}.deregister_fd") as mock_dereg,
            patch("os.close"),
        ):
            client.close()  # first close
            client.close()  # second close — must be no-op
            client.close()  # third close — must be no-op

        assert client._closed is True
        assert mock_dereg.call_count == 1, (
            f"deregister_fd called {mock_dereg.call_count} times; expected 1"
        )
        for attr in (
            "iov_r",
            "iov_w",
            "ior_r",
            "ior_w",
            "shm_r_tensor",
            "shm_w_tensor",
            "shm_r",
            "shm_w",
            "file",
        ):
            assert getattr(client, attr) is None, f"{attr} should be None after close()"
        assert shm_r.closed is True
        assert shm_w.closed is True

    def test_flush_after_close_is_noop(self, tmp_path):
        """flush() after close() must silently do nothing (no fsync call)."""
        client, _, _ = self._make_client(tmp_path)

        with (
            patch(f"{self._MOD}.deregister_fd"),
            patch("os.close"),
            patch("os.fsync") as mock_fsync,
        ):
            client.close()
            client.flush()

        mock_fsync.assert_not_called()

    # ------------------------------------------------------------------
    # Constructor failure leaves no leaked resources
    # ------------------------------------------------------------------

    def test_constructor_failure_after_file_open_cleans_file(self, tmp_path):
        """If the constructor raises after os.open(), the fd must be closed."""
        with (
            patch(f"{self._MOD}.HF3FS_AVAILABLE", True),
            patch(f"{self._MOD}.register_fd"),
            patch(f"{self._MOD}.deregister_fd"),
            patch(
                f"{self._MOD}.extract_mount_point",
                side_effect=RuntimeError("mount point not found"),
            ),
            patch("os.open", return_value=55),
            patch("os.ftruncate"),
            patch("os.close") as mock_os_close,
            patch("torch.cuda.Stream", return_value=MagicMock()),
            patch("torch.Stream", return_value=MagicMock()),
            pytest.raises(RuntimeError, match="mount point not found"),
        ):
            Hf3fsClient(
                path=str(tmp_path / "fail.bin"),
                size=1024,
                bytes_per_page=256,
                entries=4,
            )

        mock_os_close.assert_called_once_with(55)

    def test_constructor_failure_after_shm_alloc_closes_shm(self, tmp_path):
        """Constructor raises after SharedMemory creation → both shm objects closed."""
        fake_shm_r = _FakeShm()
        fake_shm_w = _FakeShm()

        with (
            patch(f"{self._MOD}.HF3FS_AVAILABLE", True),
            patch(f"{self._MOD}.register_fd"),
            patch(f"{self._MOD}.deregister_fd"),
            patch(f"{self._MOD}.extract_mount_point", return_value="/mnt/hf3fs"),
            patch(
                "multiprocessing.shared_memory.SharedMemory",
                side_effect=[fake_shm_r, fake_shm_w],
            ),
            patch("os.open", return_value=66),
            patch("os.ftruncate"),
            patch("os.close"),
            patch("torch.frombuffer", return_value=MagicMock()),
            patch("torch.empty", return_value=MagicMock()),
            patch(
                f"{self._MOD}.make_ioring",
                side_effect=RuntimeError("ioring init failed"),
            ),
            patch(f"{self._MOD}.make_iovec", return_value=MagicMock()),
            patch("torch.cuda.Stream", return_value=MagicMock()),
            patch("torch.Stream", return_value=MagicMock()),
            pytest.raises(RuntimeError, match="ioring init failed"),
        ):
            Hf3fsClient(
                path=str(tmp_path / "fail2.bin"),
                size=1024,
                bytes_per_page=256,
                entries=4,
            )

        assert fake_shm_r.unlink_call_count == fake_shm_w.unlink_call_count == 1
        assert fake_shm_r.closed is True, (
            "shm_r was not closed after constructor failure"
        )
        assert fake_shm_w.closed is True, (
            "shm_w was not closed after constructor failure"
        )

    def test_constructor_failure_does_not_close_unallocated_shm(self, tmp_path):
        """Failure before SharedMemory is created must not raise AttributeError
        or TypeError from cleanup."""
        with (
            patch(f"{self._MOD}.HF3FS_AVAILABLE", True),
            patch(f"{self._MOD}.register_fd"),
            patch(f"{self._MOD}.deregister_fd"),
            patch(
                f"{self._MOD}.extract_mount_point",
                side_effect=RuntimeError("early failure"),
            ),
            patch("os.open", return_value=77),
            patch("os.ftruncate"),
            patch("os.close"),
            patch("torch.cuda.Stream", return_value=MagicMock()),
            patch("torch.Stream", return_value=MagicMock()),
            pytest.raises(RuntimeError, match="early failure"),
        ):
            Hf3fsClient(
                path=str(tmp_path / "early_fail.bin"),
                size=1024,
                bytes_per_page=256,
                entries=4,
            )

    # ------------------------------------------------------------------
    # _release_resources on already-cleared state must be a no-op
    # ------------------------------------------------------------------

    def test_release_resources_on_empty_state_is_safe(self, tmp_path):
        """_release_resources() on a fully-cleared client must not raise."""
        client, _, _ = self._make_client(tmp_path)

        with (
            patch(f"{self._MOD}.deregister_fd"),
            patch("os.close"),
        ):
            client.close()  # clears all handles

        with (
            patch(f"{self._MOD}.deregister_fd") as mock_dereg2,
            patch("os.close") as mock_os_close2,
        ):
            client._release_resources()  # must not raise

        mock_dereg2.assert_not_called()
        mock_os_close2.assert_not_called()


class TestHf3fsClientZeroCopyShmDma:
    _MOD = "vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.hf3fs_client"

    def _make_real_shm_client(self, tmp_path, bytes_per_page=4096, entries=8):
        with (
            patch(f"{self._MOD}.HF3FS_AVAILABLE", True),
            patch(f"{self._MOD}.register_fd"),
            patch(f"{self._MOD}.extract_mount_point", return_value="/mnt/hf3fs"),
            patch(f"{self._MOD}.make_ioring", return_value=MagicMock()),
            patch(f"{self._MOD}.make_iovec", return_value=MagicMock()),
        ):
            return Hf3fsClient(
                str(tmp_path / "storage.bin"),
                bytes_per_page * entries * 2,
                bytes_per_page,
                entries,
            )

    def test_real_shm_pin_unpin_pairing_and_rollback(self, tmp_path):
        events, reg_real, unreg_real = (
            [],
            hf3fs_client.register_host_range,
            hf3fs_client.unregister_host_range,
        )
        with (
            patch(
                f"{self._MOD}.register_host_range",
                side_effect=lambda p, n: (events.append(("reg", p)), reg_real(p, n))[1],
            ),
            patch(
                f"{self._MOD}.unregister_host_range",
                side_effect=lambda p: (events.append(("unreg", p)), unreg_real(p))[1],
            ),
        ):
            c = self._make_real_shm_client(tmp_path)
            assert not hasattr(c, "r_pinned") and not hasattr(c, "w_pinned")
            r_ptr = ctypes.addressof(ctypes.c_char.from_buffer(c.shm_r.buf))
            w_ptr = ctypes.addressof(ctypes.c_char.from_buffer(c.shm_w.buf))
            if torch.cuda.is_available():
                assert c._shm_pinned and (c._shm_r_ptr, c._shm_w_ptr) == (r_ptr, w_ptr)
            with (
                patch(f"{self._MOD}.deregister_fd"),
                patch.object(hf3fs_client.logger, "warning") as warn,
            ):
                c.close()
                c.close()
                assert all(
                    "BufferError" not in str(x) and "exported pointers" not in str(x)
                    for x in warn.call_args_list
                )
        if torch.cuda.is_available():
            assert events == [
                ("reg", r_ptr),
                ("reg", w_ptr),
                ("unreg", w_ptr),
                ("unreg", r_ptr),
            ]

        reg_calls, unreg_calls = [], []
        fake_plat = MagicMock()
        fake_plat.is_cuda_alike.return_value = True
        with (
            patch(f"{self._MOD}.current_platform", fake_plat),
            patch("torch.cuda.is_available", return_value=True),
            patch.object(torch.ops._C_cache_ops, "swap_blocks_batch", create=True),
            patch("torch.cuda.Stream", return_value=MagicMock()),
            patch(
                f"{self._MOD}.register_host_range",
                side_effect=lambda p, n: (
                    reg_calls.append(p),
                    0 if len(reg_calls) == 1 else 712,
                )[1],
            ),
            patch(
                f"{self._MOD}.unregister_host_range",
                side_effect=lambda p: (unreg_calls.append(p), 0)[1],
            ),
            patch(f"{self._MOD}.host_error_text", return_value="mock error (code=712)"),
        ):
            c2 = self._make_real_shm_client(tmp_path)
            try:
                assert (
                    len(reg_calls) == 2
                    and not c2._shm_pinned
                    and c2._shm_r_ptr == c2._shm_w_ptr == 0
                    and unreg_calls == [reg_calls[0]]
                )
            finally:
                with patch(f"{self._MOD}.deregister_fd"):
                    c2.close()

    @pytest.mark.parametrize("rollback", [False, True])
    def test_unregister_failure_keeps_mapping_until_retry(
        self, tmp_path, caplog, rollback
    ):
        with (
            patch(f"{self._MOD}.current_platform.is_cuda_alike", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
            patch.object(torch.ops._C_cache_ops, "swap_blocks_batch", create=True),
            patch("torch.cuda.Stream"),
            patch(
                f"{self._MOD}.register_host_range",
                side_effect=[0, 1 if rollback else 0],
            ),
            patch(
                f"{self._MOD}.unregister_host_range", side_effect=[712, 0, 0]
            ) as unreg,
            patch(
                f"{self._MOD}.host_error_text", side_effect=lambda err: f"code={err}"
            ),
            patch(f"{self._MOD}.deregister_fd") as dereg,
        ):
            client = self._make_real_shm_client(tmp_path)
            retained = client.shm_r if rollback else client.shm_w
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(retained.buf))
            if not rollback:
                client.close()
                assert client.shm_r is None and client.file is None
            assert not client._shm_pinned
            assert retained.buf is not None
            assert "code=712" in caplog.text
            client.close()
            client.close()
            assert retained.buf is None
            assert client.shm_r is client.shm_w is None
            assert [a.args[0] for a in unreg.call_args_list].count(ptr) == 2
            assert unreg.call_count == (2 if rollback else 3)
            dereg.assert_called_once()

    @pytest.mark.parametrize("num_pages", [1, 3, 8])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.uint8])
    def test_bit_exact_roundtrip_and_tail_untouched(self, tmp_path, num_pages, dtype):
        shape = (2, 2, 16, 64)
        page_bytes = int(np.prod(shape)) * torch.tensor([], dtype=dtype).element_size()
        c = self._make_real_shm_client(tmp_path, bytes_per_page=page_bytes, entries=8)
        try:
            c.shm_w_tensor.fill_(0xA5)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            torch.manual_seed(1234 + num_pages)
            src = [
                torch.randint(0, 255, shape, dtype=dtype, device=dev)
                if dtype == torch.uint8
                else torch.randn(shape, dtype=dtype, device=dev)
                for _ in range(num_pages)
            ]
            dst = [torch.zeros_like(t) for t in src]
            ev = (
                torch.cuda.Event()
                if torch.cuda.is_available()
                else torch.Event(device="cpu")
            )
            if torch.cuda.is_available():
                assert c._shm_pinned
                ev.record()
            c._write_shm(src, ev)
            nbytes = num_pages * page_bytes
            if num_pages < 8:
                assert torch.all(c.shm_w_tensor[nbytes:] == 0xA5).item()
            c.shm_r_tensor[:nbytes].copy_(c.shm_w_tensor[:nbytes])
            c._read_shm(dst)
            assert all(torch.equal(s, d) for s, d in zip(src, dst))
        finally:
            with patch(f"{self._MOD}.deregister_fd"):
                c.close()

    def test_high_64bit_pointer_guards_and_cpu_only_path(self, tmp_path):
        c = self._make_real_shm_client(tmp_path, bytes_per_page=4096, entries=4)
        try:
            nc = torch.randn(16, 16).t()
            with pytest.raises(ValueError, match="contiguous"):
                c._read_shm([nc])
            with pytest.raises(ValueError, match="contiguous"):
                c._write_shm([nc], MagicMock())
            with pytest.raises(ValueError, match="Too many tensors"):
                c._read_shm([torch.zeros(16, dtype=torch.uint8) for _ in range(5)])
            with pytest.raises(ValueError, match="exceeds shm capacity"):
                c._read_shm([torch.zeros(4096 * 5, dtype=torch.uint8)])
            c._read_shm([])
            c._write_shm([], MagicMock())
            c._read_shm([torch.empty(0, dtype=torch.uint8)])

            cpu_src, cpu_dst = (
                [torch.arange(64, dtype=torch.uint8)],
                [torch.zeros(64, dtype=torch.uint8)],
            )
            ev = (
                torch.cuda.Event()
                if torch.cuda.is_available()
                else torch.Event(device="cpu")
            )
            if torch.cuda.is_available():
                ev.record()
            c._write_shm(cpu_src, ev)
            c.shm_r_tensor[:64].copy_(c.shm_w_tensor[:64])
            c._read_shm(cpu_dst)
            assert torch.equal(cpu_src[0], cpu_dst[0])

            hi_src, hi_dst = (1 << 63) + 0x12345000, (1 << 63) + 0xABCDEF00
            fake_t = MagicMock(is_cuda=True)
            fake_t.is_contiguous.return_value, fake_t.numel.return_value = True, 128
            fake_t.element_size.return_value, fake_t.data_ptr.return_value = 1, hi_dst
            got: dict[str, Any] = {}

            def _cap(src_p, dst_p, sz, is_src_access_order_any=False):
                got.update(
                    src=int(src_p.numpy().view(np.uint64)[0]),
                    dst=int(dst_p.numpy().view(np.uint64)[0]),
                    size=int(sz[0].item()),
                    any_order=is_src_access_order_any,
                )

            with (
                patch.object(c, "_shm_r_ptr", hi_src),
                patch.object(c, "_shm_pinned", True),
                patch("torch.cuda.stream", return_value=nullcontext()),
                patch.object(c, "stream", MagicMock()),
                patch(f"{self._MOD}.ops.swap_blocks_batch", side_effect=_cap),
            ):
                c._read_shm([fake_t])
            assert got == {"src": hi_src, "dst": hi_dst, "size": 128, "any_order": True}
        finally:
            with patch(f"{self._MOD}.deregister_fd"):
                c.close()

        fake_plat, fake_stream = MagicMock(), MagicMock()
        fake_plat.is_cuda_alike.return_value = False
        fake_stream.__enter__.return_value = fake_stream.__exit__.return_value = None
        with (
            patch(f"{self._MOD}.current_platform", fake_plat),
            patch("torch.Stream", return_value=fake_stream),
        ):
            c3 = self._make_real_shm_client(tmp_path, bytes_per_page=1024, entries=4)
            try:
                assert not c3._shm_pinned
                src, dst, ev = (
                    [torch.arange(256, dtype=torch.uint8)],
                    [torch.zeros(256, dtype=torch.uint8)],
                    MagicMock(),
                )
                c3._write_shm(src, ev)
                c3.shm_r_tensor[:256].copy_(c3.shm_w_tensor[:256])
                c3._read_shm(dst)
                assert (
                    torch.equal(src[0], dst[0])
                    and fake_stream.synchronize.call_count == 2
                )
                fake_stream.wait_event.assert_called_once_with(ev)
            finally:
                with patch(f"{self._MOD}.deregister_fd"):
                    c3.close()
