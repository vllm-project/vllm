# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real owners and schedulers shared by the peer L1 component suites."""

import ctypes
import shlex
import subprocess
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import pytest
from torch.utils.cpp_extension import get_cxx_compiler

from tests.v1.kv_connector.unit.peer_l1.utils import (
    OwnerSession,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import native
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import (
    CleanupQueue,
    NativeOwner,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
)


@pytest.fixture
def owner_resources(request):
    num_blocks, pin_window, cap = getattr(request, "param", (128, 10, 64))
    with ExitStack() as stack:
        owner = NativeOwner(
            f"vllm-peer-l1/test/{uuid4().hex}",
            17,
            num_blocks,
            pin_window=pin_window,
            pin_cap=cap,
            log_capacity=16,
            credential=bytes(32),
        )
        stack.callback(owner.close)
        cleanup = CleanupQueue(credential=bytes(32))
        stack.callback(cleanup.close)
        channel = NativeOwnerChannel(owner.endpoint, owner.epoch, 1, cleanup)
        yield OwnerSession(owner, channel)


@pytest.fixture(scope="module")
def native_allocation_probe(tmp_path_factory):
    """Link the real server with an allocator probe, without replacing its classes."""
    directory = tmp_path_factory.mktemp("native-allocation")
    probe = directory / "allocation.cpp"
    probe.write_text(
        '#include "rpc.h"\n'
        "#include <atomic>\n#include <cstdlib>\n#include <new>\n#include <stdexcept>\n"
        "static std::atomic<size_t> largest{0};\n"
        "void* operator new(size_t n) {\n"
        "  size_t old = largest.load();\n"
        "  while (old < n && !largest.compare_exchange_weak(old, n)) {}\n"
        "  if (auto* p = std::malloc(n ? n : 1)) return p;\n"
        "  throw std::bad_alloc();\n}\n"
        "void operator delete(void* p) noexcept { std::free(p); }\n"
        "void operator delete(void* p, size_t) noexcept { std::free(p); }\n"
        'extern "C" void reset_allocation() { largest.store(0); }\n'
        'extern "C" size_t largest_allocation() { return largest.load(); }\n'
    )
    with probe.open("a") as f:
        f.write(
            """
#include <thread>

static std::atomic<int> scan_permits{-1}, scan_timeout{-1};

extern "C" void snapshot_poll_step(int permits) {
  scan_timeout.store(-1);
  scan_permits.store(permits);
}
extern "C" int snapshot_poll_timeout() { return scan_timeout.load(); }
extern "C" int __real_poll(pollfd*, nfds_t, int);
extern "C" int __wrap_poll(pollfd* fds, nfds_t n, int timeout) {
  auto result = __real_poll(fds, n, timeout);
  if (scan_permits.load() < 0 || n != 2 || fds[1].events ||
      fds[1].revents) return result;
  sockaddr_un addr{};
  socklen_t length = sizeof(addr);
  if (getsockname(fds[0].fd, reinterpret_cast<sockaddr*>(&addr), &length) ||
      addr.sun_family != AF_UNIX || length < offsetof(sockaddr_un, sun_path) + 5 ||
      memcmp(reinterpret_cast<char*>(&addr) + length - 4, ".sub", 4))
    return result;
  scan_timeout.store(timeout);
  while (scan_permits.load() == 0) std::this_thread::yield();
  if (scan_permits.load() > 0) scan_permits.fetch_sub(1);
  return result;
}
"""
        )
    target = directory / "probe.so"
    sources = Path(native.__file__).with_suffix("")
    subprocess.run(
        [
            *shlex.split(get_cxx_compiler()),
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-pthread",
            "-O1",
            "-U_FORTIFY_SOURCE",
            "-Wl,-Bsymbolic,--wrap=poll",
            "-I",
            str(sources),
            *map(str, sorted(sources.glob("*.cpp"))),
            str(probe),
            "-o",
            str(target),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    lib = ctypes.CDLL(str(target))
    for name in (
        "l1_owner_start",
        "l1_owner_stop",
        "l1_owner_pending",
        "l1_owner_rpc",
    ):
        function = getattr(lib, name)
        function.argtypes = getattr(native.library(), name).argtypes
        function.restype = ctypes.c_int64
    lib.snapshot_poll_step.argtypes = [ctypes.c_int]
    lib.snapshot_poll_step.restype = None
    lib.snapshot_poll_timeout.restype = ctypes.c_int
    lib.largest_allocation.restype = ctypes.c_size_t
    lib.l1_owner_error.restype = ctypes.c_char_p
    return lib
