# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional lossless BF16 vocabulary panel for TP8 target and draft graphs.

Run this file once before starting the workers to build the gfx950 library.
Only a verified panel can participate in the all-rank admission vote.
"""

import ctypes
import functools
import hashlib
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

_SOURCE = Path(__file__).resolve().with_suffix(".hip")
_FLAGS = ("-O3", "-std=c++20", "-fPIC", "--offload-arch=gfx950", "-shared")
_N, _K, _TILES, _LIMIT = 20480, 7168, 256, 512
_PAYLOAD = _N * _K * 3 // 8
_ESCAPES = _TILES * _LIMIT * 4
_BASES = (54, 54, 54, 55, 55, 55, 55, 55)


def _binary() -> Path:
    digest = hashlib.sha256(_SOURCE.read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(" ".join(_FLAGS).encode())
    return _SOURCE.with_name(f"_nf12_{digest.hexdigest()[:16]}.so")


def _build() -> None:
    output = _binary()
    with tempfile.TemporaryDirectory(dir=output.parent) as d:
        tmp = Path(d) / output.name
        subprocess.run(["hipcc", *_FLAGS, str(_SOURCE), "-o", str(tmp)], check=True)
        tmp.replace(output)
    print(output)


@functools.cache
def _library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_binary()))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.k31_nf12_pack.argtypes = [ptr] * 5 + [integer, ptr]
    lib.k31_nf12_pack.restype = integer
    lib.k31_nf12_project.argtypes = [ptr] * 5 + [integer, integer, ptr]
    lib.k31_nf12_project.restype = integer
    lib.k31_nf12_draft.argtypes = [ptr] * 4 + [integer, ptr]
    lib.k31_nf12_draft.restype = integer
    lib.k31_nf12_project_local.argtypes = [ptr] * 4 + [integer, integer, ptr]
    lib.k31_nf12_project_local.restype = integer
    lib.k31_nf12_project_local_stats.argtypes = [ptr] * 4 + [integer, integer, ptr, ptr]
    lib.k31_nf12_project_local_stats.restype = integer
    return lib


def _stamp(t: torch.Tensor) -> tuple[int, int | None]:
    return (t.data_ptr(), None if t.is_inference() else t._version)


def _validate(counts: list[int]) -> None:
    # One extra word counts mismatched raw BF16 fragments in the device
    # verification pass. Every tile must independently fit its LDS slice.
    if len(counts) != _TILES + 1 or any(n < 0 or n > _LIMIT for n in counts[:-1]):
        raise ValueError("Kimi NF12 escape table overflow")
    if counts[-1]:
        raise ValueError("Kimi NF12 did not reconstruct the original BF16 weights")


@dataclass(frozen=True)
class Packed:
    """Both allocations live as long as the captured target graph."""

    payload: torch.Tensor
    escapes: torch.Tensor
    rank: int
    stamps: tuple

    def _check(self, hidden: torch.Tensor, rows: int) -> None:
        if not (
            hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and hidden.shape == (rows, _K)
            and hidden.is_contiguous()
            and hidden.data_ptr() % 16 == 0
            and hidden.get_device() == torch.accelerator.current_device_index()
            and 0 <= self.rank < 8
            and self.stamps == (_stamp(self.payload), _stamp(self.escapes))
            and all(
                t.dtype == torch.int32
                and t.device == hidden.device
                and t.shape == (n,)
                and t.is_contiguous()
                and t.data_ptr() % 16 == 0
                for t, n in ((self.payload, _PAYLOAD), (self.escapes, _ESCAPES))
            )
        ):
            raise RuntimeError("Kimi NF12 vocabulary panel lost its static layout")

    def draft(self, hidden: torch.Tensor) -> torch.Tensor:
        self._check(hidden, 7)
        out = torch.empty((7, _N), dtype=torch.bfloat16, device=hidden.device)
        status = _library().k31_nf12_draft(
            hidden.data_ptr(),
            self.payload.data_ptr(),
            self.escapes.data_ptr(),
            out.data_ptr(),
            _BASES[self.rank],
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(
                f"Kimi NF12 draft projection failed with HIP status {status}"
            )
        return out

    def project(
        self, hidden: torch.Tensor, addresses: torch.Tensor, local: int
    ) -> None:
        self._check(hidden, 8)
        if not (
            addresses.device == hidden.device
            and addresses.dtype == torch.int64
            and addresses.shape == (8,)
            and addresses.is_contiguous()
            and addresses.data_ptr() % 8 == 0
            and local > 0
            and local % 4 == 0
        ):
            raise RuntimeError("Kimi NF12 target lost its TP8 address table")
        status = _library().k31_nf12_project(
            hidden.data_ptr(),
            self.payload.data_ptr(),
            self.escapes.data_ptr(),
            addresses.data_ptr(),
            local,
            self.rank,
            _BASES[self.rank],
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"Kimi NF12 projection failed with HIP status {status}")

    def project_local(
        self,
        hidden: torch.Tensor,
        addresses: torch.Tensor,
        stat: torch.Tensor | None = None,
    ) -> None:
        """K31_DIST_VERIFY: this rank's 20480-column shard into its OWN buffer
        (``addresses[rank]``) with plain stores: no READY epoch, no peer stores,
        no DONE words. The verification of the rank's shard consumes it after
        the launch. ``stat`` (float32 [256, 8, 2]): also the per-CTA (max,
        sum exp) of every token's 80 logits."""
        self._check(hidden, 8)
        if not (
            addresses.device == hidden.device
            and addresses.dtype == torch.int64
            and addresses.shape == (8,)
            and addresses.is_contiguous()
            and addresses.data_ptr() % 8 == 0
            and (
                stat is None
                or (
                    stat.dtype == torch.float32
                    and stat.numel() == _TILES * 16
                    and stat.is_contiguous()
                    and stat.device == hidden.device
                )
            )
        ):
            raise RuntimeError("Kimi NF12 target lost its TP8 address table")
        args = (
            hidden.data_ptr(),
            self.payload.data_ptr(),
            self.escapes.data_ptr(),
            addresses.data_ptr(),
            self.rank,
            _BASES[self.rank],
        )
        stream = torch.cuda.current_stream().cuda_stream
        if stat is None:
            status = _library().k31_nf12_project_local(*args, stream)
        else:
            status = _library().k31_nf12_project_local_stats(
                *args, stat.data_ptr(), stream
            )
        if status:
            raise RuntimeError(
                f"Kimi NF12 local projection failed with HIP status {status}"
            )


def pack(weight: torch.Tensor, rank: int) -> Packed:
    if not (
        weight.is_cuda
        and 0 <= rank < 8
        and weight.dtype == torch.bfloat16
        and weight.shape == (_N, _K)
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and weight.get_device() == torch.accelerator.current_device_index()
        and not torch.cuda.is_current_stream_capturing()
        and torch.cuda.get_device_properties(weight.device).gcnArchName.split(":")[0]
        == "gfx950"
    ):
        raise ValueError("Expected a contiguous Kimi TP8 BF16 vocabulary shard")
    lib = _library()
    dev = weight.device
    payload = torch.empty(_PAYLOAD, device=dev, dtype=torch.int32)
    escapes = torch.zeros(_ESCAPES, device=dev, dtype=torch.int32)
    counts = torch.zeros(_TILES + 1, device=dev, dtype=torch.int32)
    status = lib.k31_nf12_pack(
        weight.data_ptr(),
        payload.data_ptr(),
        escapes.data_ptr(),
        counts.data_ptr(),
        counts[_TILES:].data_ptr(),
        _BASES[rank],
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"Kimi NF12 pack failed with HIP status {status}")
    _validate(counts.tolist())
    return Packed(payload, escapes, rank, (_stamp(payload), _stamp(escapes)))


if __name__ == "__main__":
    _build()
