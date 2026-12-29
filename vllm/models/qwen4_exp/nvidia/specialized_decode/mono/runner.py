# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 MonoRunner: manages scratch memory, monotonic barrier state, and JIT cache."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Int32, Int64

from .config import DEFAULT_DEADLINE_NS, MAX_T
from .kernel import build_mono_launcher
from .layout import compute_scratch_layout
from .sync import SYNC_STATE_U64S

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LaunchKey:
    nreq: int
    ntok: int
    lead_moe: bool
    lead_combine: bool
    trail_mix: bool
    final_mix: bool
    conv_slot_stride: int
    conv_ch_stride: int
    conv_win_stride: int
    ssm_slot_stride: int
    sidx_row_stride: int
    ssm_bf16: bool
    gate_sigmoid: bool
    tp_size: int = 1
    fp8_mode: int = 0
    lead_qsa_o: bool = False
    lead_unit_inj: bool = False
    trail_qsa_qkv: bool = False
    qsa_qkv_dim: int = 0
    has_gdn: bool = True
    fuse_lm_head: bool = False
    lm_head_vocab: int = 0
    lm_head_fp8_mode: int = 0
    lm_head_argmax: bool = False
    lead_mtp_pre: bool = False
    mtp_fc_fp8_mode: int = 0
    w13_layout: int = 0


# Keep strong refs to loaded ExternalBinaryModule objects alongside callables
# so the underlying CUDA module is never GC'd while cached functions are live.
_COMPILE_CACHE: dict[tuple[int, int, LaunchKey], tuple[object | None, object]] = {}
_SOURCE_HASH_LOCK = threading.Lock()
_SOURCE_HASH: str | None = None


def _get_mono_source_hash() -> str:
    """Compute a deterministic fingerprint of all SM90 monokernel Python sources."""
    global _SOURCE_HASH
    if _SOURCE_HASH is not None:
        return _SOURCE_HASH
    with _SOURCE_HASH_LOCK:
        if _SOURCE_HASH is not None:
            return _SOURCE_HASH
        h = hashlib.sha256()
        h.update(f"cutlass={getattr(cutlass, '__version__', 'unknown')}\n".encode())
        h.update(f"cuda={torch.version.cuda}\n".encode())
        mono_dir = Path(__file__).resolve().parent
        for py_path in sorted(mono_dir.rglob("*.py")):
            rel = py_path.relative_to(mono_dir).as_posix()
            h.update(rel.encode())
            h.update(b"\0")
            h.update(py_path.read_bytes())
            h.update(b"\0")
        _SOURCE_HASH = h.hexdigest()[:24]
        return _SOURCE_HASH


def _get_disk_cache_dir() -> Path | None:
    """Return writable on-disk binary cache directory, or None if disabled."""
    if os.environ.get("QWEN4_SM90_MONO_DISK_CACHE", "1") == "0":
        return None
    explicit = os.environ.get("QWEN4_SM90_MONO_CACHE_DIR")
    if explicit:
        cache_dir = Path(explicit)
    else:
        vllm_cache = os.environ.get("VLLM_CACHE_ROOT")
        if vllm_cache:
            cache_dir = Path(vllm_cache) / "qwen4_sm90_mono"
        else:
            xdg = os.environ.get("XDG_CACHE_HOME")
            base = Path(xdg) if xdg else Path.home() / ".cache"
            cache_dir = base / "vllm" / "qwen4_sm90_mono"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return cache_dir


class SM90MonoRunner:
    """Compiles and dispatches persistent SM90 monokernel launches on one GPU."""

    def __init__(
        self,
        device: torch.device,
        *,
        ctas_per_sm: int = 2,
        deadline_ns: int = DEFAULT_DEADLINE_NS,
    ) -> None:
        self.device = torch.device(device)
        props = torch.cuda.get_device_properties(self.device)
        self.num_sms = props.multi_processor_count
        self.sm_arch = f"sm{props.major}{props.minor}"
        self.ctas_per_sm = ctas_per_sm
        self.num_blocks = self.num_sms * ctas_per_sm

        self.scratch = torch.empty(
            compute_scratch_layout(MAX_T).total_bytes,
            dtype=torch.uint8,
            device=self.device,
        )
        self.sync_state = torch.zeros(
            SYNC_STATE_U64S, dtype=torch.int64, device=self.device
        )
        self.sync_state[3] = deadline_ns
        # Dummy zero buffer for unused optional pointers
        self._dummy = torch.zeros(16, dtype=torch.int32, device=self.device)

    def _cur_stream(self) -> CUstream:
        return CUstream(torch.cuda.current_stream(self.device).cuda_stream)

    def _disk_cache_spec(self, key: LaunchKey) -> tuple[Path, str] | None:
        cache_dir = _get_disk_cache_dir()
        if cache_dir is None:
            return None
        payload = (
            f"v1|{_get_mono_source_hash()}|{self.sm_arch}"
            f"|nb{self.num_blocks}|cps{self.ctas_per_sm}"
            f"|{dataclasses.astuple(key)!r}"
        )
        digest = hashlib.sha256(payload.encode()).hexdigest()[:24]
        sym = f"qwen4_mono_{digest}"
        return cache_dir / f"{sym}.o", sym

    def get_compiled(self, key: LaunchKey):
        cache_key = (self.num_blocks, self.ctas_per_sm, key)
        cached = _COMPILE_CACHE.get(cache_key)
        if cached is not None:
            return cached[1]

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"SM90 monokernel compile requested during graph capture: {key}"
            )

        disk_spec = self._disk_cache_spec(key)
        if disk_spec is not None:
            obj_path, sym = disk_spec
            if obj_path.is_file():
                try:
                    mod = cute.runtime.load_module(str(obj_path))
                    fn = getattr(mod, sym)
                    _COMPILE_CACHE[cache_key] = (mod, fn)
                    return fn
                except Exception as exc:
                    logger.warning(
                        "Failed to load cached SM90 monokernel %s (%s); recompiling.",
                        obj_path,
                        exc,
                    )

        launcher = build_mono_launcher(
            nreq=key.nreq,
            ntok=key.ntok,
            num_blocks=self.num_blocks,
            min_blocks_per_mp=self.ctas_per_sm,
            lead_moe=key.lead_moe,
            lead_combine=key.lead_combine,
            trail_mix=key.trail_mix,
            final_mix=key.final_mix,
            conv_slot_stride=key.conv_slot_stride,
            conv_ch_stride=key.conv_ch_stride,
            conv_win_stride=key.conv_win_stride,
            ssm_slot_stride=key.ssm_slot_stride,
            sidx_row_stride=key.sidx_row_stride,
            ssm_bf16=key.ssm_bf16,
            gate_sigmoid=key.gate_sigmoid,
            tp_size=key.tp_size,
            fp8_mode=key.fp8_mode,
            lead_qsa_o=key.lead_qsa_o,
            lead_unit_inj=key.lead_unit_inj,
            trail_qsa_qkv=key.trail_qsa_qkv,
            qsa_qkv_dim=key.qsa_qkv_dim,
            has_gdn=key.has_gdn,
            fuse_lm_head=key.fuse_lm_head,
            lm_head_vocab=key.lm_head_vocab,
            lm_head_fp8_mode=key.lm_head_fp8_mode,
            lm_head_argmax=key.lm_head_argmax,
            lead_mtp_pre=key.lead_mtp_pre,
            mtp_fc_fp8_mode=key.mtp_fc_fp8_mode,
            w13_layout=key.w13_layout,
        )
        z = Int64(self._dummy.data_ptr())
        fn = cute.compile(
            launcher,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            Int32(0),
            z,
            z,
            Int64(self.scratch.data_ptr()),
            Int64(self.sync_state.data_ptr()),
            z,
            Int32(0),
            self._cur_stream(),
        )
        _COMPILE_CACHE[cache_key] = (None, fn)

        if disk_spec is not None and hasattr(fn, "dump_to_object"):
            obj_path, sym = disk_spec
            tmp_path = obj_path.with_name(
                f".{obj_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
            )
            try:
                tmp_path.write_bytes(fn.dump_to_object(sym))
                os.replace(tmp_path, obj_path)
            except Exception as exc:
                logger.warning(
                    "Failed to save SM90 monokernel cache %s: %s", obj_path, exc
                )
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
        return fn

    def launch(
        self,
        key: LaunchKey,
        *,
        h_in: torch.Tensor,
        h_out: torch.Tensor,
        ptrs: torch.Tensor,
        n_gdn: int,
        sidx: torch.Tensor | None,
        nacc: torch.Tensor | None,
        blk_in_ext: torch.Tensor | None = None,
        inj_in_ext: torch.Tensor | None = None,
        blk_out_ext: torch.Tensor | None = None,
        inj_out_ext: torch.Tensor | None = None,
        peer_bases: torch.Tensor | None = None,
        tp_rank: int = 0,
    ) -> None:
        fn = self.get_compiled(key)
        dummy_ptr = self._dummy.data_ptr()
        fn(
            Int64(h_in.data_ptr()),
            Int64(h_out.data_ptr()),
            Int64(blk_in_ext.data_ptr() if blk_in_ext is not None else dummy_ptr),
            Int64(inj_in_ext.data_ptr() if inj_in_ext is not None else dummy_ptr),
            Int64(blk_out_ext.data_ptr() if blk_out_ext is not None else dummy_ptr),
            Int64(inj_out_ext.data_ptr() if inj_out_ext is not None else dummy_ptr),
            Int64(ptrs.data_ptr()),
            Int32(n_gdn),
            Int64(sidx.data_ptr() if sidx is not None else dummy_ptr),
            Int64(nacc.data_ptr() if nacc is not None else dummy_ptr),
            Int64(self.scratch.data_ptr()),
            Int64(self.sync_state.data_ptr()),
            Int64(peer_bases.data_ptr() if peer_bases is not None else dummy_ptr),
            Int32(tp_rank),
            self._cur_stream(),
        )
