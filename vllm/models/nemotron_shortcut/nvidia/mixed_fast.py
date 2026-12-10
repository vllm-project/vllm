# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron Shortcut: host-time levers for prefill + decode ("mixed") engine
steps.

The levers cut the host work of the eager regions of a mixed step (the
splitting ops between its piecewise CUDA graphs) without changing any GPU math;
each is bit-identical to the plain path it replaces:

* GDP (`NemotronShortcutGDPMixer._forward`): when a batch's speculative rows come
  first (V2 orders decodes before prefills), the spec / non-spec parts of the
  small `b` / `a` projections are row slices instead of gathers, and the
  recurrences write their outputs straight into `core_out`'s row ranges
  instead of an `index_copy_` each; per-step and per-layer constants
  (`~has_initial_state`, the checkpoint rows' state slots, `-exp(A_log)`)
  are computed once instead of once per layer.
* SDSA core: the trtllm-gen token-sparse decode kernel is launched with the
  argument list FlashInfer's Python wrapper builds for SDSA's calls, built
  once per layer call instead of once per launch (checked against the
  wrapper's output on the process's first launch; any difference falls back
  to the wrapper).
* GDP prefill gates (decay -> g, b -> beta) in one Triton kernel that replays
  PyTorch's eager per-op rounding (`gdp_gates`); the key and query rows
  L2-normalised in one `l2norm_fwd` launch over one buffer; the state
  gather / zero-fill / scatter as the ATen ops Python indexing dispatches to,
  without the indexing parser.
* GDP decode (CAKE MTP): the kernel launched with a prebuilt argument list and
  TVM-FFI's stream set from the raw current stream (`CakeMtpLauncher`).
* SDSA indexer: prefill selections exchanged by in-place NCCL broadcasts into
  their rows (`inplace_gatherv`).

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# SDSA core: trtllm-gen token-sparse decode launched with a prebuilt argument
# list.
# ---------------------------------------------------------------------------
# state: None until decided, then True / False; check: the first launch's
# comparison while it is in flight (only where the host may not wait).
_FMHA_CHECK: dict[str, Any] = {"state": None, "check": None}
# device -> (SM count, PDL support, the trtllm-gen decode entry point)
_DEVICE_INFO: dict[Any, tuple] = {}
# Integer views of 1-, 2- and 4-byte elements, to compare outputs bit for bit.
_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32}


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    bits = _BITS[a.element_size()]
    return a.dtype == b.dtype and torch.equal(a.view(bits), b.view(bits))


def _host_may_wait() -> bool:
    """Whether the host may wait for the GPU here: torch's sync debug mode is
    off. vLLM's VLLM_GPU_SYNC_CHECK turns it on only inside the forwards it
    checks after warm-up, and reports any wait there; warm-up, CUDA graph
    capture and serving without the check run with it off."""
    return torch.cuda.get_sync_debug_mode() == 0


class _BitCheck:
    """`_same_bits` for a host that may not wait for the GPU: the GPU compares
    the bits and copies the answer into pinned host memory behind an event,
    and the host reads it once the event has completed."""

    def __init__(self, a: torch.Tensor, b: torch.Tensor) -> None:
        bits = _BITS[a.element_size()]
        same = torch.eq(a.view(bits), b.view(bits)).all()
        self.flag = torch.empty((), dtype=torch.bool, pin_memory=True)
        self.flag.copy_(same, non_blocking=True)
        self.event = torch.cuda.Event()
        self.event.record(torch.cuda.current_stream(a.device))

    def result(self, wait: bool) -> bool | None:
        """The answer; None while the GPU has not produced it, unless `wait`
        lets the host wait for it."""
        if wait:
            self.event.synchronize()
        elif not self.event.query():
            return None
        return bool(self.flag)


class SparseDecodeLauncher:
    """trtllm-gen token-sparse decode launches of one SDSA `converted_attention`
    call: FP8 [K | V] page-size-1 rows, one query token per request, separate
    K / V lists of `top_k` slots, BF16 output in place, no LSE, no sinks.

    `__call__(query, out, tables, lengths)` issues exactly the
    `trtllm_paged_attention_decode` call that
    `flashinfer.decode.trtllm_batch_decode_with_kv_cache(query, (keys, values),
    workspace, tables, lengths, top_k, bmm1_scale=..., bmm2_scale=..., out=out,
    backend="trtllm-gen", uses_shared_paged_kv_idx=False,
    multi_ctas_kv_counter_buffer=counters, sparse_top_k=top_k)` issues: the
    same kernel, the same arguments. Only the wrapper's per-call validation and
    argument assembly are skipped. The process's first launch outside a CUDA
    graph capture goes through the wrapper, then once more with this argument
    list into a copy of its output; unless the two outputs are bit-identical,
    the wrapper is used from then on. Where the host may not wait for the GPU,
    the GPU compares them and launches go through the wrapper until that
    answer reaches the host.
    """

    def __init__(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        workspace: torch.Tensor,
        counters: torch.Tensor,
        top_k: int,
        bmm1_scale: float,
        bmm2_scale: float,
    ) -> None:
        import flashinfer.decode as fdec

        self.fdec = fdec
        self.keys, self.values = keys, values
        self.workspace, self.counters = workspace, counters
        self.top_k = top_k
        self.bmm1_scale, self.bmm2_scale = bmm1_scale, bmm2_scale
        device = keys.device
        info = _DEVICE_INFO.get(device)
        if info is None:
            info = _DEVICE_INFO[device] = (
                fdec.get_device_sm_count(device),
                fdec.device_support_pdl(device),
                fdec.get_trtllm_gen_fmha_module().trtllm_paged_attention_decode,
            )
        self.sm_count, self.enable_pdl, self.run_func = info
        self.workspace_bytes = workspace.numel() * workspace.element_size()
        # The argument list with the per-launch slots (0 out, 2 query,
        # 7 tables, 8 lengths, 16 batch) still empty.
        self._template = self.args(None, None, None, None, batch=0)

    def launch_all(
        self,
        query: torch.Tensor,
        out: torch.Tensor,
        tables: torch.Tensor,
        lengths: torch.Tensor,
        step: int,
    ) -> None:
        """Launch rows [i, i + step) for i = 0, step, ...: the views of
        query[i:i + step] etc., made by one split per tensor."""
        state = _FMHA_CHECK["state"]
        parts = zip(
            query.split(step), out.split(step), tables.split(step), lengths.split(step)
        )
        if state:
            run, template = self.run_func, self._template
            for q, o, t, n in parts:
                a = template.copy()
                a[0], a[2], a[7], a[8], a[16] = o, q, t, n, q.size(0)
                run(*a)
            return
        for q, o, t, n in parts:
            self(q, o, t, n)

    def args(
        self,
        query: torch.Tensor | None,
        out: torch.Tensor | None,
        tables: torch.Tensor | None,
        lengths: torch.Tensor | None,
        batch: int | None = None,
    ) -> list:
        if batch is None:
            assert query is not None  # only the template passes no query
            batch = query.size(0)
        return [
            out,
            None,  # out_scale_factor
            query,
            self.keys,
            self.values,
            self.workspace,
            self.counters,
            tables,
            lengths,
            1,  # max_q_len (q_len_per_req)
            self.top_k,  # max_seq_len
            self.bmm1_scale,
            self.bmm2_scale,
            -1.0,  # o_sf_scale
            -1,  # o_sf_vec_size
            0,  # o_sf_start_index
            batch,  # batch_size
            -1,  # window_left
            self.top_k,  # sparse_top_k
            self.sm_count,
            self.enable_pdl,
            self.workspace_bytes,
            None,  # sinks
            None,  # cum_seq_lens_q
            None,  # k block scales
            None,  # v block scales
            None,  # skip_softmax_threshold_scale_factor
            False,  # uses_shared_paged_kv_idx
            None,  # lse
            1.0,  # lse_scale
            0,  # lse_stride_tokens
            0,  # lse_stride_heads
            False,  # enable_block_sparse_attention
            None,  # sparse_mla_top_k_lens
            0,  # bf16q_fp8kv_transform_mode (FP8 query)
            None,  # use_fp16_softmax
        ]

    def _wrapper(self, query, out, tables, lengths) -> None:
        self.fdec.trtllm_batch_decode_with_kv_cache(
            query,
            (self.keys, self.values),
            self.workspace,
            tables,
            lengths,
            self.top_k,
            bmm1_scale=self.bmm1_scale,
            bmm2_scale=self.bmm2_scale,
            out=out,
            backend="trtllm-gen",
            uses_shared_paged_kv_idx=False,
            multi_ctas_kv_counter_buffer=self.counters,
            sparse_top_k=self.top_k,
        )

    def _checked_launch(self, query, out, tables, lengths) -> None:
        """A launch before the decision: through the wrapper into `out`. The
        process's first one outside a CUDA graph capture also launches this
        launcher's argument list into a copy of `out` made before it; the
        direct launches are used from then on only if both outputs are
        bit-identical. A host that may wait for the GPU compares them at once.
        Otherwise the GPU compares them, and a later launch outside a capture
        decides once that answer has reached the host. Under a capture the
        wrapper runs alone (a capture can neither wait nor query the answer's
        event)."""
        if torch.cuda.is_current_stream_capturing():
            self._wrapper(query, out, tables, lengths)
            return
        wait = _host_may_wait()
        check = _FMHA_CHECK["check"]
        if check is not None:  # the first launch's comparison is in flight
            same = check.result(wait)
            if same is not None:
                self._decide(same, "their outputs differ")
            self._wrapper(query, out, tables, lengths)
            return
        mine = out.clone()  # rows the kernel does not write stay alike
        self._wrapper(query, out, tables, lengths)
        try:
            self.run_func(*self.args(query, mine, tables, lengths))
            if not wait:  # the GPU compares; a later launch decides
                _FMHA_CHECK["check"] = _BitCheck(out, mine)
                return
            ok, why = _same_bits(out, mine), "their outputs differ"
        except Exception as e:  # e.g. an argument the kernel's binding rejects
            ok, why = False, repr(e)
        self._decide(ok, why)

    @staticmethod
    def _decide(ok: bool, why: str) -> None:
        _FMHA_CHECK["state"], _FMHA_CHECK["check"] = ok, None
        if ok:
            logger.info(
                "mixed fast: direct SDSA FMHA launches give the FlashInfer "
                "wrapper's output bit for bit; using them"
            )
        else:
            logger.warning(
                "mixed fast: direct SDSA FMHA launch does not match the "
                "wrapper (%s); falling back to the wrapper",
                why,
            )

    def __call__(self, query, out, tables, lengths) -> None:
        state = _FMHA_CHECK["state"]
        if state:
            self.run_func(*self.args(query, out, tables, lengths))
        elif state is None:
            self._checked_launch(query, out, tables, lengths)
        else:
            self._wrapper(query, out, tables, lengths)


# ---------------------------------------------------------------------------
# GDP spec branch: CAKE MTP kernel launched without the wrapper's checks.
# ---------------------------------------------------------------------------


class CakeMtpLauncher:
    """Drop-in for `flashinfer.cake_gdp.cake_gated_delta_product_mtp` as the
    GDP spec branch calls it (keyword arguments; BF16 activations, an FP32
    state pool, FP32 A_log / dt_bias, int32 slot indices, a BF16 output
    buffer, per-token scatter slots, state updates on).

    The wrapper validates every input and, for such inputs, passes them on
    unchanged (q / k / v / a / b / output / indices / A_log / dt_bias are used
    as given; k, v, b flattened over (T, householder)) to
    `cake_jit.run_module(name, values, batch=B, heads=HV, device_index)`,
    which orders them by the module's argument plan and calls its FFI entry
    under `tvm_ffi.use_torch_stream()`. This launcher builds the same launch
    from the loader's public helpers: the module FlashInfer's own
    `selected_module` picks for the call, its argument plan and launch grid,
    and its FFI entry. It keys a call on everything the wrapper's checks and
    the module choice read (shapes, strides, dtypes, device, use_qk_l2norm)
    plus the alignment bits the wrapper tests on base addresses. On the first
    call of a key its launch runs once with no state writes into a copy of
    the output, then the wrapper's call runs; the key keeps the direct launch
    only if both outputs are bit-identical. Where the host may not wait for
    the GPU, the GPU compares them and the key's calls go through the wrapper
    until that answer reaches the host. Later calls of the key make that
    launch: the same kernel, the same arguments. Any other call goes through
    the wrapper.
    """

    def __init__(self) -> None:
        import tvm_ffi
        from flashinfer import cake_gdp
        from flashinfer.cake_gdp_backend import cake_jit

        self.wrapper = cake_gdp.cake_gated_delta_product_mtp
        self.loader = cake_jit
        # What use_torch_stream() does around the call
        # (set TVM-FFI's CUDA stream of the current device to torch's current
        # stream, restore it after), from the raw current-stream handle.
        self.env_set_stream = tvm_ffi.core._env_set_current_stream
        self.cuda_dl_type = tvm_ffi.device("cuda", 0).dlpack_device_type()
        self.raw_stream = torch._C._cuda_getCurrentRawStream
        self.entries: dict[tuple, Any] = {}
        # key -> (its entry, the first call's comparison) until decided
        self.checks: dict[tuple, tuple[Any, _BitCheck]] = {}

    @staticmethod
    def _values(q, k, v, state, A_log, a, dt_bias, b, out, read, scatter):
        B, T, H, K = q.shape
        return {
            "q": q,
            "k": k.flatten(1, 2),
            "v": v.flatten(1, 2),
            "state": state,
            "A_log": A_log,
            "a": a,
            "dt_bias": dt_bias,
            "b": b.flatten(1, 2),
            "out": out,
            "initial_state_indices": read,
            "output_state_indices": read,
            "ssm_state_indices": scatter,
            "heads": int(v.shape[3]),
            "num_tokens": int(T),
            "scale": float(K**-0.5),
            "disable_state_update": 0,
            "use_ssm_state_indices": 1,
        }

    def __call__(
        self,
        *,
        q,
        k,
        v,
        initial_state,
        initial_state_indices,
        A_log,
        a,
        dt_bias,
        b,
        ssm_state_indices=None,
        disable_state_update=None,
        use_qk_l2norm=True,
        output=None,
        scale=None,
        output_state_indices=None,
    ):
        kwargs = dict(
            q=q,
            k=k,
            v=v,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            scale=scale,
            output=output,
            ssm_state_indices=ssm_state_indices,
            disable_state_update=disable_state_update,
            use_qk_l2norm=use_qk_l2norm,
            output_state_indices=output_state_indices,
        )
        bf16, fp32, i32 = torch.bfloat16, torch.float32, torch.int32
        if (
            output is None
            or scale is not None
            or output_state_indices is not None
            or disable_state_update
            or ssm_state_indices is None
            or q.dim() != 4
            or q.shape[0] == 0
            or q.shape[1] == 0
            or q.dtype is not bf16
            or output.dtype is not bf16
            # the inputs the wrapper passes on as they are: an FP32 pool (an
            # FP16 one takes stochastic-rounding values), FP32 vectors and
            # int32 indices
            or initial_state.dtype is not fp32
            or A_log.dtype is not fp32
            or dt_bias.dtype is not fp32
            or initial_state_indices.dtype is not i32
            or ssm_state_indices.dtype is not i32
            # the wrapper's base-address alignment tests (q / k / output in
            # 8-byte pieces, the state pool 16-byte aligned)
            or q.data_ptr() % 8
            or k.data_ptr() % 8
            or output.data_ptr() % 8
            or initial_state.data_ptr() % 16
            or q.device.index != torch.accelerator.current_device_index()
        ):
            return self.wrapper(**kwargs)
        tensors = (
            q,
            k,
            v,
            initial_state,
            initial_state_indices,
            A_log,
            a,
            dt_bias,
            b,
            output,
            ssm_state_indices,
        )
        key = (bool(use_qk_l2norm), q.device) + tuple(
            (tuple(t.shape), t.stride(), t.dtype) for t in tensors
        )
        entry = self.entries.get(key)
        if entry is None:
            if torch.cuda.is_current_stream_capturing():
                return self.wrapper(**kwargs)
            return self._checked(key, kwargs)
        if entry is False:
            return self.wrapper(**kwargs)
        values = self._values(
            q,
            k,
            v,
            initial_state,
            A_log,
            a,
            dt_bias,
            b,
            output,
            initial_state_indices,
            ssm_state_indices,
        )
        self._launch(entry, values, q.device.index)
        return output, initial_state

    def _launch(self, entry, values, device_index) -> None:
        """The module's FFI entry over `values` on torch's current stream of
        `device_index` (the current device, checked by the caller)."""
        fn, plan, grid = entry
        args = [grid[x] if is_grid else values[x] for is_grid, x in plan]
        set_stream = self.env_set_stream
        prev = set_stream(
            self.cuda_dl_type, device_index, self.raw_stream(device_index)
        )
        try:
            fn(*args)
        finally:
            set_stream(self.cuda_dl_type, device_index, prev)

    def _entry(self, kwargs):
        """(FFI entry, argument plan, grid values) of the module the wrapper
        launches for this call, from the loader's public helpers, with the
        host values the wrapper passes them (an FP32 pool's launch class:
        no rounding, per-token snapshots)."""
        loader = self.loader
        q, v = kwargs["q"], kwargs["v"]
        batch, tokens = int(q.shape[0]), int(q.shape[1])
        heads, device = int(v.shape[3]), q.device.index
        arch = loader.device_arch(device)
        name = loader.selected_module(
            arch,
            int(kwargs["k"].shape[2]),
            tokens,
            batch * heads,
            sm_count=loader.sm_count(device),
            use_qk_l2norm=bool(kwargs["use_qk_l2norm"]),
            state_dtype=kwargs["initial_state"].dtype,
            philox_rounds=0,
            use_ssm_state_indices=True,
        )
        record = loader.MODULES[name]
        grid = loader.launch_grid(record, batch, heads)
        logical = record["logical"]
        plan = [
            (True, key) if kind == "grid" else (False, logical[key])
            for kind, key in record["arg_plan"]
        ]
        fn = getattr(loader.load(name, arch), record["ffi_entry"])
        return fn, plan, dict(zip(("grid_x", "grid_y", "grid_z"), grid))

    def _checked(self, key, kwargs):
        """A call of a key not decided yet, outside a CUDA graph capture: the
        wrapper's call (the one that counts). The key's first call runs this
        launcher's launch with no state writes into a copy of the output
        before it; the key keeps the direct launch only if both outputs are
        bit-identical. A host that may wait for the GPU compares them at once.
        Otherwise the GPU compares them, and a later call decides once that
        answer has reached the host."""
        wait = _host_may_wait()
        pending = self.checks.get(key)
        if pending is not None:  # the first call's comparison is in flight
            entry, check = pending
            same = check.result(wait)
            if same is not None:
                self.checks.pop(key, None)
                self._decide(key, entry if same else False)
            return self.wrapper(**kwargs)
        output = kwargs["output"]
        entry: Any = False
        mine: torch.Tensor | None = None
        try:
            entry = self._entry(kwargs)
            mine = output.clone()  # rows the kernel skips stay alike
            values = self._values(
                kwargs["q"],
                kwargs["k"],
                kwargs["v"],
                kwargs["initial_state"],
                kwargs["A_log"],
                kwargs["a"],
                kwargs["dt_bias"],
                kwargs["b"],
                mine,
                kwargs["initial_state_indices"],
                kwargs["ssm_state_indices"],
            )
            # Read the pool, write nothing to it: the wrapper's call then
            # reads the same states.
            values["disable_state_update"] = 1
            values["use_ssm_state_indices"] = 0
            self._launch(entry, values, kwargs["q"].device.index)
        except Exception:  # a module or an argument the loader refuses
            entry = False
        result = self.wrapper(**kwargs)
        if not entry or mine is None or result[0] is not output:
            self._decide(key, False)
        elif wait:
            self._decide(key, entry if _same_bits(output, mine) else False)
        else:  # the GPU compares; a later call decides
            self.checks[key] = (entry, _BitCheck(output, mine))
        return result

    def _decide(self, key, entry) -> None:
        self.entries[key] = entry
        if not entry:
            logger.warning_once(
                "mixed fast: CAKE MTP direct launch rejected for a call "
                "signature (wrapper used for it)"
            )


# ---------------------------------------------------------------------------
# GDP prefill gates in one kernel (fused GDP gates).
# ---------------------------------------------------------------------------
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _gdp_gates_kernel(
        a_ptr,
        dtb_ptr,
        nea_ptr,
        g_ptr,
        n_a,
        b_ptr,
        beta_ptr,
        n_b,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
        s_a=None,
        s_b=None,
        NBH: tl.constexpr = 0,
        PDL: tl.constexpr = False,
    ):
        # s_a / s_b (GDP no-copy): row strides of a [T, H] and b [T, NBH]
        # views (None: contiguous). Loads only; the arithmetic is unchanged.
        if PDL:
            # GDP prefill PDL (gdp_pdl.py): a programmatic dependent launch
            # waits for its producer before any access.
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        # g = exp(-exp(A_log) * softplus(float(a) + dt_bias)): PyTorch's add,
        # softplus, mul and exp kernels, each rounded to fp32 (the .rn ops
        # keep the boundaries from fusing across them).
        m = offs < n_a
        h = offs % H
        if s_a is None:
            a = tl.load(a_ptr + offs, mask=m, other=0.0).to(tl.float32)
        else:
            a = tl.load(a_ptr + (offs // H) * s_a + h, mask=m, other=0.0).to(tl.float32)
        x = libdevice.add_rn(a, tl.load(dtb_ptr + h, mask=m, other=0.0))
        sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
        decay = libdevice.mul_rn(tl.load(nea_ptr + h, mask=m, other=0.0), sp)
        tl.store(g_ptr + offs, libdevice.exp(decay), mask=m)
        # beta = float(sigmoid(b)): PyTorch's bf16 sigmoid (1 / (1 + exp(-x))
        # in fp32, IEEE division, rounded to bf16), then float.
        mb = offs < n_b
        if s_b is None:
            bv = tl.load(b_ptr + offs, mask=mb, other=0.0).to(tl.float32)
        else:
            bv = tl.load(
                b_ptr + (offs // NBH) * s_b + offs % NBH, mask=mb, other=0.0
            ).to(tl.float32)
        sig = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-bv))
        tl.store(beta_ptr + offs, sig.to(tl.bfloat16).to(tl.float32), mask=mb)

except ImportError:  # pragma: no cover
    _gdp_gates_kernel = None


def _gates_kernel():
    return _gdp_gates_kernel


def gdp_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    neg_exp_a: torch.Tensor,
    num_householder: int,
    pdl: bool = False,
):
    """(g, beta) as the GDP prefill computes them eagerly:
    g = (neg_exp_a * softplus(a + dt_bias)).exp() as fp32 [T, H], and
    beta = b.reshape(T, n, H).sigmoid().float() as fp32 [T, n, H]; or None
    when the inputs are not the contiguous bf16 / fp32 ones it handles.
    `pdl`: launched as a PDL launch (gdp_pdl.py; the same arithmetic)."""
    T, H = a.shape
    if not (
        a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and dt_bias.dtype == torch.float32
        and neg_exp_a.dtype == torch.float32
        and a.dim() == 2
        and b.dim() == 2
        and a.stride(1) == 1
        and b.stride(1) == 1
        and dt_bias.is_contiguous()
        and neg_exp_a.is_contiguous()
        and b.numel() == T * num_householder * H
        and T > 0
    ):
        return None
    g = torch.empty((T, H), dtype=torch.float32, device=a.device)
    beta = torch.empty((T, num_householder, H), dtype=torch.float32, device=a.device)
    n_a, n_b, block = T * H, b.numel(), 1024
    strided = not (a.is_contiguous() and b.is_contiguous())
    extra = {"PDL": True, "launch_pdl": True} if pdl else {}
    _gates_kernel()[(triton_cdiv(max(n_a, n_b), block),)](
        a,
        dt_bias,
        neg_exp_a,
        g,
        n_a,
        b,
        beta,
        n_b,
        H=H,
        BLOCK=block,
        s_a=a.stride(0) if strided else None,
        s_b=b.stride(0) if strided else None,
        NBH=b.shape[1] if strided else 0,
        num_warps=4,
        # fp contraction inside each replayed op, as nvcc's default
        # -fmad=true builds PyTorch.
        enable_fp_fusion=True,
        enable_reflect_ftz=False,
        **extra,
    )
    return g, beta


def triton_cdiv(x: int, y: int) -> int:
    return -(-x // y)


# ---------------------------------------------------------------------------
# GDP helpers.
# ---------------------------------------------------------------------------
def gdp_spec_first_split(attn_metadata: Any) -> int | None:
    """Rows [0, S) speculative and [S, N) not, i.e. spec_token_indx ==
    arange(S) and non_spec_token_indx == arange(S, N)? Returns S, else None.

    The builder sorts tokens by a stable argsort of the spec-token mask, so the
    two index lists are those ranges exactly when the spec requests are the
    batch's first requests (V2 puts decodes before prefills). Decided on the
    host from the CPU mask, once per metadata object (shared by its layers).
    """
    cached = attn_metadata.__dict__.get("_snv_spec_first", False)
    if cached is not False:
        return cached
    result = None
    masks = attn_metadata.spec_sequence_masks_cpu
    n_spec = attn_metadata.num_spec_decodes
    if (
        masks is not None
        and n_spec > 0
        and attn_metadata.num_prefills > 0
        and attn_metadata.num_decodes == 0
        and bool(masks[:n_spec].all())
        and not bool(masks[n_spec:].any())
    ):
        result = int(attn_metadata.num_spec_decode_tokens)
    attn_metadata.__dict__["_snv_spec_first"] = result
    return result


def inplace_gatherv(tp: Any, tensors: tuple, sizes: list[int]) -> bool:
    """`all_gatherv` of row blocks into the rows themselves.

    Each tensor's first `sum(sizes)` rows hold, in rank order, every rank's
    block of `sizes[r]` rows; this rank's block is filled in. The caller's
    `all_gatherv` of its block plus copy of the result over those rows ends
    with each block r equal to rank r's; here every rank issues, in one NCCL
    group and in the same order, the broadcasts PyNCCL's `all_gatherv`
    issues (block r from root r), sending from and receiving into the rows
    themselves (in place at the root), so the rows end the same without the
    staging copy, the output allocations and the copy-back. Returns False
    (nothing issued) unless every tensor's rows are contiguous and PyNCCL is
    up; the conditions are the same on every rank."""
    comm = getattr(getattr(tp, "device_communicator", None), "pynccl_comm", None)
    total = sum(sizes)
    if comm is None or comm.disabled or len(sizes) != tp.world_size or total <= 0:
        return False
    plans = []
    for t in tensors:
        rows = t[:total]
        if (
            rows.shape[0] != total
            or not rows.is_contiguous()
            or rows.device != comm.device
        ):
            return False
        row = rows[0].numel() if rows.dim() > 1 else 1
        plans.append((rows.data_ptr(), row, rows.element_size(), rows.dtype))
    from vllm.distributed.device_communicators.pynccl_wrapper import (
        buffer_type,
        cudaStream_t,
        ncclDataTypeEnum,
    )
    from vllm.utils.torch_utils import current_stream

    nccl, handle = comm.nccl, comm.comm
    stream = cudaStream_t(current_stream().cuda_stream)
    nccl.ncclGroupStart()
    try:
        for base, row, size, dtype in plans:
            dt = ncclDataTypeEnum.from_torch(dtype)
            offset = 0
            for root, n in enumerate(sizes):
                buf = buffer_type(base + offset * row * size)
                nccl.ncclBroadcast(buf, buf, n * row, dt, root, handle, stream)
                offset += n
    finally:
        nccl.ncclGroupEnd()
    return True


def metadata_cached(attn_metadata: Any, name: str, key: Any, make: Callable):
    """`make()` once per (metadata object, key); for step-constant tensors
    that every GDP layer of a KV-cache group would otherwise rebuild."""
    entry = attn_metadata.__dict__.get(name)
    if entry is not None and entry[0] is key:
        return entry[1]
    value = make()
    attn_metadata.__dict__[name] = (key, value)
    return value
