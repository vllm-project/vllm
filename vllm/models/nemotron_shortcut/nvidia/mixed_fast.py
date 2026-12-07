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
  once per layer call instead of once per launch (checked against the wrapper
  on the first launch of the process; any mismatch falls back to the wrapper).
  The row blocks of a partitioned call run as one launch where FlashInfer
  offers trtllm_fmha_set_config_batch.
* GDP prefill gates (decay -> g, b -> beta) in one Triton kernel that replays
  PyTorch's eager per-op rounding (`gdp_gates`); the key and query rows
  L2-normalised in one `l2norm_fwd` launch over one buffer; the state
  gather / zero-fill / scatter as the ATen ops Python indexing dispatches to,
  without the indexing parser.
* GDP decode (CAKE MTP): the kernel launched with a prebuilt argument list and
  TVM-FFI's stream set from the raw current stream (`CakeMtpLauncher`).
* SDSA indexer: prefill selections exchanged by in-place NCCL broadcasts into
  their rows (`inplace_gatherv`).
* Triton: repeated launches of a kernel with an equal argument key skip the
  binder, the cache-key build and the launcher's per-pointer checks
  (`install_triton_fast_launch`); the model's constructor installs it, so it
  covers every Triton launch of the process.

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
_FMHA_CHECK: dict[str, Any] = {"state": None}  # None: unchecked, True/False
# device -> (SM count, PDL support, the trtllm-gen decode entry point)
_DEVICE_INFO: dict[Any, tuple] = {}

# The row blocks of a partitioned SDSA FMHA call run as ONE launch whose kernel
# and CTA grid are those of a single block (FlashInfer's
# trtllm_fmha_set_config_batch), so every row gets the same kernel, KV split and
# reduction as before: bit-identical, fewer launches. Without that FlashInfer
# entry point (fmha_config_setter() is None) the blocks keep their own launches.
_CFG_SETTER: dict[str, Any] = {}


def fmha_config_setter() -> Callable[[int], None] | None:
    """FlashInfer's per-thread "configure as N requests" setter, or None."""
    if "fn" not in _CFG_SETTER:
        import flashinfer.decode as fdec

        fn = getattr(
            fdec.get_trtllm_gen_fmha_module(), "trtllm_fmha_set_config_batch", None
        )
        if fn is None:
            logger.info(
                "SDSA decode: this FlashInfer has no trtllm_fmha_set_config_batch; "
                "the FMHA row blocks keep their own launches"
            )
        else:
            logger.info("one-launch FMHA: SDSA FMHA row blocks as one launch")
        _CFG_SETTER["fn"] = fn
    return _CFG_SETTER["fn"]


def one_launch_split(n: int, step: int) -> int:
    """Rows covered by the one-launch part (whole blocks of `step`), 0 if the
    feature is off or there is at most one block."""
    if step <= 0 or n <= step or fmha_config_setter() is None:
        return 0
    return n - n % step


def _same_arg(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return a is b
    return type(a) is type(b) and a == b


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
    argument assembly are skipped. The first launch of the process goes through
    the wrapper and is compared with this argument list; on any difference the
    wrapper is used from then on.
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
        full = one_launch_split(query.size(0), step)
        if full and state is not None:
            # Whole blocks: one launch configured as one block; then the
            # remainder (if any) exactly as the loop launches it.
            setter = fmha_config_setter()
            assert setter is not None  # one_launch_split is 0 without it
            setter(step)
            try:
                if state:
                    a = self._template.copy()
                    a[0], a[2], a[7], a[8], a[16] = (
                        out[:full],
                        query[:full],
                        tables[:full],
                        lengths[:full],
                        full,
                    )
                    self.run_func(*a)
                else:
                    self(query[:full], out[:full], tables[:full], lengths[:full])
            finally:
                setter(0)
            if full < query.size(0):
                self.launch_all(
                    query[full:], out[full:], tables[full:], lengths[full:], step
                )
            return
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
        """The process's first launch: through the wrapper, recording the
        arguments it hands the kernel, then compared with ours."""
        fdec = self.fdec
        real_get = fdec.get_trtllm_gen_fmha_module
        recorded: list = []

        class _Recorder:
            def __init__(self, module):
                self._module = module

            def __getattr__(self, name):
                attr = getattr(self._module, name)
                if name != "trtllm_paged_attention_decode":
                    return attr

                def run(*args):
                    recorded.append(args)
                    return attr(*args)

                return run

        fdec.get_trtllm_gen_fmha_module = lambda: _Recorder(real_get())
        try:
            self._wrapper(query, out, tables, lengths)
        finally:
            fdec.get_trtllm_gen_fmha_module = real_get
        ours = self.args(query, out, tables, lengths)
        ok = len(recorded) == 1 and len(recorded[0]) == len(ours)
        bad = []
        if ok:
            bad = [
                i
                for i, (a, b) in enumerate(zip(recorded[0], ours))
                if not _same_arg(a, b)
            ]
            ok = not bad
        _FMHA_CHECK["state"] = ok
        if ok:
            logger.info(
                "mixed fast: direct SDSA FMHA launches match the FlashInfer "
                "wrapper's arguments (%d args); using them",
                len(ours),
            )
        else:
            logger.warning(
                "mixed fast: direct SDSA FMHA launch arguments differ from "
                "the wrapper's (calls %d, mismatching positions %s); falling back "
                "to the wrapper",
                len(recorded),
                bad,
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


def _tensor_desc(t: torch.Tensor) -> tuple:
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and _tensor_desc(a) == _tensor_desc(b)
        )
    return type(a) is type(b) and a == b


class CakeMtpLauncher:
    """Drop-in for `flashinfer.cake_gdp.cake_gated_delta_product_mtp` as the
    GDP spec branch calls it (keyword arguments; BF16 activations, FP32
    A_log / dt_bias, int32 slot indices, a BF16 output buffer, per-token
    scatter slots, state updates on).

    The wrapper validates every input and, for such inputs, passes them on
    unchanged (q / k / v / a / b / output / indices / A_log / dt_bias are used
    as given; k, v, b flattened over (T, householder)) to
    `cake_jit.run_module(name, values, batch=B, heads=HV, device_index)`,
    which orders them by the module's argument plan and calls its FFI entry
    under `tvm_ffi.use_torch_stream()`. This launcher keys a call on
    everything those checks and the module choice read (shapes, strides,
    dtypes, device, use_qk_l2norm) plus the alignment bits the wrapper tests
    on base addresses; the first call of a key goes through the wrapper with
    `run_module` recorded, and the key's entry is kept only if this
    launcher's values for that call equal the recorded ones (tensors by
    address, shape, strides, dtype). Later calls of the key build the same
    values and arguments and call the same FFI entry: the same kernel, the
    same arguments. Any other call goes through the wrapper.
    """

    def __init__(self) -> None:
        import tvm_ffi
        from flashinfer import cake_gdp
        from flashinfer.cake_gdp_backend import cake_jit

        self.wrapper = cake_gdp.cake_gated_delta_product_mtp
        self.loader = cake_jit
        self.use_torch_stream = tvm_ffi.use_torch_stream
        # What use_torch_stream() does around the call
        # (set TVM-FFI's CUDA stream of the current device to torch's current
        # stream, restore it after), from the raw current-stream handle.
        self.env_set_stream = tvm_ffi.core._env_set_current_stream
        self.cuda_dl_type = tvm_ffi.device("cuda", 0).dlpack_device_type()
        self.raw_stream = torch._C._cuda_getCurrentRawStream
        self.entries: dict[tuple, Any] = {}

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
        bf16 = torch.bfloat16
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
        fn, plan, grid = entry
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
        args = [grid[x] if is_grid else values[x] for is_grid, x in plan]
        # q is on the current device (checked above): torch's current
        # stream there is torch.cuda.current_stream().cuda_stream.
        dev, set_stream = q.device.index, self.env_set_stream
        prev = set_stream(self.cuda_dl_type, dev, self.raw_stream(dev))
        try:
            fn(*args)
        finally:
            set_stream(self.cuda_dl_type, dev, prev)
        return output, initial_state

    def _checked(self, key, kwargs):
        loader = self.loader
        real = loader.run_module
        recorded: list = []

        def recorder(name, values, **kw):
            recorded.append((name, dict(values), kw))
            return real(name, values, **kw)

        loader.run_module = recorder
        try:
            result = self.wrapper(**kwargs)
        finally:
            loader.run_module = real
        entry = False
        try:
            if len(recorded) == 1 and result[0] is kwargs["output"]:
                name, rec_values, kw = recorded[0]
                ours = self._values(
                    kwargs["q"],
                    kwargs["k"],
                    kwargs["v"],
                    kwargs["initial_state"],
                    kwargs["A_log"],
                    kwargs["a"],
                    kwargs["dt_bias"],
                    kwargs["b"],
                    kwargs["output"],
                    kwargs["initial_state_indices"],
                    kwargs["ssm_state_indices"],
                )
                # k and v are not viewable over (T, householder), so both
                # flattens copy: compare those copies by layout; everything
                # else by address too.
                copies = ("k", "v", "b")
                same = set(kw) == {"batch", "heads", "device_index"} and set(
                    ours
                ) == set(rec_values)
                for n in ours if same else ():
                    x, y = ours[n], rec_values[n]
                    if n in copies and isinstance(x, torch.Tensor):
                        same = isinstance(y, torch.Tensor) and (
                            _tensor_desc(x)[1:] == _tensor_desc(y)[1:]
                        )
                    else:
                        same = _same_value(x, y)
                    if not same:
                        break
                if same:
                    record = loader.MODULES[name]
                    grid = loader.launch_grid(record, kw["batch"], kw["heads"])
                    grid_values = {
                        "grid_x": grid[0],
                        "grid_y": grid[1],
                        "grid_z": grid[2],
                    }
                    logical = record["logical"]
                    plan = []
                    for kind, k in record["arg_plan"]:
                        if kind == "grid":
                            plan.append((True, k))
                        else:
                            plan.append((False, logical[k]))
                    module = loader.load(name, loader.device_arch(kw["device_index"]))
                    fn = getattr(module, record["ffi_entry"])
                    entry = (fn, plan, grid_values)  # type: ignore[assignment]
        except Exception:
            entry = False
        self.entries[key] = entry
        if not entry:
            logger.warning_once(
                "mixed fast: CAKE MTP direct launch rejected for a call "
                "signature (wrapper used for it)"
            )
        return result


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


# ---------------------------------------------------------------------------
# Triton launches: a per-call-site cache of the compiled kernel, keyed by
# everything Triton specializes a launch on.
# ---------------------------------------------------------------------------
class _Unsupported(Exception):
    pass


_I32_MIN, _I32_MAX, _U64_MIN = -(2**31), 2**31 - 1, 2**63
# Launch replay (launch_replay.py): while a list, the cached launch path
# appends each raw launch it makes (or None for any other launch path).
LAUNCH_RECORDER: list | None = None
_Tensor = torch.Tensor


def _triton_arg_key(value: Any, constexpr: bool) -> Any:
    """A key that determines Triton's specialization of one argument (finer
    than Triton's own: equal keys imply equal specializations)."""
    if constexpr:
        hash(value)  # unhashable constexprs are not keyed: slow path
        return ("c", type(value), value)
    if isinstance(value, _Tensor):
        # dtype and 16-byte alignment (Triton's "D" pointer attribute); a CPU
        # tensor (which Triton's launcher rejects) keys apart.
        return (value.dtype, value.data_ptr() % 16 == 0, value.is_cuda)
    if value is None:
        return None
    t = type(value)
    if t is bool:
        return ("b", value)
    if t is int:
        # == 1 (constexpr), % 16 (divisibility), i32 / i64 / u64 range
        return (
            "i",
            value == 1,
            value % 16 == 0,
            _I32_MIN <= value <= _I32_MAX,
            value >= _U64_MIN,
        )
    if t is float:
        return ("f",)
    raise _Unsupported


def install_triton_fast_launch() -> bool:
    """Patch `JITFunction.run` with a launch path that skips the binder,
    the cache-key build and the launch-hook plumbing on repeated launches.

    The first launch of a (kernel, device, argument key) goes through
    Triton's own `run`; the entry is kept only if Triton's binder, run on
    the same arguments, yields the same bound arguments and Triton's kernel
    cache maps its key to the kernel that launched. Later launches with an
    equal key reuse that kernel and hand its launcher the same argument list
    (signature order, defaults filled) Triton would. Launch hooks, pre-run
    hooks, warmup and unsupported argument types (tuples,
    tensor descriptors, ...) always take Triton's path. A callable grid is
    called once per launch on the bound arguments, as Triton calls it.
    """
    try:
        from triton import knobs
        from triton.runtime.driver import driver
        from triton.runtime.jit import JITFunction, compute_cache_key
    except ImportError:
        return False
    if getattr(JITFunction.run, "__snv_fast__", False):
        return True
    orig_run = JITFunction.run
    empty = object()

    def bind_full(self, args, kwargs, params):
        full = list(args)
        for p in params[len(args) :]:
            v = kwargs.get(p.name, empty)
            if v is empty:
                v = p.default
                if v is p._param.empty:
                    raise _Unsupported
            full.append(v)
        return full

    def make_entry(self, device, args, kwargs, kernel):
        """Check that Triton itself would launch `kernel` with our list."""
        params = self.params
        if len(args) > len(params):
            raise _Unsupported
        full = bind_full(self, args, kwargs, params)
        kernel_cache, kernel_key_cache, _, _, binder = self.device_caches[device]
        kw = dict(kwargs)
        kw["debug"] = kw.get("debug", self.debug) or knobs.runtime.debug
        kw["instrumentation_mode"] = knobs.compilation.instrumentation_mode
        bound, specialization, options = binder(*args, **kw)
        key = compute_cache_key(kernel_key_cache, specialization, options)
        values = list(bound.values())
        same = len(values) == len(full) and all(
            a is b
            or (type(a) is type(b) and not isinstance(a, torch.Tensor) and a == b)
            for a, b in zip(values, full)
        )
        if not same or kernel_cache.get(key) is not kernel:
            raise _Unsupported
        return (
            kernel.run,
            kernel.function,
            kernel.packed_metadata,
            kernel,
            raw_plan(kernel, full),
        )

    def raw_plan(kernel, full):
        """Raw Triton launches: what CudaLauncher.__call__ passes the C
        launcher when the kernel needs no global / profile scratch (both
        None then), or None to keep calling the CudaLauncher. Tensor
        arguments are pointer parameters (Triton specializes every tensor as
        one); they are passed as their data_ptr(), which the C launcher takes
        as the pointer unchanged, instead of the tensor, for which it calls
        data_ptr() and cuPointerGetAttribute(DEVICE_POINTER). Only kept if,
        for this first launch's tensors, that attribute is the address
        itself (device memory and UVA mappings)."""
        try:
            from triton.runtime import _allocation

            run = kernel.run
            if (
                type(run).__name__ != "CudaLauncher"
                or run.global_scratch_size
                or run.profile_scratch_size
                or getattr(run, "gsan_enabled", False)
                or _allocation.has_profile_allocator()
                or run.launch is not driver.active.utils.launch
            ):
                return None
            from cuda.bindings import driver as cu

            ptr_pos = tuple(i for i, v in enumerate(full) if isinstance(v, _Tensor))
            for i in ptr_pos:
                ptr = full[i].data_ptr()
                if ptr == 0:
                    continue
                err, dev = cu.cuPointerGetAttribute(
                    cu.CUpointer_attribute.CU_POINTER_ATTRIBUTE_DEVICE_POINTER, ptr
                )
                if err != cu.CUresult.CUDA_SUCCESS or int(dev) != ptr:
                    return None
            return (
                run.launch,
                bool(run.launch_cooperative_grid),
                bool(run.launch_pdl),
                run.arg_annotations,
                run.kernel_signature,
                ptr_pos,
            )
        except Exception:
            return None

    def hooks_active() -> bool:
        rt = knobs.runtime
        for hook in (rt.launch_enter_hook, rt.launch_exit_hook):
            if hook is not None and getattr(hook, "calls", True):
                return True
        return rt.add_stages_inspection_hook is not None

    def v2_state(self):
        params = self.params
        names = {}
        defaults = []
        for i, p in enumerate(params):
            names[p.name] = (i, p.is_constexpr)
            d = p.default
            defaults.append(empty if d is p._param.empty else d)
        st = ({}, tuple(p.is_constexpr for p in params), names, defaults)  # type: ignore[var-annotated]
        self.__dict__["_snv_v2"] = st
        return st

    def fast_run(self, *args, grid, warmup, **kwargs):
        """The cached launch: the bound list first (the positional
        arguments, then keyword parameters and defaults), then one pass over
        it for the key and the pointer values. The key holds, per parameter,
        what _triton_arg_key holds (constexpr type and value; tensor
        dtype, 16-byte alignment and device kind; integer classes; None; bool
        value; float), flat, plus the launch options by name: equal keys imply
        equal bound lists up to tensor addresses of equal alignment, i.e. the
        kernel and launch arguments Triton itself would use."""
        if warmup or getattr(self, "pre_run_hooks", None) or hooks_active():
            if LAUNCH_RECORDER is not None:
                LAUNCH_RECORDER.append(None)
            return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        st = self.__dict__.get("_snv_v2")
        if st is None:
            st = v2_state(self)
        cache, cflags, names, defaults = st
        n = len(args)
        if n > len(cflags):
            if LAUNCH_RECORDER is not None:
                LAUNCH_RECORDER.append(None)
            return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        full = list(args)
        full.extend(defaults[n:])
        key = []  # type: ignore[var-annotated]
        push = key.append
        try:
            for k, v in kwargs.items():
                info = names.get(k)
                if info is None:
                    # launch option (num_warps, ...): keyed by name and value
                    push(k)
                    push(v)
                else:
                    i = info[0]
                    if i < n:
                        raise _Unsupported  # bound twice: Triton's error path
                    full[i] = v
            vals = full.copy()
            for i, (a, c) in enumerate(zip(full, cflags)):
                if a is empty:
                    raise _Unsupported  # missing argument: Triton's error path
                t = type(a)
                if c:
                    push(t)
                    push(a)
                elif t is _Tensor:
                    ptr = a.data_ptr()
                    push(a.dtype)
                    push(ptr % 16 == 0)
                    push(a.is_cuda)
                    vals[i] = ptr
                elif a is None:
                    push(None)
                elif t is int:
                    push(
                        (
                            "i",
                            a == 1,
                            a % 16 == 0,
                            _I32_MIN <= a <= _I32_MAX,
                            a >= _U64_MIN,
                        )
                    )
                else:
                    push(_triton_arg_key(a, False))
            device = driver.active.get_current_device()
            push(device)
            key = tuple(key)  # type: ignore[assignment]
            entry = cache.get(key)
        except (_Unsupported, TypeError):
            if LAUNCH_RECORDER is not None:
                LAUNCH_RECORDER.append(None)
            return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        if entry is None:
            if LAUNCH_RECORDER is not None:
                LAUNCH_RECORDER.append(None)
            kernel = orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
            if key not in cache and kernel is not None:
                try:
                    cache[key] = make_entry(self, device, args, kwargs, kernel)
                except (_Unsupported, Exception):
                    cache[key] = False
            return kernel
        if entry is False:
            if LAUNCH_RECORDER is not None:
                LAUNCH_RECORDER.append(None)
            return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        run, function, packed, kernel, raw = entry
        if callable(grid):
            # As Triton: the grid function sees the bound arguments by name
            # (it may have side effects, so it runs once, here).
            grid = grid(dict(zip(self.arg_names, full)))
        stream = driver.active.get_current_stream(device)
        g = len(grid)
        if raw is not None:
            launch, coop, pdl, annotations, signature, ptr_pos = raw
            gx, gy, gz = grid[0], grid[1] if g > 1 else 1, grid[2] if g > 2 else 1
            try:
                launch(
                    gx,
                    gy,
                    gz,
                    stream,
                    function,
                    coop,
                    pdl,
                    packed,
                    None,
                    None,
                    None,
                    None,
                    None,
                    annotations,
                    signature,
                    tuple(vals),
                )
            except TypeError:
                # A Triton whose C launcher takes other arguments (rejected
                # while parsing them, before any launch): this entry keeps
                # the CudaLauncher from now on.
                cache[key] = (run, function, packed, kernel, None)
            else:
                if LAUNCH_RECORDER is not None:
                    LAUNCH_RECORDER.append(
                        (
                            launch,
                            gx,
                            gy,
                            gz,
                            stream,
                            function,
                            coop,
                            pdl,
                            packed,
                            annotations,
                            signature,
                            vals,
                            ptr_pos,
                        )
                    )
                return kernel
        if LAUNCH_RECORDER is not None:
            LAUNCH_RECORDER.append(None)
        run(
            grid[0],
            grid[1] if g > 1 else 1,
            grid[2] if g > 2 else 1,
            stream,
            function,
            packed,
            None,
            None,
            None,
            *full,
        )
        return kernel

    # Typed as Any: the marker and the original are set as function attributes.
    patched: Any = fast_run
    patched.__snv_fast__ = True
    patched.__wrapped__ = orig_run
    JITFunction.run = patched
    return True


def maybe_install_triton_fast_launch() -> None:
    """Called by the model's constructor. The patch then covers every Triton
    launch in that process (the cache is per kernel and checks each entry
    against Triton's own binder on its first launch)."""
    if install_triton_fast_launch():
        logger.info_once("Triton launch cache installed")
