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
  wrapper's output, bit for bit, once per process; a difference raises).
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
# device -> (SM count, PDL support, the trtllm-gen decode entry point)
_DEVICE_INFO: dict[Any, tuple] = {}
# Whether this process's prebuilt SDSA FMHA launch has been checked against
# FlashInfer's call (SparseDecodeLauncher._check).
_FMHA_CHECKED = [False]
# Integer views of 1-, 2- and 4-byte elements, to compare outputs bit for bit.
_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32}


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    bits = _BITS[a.element_size()]
    return a.dtype == b.dtype and torch.equal(a.view(bits), b.view(bits))


def _host_may_wait() -> bool:
    """Whether the host may wait for the GPU here: outside a CUDA graph
    capture, with torch's sync debug mode off. vLLM's VLLM_GPU_SYNC_CHECK
    turns that mode on only inside the forwards it checks after warm-up."""
    return (
        not torch.cuda.is_current_stream_capturing()
        and torch.cuda.get_sync_debug_mode() == 0
    )


class SparseDecodeLauncher:
    """trtllm-gen token-sparse decode launches of one SDSA `converted_attention`
    call: FP8 [K | V] page-size-1 rows, one query token per request, separate
    K / V lists of `top_k` slots, BF16 output in place, no LSE, no sinks.

    `__call__(query, out, tables, lengths)` issues exactly the
    `trtllm_paged_attention_decode` call that FlashInfer v0.7.6.post1's
    `flashinfer.decode.trtllm_batch_decode_with_kv_cache(query, (keys, values),
    workspace, tables, lengths, top_k, bmm1_scale=..., bmm2_scale=..., out=out,
    backend="trtllm-gen", uses_shared_paged_kv_idx=False,
    multi_ctas_kv_counter_buffer=counters, sparse_top_k=top_k)` issues: the
    same kernel, the same arguments. Only the wrapper's per-call validation and
    argument assembly are skipped. The FlashInfer internals it reads are read
    when it is built, so a release that moves them fails there. The argument
    order is FlashInfer's own, so the process's first launch where the host
    may wait (outside a CUDA graph capture and the GPU sync check) runs
    FlashInfer's call too and compares the two outputs bit for bit: a
    difference raises.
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
        parts = zip(
            query.split(step), out.split(step), tables.split(step), lengths.split(step)
        )
        run, template = self.run_func, self._template
        for q, o, t, n in parts:
            if not _FMHA_CHECKED[0] and _host_may_wait():
                self._check(q, o, t, n)
                continue
            a = template.copy()
            a[0], a[2], a[7], a[8], a[16] = o, q, t, n, q.size(0)
            run(*a)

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

    def _check(self, query, out, tables, lengths) -> None:
        """FlashInfer's call into `out`, then the prebuilt argument list into
        a copy of `out` made before it; raise unless both are bit-identical."""
        mine = out.clone()  # rows the kernel does not write stay alike
        self._wrapper(query, out, tables, lengths)
        self.run_func(*self.args(query, mine, tables, lengths))
        if not _same_bits(out, mine):
            raise RuntimeError(
                "SDSA FMHA: the prebuilt trtllm-gen launch does not give "
                "FlashInfer's output bit for bit: its argument list no longer "
                "matches the installed FlashInfer"
            )
        _FMHA_CHECKED[0] = True
        logger.info(
            "mixed fast: prebuilt SDSA FMHA launch checked against FlashInfer's "
            "call: bit-identical"
        )

    def __call__(self, query, out, tables, lengths) -> None:
        if not _FMHA_CHECKED[0] and _host_may_wait():
            self._check(query, out, tables, lengths)
        else:
            self.run_func(*self.args(query, out, tables, lengths))


# ---------------------------------------------------------------------------
# GDP spec branch: CAKE MTP kernel launched without the wrapper's checks.
# ---------------------------------------------------------------------------


def _rows_share_slots(read: torch.Tensor, scatter: torch.Tensor) -> bool:
    """Whether two rows of a CAKE MTP call read or write the same state slot,
    as CUDA graph warm-up batches do (every row on slot 0). Rows that only
    read a shared slot are flagged too, though FlashInfer allows that; it
    only defers the check to a later call."""
    rows = torch.arange(read.shape[0], device=read.device)
    slots = torch.cat((read, scatter.flatten())).long()
    owners = torch.cat((rows, rows.repeat_interleave(scatter.shape[1])))
    live = slots >= 0
    slots, owners = slots[live], owners[live]
    return torch.stack((slots, owners)).unique(dim=1).shape[1] != slots.unique().numel()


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
    plus the alignment bits the wrapper tests on base addresses. The first
    call of a key builds that launch (an error there raises), and every call
    of the key makes it: the same kernel, the same arguments, as FlashInfer
    v0.7.6.post1's wrapper. Where the host may wait (outside a CUDA graph
    capture and the GPU sync check), that first call also runs the launch
    with no state writes into a copy of the output, then the wrapper's call
    (the one that counts), and raises unless both outputs are bit-identical.
    A key first seen inside a capture is captured through the wrapper, since
    building the launch loads the kernel's module. A first call whose rows
    share a state slot also runs the wrapper, eagerly, and builds no launch:
    FlashInfer's output is undefined there, so a later call of the key is
    checked. Calls outside the rules
    below go through the wrapper. The loader helpers are read when the
    launcher is built, so a FlashInfer release that moves them fails there.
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
        # The loader helpers _entry reads, read now so that a release that
        # moves them fails here rather than at the first call.
        for name in (
            "device_arch",
            "selected_module",
            "sm_count",
            "MODULES",
            "launch_grid",
            "load",
        ):
            getattr(cake_jit, name)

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
                # Building the launch loads the kernel's module: not inside
                # a capture.
                return self.wrapper(**kwargs)
            check = _host_may_wait()
            if check and _rows_share_slots(initial_state_indices, ssm_state_indices):
                # FlashInfer's call is undefined there (rows race on a slot),
                # so it cannot be checked against: check a later call.
                return self.wrapper(**kwargs)
            entry = self.entries[key] = self._entry(kwargs)
            if check:
                return self._checked_call(entry, kwargs)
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

    def _checked_call(self, entry, kwargs):
        """A key's first call where the host may wait: the launch with no
        state writes into a copy of the output, then the wrapper's call (the
        one that counts); raise unless both outputs are bit-identical."""
        output = kwargs["output"]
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
        # Read the pool, write nothing to it: the wrapper's call then reads
        # the same states.
        values["disable_state_update"] = 1
        values["use_ssm_state_indices"] = 0
        self._launch(entry, values, kwargs["q"].device.index)
        result = self.wrapper(**kwargs)
        if result[0] is not output or not _same_bits(output, mine):
            raise RuntimeError(
                "CAKE MTP: the prebuilt launch does not give FlashInfer's "
                "output bit for bit for a call signature: it no longer "
                "matches the installed FlashInfer"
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
