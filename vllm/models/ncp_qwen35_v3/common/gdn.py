# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream-routed Gated Delta Network layer for both text and concept clocks.

Purpose and Design
------------------
Each GDN layer inherits state shapes, recurrence kernels, and output gating
from ``QwenGatedDeltaNetAttention``. Unlike single-stream GDN, MUDD routes
three normalized input streams ``[3, rows, hidden]`` into the input
projections: stream 0 (query stream) drives decay parameters (``beta``,
``alpha``), output gate, and query; stream 1 drives key; stream 2 drives value.

After checkpoint loading, ``fold_absorbed()`` packs the weight blocks into
``[ba, gate, query, key, value]`` order in place so all three stream GEMMs write
directly into non-overlapping slices of a single ``[rows, total_width]`` buffer.
This places ``[query, key, value]`` adjacently with ``stride(-1) == 1``,
eliminating ``torch.cat((q, k, v))``, ``beta.contiguous()`` / ``alpha.contiguous()``
copies on pure decode and prefill, ``core_out`` zero-initialization, and the
separate output buffer of ``RMSNormGated`` (which updates ``core_out`` in place).

Public Classes
--------------
- ``NCPGatedDeltaNet(config, vllm_config, prefix="", concept_clock=False)``:
  - Interface:
    - ``fold_absorbed() -> None``: Packs ``in_proj_qkvz`` and ``in_proj_ba``
      into ``[ba, gate, query, key, value]`` order and caches wide norm weights.
    - ``get_attn_backend() -> type[AttentionBackend]``: Returns
      ``NCPConceptGDNBackend`` on the concept clock and the inherited text-clock
      GDN backend otherwise.
    - ``get_prefill_checkpoint_alignment() -> int | None``: Returns ``None`` on
      the concept clock, whose restated row lengths do not index text-token
      Mamba block tables, and the inherited alignment on the text clock.
    - ``forward(streams: torch.Tensor) -> torch.Tensor``: Takes
      ``[3, rows, hidden]`` normalized query/key/value streams and returns
      ``[rows, hidden]``.
"""

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
)
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    fused_post_conv_prep,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    layer_norm_fwd,
)
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from ..nvidia.concept_gdn import NCPConceptGDNBackend
from ..nvidia.ops.linear_kernels import (
    gated_rmsnorm_inplace,
    grouped_gdn_in_proj,
)
from .config import NCPQwen35V3Config
from .mudd import effective_gamma_loader

_NOCP_FI_WARMED = False


def _ncp_gdn_in_proj(
    streams: torch.Tensor,
    packed_w: torch.Tensor,
    w0_t: torch.Tensor,
    wk_t: torch.Tensor,
    wv_t: torch.Tensor,
    q_end: int,
    k_end: int,
    total_width: int,
) -> torch.Tensor:
    grouped = grouped_gdn_in_proj(
        streams, packed_w, q_end, k_end, total_width
    )
    if grouped is not None:
        return grouped
    rows = streams.shape[1]
    buf = streams.new_empty((rows, total_width))
    if rows > 0:
        torch.mm(streams[0], w0_t, out=buf[:, :q_end])
        torch.mm(streams[1], wk_t, out=buf[:, q_end:k_end])
        torch.mm(streams[2], wv_t, out=buf[:, k_end:])
    return buf


def _ncp_gdn_in_proj_fake(
    streams: torch.Tensor,
    packed_w: torch.Tensor,
    w0_t: torch.Tensor,
    wk_t: torch.Tensor,
    wv_t: torch.Tensor,
    q_end: int,
    k_end: int,
    total_width: int,
) -> torch.Tensor:
    return streams.new_empty((streams.shape[1], total_width))


direct_register_custom_op(
    op_name="ncp_gdn_in_proj",
    op_func=_ncp_gdn_in_proj,
    mutates_args=[],
    fake_impl=_ncp_gdn_in_proj_fake,
    dispatch_key=current_platform.dispatch_key,
    tags=(torch.Tag.flexible_layout,),
)


@eager_break_during_capture
def ncp_gdn_core_and_norm(
    buf: torch.Tensor,
    core_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    resolved = _resolve_layer_name(layer_name)
    forward_context: ForwardContext = get_forward_context()
    layer: NCPGatedDeltaNet = forward_context.no_compile_layers[resolved]
    mixed_qkv = buf[:, layer._gate_end :]
    attn_metadata_raw = forward_context.attn_metadata
    attn_metadata = (
        attn_metadata_raw.get(resolved)
        if isinstance(attn_metadata_raw, dict)
        else None
    )
    if attn_metadata is None:
        core_out.zero_()
        if not layer._prefill_kernels_warmed_up:
            layer._warmup_prefill_kernels(mixed_qkv.contiguous(), 0)
        global _NOCP_FI_WARMED
        if (
            not _NOCP_FI_WARMED
            and mixed_qkv.is_cuda
            and getattr(
                layer.chunk_gated_delta_rule, "gdn_prefill_backend", None
            )
            == "flashinfer"
        ):
            _NOCP_FI_WARMED = True
            try:
                from flashinfer.gdn_prefill import (
                    chunk_gated_delta_rule as chunk_gated_delta_rule_fi,
                )

                dev = mixed_qkv.device
                dt = mixed_qkv.dtype
                hk = layer.num_k_heads // layer.tp_size
                hv = layer.num_v_heads // layer.tp_size
                dk = layer.head_k_dim
                wq = torch.zeros((16, hk, dk), device=dev, dtype=dt)
                wg = torch.ones((16, hv), device=dev, dtype=torch.float32)
                wb = torch.zeros((16, hv), device=dev, dtype=torch.float32)
                ws = torch.zeros(
                    (1, hv, dk, dk), device=dev, dtype=torch.float32
                )
                wcu = torch.tensor([0, 16], device=dev, dtype=torch.int64)
                chunk_gated_delta_rule_fi(
                    q=wq,
                    k=wq,
                    v=torch.zeros((16, hv, dk), device=dev, dtype=dt),
                    g=wg,
                    beta=wb,
                    initial_state=ws,
                    output_final_state=True,
                    cu_seqlens=wcu,
                    use_qk_l2norm_in_kernel=False,
                    use_cp=False,
                    backend="flashinfer",
                )
            except Exception:
                pass
        return

    assert isinstance(attn_metadata, GDNAttentionMetadata)
    rows = core_out.shape[0]
    n = attn_metadata.num_actual_tokens
    if n < rows:
        core_out[n:].zero_()
    if n <= 0:
        return

    ba = buf[:, : layer._ba_width]
    b, a = layer.split_ba(ba)
    pure_packed_decode = (
        layer.enable_packed_recurrent_decode
        and attn_metadata.spec_sequence_masks is None
        and attn_metadata.num_prefills == 0
        and attn_metadata.num_decodes > 0
    )
    pure_prefill = (
        attn_metadata.spec_sequence_masks is None
        and attn_metadata.num_prefills > 0
        and attn_metadata.num_decodes == 0
    )
    if not (pure_packed_decode or pure_prefill):
        b = b.contiguous()
        a = a.contiguous()

    if (
        pure_prefill
        and attn_metadata.flashinfer_checkpoint_plan is None
        and getattr(layer.chunk_gated_delta_rule, "gdn_prefill_backend", None)
        == "flashinfer"
    ):
        layer._forward_pure_prefill_fi(
            mixed_qkv=mixed_qkv[:n],
            b=b[:n],
            a=a[:n],
            core_out_3d=core_out[:n].view(n, -1, layer.head_v_dim),
            attn_metadata=attn_metadata,
        )
    else:
        layer._forward_core(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            core_attn_out=core_out.view(rows, -1, layer.head_v_dim),
        )
    assert layer._norm_weight_wide is not None
    gate = buf[:n, layer._ba_width : layer._gate_end]
    if not (
        layer.norm.bias is None
        and layer.norm.norm_before_gate
        and layer.norm.activation in ("silu", "swish")
        and gated_rmsnorm_inplace(
            core_out[:n],
            gate,
            layer.norm.weight,
            layer.norm.eps,
            layer.head_v_dim,
        )
    ):
        layer_norm_fwd(
            core_out[:n],
            layer._norm_weight_wide,
            layer.norm.bias,
            layer.norm.eps,
            z=gate,
            out=core_out[:n],
            group_size=layer.head_v_dim,
            norm_before_gate=layer.norm.norm_before_gate,
            is_rms_norm=True,
            activation=layer.norm.activation,
        )


direct_register_custom_op(
    op_name="ncp_gdn_core_and_norm",
    op_func=ncp_gdn_core_and_norm,
    mutates_args=["core_out"],
)


class NCPGatedDeltaNet(QwenGatedDeltaNetAttention):
    def __init__(
        self,
        config: NCPQwen35V3Config,
        vllm_config: VllmConfig,
        prefix: str = "",
        concept_clock: bool = False,
    ) -> None:
        super().__init__(config=config, vllm_config=vllm_config, prefix=prefix)
        self.concept_clock = concept_clock
        self.norm.weight.weight_loader = effective_gamma_loader
        self.narrow = self.key_dim // self.tp_size
        self.wide = self.value_dim // self.tp_size
        self._ba_width = 0
        self._gate_end = 0
        self._q_end = 0
        self._k_end = 0
        self._total_width = 0
        self._w0_t: torch.Tensor | None = None
        self._wk_t: torch.Tensor | None = None
        self._wv_t: torch.Tensor | None = None
        self._out_bmm_t: torch.Tensor | None = None
        self._norm_weight_wide: torch.Tensor | None = None
        self._folded = False

        compilation = get_current_vllm_config().compilation_config
        if (
            compilation.splitting_ops is not None
            and "vllm::ncp_gdn_core_and_norm" not in compilation.splitting_ops
        ):
            compilation.splitting_ops.append("vllm::ncp_gdn_core_and_norm")

    def get_attn_backend(self):
        if self.concept_clock:
            return NCPConceptGDNBackend
        return super().get_attn_backend()

    def get_prefill_checkpoint_alignment(self) -> int | None:
        if self.concept_clock:
            return None
        return super().get_prefill_checkpoint_alignment()

    def fold_absorbed(self) -> None:
        if self._folded:
            return
        weight = self.in_proj_qkvz.weight.data
        ba = self.in_proj_ba.weight.data
        pair = 2 * self.narrow
        query_w, key_w = weight[:pair].split(self.narrow)
        value_w, gate_w = weight[pair:].split(self.wide)
        packed = torch.cat(
            (ba, gate_w, query_w, key_w, value_w), dim=0
        ).contiguous()
        self._ba_width = ba.shape[0]
        self._gate_end = self._ba_width + self.wide
        self._q_end = self._gate_end + self.narrow
        self._k_end = self._q_end + self.narrow
        self._total_width = self._k_end + self.wide
        self.in_proj_qkvz.weight.data = packed
        self.in_proj_ba.weight.data = packed.new_empty(0)
        w = self.in_proj_qkvz.weight
        self._w0_t = w[: self._q_end].t()
        self._wk_t = w[self._q_end : self._k_end].t()
        self._wv_t = w[self._k_end :].t()
        self._norm_weight_wide = self.norm.weight.data.repeat(
            self.num_v_heads // self.tp_size
        ).contiguous()
        if (
            self.tp_size == 1
            and hasattr(self.out_proj, "weight")
            and self.out_proj.weight.shape == (4096, 4096)
            and self.out_proj.weight.dtype == torch.bfloat16
            and getattr(self.out_proj, "bias", None) is None
        ):
            self._out_bmm_t = (
                self.out_proj.weight.data.contiguous()
                .reshape(2, 2048, 4096)
                .transpose(1, 2)
            )
        self._folded = True

    def _forward_pure_prefill_fi(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_out_3d: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ) -> None:
        from flashinfer.gdn_prefill import (
            chunk_gated_delta_rule as chunk_gated_delta_rule_fi,
        )

        self_kv_cache = self.kv_cache
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        conv_out = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            conv_weights,
            self.conv1d.bias,
            activation=self.activation,
            conv_states=conv_state,
            has_initial_state=attn_metadata.has_initial_state,
            cache_indices=attn_metadata.non_spec_state_indices_tensor,
            query_start_loc=attn_metadata.non_spec_query_start_loc,
            metadata=attn_metadata,
        ).transpose(0, 1)

        q, k, v, g_exp, beta = fused_post_conv_prep(
            conv_output=conv_out,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_k_heads=self.num_k_heads // self.tp_size,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            apply_l2norm=True,
            output_g_exp=True,
        )
        prefill_state_indices = attn_metadata.prefill_state_indices
        prefill_has_initial_state = attn_metadata.prefill_has_initial_state
        assert prefill_state_indices is not None
        assert prefill_has_initial_state is not None
        initial_state = ssm_state[prefill_state_indices]
        initial_state[~prefill_has_initial_state, ...] = 0
        fi_state = (
            initial_state
            if initial_state.dtype == torch.float32
            else initial_state.to(torch.float32)
        )
        cu_i64 = getattr(attn_metadata, "_ncp_cu_i64", None)
        if cu_i64 is None:
            assert attn_metadata.prefill_query_start_loc is not None
            cu_i64 = attn_metadata.prefill_query_start_loc.to(torch.int64)
            attn_metadata._ncp_cu_i64 = cu_i64  # type: ignore[attr-defined]
        num_prefill_seqs = max(1, int(prefill_state_indices.shape[0]))
        use_cp = (
            False
            if mixed_qkv.shape[0] <= 2048 * num_prefill_seqs
            else "auto"
        )
        _, final_state = chunk_gated_delta_rule_fi(
            q=q,
            k=k,
            v=v,
            g=g_exp,
            beta=beta,
            initial_state=fi_state,
            output_final_state=True,
            cu_seqlens=cu_i64,
            use_qk_l2norm_in_kernel=False,
            output=core_out_3d,
            use_cp=use_cp,
            backend="flashinfer",
        )
        ssm_state[prefill_state_indices] = final_state.to(ssm_state.dtype)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        if not self._folded:
            raise RuntimeError(
                f"{self.prefix} weights have not been folded; "
                "call fold_absorbed() after loading weights"
            )
        assert self._w0_t is not None
        assert self._wk_t is not None
        assert self._wv_t is not None
        buf = torch.ops.vllm.ncp_gdn_in_proj(
            streams,
            self.in_proj_qkvz.weight,
            self._w0_t,
            self._wk_t,
            self._wv_t,
            self._q_end,
            self._k_end,
            self._total_width,
        )
        core_out = streams.new_empty((streams.size(1), self.wide))
        torch.ops.vllm.ncp_gdn_core_and_norm(
            buf,
            core_out,
            layer_name=_encode_layer_name(self.prefix),
        )
        if self._out_bmm_t is not None:
            return torch.ops.vllm.ncp_bmm_linear(
                core_out, self.out_proj.weight, self._out_bmm_t, 2, 48
            )
        output, _ = self.out_proj(core_out)
        return output
