"""Isolated experimental TopoPin adapter for pinned f177 eager Qwen GDN."""
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from .topopin_exact_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode as exact_decode,
    fused_recurrent_gated_delta_rule_packed_varlen as exact_prefill,
)

def layout(m):
    d, p = m.num_decodes, m.num_prefills
    n = m.num_actual_tokens
    if (m.spec_sequence_masks is not None or m.num_spec_decodes or d != m.num_decode_tokens
        or n <= 0 or d + p <= 0):
        raise RuntimeError("unsupported TopoPin eager metadata")
    slots=m.non_spec_state_indices_tensor
    cu=m.non_spec_query_start_loc
    if slots is None or cu is None or slots.numel() != d+p or cu.numel() != d+p+1:
        raise RuntimeError("unsupported TopoPin metadata slot/row mismatch")
    if d and p and not m.convolve_decodes_separately:
        raise RuntimeError("Topopin mixed conv must separate decode and prefill")
    if p and (m.prefill_state_indices is None or m.prefill_has_initial_state is None
              or m.prefill_query_start_loc is None or m.prefill_state_indices.numel()!=p
              or m.prefill_has_initial_state.numel()!=p or m.prefill_query_start_loc.numel()!=p+1):
        raise RuntimeError("unsupported TopoPin prefill row mapping")
    cp=m.checkpoint
    if cp is not None:
        if not p or cp.offsets is None or cp.query_lens is None or (
            cp.checkpoint_offsets.numel()!=d+p or cp.state_indices.numel()!=d+p or
            len(cp.offsets)!=d+p or len(cp.query_lens)!=d+p or any(cp.offsets[:d])
        ):
            raise RuntimeError("unsupported TopoPin checkpoint row mapping")
    return d,p,n,slots,cu

def forward(layer,m,raw,a,b,out,conv,state):
    d,p,n,slots,cu=layout(m)
    if (raw.dtype!=torch.bfloat16 or a.dtype!=raw.dtype or b.dtype!=raw.dtype
        or out.dtype!=raw.dtype or state.dtype!=torch.float32 or
        state.shape[-3:]!=(32,128,128) or state.stride()[1:]!=(16384,128,1)
        or raw.shape[1]!=8192 or tuple(conv.shape[-2:])!=(8192,layer.conv_kernel_size-1)):
        raise RuntimeError("unsupported TopoPin pinned Hopper geometry/dtype/layout")
    raw,a,b,out=raw[:n],a[:n],b[:n],out[:n]
    w=layer.conv1d.weight.view(layer.conv1d.weight.size(0),layer.conv1d.weight.size(2))
    # Preflight checkpoint shape/order before mutating either cache.
    cp=m.checkpoint
    if cp is not None and any(o and not layer.conv_kernel_size-1<=o<=L
                             for o,L in zip(cp.offsets,cp.query_lens)):
        raise RuntimeError("invalid TopoPin checkpoint offset")
    if d:
        post=causal_conv1d_update(raw[:d],conv,w,layer.conv1d.bias,layer.activation,
            conv_state_indices=slots[:d],out=torch.empty_like(raw[:d]))
        exact_decode(mixed_qkv=post,a=a[:d],b=b[:d],A_log=layer.A_log,dt_bias=layer.dt_bias,
            scale=layer.head_k_dim**-.5,initial_state=state,out=out[:d].unsqueeze(1),
            ssm_state_indices=slots[:d],use_qk_l2norm_in_kernel=True)
    if not p:
        return
    post=causal_conv1d_fn(raw[d:].transpose(0,1),w,layer.conv1d.bias,
        conv_states=conv,has_initial_state=m.prefill_has_initial_state,
        cache_indices=m.prefill_state_indices,query_start_loc=m.prefill_query_start_loc,
        activation=layer.activation,metadata=m).transpose(0,1)
    scratch=rows=offsets=ids=None
    if cp is not None:
        scratch=torch.empty((d+p+1,*state.shape[1:]),dtype=state.dtype,device=state.device)
        rows=torch.arange(1,d+p+1,dtype=torch.int32,device=state.device)
        offsets=cp.checkpoint_offsets[d:]
        ids=rows[d:]
    exact_prefill(mixed_qkv=post,a=a[d:],b=b[d:],A_log=layer.A_log,dt_bias=layer.dt_bias,
        scale=layer.head_k_dim**-.5,initial_state=state,out=out[d:],
        ssm_state_indices=m.prefill_state_indices,cu_seqlens=m.prefill_query_start_loc,
        has_initial_state=m.prefill_has_initial_state,use_qk_l2norm_in_kernel=True,
        identity_token_order=True,checkpoint_scratch=scratch,ckpt_offsets=offsets,
        ckpt_state_indices=ids,allow_prepared=layer._topopin_exact_mode=='prepared')
    if cp is not None:
        MambaPrefillCheckpointExporter(state_len=layer.conv_kernel_size-1).export(
           cp,raw_qkv=raw,conv_state=conv,cu_seqlens=cu,recurrent_checkpoint=scratch,
           recurrent_state=state,recurrent_rows=rows)
