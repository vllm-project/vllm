# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bitwise output and complete convolution/recurrent cache checks for SM90 GDN."""
import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="Pinned Hopper GDN route",
)
def test_exact_gdn_prefill_keeps_serial_state_and_checkpoint_bits(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter, MambaPrefillCheckpointMetadata
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops import topopin_exact_recurrent as m
    run=m.fused_recurrent_gated_delta_rule_packed_varlen
    dec=m.fused_recurrent_gated_delta_rule_packed_decode
    H,HV,K,V=16,32,128,128; width=2*H*K+HV*V
    def it(x): return torch.tensor(x,dtype=torch.int32,device='cuda')
    def bits(x,y):
     assert x.shape==y.shape and x.dtype==y.dtype
     typ=torch.int32 if x.dtype==torch.float32 else torch.int16
     return (x.contiguous().view(typ)!=y.contiguous().view(typ)).sum().item()
    for n in (63,65,1023,1024,1025,16384,16385):
     torch.manual_seed(n)
     raw=torch.randn(n+1,width,device='cuda',dtype=torch.bfloat16)
     ga=torch.randn(n+1,HV,device='cuda',dtype=raw.dtype); gb=torch.randn_like(ga)
     A=torch.randn(HV,device='cuda')*.1-1
     bias=torch.randn(HV,device='cuda',dtype=raw.dtype)*.05
     W=torch.randn(width,3,device='cuda',dtype=raw.dtype)*.05
     c0=torch.randn(6,2,width,device='cuda',dtype=raw.dtype).transpose(1,2)
     s0=torch.randn(6,HV,V,K,device='cuda')*.025
     offset=min(64,n-1)
     def chunk(x,c,slot):
      return causal_conv1d_fn(x.transpose(0,1),W,None,activation='silu',conv_states=c,
       has_initial_state=torch.ones(1,device='cuda',dtype=torch.bool),cache_indices=it([slot]),
       query_start_loc=it([0,len(x)])).transpose(0,1)
     def recurrent(x,aa,bb,s,slot,prepared,scratch=None,offset=0):
      y=torch.empty((len(x),HV,V),device=x.device,dtype=x.dtype)
      run(mixed_qkv=x,a=aa,b=bb,A_log=A,dt_bias=bias,scale=K**-.5,initial_state=s,out=y,
       cu_seqlens=it([0,len(x)]),ssm_state_indices=it([slot]),use_qk_l2norm_in_kernel=True,
       allow_prepared=prepared,identity_token_order=True,checkpoint_scratch=scratch,
       ckpt_offsets=it([offset]) if scratch is not None else None,
       ckpt_state_indices=it([2]) if scratch is not None else None)
      return y
     def step(x,aa,bb,c,s,slot):
      z=causal_conv1d_update(x,c,W,None,'silu',conv_state_indices=it([slot]),out=torch.empty_like(x))
      y=torch.empty((1,1,HV,V),device=x.device,dtype=x.dtype)
      dec(mixed_qkv=z,a=aa,b=bb,A_log=A,dt_bias=bias,scale=K**-.5,initial_state=s,out=y,
        ssm_state_indices=it([slot]),use_qk_l2norm_in_kernel=True)
      return y.reshape(1,HV,V)
     for prepared in (False,True):
      c,s=c0.clone(),s0.clone()
      y0=step(raw[:1],ga[:1],gb[:1],c,s,1)
      scratch=torch.full_like(s[:3],-11.)
      y=recurrent(chunk(raw[1:],c,2),ga[1:],gb[1:],s,2,prepared,scratch,offset)
      assert bits(s[4],s0[4])==0 and bits(c[4],c0[4])==0
      cp=MambaPrefillCheckpointMetadata(it([0,offset]),it([0,4]),offsets=[0,offset],query_lens=[1,n])
      MambaPrefillCheckpointExporter().export(cp,raw_qkv=raw,conv_state=c,cu_seqlens=it([0,1,n+1]),
        recurrent_checkpoint=scratch,recurrent_state=s,recurrent_rows=it([1,2]))
      oracle_c,oracle_s=c0.clone(),s0.clone()
      o0=step(raw[:1],ga[:1],gb[:1],oracle_c,oracle_s,1)
      ox=recurrent(chunk(raw[1:1+offset],oracle_c,2),ga[1:1+offset],gb[1:1+offset],oracle_s,2,False)
      delta={'decode':bits(y0,o0),'prefix':bits(y[:offset],ox),'restored_conv':bits(c[4],oracle_c[2]),'restored_ssm':bits(s[4],oracle_s[2]),
             'untouched_conv':bits(c[[0,3,5]],c0[[0,3,5]]),'untouched_ssm':bits(s[[0,3,5]],s0[[0,3,5]]),
             'scratch_sentinels':bits(scratch[:2],torch.full_like(scratch[:2],-11.))}
      if n-offset==1:
       resumed=step(raw[1+offset:],ga[1+offset:],gb[1+offset:],c,s,4)
      else:
       resumed=recurrent(chunk(raw[1+offset:],c,4),ga[1+offset:],gb[1+offset:],s,4,False)
      delta.update(continuation=bits(y[offset:],resumed),final_conv=bits(c[2],c[4]),final_ssm=bits(s[2],s[4]))
      assert not any(delta.values()), (n, prepared, delta)
      if n <= 65:
       serial_c, serial_s = c0.clone(), s0.clone()
       serial = torch.cat([
           step(raw[i:i+1], ga[i:i+1], gb[i:i+1], serial_c, serial_s, 2)
           for i in range(1, n+1)
       ])
       assert bits(y, serial) == 0
       assert bits(c[2], serial_c[2]) == 0
       assert bits(s[2], serial_s[2]) == 0
       wrong = serial.clone()
       wrong.view(torch.int16).flatten()[0] ^= 1
       assert bits(y, wrong) == 1
