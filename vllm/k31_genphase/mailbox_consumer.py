"""Consume a T3B mailbox before the next attention, once per producer."""
import torch
from . import ROWS
from .attn_res_1cta_v2 import run_attn_res_1cta_mailbox

def consume(layer, mailbox, prefix, blocks, quant):
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation, get_input_quant_key
    n=layer.prev_valid_blocks
    m=prefix.shape[0]
    assert layer.use_attn_res and not layer.is_block_write_layer and 1<=n<=8
    assert prefix.shape==mailbox.shape==(m,7168) and m in ROWS
    assert blocks.ndim==3 and blocks.is_contiguous() and blocks.dtype==torch.bfloat16 and blocks.is_cuda
    snapshots=blocks[:,:n].transpose(0,1)
    assert snapshots.shape==(n,m,7168)
    w=[p.weight.reshape(-1) for p in (layer.self_attention_res_proj,layer.self_attention_res_norm,layer.input_layernorm)]
    assert all(v.numel()==7168 for v in w)
    assert all(v.is_contiguous() and v.dtype==torch.bfloat16 and v.is_cuda for v in (prefix,mailbox,*w))
    mx=None
    if quant:
        q=torch.empty_like(prefix,dtype=torch.float8_e4m3fn)
        sfb=(m+127)//128
        sf=prefix.new_empty(sfb*128*224,dtype=torch.uint8)
        mx=(q,sf,sfb)
    updated,out=run_attn_res_1cta_mailbox(prefix,mailbox,snapshots,*w,
        float(layer.self_attention_res_norm.variance_epsilon),float(layer.input_layernorm.variance_epsilon),
        mx_out=mx,use_pdl=False)
    if not quant:return out,updated,None
    return updated,updated,QuantizedActivation(data=q,scale=sf,orig_dtype=prefix.dtype,
        orig_shape=prefix.shape,quant_key=get_input_quant_key(layer.self_attn.in_proj_qkvgfab))
