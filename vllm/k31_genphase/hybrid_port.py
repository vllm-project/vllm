"""Hybrid TP8 DCP8 adapter (EP32, EP48, EP64). One owner-local bucket shared by all 92 layers."""
import torch
from . import dep_nvfp4_megamoe as api
from .routed import Routed


class OwnerPath:
    def __init__(self, m, ws, unit, eplb):
        self.m = m
        self.eplb = eplb
        self.unit = unit
        self.cap = ws.chunk_tokens
        act=m.experts.activation
        if (act.name,act.alpha,act.beta) != ("situ",4.0,25.0):
            raise RuntimeError("unsupported activation")
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        if not isinstance(m.routed_expert_up_proj.quant_method, UnquantizedLinearMethod):
            raise RuntimeError("requires BF16 up projection")
        norm=m.routed_expert_norm
        self.gamma=norm.weight
        self.eps=norm.variance_epsilon
        if self.gamma.dtype != torch.bfloat16 or self.gamma.shape != (3584,):
            raise RuntimeError("unsupported routed RMSNorm")
        if (m.num_expert_group, m.topk_group, m.routed_scaling_factor, m.moe_router_activation_func) != (
            1, 1, 1.0, "sigmoid") or not m.moe_renormalize or m.experts.top_k != 16:
            raise RuntimeError("unsupported router")
        self.routed = Routed(m.experts, ws, api)

    def __call__(self, x, *, after_gp):
        from . import helix_head_dsmem_push_gemm as h
        assert x.shape==(8*self.cap,7168) and x.dtype==torch.bfloat16 and x.is_contiguous()
        b=self.routed.ws.buckets[0]
        h.run_head_dsmem_push(x.detach(),self.w576,self.dummy,self.head_ws,self.tactic,use_pdl=True,pdl_in_epilog=self.epi)
        h.run_zero_p1_stage_4w(self.head_ws,self.bias,1.0,b,x.shape[0],row_offset=self.head_ws.rank*self.cap,early_pdl=True,
            eplb_state=self.m.experts.eplb_state if self.eplb else None)
        return api.run_bucket(self.routed.ws,b,**self.routed.weights,
            weight_cache=self.routed.cache,num_tokens=self.cap,
            rms_weight=self.gamma,rms_eps=self.eps,
            t3b_lat_mc=self.tail._lat_mc[self.slot],t3b_tp_rank=self.tail.tp_rank,post_genphase_cb=after_gp)


@torch.no_grad()
def bind(runtime, modules, pc, ring):
    from vllm.distributed import get_ep_group
    ep = get_ep_group()
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.hybrid import _GP_LAYOUTS, _gp_dynamic, _gp_static
    if pc is None or (runtime.tp,runtime.dcp,len(modules)) != (8,8,92) or (
        runtime.q not in (6,8)) or (
        pc.data_parallel_size not in _GP_LAYOUTS or ep.world_size != 8*pc.data_parallel_size):
        raise RuntimeError("expected hybrid EP32, EP48 or EP64 TP8 DCP8 k5 or k7")
    eplb = _gp_dynamic(pc)
    if not (eplb or _gp_static(pc)):
        raise RuntimeError("unsupported expert placement")
    # Under a static placement the logical expert ids are the physical ids of the
    # primary copies; redundant slots stay idle.
    local = _GP_LAYOUTS[pc.data_parallel_size]
    if any(m.moe.experts.num_local_experts != local for m in modules.values()):
        raise RuntimeError("unexpected physical experts per rank")
    cap = max(runtime.wide)//8
    if 8*cap != max(runtime.wide) or api.weight_2d_kw(3584, 3072) != 512:
        raise RuntimeError("mismatched cap and GenPhase layout")
    ws=api.build_nvfp4_megamoe_workspace(ep.device_group,ep.rank_in_group,ep.world_size,local,
                                        3584,3072,16,cap,runtime.device,rungs=[cap])
    if len(ws.buckets)!=1 or not api._is_genphase_kernel(ws.buckets[0].kernel):
        raise RuntimeError("expected GenPhase")
    if not api.fused_rmsnorm_enabled():
        raise RuntimeError("missing GenPhase fused residual norm")
    unit=torch.ones(1,device=runtime.device,dtype=torch.float32)
    from .tail64 import Tail
    if list(modules)!=list(range(1,93)):
        raise RuntimeError("tail slots require 92 consecutive layers")
    from .col64 import Columns
    tail=Tail(runtime,cap)
    tail.columns=Columns(runtime,cap*8)
    from . import helix_head_dsmem_push_gemm as h
    ring.world=8
    ring.uc_local=ring.local
    ring.peer_ptrs=torch.tensor([int(ring.owner.get_unicast_ptr(i)) for i in range(8)],dtype=torch.int64,device=runtime.device)
    dummy=torch.empty((cap*8,576),dtype=torch.float32,device=runtime.device)
    tactic,epi=h.select_head_dsmem_tactic(cap*8)
    r=runtime.rank
    for i,mod in enumerate(modules.values()):
        m=mod.moe
        gp=mod.owner_gp=OwnerPath(m,ws,unit,eplb)
        gp.fork = torch.cuda.Event()
        gp.join = torch.cuda.Event()
        gp.tail=tail
        gp.slot=i%4
        gp.head_ws=ring
        gp.dummy=dummy
        gp.tactic,gp.epi=tactic,epi
        gp.w576=h.pack_head_weight_router_first(m.routed_expert_down_proj.weight.detach()[r*448:(r+1)*448],m.gate.weight.detach()[r*112:(r+1)*112])
        gp.bias=m.gate.e_score_correction_bias.data
        assert gp.w576.dtype==torch.bfloat16 and gp.bias.dtype==torch.float32 and gp.bias.shape==(896,)
    first=next(iter(modules.values())).owner_gp.routed
    api.precompile_workspace(ws,**first.weights)
    # The first launch of these is inside graph capture.
    from . import attn_res_1cta_v2 as attn, moe_tail_lamport_copy as copy
    from .tail_launch import _HIDDEN_DIM, _LCOPY_CTAS, _LCOPY_THREADS
    dev=torch.cuda.current_device()
    h.compiled_head_dsmem_push(tactic,7168,True,bool(epi),dev)
    h.compiled_zero_p1_stage_4w(8,True,eplb,h.Int64,True)
    copy.compile_kernel(_HIDDEN_DIM,tail.max_rows,_LCOPY_CTAS,_LCOPY_THREADS,dev)
    for blocks in range(1,9):
        for mx in (False,True):
            attn._compiled_1cta(blocks+1,False,True,0,8,mx,dev,False)
    print("K31 GP bound",ep.rank_in_group,cap,len(modules),flush=True)
