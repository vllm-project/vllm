"""TP8 shared-expert communication for the GenPhase trial on GB300."""
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as sm
import cuda.bindings.driver as cuda
from cutlass import Int32, Int64
from vllm.models.kimi_k3.nvidia.specialized_decode.symm import peer_rendezvous
from . import ROWS, col_mx, col_reduce

class Columns:
    def __init__(self,rt,rows):
        assert rows in ROWS and rt.group.size()==8 and rt.group.rank()==rt.rank
        self.rows,self.rank=rows,rt.rank
        self.shared_stream=torch.cuda.Stream(priority=-1)
        for layout in (False,True):
            col_mx.compile_gate48(rows,layout)
        col_mx._compiled_mid_quant(7168,(rows+127)//128,True)
        dev=torch.device('cuda',torch.cuda.current_device())
        self.stride=((rows*7168*2+65535)//65536)*65536
        self.storage=sm.empty((3,self.stride),dtype=torch.uint8,device=dev)
        self.handle=peer_rendezvous(self.storage,rt.group)
        self.storage.view(torch.int32).fill_(-2147483648)
        self.count=torch.zeros(4,dtype=torch.int32,device=dev)
        self.layout=torch.tensor([0,self.stride],dtype=torch.int64,device=dev)
        peers=list(self.handle.buffer_ptrs)
        assert len(set(peers))==8 and peers[rt.rank]==self.storage.data_ptr()
        self.desc=torch.tensor([0]*16+peers+[self.count.data_ptr(),self.layout.data_ptr()],dtype=torch.int64,device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=rt.group)
        col_mx.prepare_mxfp8_col_sp_push(rows,7168,768,8,use_pdl=True)
        self.reduce_fn=col_reduce._compiled_shared_col_reduce(8,True,dev.index,56)

    def push(self,mod,x,shared_input):
        h=col_mx.shared_gate48(x,mod.mx_gate_up.layer,shared_input)
        a=mod.act(h)
        dn=mod.mx_down.layer
        w=dn.weight.detach()
        if w.shape==(768,7168): w=w.t()
        sf=dn.weight_scale.detach().view(torch.uint8)
        if (w.shape!=(7168,768) or sf.numel()!=7168*24 or
            not w.is_contiguous() or w.dtype!=torch.float8_e4m3fn or not sf.is_contiguous() or
            a.shape!=(self.rows,768) or not a.is_contiguous() or a.dtype!=torch.bfloat16):
            raise RuntimeError(f'unsupported shared input {a.shape} {w.shape} {w.stride()} {sf.shape}')
        col_mx.run_mxfp8_col_sp_push(a,w,sf,self.desc.data_ptr()+128,
                                    self.stride,self.count.data_ptr(),self.rank,8,use_pdl=True)

    def reduce(self,out):
        assert out.shape[0]>=self.rows and out.shape[1:]==(7168,) and out.is_contiguous() and out.dtype==torch.bfloat16
        self.reduce_fn(Int64(self.desc.data_ptr()),Int64(out.data_ptr()),Int32(self.rows),
                       Int32(self.rank),cuda.CUstream(torch.cuda.current_stream().cuda_stream))
