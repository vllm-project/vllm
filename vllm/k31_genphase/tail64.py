"""EP64 k7 GenPhase multicast trial. Only whole 92-layer TP8 graphs may use it."""
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as sm
from vllm.models.kimi_k3.nvidia.specialized_decode.symm import multicast_rendezvous
from . import t3b_ep64_tail as t3b
from . import moe_tail_splitk_multicast_gemm as sk
from .tail_launch import TailLaunch


class Tail(TailLaunch):
    def __init__(self, rt, cap):
        self.tp_rank = rt.rank
        self.rows = 8 * cap
        self.device = torch.device("cuda", torch.cuda.current_device())
        assert rt.group.size() == 8 and rt.group.rank() == self.tp_rank
        self.max_rows = rows = max(256, self.rows)
        assert rows <= t3b._MAX_M_GROUP
        # Four slots of [rows, 7168] output then [rows, 3584] latent, each on a 1 Mi
        # element boundary. The kernel re-arms the slot two calls behind the writer.
        lat = -(-rows * 7168 >> 20) << 20
        size = -(-(lat + rows * 3584) >> 20) << 20
        self.storage = sm.empty((4, size), dtype=torch.bfloat16, device=self.device)
        self.handle, ptr = multicast_rendezvous(self.storage, rt.group, "GenPhase tail")
        if not ptr:
            raise RuntimeError("multicast unavailable")
        self._mb_uc, self._mb_mc, self._lat_uc, self._lat_mc = [], [], [], []
        for slot, x in enumerate(self.storage.unbind()):
            address = ptr + slot * size * 2
            self._mb_uc.append(x[:rows*7168].view(1,rows,7168))
            self._mb_mc.append(address)
            self._lat_uc.append(x[lat:][:rows*3584].view(1,rows,3584))
            self._lat_mc.append(address + lat * 2)
            self._mb_uc[-1].view(torch.int32).fill_(-2147450880)
            self._lat_uc[-1].view(torch.int32).fill_(-2147483648)
        self._lat_slot_m = torch.zeros(4,dtype=torch.int32,device=self.device)
        self._y_grp_buf = torch.empty((rows,3584), dtype=torch.bfloat16,device=self.device)
        self.shared = torch.empty((rows,7168),dtype=torch.bfloat16,device=self.device)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=rt.group)
        self._t3b_poll_fast = t3b.compile_latent_poll_fast(False,True,128,self.device.index)
        # The shared rows are read in whole token tiles, so rows holds whole tiles.
        tactic = {6: sk.SplitKTactic(64,16,2,7), 8: sk.SplitKTactic(64,16,2,7), 9: sk.SplitKTactic(64,32,2,7),
                  12: sk.SplitKTactic(64,32,2,7), 16: sk.SplitKTactic(64,64,4,5), 18: sk.SplitKTactic(64,32,2,7),
                  48: sk.SplitKTactic(64,64,1,6)}.get(cap, sk.SplitKTactic(64,32,1,8))
        assert rows % tactic.mma_n == 0
        fn = t3b.compile_t3b_shadow_up(tactic,self.device,ao_rd=(cap==16),shard_dim=896,max_m=rows)
        self._t3b_shadow_b64 = self._t3b_shadow_b128 = self._t3b_shadow_b256 = fn
        self._t3b_ready = True

    def finish(self, slot, weight, defer=False):
        lo = 896 * self.tp_rank
        assert weight.shape == (7168,3584)
        mb = self.push_only_shard8_t3b(weight[lo:lo+896], self.shared, slot=slot, m_group=self.rows)
        if defer: return mb
        return self.drain_mailbox(slot=slot,m_group=self.rows)
