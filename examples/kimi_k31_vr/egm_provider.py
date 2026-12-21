# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# One Mooncake 0.3.14 store per socket with an EGM-backed global segment (protocol nvlink, no RDMA).
# cuMemCreate for the EGM pool does not evict clean page cache, and the model weights on the node-local model disk can fill a
# socket's memory with page cache (e.g. FilePages 680 GiB, MemFree 6 GiB), so the 500 GiB pool fails part way
# ("cuMemCreate failed with CUDA result 2"). Before setup, drop the page cache of the weight files with
# posix_fadvise(DONTNEED) (user level, ~1-2 s for 1.5 TB); the workers' weight load is unchanged (it reads NVMe).
import argparse, os, sys, time
import torch
from mooncake.store import MooncakeDistributedStore


def drop_page_cache(roots):
    n, t0 = 0, time.time()
    for root in roots:
        for dirpath, _, files in os.walk(root, followlinks=True):
            for f in files:
                try:
                    fd = os.open(os.path.join(dirpath, f), os.O_RDONLY)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    n += 1
                finally:
                    os.close(fd)
    print(f"egm provider: dropped page cache of {n} files under {roots} in {time.time() - t0:.1f}s", flush=True)


p = argparse.ArgumentParser()
p.add_argument("--master", required=True)
p.add_argument("--hostname", required=True)
p.add_argument("--size-gib", type=int, required=True)
p.add_argument("--numa-node", required=True)
a = p.parse_args()
drop_page_cache([d for d in ("<MODEL_ROOT>",) if os.path.isdir(d)])
torch.cuda.set_device(0)
torch.zeros(1, device="cuda")
cfg = dict(local_hostname=a.hostname, metadata_server="P2PHANDSHAKE",
           global_segment_size=str(a.size_gib << 30), local_buffer_size=str(16 << 20),
           protocol="nvlink", rdma_devices="", master_server_addr=a.master,
           enable_egm_store_pool="true", egm_numa_nodes=str(a.numa_node))


def node_mem():
    out = {}
    try:
        for line in open(f"/sys/devices/system/node/node{a.numa_node}/meminfo"):
            k = line.split()
            if k[2].rstrip(":") in ("MemTotal", "MemFree", "FilePages", "Shmem", "AnonPages", "KReclaimable", "SUnreclaim"):
                out[k[2].rstrip(":")] = int(k[3]) >> 20
    except OSError:
        pass
    return " ".join(f"{k}={v}GiB" for k, v in out.items())


# The previous job on this node (often the head node) can still be releasing host memory when this job starts,
# leaving the socket a few GiB short of the pool (cuMemCreate CUDA result 2). Retry with a bounded wait.
attempts, wait_s = 20, 30
for i in range(1, attempts + 1):
    print(f"egm provider numa {a.numa_node} attempt {i}/{attempts}: {node_mem()}", flush=True)
    st = MooncakeDistributedStore()
    t0 = time.time()
    ret = st.setup(cfg)
    print("egm provider numa", a.numa_node, "size GiB", a.size_gib, "setup ret", ret, "in %.1fs" % (time.time() - t0), flush=True)
    if ret == 0:
        break
    del st
    if i == attempts:
        sys.exit(2)
    time.sleep(wait_s)
    drop_page_cache([d for d in ("<MODEL_ROOT>",) if os.path.isdir(d)])
print("EGM provider ready", flush=True)
while True:
    time.sleep(60)
