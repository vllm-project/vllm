# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA IPC weight sync over HTTP from a trainer that never imports vLLM.

The trainer uses only `torch`, `requests`, `safetensors`, and the standard
library. It exports tensors with `torch.multiprocessing.reductions.reduce_tensor`
and sends their metadata as JSON in `ipc_handles`. See "Trainer Without vLLM over
HTTP" in `docs/training/weight_updates/engines/ipc.md` for the wire format.

IPC requires colocation: this process holds a full copy of the weights on every
GPU the server uses, and keys each handle by that GPU's UUID. A multi-process
trainer would gather the per-rank `{uuid: handle}` dicts to one rank.

Start a server with dummy weights:

    VLLM_SERVER_DEV_MODE=1 \
        CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-0.6B \
        --load-format dummy --enforce-eager --gpu-memory-utilization 0.4 \
        --weight-transfer-config '{"backend": "ipc"}'

Then run the trainer on the same GPU(s) (`--packed` for chunked transfer):

    CUDA_VISIBLE_DEVICES=0 python examples/rl/rlhf_http_ipc_no_vllm.py \
        --checkpoint /path/to/Qwen3-0.6B

For a TP=2 server on GPUs 0-1, use `CUDA_VISIBLE_DEVICES=0,1` on both sides and
pass `--num-gpus 2` to the trainer.
"""

import sys


class _BlockVLLM:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "vllm":
            raise ImportError(f"this trainer must not import {name!r}")
        return None


sys.meta_path.insert(0, _BlockVLLM())

import argparse  # noqa: E402
import base64  # noqa: E402
import glob  # noqa: E402

import requests  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from torch.multiprocessing.reductions import (  # noqa: E402
    rebuild_cuda_tensor,
    reduce_tensor,
)

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://localhost:8000")
parser.add_argument("--checkpoint", required=True, help="dir with *.safetensors")
parser.add_argument("--num-gpus", type=int, default=1)
parser.add_argument("--packed", action="store_true")
parser.add_argument("--packed-buffer-size-bytes", type=int, default=512 << 20)
args = parser.parse_args()
if args.packed_buffer_size_bytes < 16:
    parser.error("--packed-buffer-size-bytes must be at least 16")


def post(path: str, body: dict | None = None) -> dict:
    r = requests.post(args.url + path, json=body or {}, timeout=600)
    r.raise_for_status()
    return r.json()


def generate(prompts: list[str]) -> list[str]:
    model = requests.get(args.url + "/v1/models", timeout=60).json()["data"][0]["id"]
    body = {"model": model, "prompt": prompts, "max_tokens": 16, "temperature": 0}
    choices = post("/v1/completions", body)["choices"]
    return [c["text"] for c in sorted(choices, key=lambda c: c["index"])]


# Weights are {gpu_uuid: {name: tensor}}: one full copy per colocated GPU. The
# UUID is str(torch.cuda.get_device_properties(i).uuid), with no "GPU-" prefix.
Weights = dict[str, dict[str, torch.Tensor]]
IPCHandle = dict[str, list[int] | int | str | bool | None]


def export_ipc_handle(tensor: torch.Tensor) -> IPCHandle:
    rebuild, ipc_args = reduce_tensor(tensor)
    if rebuild is not rebuild_cuda_tensor:
        raise ValueError("IPC weight transfer requires a dense CUDA tensor")
    (
        _tensor_cls,
        tensor_size,
        tensor_stride,
        tensor_offset,
        _storage_cls,
        dtype,
        storage_device,
        storage_handle,
        storage_size_bytes,
        storage_offset_bytes,
        requires_grad,
        ref_counter_handle,
        ref_counter_offset,
        event_handle,
        event_sync_required,
    ) = ipc_args
    if storage_size_bytes == 0 and storage_handle is None:
        # PyTorch returns null handles and sync flag for empty CUDA storage.
        storage_handle = b""
        ref_counter_handle = b""
        event_sync_required = False

    return {
        "tensor_size": list(tensor_size),
        "tensor_stride": list(tensor_stride),
        "tensor_offset": tensor_offset,
        "dtype": str(dtype).removeprefix("torch."),
        "storage_device": storage_device,
        "storage_handle": base64.b64encode(storage_handle).decode("ascii"),
        "storage_size_bytes": storage_size_bytes,
        "storage_offset_bytes": storage_offset_bytes,
        "requires_grad": requires_grad,
        "ref_counter_handle": base64.b64encode(ref_counter_handle).decode("ascii"),
        "ref_counter_offset": ref_counter_offset,
        "event_handle": (
            None
            if event_handle is None
            else base64.b64encode(event_handle).decode("ascii")
        ),
        "event_sync_required": event_sync_required,
    }


def update_weights(
    weights: Weights,
    names: list[str],
    ipc_handles: list[dict[str, IPCHandle]] | dict[str, IPCHandle],
    chunk_capacity: int | None = None,
    last: bool = False,
) -> None:
    w = next(iter(weights.values()))
    update_info = {
        "names": names,
        "dtype_names": [str(w[n].dtype).removeprefix("torch.") for n in names],
        "shapes": [list(w[n].shape) for n in names],
        "ipc_handles": ipc_handles,
        "chunk_capacity": chunk_capacity,
        "last": last,
    }
    post("/update_weights", {"update_info": update_info})


def send_unpacked(weights: Weights, names: list[str]) -> list[torch.Tensor]:
    """Send one {uuid: handle} dict per parameter in an /update_weights call."""
    copies = {u: {n: w[n].contiguous() for n in names} for u, w in weights.items()}
    handles = [{u: export_ipc_handle(copies[u][n]) for u in copies} for n in names]
    update_weights(weights, names, handles)
    return [t for c in copies.values() for t in c.values()]


def send_packed(weights: Weights, names: list[str], cap: int) -> list[torch.Tensor]:
    """One /update_weights call per chunk of the 16-byte aligned byte stream;
    only the first carries the chunk size and the buffer's handles, only the
    last `last`."""
    cap -= cap % 16
    total = 0  # the stream's length
    for n in names:
        total = (total + 15) // 16 * 16 + next(iter(weights.values()))[n].nbytes
    size = min(cap, (total + 15) // 16 * 16)  # smaller when one chunk holds all
    buffers = {
        u: torch.empty(size, dtype=torch.uint8, device=w[names[0]].device)
        for u, w in weights.items()
    }
    handle = {u: export_ipc_handle(b) for u, b in buffers.items()}
    first = [True]
    started: list[str] = []  # the tensors starting in the current chunk
    used = 0  # bytes of the current chunk taken

    def flush(last: bool) -> None:
        for b in buffers.values():
            torch.accelerator.synchronize(b.device)  # copies must land before the read
        if first[0]:
            update_weights(weights, started, handle, cap, last)
        else:
            update_weights(weights, started, {}, last=last)
        first[0] = False
        started.clear()

    for n in names:
        used = (used + 15) // 16 * 16
        started.append(n)
        flats = {
            u: w[n].contiguous().view(-1).view(torch.uint8) for u, w in weights.items()
        }
        nbytes, start = next(iter(flats.values())).numel(), 0
        while True:
            end = min(nbytes, start + cap - used)
            for u, flat in flats.items():
                buffers[u][used : used + end - start].copy_(flat[start:end])
            used += end - start
            start = end
            if (used + 15) // 16 * 16 == cap:  # full: send it
                flush(last=n == names[-1] and start == nbytes)
                used = 0
            if start == nbytes:
                break
    if started or used:
        flush(last=True)
    return list(buffers.values())


def main() -> None:
    weights: Weights = {}
    for i in range(args.num_gpus):
        uuid = str(torch.cuda.get_device_properties(i).uuid)
        weights[uuid] = {}
        for path in sorted(glob.glob(f"{args.checkpoint}/*.safetensors")):
            weights[uuid].update(load_file(path, device=f"cuda:{i}"))
    names = sorted(next(iter(weights.values())))

    prompts = ["The capital of France is", "def fibonacci(n):"]
    print("before:", generate(prompts))

    post("/init_weight_transfer_engine", {"init_info": {"packed": args.packed}})
    post("/start_weight_update")
    if args.packed:
        exported = send_packed(weights, names, args.packed_buffer_size_bytes)
    else:
        exported = send_unpacked(weights, names)
    post("/finish_weight_update", {"weight_version": None})
    # The worker reads the exported memory until finish; only then release it.
    del exported
    torch.cuda.ipc_collect()

    print("after: ", generate(prompts))
    assert not [m for m in sys.modules if m.split(".")[0] == "vllm"]


if __name__ == "__main__":
    main()
