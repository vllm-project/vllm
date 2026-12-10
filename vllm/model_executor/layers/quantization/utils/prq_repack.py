# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Re-pack the seeds of a PRQ checkpoint as uint8 bytes.

vLLM loads PRQ seeds (`weight` of a PRQ layer) as raw little-endian bytes
(safetensors U8). Older checkpoints store them as U16 (PRQ1, PRQ2) or I32
(PRQ3). This tool rewrites only the safetensors headers: each seed tensor
becomes U8 with a last dimension 2x (U16) or 4x (I32) as wide. Every data byte
stays the same. A seed tensor is a U16 or I32 `<prefix>.weight` with a
F8_E4M3 `<prefix>.weight_scale` (in any shard).

    python -m vllm.model_executor.layers.quantization.utils.prq_repack SRC DST

DST must not exist. Other files (config, index, tokenizer) are copied. After
the copy, the tool checks that each seed tensor's bytes hash the same as in
SRC.
"""

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

_WIDTH = {"U16": 2, "I32": 4}
_CHUNK = 1 << 24
_MAX_HEADER = 100 << 20  # the safetensors header limit


def _read_header(path: Path) -> tuple[dict, int]:
    """The safetensors header and the file offset of the data region."""
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        (size,) = struct.unpack("<Q", raw)
        if size > min(_MAX_HEADER, path.stat().st_size - 8):
            raise ValueError(f"{path}: invalid safetensors header size {size}")
        return json.loads(f.read(size)), 8 + size


def _seed_names(headers: list[dict]) -> set[str]:
    """Names of the U16/I32 seed tensors, with their scales in any shard."""
    dtypes = {k: v["dtype"] for h in headers for k, v in h.items() if k[:2] != "__"}
    return {
        name
        for name, dtype in dtypes.items()
        if name.endswith(".weight")
        and dtype in _WIDTH
        and dtypes.get(name + "_scale") == "F8_E4M3"
    }


def _digest(path: Path, start: int, stop: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(start)
        while start < stop:
            block = f.read(min(_CHUNK, stop - start))
            if not block:
                raise ValueError(f"{path} ends before byte {stop}")
            h.update(block)
            start += len(block)
    return h.hexdigest()


def repack_file(src: Path, dst: Path, seeds: set[str]) -> list[str]:
    """Write `dst` with U8 headers for `seeds` and the data bytes of `src`."""
    header, base = _read_header(src)
    names = sorted(seeds & header.keys())
    for name in names:
        info = header[name]
        if not info["shape"]:
            raise ValueError(f"{src}: seed tensor {name} has an empty shape")
        info["shape"][-1] *= _WIDTH[info["dtype"]]
        info["dtype"] = "U8"
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with src.open("rb") as fin, dst.open("wb") as fout:
        fout.write(struct.pack("<Q", len(blob)) + blob)
        fin.seek(base)
        shutil.copyfileobj(fin, fout, _CHUNK)
    _, new_base = _read_header(dst)
    for name in names:
        start, stop = header[name]["data_offsets"]
        if _digest(src, base + start, base + stop) != _digest(
            dst, new_base + start, new_base + stop
        ):
            raise ValueError(f"{dst}: bytes of {name} differ from {src}")
    return names


def repack(src: Path, dst: Path) -> int:
    """Copy the checkpoint `src` to the new folder `dst` with U8 seeds; returns
    the number of re-packed seed tensors."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        raise FileExistsError(f"{dst} exists; give a new folder")
    files = sorted(src.rglob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {src}")
    headers = [_read_header(path)[0] for path in files]
    seeds = _seed_names(headers)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.safetensors"))
    count = 0
    for path, header in zip(files, headers):
        if seeds.isdisjoint(header):  # a shard without seeds: copied as is
            shutil.copy2(path, dst / path.relative_to(src))
            names = []
        else:
            names = repack_file(path, dst / path.relative_to(src), seeds)
        print(f"{path.relative_to(src)}: {len(names)} seed tensors re-packed")
        count += len(names)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", help="checkpoint folder with U16/I32 PRQ seeds")
    parser.add_argument("dst", help="new folder for the U8 copy")
    args = parser.parse_args()
    count = repack(args.src, args.dst)
    print(f"{count} seed tensors re-packed into {args.dst}")


if __name__ == "__main__":
    main()
