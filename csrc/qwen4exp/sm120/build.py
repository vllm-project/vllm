"""Build the optional RTX PRO 6000 CUDA kernels before installing the wheel."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    source = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=source.parents[2] / "vllm")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    args = parser.parse_args()
    if not shutil.which(args.nvcc):
        parser.error("set --nvcc to a CUDA compiler with sm_120a support")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)

    targets = json.loads((source / "targets.json").read_text())

    def compile_one(target):
        name, recipe = target
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            image = Path(tmp) / name
            subprocess.run(
                [
                    args.nvcc,
                    "-cubin",
                    "-O3",
                    "-std=c++17",
                    "-arch=sm_120a",
                    *(f"-D{define}" for define in recipe.get("defines", [])),
                    "-o",
                    str(image),
                    str(source / recipe["source"]),
                ],
                check=True,
            )
            image.replace(args.out / image.name)
            print(image.name, flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(compile_one, targets.items()))


if __name__ == "__main__":
    main()
