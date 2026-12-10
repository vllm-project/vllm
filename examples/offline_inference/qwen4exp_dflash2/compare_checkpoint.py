"""Compare local checkpoint files with the published Hugging Face file inventory."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "local-inference-lab/Qwen3.8-Flash-Next-NVFP4"
REV = "6c01ac378d22f6652c9f392c87700496eca8e5dc"


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while chunk := f.read(8 << 20):
            h.update(chunk)
        return h.hexdigest()


def main():
    from huggingface_hub import HfApi

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frozen", type=Path)
    p.add_argument("hf_snapshot", type=Path)
    p.add_argument("--rehash-frozen", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    manifest = {
        name: sha
        for sha, name in (
            line.split(maxsplit=1)
            for line in (ROOT / "reference/target.sha256").read_text().splitlines()
        )
    }
    tree = HfApi().list_repo_tree(MODEL, revision=REV, recursive=True)
    remote = {f.path: f for f in tree if getattr(f, "blob_id", None)}

    def check(name):
        ref = manifest[name]
        local = a.frozen / name
        snapshot = a.hf_snapshot / name
        published = remote[name]
        if not local.is_file() or not snapshot.is_file():
            raise ValueError(f"missing {name}")
        if (
            published.size != local.stat().st_size
            or published.size != snapshot.stat().st_size
        ):
            raise ValueError(f"size mismatch for {name}")
        if published.lfs:
            published_sha = published.lfs.sha256
            if (
                snapshot.resolve().name != published_sha
                and digest(snapshot) != published_sha
            ):
                raise ValueError(f"cached LFS digest mismatch {name}")
        else:
            blob = snapshot.read_bytes()
            if (
                hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
                != published.blob_id
            ):
                raise ValueError(f"git blob mismatch {name}")
            published_sha = hashlib.sha256(blob).hexdigest()
        if ref != published_sha:
            raise ValueError(f"public checkpoint and recorded digest differ for {name}")
        if a.rehash_frozen and digest(local) != ref:
            raise ValueError(f"local frozen digest mismatch {name}")
        return dict(
            name=name, sha256=ref, bytes=published.size, lfs=bool(published.lfs)
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        files = list(pool.map(check, manifest))
    report = dict(
        model=MODEL,
        revision=REV,
        frozen_rehashed=a.rehash_frozen,
        files=files,
        total_bytes=sum(f["bytes"] for f in files),
        published_extras=sorted(remote.keys() - manifest.keys()),
    )
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "MATCH",
        len(files),
        sum(f["lfs"] for f in files),
        "LFS;",
        report["total_bytes"],
        "bytes; frozen_rehashed",
        a.rehash_frozen,
        "public_extras",
        report["published_extras"],
    )


if __name__ == "__main__":
    main()
