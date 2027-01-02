# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def stage_result(output_path: Path, *, dry_run: bool) -> Generator[Path, None, None]:
    """Publish a resumable result only after the entire run succeeds."""
    if dry_run:
        yield output_path
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the stem for sidecars such as run=0.timeline.html.
    pending = output_path.with_suffix(f".tmp-{uuid4().hex}")
    try:
        yield pending
        pending.replace(output_path)
    finally:
        pending.unlink(missing_ok=True)


def sanitize_filename(filename: str) -> str:
    return filename.replace("/", "_").replace("..", "__").strip("'").strip('"')
