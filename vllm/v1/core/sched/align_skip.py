# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Skip a zero-length Mamba-aligned prefill chunk instead of ending the scan.

With Mamba prefix caching, ``Scheduler._mamba_block_aligned_split`` rounds a
non-final prefill chunk down to a multiple of the Mamba block size. When the
token budget left after earlier requests is smaller than one block, the head
waiting request's chunk rounds to 0 and ``schedule()`` stops scanning the
waiting queue, even though a later request (a short prompt, a final chunk) could
use the leftover budget.

With ``VLLM_MAMBA_ALIGN_SKIP=1`` the scheduler sets such a request aside, as it
does for other requests that cannot run this step, and keeps scanning. Chunk
boundaries are unchanged: every scheduled request still gets the chunk
``_mamba_block_aligned_split`` returns.

Two bounds keep this from starving the head request. A request that was set
aside ``MAX_AGE`` times without being admitted falls back to stopping the scan,
so nothing behind it is admitted and the budget refills for it. At most
``MAX_SCAN`` requests are set aside in one scan.
"""

import vllm.envs as envs

MAX_AGE = 4
MAX_SCAN = 32
# Aborted requests are never admitted; bound the age table.
_MAX_TRACKED = 20000


class MambaAlignSkip:
    def __init__(self) -> None:
        # request_id -> times set aside for a zero chunk since last admission
        self.age: dict[str, int] = {}
        self.scan_skips = 0

    @classmethod
    def maybe_create(cls) -> "MambaAlignSkip | None":
        return cls() if envs.VLLM_MAMBA_ALIGN_SKIP else None

    def begin_scan(self) -> None:
        self.scan_skips = 0

    def should_skip(self, request_id: str) -> bool:
        """True: set the zero-chunk request aside and keep scanning.
        False: stop the scan."""
        age = self.age.get(request_id, 0)
        if age >= MAX_AGE or self.scan_skips >= MAX_SCAN:
            return False
        if len(self.age) >= _MAX_TRACKED:
            self.age.clear()
        self.age[request_id] = age + 1
        self.scan_skips += 1
        return True

    def on_admit(self, request_id: str) -> None:
        self.age.pop(request_id, None)
