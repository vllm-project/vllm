# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Per-peer NIXL descriptor budget: each registered block holds a native
# descriptor for the peer session's lifetime while still allowing unequal
# CPU-tier sizes within this cap.
MAX_PEER_BLOCKS = 1_000_000
