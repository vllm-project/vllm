# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Predict-and-correct expert load balancing (PCLB), ``EPLBConfig.mode="pclb"``.

Each EP rank keeps one or two replica slots next to its home experts. After every
prefill step, a planner on a side stream forecasts the next step's per-layer
expert load from the exact routing histograms, re-places the replicas that best
relieve the most loaded rank and pulls their weights from the owning ranks over
NVLink. During a step, per-layer routers split each expert's tokens between its
home slot and its replicas.
"""
