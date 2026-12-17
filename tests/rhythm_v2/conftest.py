# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Shared pytest setup for deterministic single-thread BLAS/OpenMP CPU latency gates."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

try:
    import torch

    torch.set_num_threads(1)
except Exception:
    pass
