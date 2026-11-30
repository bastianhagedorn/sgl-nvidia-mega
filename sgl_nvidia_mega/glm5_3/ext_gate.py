# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""One switch for the GB300 SM103 TP4 / TP8 low-latency and TP4 mid-batch extensions.

``SGLANG_NVIDIA_MEGAKERNEL_GLM_SM103_LL_EXT=1`` turns on, as one unit: the default of
every extension environment variable that would otherwise default on (the SM103 TP4
attention front, dense norm hop, small-row and packed MoE, uv_proj, the mid-band
prologue / index_q / uv_proj, the indexer split and the TP8 draft ``QkvAProjSmallM``),
the K=6 / K=7 row caps (7 and 8 rows a request), the stock dense MLP fallback on
quantized dense layers, the lazily zeroed per-forward allocator, the TP4 draft
``eh_proj`` on ``ll.linear`` and the new shipped slots. Unset (the default), each of
them keeps the behaviour it had before the extensions; an extension variable set
explicitly still wins. Read once per process."""

from __future__ import annotations

import os

EXT_ENV = "SGLANG_NVIDIA_MEGAKERNEL_GLM_SM103_LL_EXT"

_ON = os.environ.get(EXT_ENV, "0") == "1"


def ext_on() -> bool:
    """Whether the extensions are switched on."""
    return _ON


def ext_default(on: str = "1", off: str = "0") -> str:
    """The default of an extension variable: ``on`` with the extensions on, else ``off``."""
    return on if _ON else off
