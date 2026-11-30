# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Which K3.1 DFlash line a server runs, decided by the attention DCP size.

Two DFlash lines serve Kimi K3.1 here, each as it was measured:

- attention DCP > 1 (TP8/DCP8, TP16/DCP16 megakernel decode): ``dflash/runtime.py`` and
  the Domino draft's layers on ``draft/domino.py``;
- attention DCP 1 (TP16 one-request serving): ``dflash/runtime_dcp1.py`` and the Domino
  draft's layers on the DFlash draft chain (``draft/serving.py``), whose head and aux the
  DCP1 runtime runs.

The DCP size is the same on every rank, so every rank picks the same line.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
}

RUNTIME_DCP = "sgl_nvidia_mega.kimi_k31.dflash.runtime:K31DFlashRuntime"
RUNTIME_DCP1 = "sgl_nvidia_mega.kimi_k31.dflash.runtime_dcp1:K31DFlashRuntime"
_LOGGED = []


def dcp1() -> bool:
    """Whether the attention DCP size is 1 (the parallel state must be published)."""
    from .dsa.verify import dcp_layout

    return dcp_layout()[0] == 1


def dflash_runtime_path() -> str:
    """The DFlash runtime of this server's line, by "module:attribute"; logged once on TP
    rank 0."""
    from sglang.srt.runtime_context import get_parallel

    from .dsa.verify import dcp_layout

    size = dcp_layout()[0]
    path = RUNTIME_DCP1 if size == 1 else RUNTIME_DCP
    if not _LOGGED:
        _LOGGED.append(True)
        try:
            rank = int(get_parallel().tp_rank)
        except (RuntimeError, ValueError):  # no parallel config published (model-free tests)
            rank = None
        if rank == 0:
            logger.info(
                "NVIDIA megakernel: K3.1 DFlash runtime for attention DCP%d: %s", size, path
            )
    return path
