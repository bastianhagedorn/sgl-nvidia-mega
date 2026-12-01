# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Which K3.1 megakernel line a server runs, decided by the attention DCP size.

Two lines serve Kimi K3.1 here, each as it was measured, in separate packages:

- attention DCP > 1 (TP8/DCP8, TP16/DCP16 megakernel decode): this package
  (``sgl_nvidia_mega.kimi_k31``), with ``dflash/runtime.py`` and the Domino draft's
  layers on ``draft/domino.py``;
- attention DCP 1 (TP16 one-request serving): the min-latency package
  (``sgl_nvidia_mega.kimi_k31_ml``), its own target verify, DFlash runtime and DFlash
  draft chain, on which the Domino draft's layers run.

The specs SGLang finds (``line_specs.py``, ``draft/domino_dispatch.py``) keep this
package's fields, which both lines share, and build from the line's package; SGLang's
K3.1 bindings import the line's modules through ``line_package``. The DCP size is the
same on every rank, so every rank picks the same line.
"""

from __future__ import annotations

import importlib
import logging
from types import ModuleType

logger = logging.getLogger(__name__)

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
}

PACKAGE = "sgl_nvidia_mega.kimi_k31"
MIN_LATENCY_PACKAGE = "sgl_nvidia_mega.kimi_k31_ml"
RUNTIME_DCP = "sgl_nvidia_mega.kimi_k31.dflash.runtime:K31DFlashRuntime"
RUNTIME_DCP1 = "sgl_nvidia_mega.kimi_k31.dflash.runtime_dcp1:K31DFlashRuntime"
_LOGGED = []
_LOGGED_PACKAGE = []


def dcp1() -> bool:
    """Whether the attention DCP size is 1 (the parallel state must be published)."""
    from .dsa.verify import dcp_layout

    return dcp_layout()[0] == 1


def _tp_rank():
    from sglang.srt.runtime_context import get_parallel

    try:
        return int(get_parallel().tp_rank)
    except (RuntimeError, ValueError):  # no parallel config published (model-free tests)
        return None


def line_package() -> str:
    """This server's K3.1 megakernel package (the parallel state must be published);
    logged once on TP rank 0."""
    package = MIN_LATENCY_PACKAGE if dcp1() else PACKAGE
    if not _LOGGED_PACKAGE:
        _LOGGED_PACKAGE.append(True)
        if _tp_rank() == 0:
            logger.info(
                "NVIDIA megakernel: K3.1 line for attention DCP%s: %s",
                "1" if package == MIN_LATENCY_PACKAGE else ">1",
                package,
            )
    return package


def line_module(name: str) -> ModuleType:
    """The module ``name`` (relative to the package root) of this server's line."""
    return importlib.import_module(f"{line_package()}.{name}")


def dflash_runtime_path() -> str:
    """This package's DFlash runtime, by "module:attribute"; logged once on TP rank 0.
    (At attention DCP1 the min-latency package builds the verify, so its runtime serves.)"""
    from .dsa.verify import dcp_layout

    size = dcp_layout()[0]
    path = RUNTIME_DCP1 if size == 1 else RUNTIME_DCP
    if not _LOGGED:
        _LOGGED.append(True)
        if _tp_rank() == 0:
            logger.info(
                "NVIDIA megakernel: K3.1 DFlash runtime for attention DCP%d: %s", size, path
            )
    return path
