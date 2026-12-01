# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The K3.1 DFlash2 Domino (corrector) draft's megakernel spec, by DFlash line
(kimi_k31/dcp_dispatch.py).

- Attention DCP 1 at TP16: the min-latency package's DFlash draft chain
  (``sgl_nvidia_mega.kimi_k31_ml.draft.serving``), whose head-space attention, head and
  aux its DFlash runtime runs; built for its rows (``serving.ROWS``) only, as its own spec
  would be.
- Otherwise: the Domino layer chain (``draft/domino.py``), beside the DCP runtime
  (``dflash/runtime.py``).

SGLang finds the spec when it loads the draft and builds it after the parallel state is
published, so the build reads the DCP size; every rank decides the same way.
"""

from __future__ import annotations

import logging

import msgspec

from sgl_nvidia_mega.kimi_k31.draft import domino

from ..dcp_dispatch import dcp1, line_module

logger = logging.getLogger(__name__)

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
}


def _build(model, hf_config, ctx):
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    tp = int(parallel.tp_size)
    if dcp1() and tp == 16:
        serving = line_module("draft.serving")
        line, build = f"DFlash draft chain ({serving.__name__})", serving._build
        ctx = msgspec.structs.replace(
            ctx, widths=tuple(w for w in ctx.widths if w <= serving.ROWS)
        )
    else:
        line, build = "Domino layer chain (draft/domino.py)", domino._build
    if int(parallel.tp_rank) == 0:
        logger.info(
            "NVIDIA megakernel: K3.1 Domino draft at TP%d, attention DCP %s: %s, widths %s",
            tp,
            "1" if dcp1() else ">1",
            line,
            list(ctx.widths),
        )
    return build(model, hf_config, ctx)


SPEC = msgspec.structs.replace(
    domino.SPEC, name="kimi_k31_dflash2_domino_draft_by_dcp_nvidia", build=_build
)
