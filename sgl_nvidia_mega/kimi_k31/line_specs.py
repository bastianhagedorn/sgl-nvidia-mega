# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The K3.1 target and DFlash draft specs, by line (``dcp_dispatch.py``).

Each keeps this package's spec fields, which the two lines share and SGLang reads before
the parallel state exists (the admission runs in the launcher). The build and the
prepare run after it is published, from the line's package: the min-latency package at
attention DCP1, this one otherwise.
"""

from __future__ import annotations

from typing import Any, Callable

import msgspec

from . import spec as target
from .dcp_dispatch import line_module
from .draft import serving


def _from_line(module: str, attr: str) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        return getattr(line_module(module), attr)(*args, **kwargs)

    call.__name__ = call.__qualname__ = f"{attr}_by_line"
    return call


TARGET_SPEC = msgspec.structs.replace(
    target.SPEC,
    build=_from_line("spec", "_build"),
    prepare=_from_line("spec", "_prepare"),
    **(
        {"tensor_verify_build": _from_line("dsa.verify", "build_from_tensors")}
        if target._K31_HOST
        else {}
    ),
)

DRAFT_SPEC = msgspec.structs.replace(
    serving.SPEC, build=_from_line("draft.serving", "_build")
)
