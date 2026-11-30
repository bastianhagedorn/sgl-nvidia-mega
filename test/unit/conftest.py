# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared pytest hooks of the unit tests.

``@pytest.mark.ext_gate(on)`` marks a test written for the GLM-5.3 SM103 LL extension
switch (``SGLANG_NVIDIA_MEGAKERNEL_GLM_SM103_LL_EXT``, ``glm5_3/ext_gate.py``) in state
``on``. ext_gate reads the switch once per process and module constants derive from it
at import, so in a process with the other state the marked tests of that state run in
one child pytest with the switch pinned, and each test reports its child outcome.
"""

import os
import re
import subprocess
import sys

import pytest

EXT_ENV = "SGLANG_NVIDIA_MEGAKERNEL_GLM_SM103_LL_EXT"
# pytest -v: "<node id> PASSED  [ 50%]"
_OUTCOME = re.compile(r"^(\S+::\S+) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b")
_CHILD = {}  # switch state -> (outcome by node id, child output)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "ext_gate(on): written for the GLM-5.3 SM103 LL extension switch in state on; "
        "runs in a child pytest with the switch pinned when this process has the other",
    )


def _pinned(item):
    marker = item.get_closest_marker("ext_gate")
    return None if marker is None else bool(marker.args[0])


def _run_child(session, on: bool):
    ids = [item.nodeid for item in session.items if _pinned(item) is on]
    root = str(session.config.rootpath)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider"]
        + ["--rootdir", root, *ids],
        cwd=root,
        env=dict(os.environ, **{EXT_ENV: "1" if on else "0"}),
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    outcomes = {}
    for line in proc.stdout.splitlines():
        match = _OUTCOME.match(line)
        if match:
            outcomes[match.group(1)] = match.group(2)
    return outcomes, proc.stdout[-20000:] + proc.stderr[-5000:]


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    on = _pinned(pyfuncitem)
    if on is None:
        return None
    from sgl_nvidia_mega.glm5_3.ext_gate import ext_on

    if ext_on() is on:
        return None
    if on not in _CHILD:
        _CHILD[on] = _run_child(pyfuncitem.session, on)
    outcomes, output = _CHILD[on]
    outcome = outcomes.get(pyfuncitem.nodeid)
    if outcome == "SKIPPED":
        pytest.skip(f"skipped in the child pytest with {EXT_ENV}={int(on)}")
    assert outcome == "PASSED", (
        f"{pyfuncitem.nodeid} with {EXT_ENV}={int(on)} in a child pytest: {outcome}\n"
        + output
    )
    return True
