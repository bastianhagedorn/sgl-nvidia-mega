# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The TP4 shared expert's GEMMs on ``ll.gemm`` (roles ``shared_gate_up`` / ``shared_down``), on CPU.

The plan and slot checks are written for the SM103 LL extensions off (``ext_gate``); on,
both roles are shipped slots that GB300 serves at 9-32 rows on TGV.

- both roles are opt-in ``ll.gemm`` units (run only when listed) with BF16 outputs;
- GB300's plan serves them at 17-24 rows (split-K for gate_up, TGV for down) and
  leaves 1-16 rows on SGLang's GEMM;
- ``ll.moe`` builds both roles for every MoE layer whose shared expert is the plain BF16
  ``DeepseekV2MLP`` path, and runs it as gate_up -> act_fn -> down on ``ll.linear``;
  any other shared expert keeps ``shared_experts(x)``.
"""

from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3 import ll, runtime, units
from sgl_nvidia_mega.glm5_3.ll import gemm_plan as plan
from sgl_nvidia_mega.glm5_3.ll import moe

ROLES = ("shared_gate_up", "shared_down")
SHAPES = {"shared_gate_up": (1024, 6144), "shared_down": (6144, 512)}  # TP4, per rank


def _linear(dtype, shape=(4, 4)):
    return SimpleNamespace(
        weight=torch.empty(shape, dtype=dtype), bias=None, input_is_parallel=True
    )


class _Shared:
    """Stands in for the shared expert's ``DeepseekV2MLP``."""

    def __init__(self, dtype=torch.bfloat16, **attrs):
        self.gate_up_proj = _linear(dtype, (1024, 6144))
        self.down_proj = _linear(dtype, (6144, 512))
        self.swiglu_limit = None
        self.is_replicated = False
        self.calls = []
        vars(self).update(attrs)

    def act_fn(self, x):
        self.calls.append("act_fn")
        return x * 2

    def __call__(self, x):
        self.calls.append("module")
        return x - 1


def _moe_mlp(shared):
    return SimpleNamespace(
        gate=_linear(torch.bfloat16, (256, 6144)), shared_experts=shared
    )


# ------------------------------------------------------------------ the roles


@pytest.mark.ext_gate(False)
def test_the_roles_are_opt_in_gemm_units(monkeypatch):
    for role in ROLES:
        unit = f"ll.gemm.{role}"
        assert plan.ROLE_DTYPES[role] == "bfloat16"
        assert unit in units.GEMM_UNITS and unit in units.KNOWN
        assert unit in runtime.OPT_IN_SLOTS and unit not in runtime.SHIPPED_SLOTS
        monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
        assert not units.enabled(unit)
        monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS) | {unit})
        assert units.enabled(unit)
    assert not [r for r in runtime.slot_reasons() if "unknown slot" in r]


@pytest.mark.ext_gate(False)
def test_gb300_serves_17_to_24_rows_only():
    for role in ROLES:
        e = plan.entry(role, SHAPES[role])
        assert e is not None and e.preferred
        for m in (1, 6, 12, 16, 25, 30, 48):
            assert plan.range_at(e, m) is None, (role, m)
        for m in (17, 18, 20, 24):
            assert plan.range_at(e, m) is not None, (role, m)
    gate_up = plan.range_at(plan.entry("shared_gate_up", SHAPES["shared_gate_up"]), 24)
    assert gate_up.kernel == plan.SPLITK and gate_up.tactic == (64, 32, 2, 9)
    down = plan.range_at(plan.entry("shared_down", SHAPES["shared_down"]), 24)
    assert down.kernel == plan.TGV


@pytest.mark.ext_gate(False)
@pytest.mark.parametrize("m", [17, 18, 20, 24])
def test_the_split_k_tactic_fits_one_wave(m):
    n = SHAPES["shared_gate_up"][0]
    tactic = plan.range_at(
        plan.entry("shared_gate_up", SHAPES["shared_gate_up"]), m
    ).tactic
    split_k = tactic[2]
    assert (
        plan.splitk_ctas(tactic, m, n)
        <= plan.MEASURED_DEVICE[1] - (split_k - 1) * plan.GPCS
    )


def test_tp8_shapes_have_no_entry():
    assert plan.entry("shared_gate_up", (512, 6144)) is None
    assert plan.entry("shared_down", (6144, 256)) is None


# ------------------------------------------------------------------ ll.moe


def test_the_plain_bf16_shared_expert_is_served():
    assert moe.shared_reason(_moe_mlp(_Shared())) is None


@pytest.mark.parametrize(
    "attrs, why",
    [
        ({"swiglu_limit": 7.0}, "a clamped SwiGLU"),
        ({"is_replicated": True}, "a replicated dense MLP"),
        ({"_enable_nvfp4_gemm_swiglu_fusion": True}, "the NVFP4 GEMM + SwiGLU fusion"),
    ],
)
def test_other_shared_experts_keep_their_module(attrs, why):
    assert moe.shared_reason(_moe_mlp(_Shared(**attrs))) == why


def test_a_quantized_shared_expert_keeps_its_module():
    reason = moe.shared_reason(_moe_mlp(_Shared(torch.float8_e4m3fn)))
    assert reason == "dense gate_up_proj is not a bf16 linear"


def test_shared_forward_runs_both_gemms_on_ll_linear(monkeypatch):
    calls = []

    def fake_linear(role, module, x, *, out_dtype=None):
        calls.append((role, module, x.clone()))
        return x + 10

    monkeypatch.setattr(ll, "linear", fake_linear)
    shared = _Shared()
    x = torch.zeros(3, 4)
    out = moe.shared_forward(shared, x)
    assert [(r, m) for r, m, _ in calls] == [
        ("shared_gate_up", shared.gate_up_proj),
        ("shared_down", shared.down_proj),
    ]
    assert shared.calls == ["act_fn"]
    torch.testing.assert_close(calls[1][2], (x + 10) * 2)
    torch.testing.assert_close(out, (x + 10) * 2 + 10)


def test_compile_builds_the_shared_roles_for_served_layers(monkeypatch):
    built = []
    monkeypatch.setattr(
        ll,
        "build_linear",
        lambda role, module, rows, **kw: built.append((role, module, tuple(rows))),
    )
    served, clamped = _moe_mlp(_Shared()), _moe_mlp(_Shared(swiglu_limit=7.0))
    family = moe.LlMoeFamily({3: (served, None), 4: (clamped, None)}, {})
    family.compile([18, 6, 12])
    assert built == [
        ("router", served.gate, (6, 12, 18)),
        ("shared_gate_up", served.shared_experts.gate_up_proj, (6, 12, 18)),
        ("shared_down", served.shared_experts.down_proj, (6, 12, 18)),
        ("router", clamped.gate, (6, 12, 18)),
    ]
