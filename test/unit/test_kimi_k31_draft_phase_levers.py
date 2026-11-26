# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""CPU tests of the K3.1 DFlash draft phase levers:

- the draft layer chain's window core (draft/domino.py ``_core``): the backend's in-place
  ``forward_window_latent`` when it serves the call, else the attention module and a copy.
"""

import types
import unittest
from unittest.mock import patch

import pytest
import torch


# ---- the window core


class WindowCore(unittest.TestCase):
    def setUp(self):
        self.domino = pytest.importorskip("sgl_nvidia_mega.kimi_k31.draft.domino")

    def _layers(self, log):
        def module(q, k, v, forward_batch, save_kv_cache=True):
            log.append(("module", save_kv_cache))
            return torch.full((q.shape[0], q.shape[1] * 4), 3.0, dtype=torch.bfloat16)

        attn = types.SimpleNamespace(self_attn=types.SimpleNamespace(attn_mqa=module))
        return types.SimpleNamespace(layers=[attn, attn])

    def _core(self, window, enabled=True):
        log = []
        draft = self.domino.DominoDraftLayers.__new__(self.domino.DominoDraftLayers)
        draft.model = self._layers(log)
        draft._core_logged, draft._tp_rank = set(), 1
        backend = types.SimpleNamespace()
        if window is not None:
            def forward_window_latent(q, layer, forward_batch, out):
                log.append(("window", tuple(q.shape)))
                if window:
                    out.fill_(7.0)
                return window

            backend.forward_window_latent = forward_window_latent
        forward_context = types.SimpleNamespace(get_attn_backend=lambda: backend)
        with patch.dict(
            "sys.modules", {"sglang.srt.model_executor.forward_context": forward_context}
        ), patch.object(self.domino, "WINDOW_LATENT", enabled):
            core = draft._core("batch")
        query = torch.zeros(5, 2, 8, dtype=torch.uint8)
        latent = torch.zeros(5, 2, 4, dtype=torch.bfloat16)
        core(0, query, latent)
        return log, latent

    def test_the_backend_writes_the_latent_in_place(self):
        log, latent = self._core(True)
        self.assertEqual(log, [("window", (5, 2, 8))])
        self.assertTrue(bool((latent == 7.0).all()))

    def test_a_declined_call_runs_the_attention_module(self):
        log, latent = self._core(False)
        self.assertEqual(log, [("window", (5, 2, 8)), ("module", False)])
        self.assertTrue(bool((latent == 3.0).all()))

    def test_a_backend_without_it_runs_the_attention_module(self):
        log, latent = self._core(None)
        self.assertEqual(log, [("module", False)])
        self.assertTrue(bool((latent == 3.0).all()))

    def test_the_switch_keeps_the_attention_module(self):
        log, _ = self._core(True, enabled=False)
        self.assertEqual(log, [("module", False)])
