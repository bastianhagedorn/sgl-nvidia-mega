# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The attention-DCP1 DFlash runtime (dflash/runtime_dcp1.py, kimi_k31/dcp_dispatch.py): its round
order, hand-backs, corrector rounds and SGLang binding, as in sgl-project/sgl-nvidia-mega#87, #114,
#115 and #116 (test_kimi_k31_split_merge.py holds the attention-DCP runtime's)."""

import ast
import contextlib
import copy
import sys
import types
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import patch
import torch


class K31DFlashRuntimeRound(unittest.TestCase):
    """The K3.1 DFlash runtime on CPU, over fakes of SGLang's worker bindings and the
    megakernel's target and draft chain: what it launches, in which order, and what it
    hands back to SGLang's stock round."""

    BLOCK = 8
    # SGLang binds its own phases (DFLASH_STOCK_BINDINGS); False: an SGLang without them.
    STOCK = True

    def setUp(self):
        try:
            from sglang.srt.kernel_plugins.nvidia import (  # noqa: F401
                kimi_k31_dflash_binding,
            )
        except ImportError:
            self.skipTest("this SGLang has no DFlash runtime binding")
        from sgl_nvidia_mega.kimi_k31.dflash import protocol
        from sgl_nvidia_mega.kimi_k31.dflash import runtime_dcp1 as rt

        self.rt, self.calls = rt, []
        bound = rt.DFLASH_BINDINGS | (rt.DFLASH_STOCK_BINDINGS if self.STOCK else set())
        bindings = patch.object(rt.K31DFlashRuntime, "bindings", bound)
        bindings.start()
        self.addCleanup(bindings.stop)
        # No MLP sync unless a test says so (SGLang reads it from the parallel config).
        mlp_sync = patch.object(rt, "require_mlp_sync", return_value=False)
        mlp_sync.start()
        self.addCleanup(mlp_sync.stop)
        log = self.calls.append
        self.chain = types.SimpleNamespace(
            widths=(self.BLOCK,),
            draft_aux_rows=(self.BLOCK,),
            draft_head_requests=(1,),
            draft_head_sampling=True,
            attach_draft_head=lambda **kw: (
                log("attach_head")
                or (torch.arange(7), torch.zeros(1, 7, 16), torch.zeros(1, 7, 16))
            ),
            stage_draft_head_sampling=lambda **kw: log("stage_head"),
        )
        protocol.DRAFT_CHAINS.append(self.chain)
        self.addCleanup(protocol.DRAFT_CHAINS.remove, self.chain)
        self.target = types.SimpleNamespace(
            prepare_sampled_accept=lambda **kw: log("prepare_sampled") or True,
            sampled_accept_fits=lambda bs, logits=None: True,
            sampled_accept=lambda **kw: (
                log("sampled_accept")
                or (torch.tensor([2], dtype=torch.int32), torch.tensor([9]), None)
            ),
            prepare_rank0_broadcast=lambda: log("prepare_bcast") or True,
            rank0_broadcast=lambda accept_len, bonus: log("rank0_broadcast"),
            kda_commit_serves=lambda state: True,
        )
        lp = types.SimpleNamespace(
            vocab_size=32,
            final_logit_softcapping=None,
            defer_plain_gather=False,
            is_deferred_shard=lambda x: log("is_deferred_shard") or True,
            deferred_argmax=lambda x: log("deferred_argmax") or torch.zeros(1, 8),
            finish_deferred_gather=lambda x: log("gather") or torch.zeros(8, 32),
        )
        runner = types.SimpleNamespace(
            model=types.SimpleNamespace(
                lm_head=types.SimpleNamespace(num_embeddings_per_partition=128),
                get_input_embeddings=lambda: (
                    lambda ids: log("embed") or torch.zeros(*ids.shape, 4)
                ),
            ),
            req_to_token_pool=types.SimpleNamespace(req_to_token=None),
            runner_ids=types.SimpleNamespace(plan=self._plan),
            attn_backend="target attention",
            sampling_pipeline=types.SimpleNamespace(
                plan_verify=lambda batch, **kw: types.SimpleNamespace(
                    adjust=lambda logits, draft_tokens: log("adjust")
                )
            ),
            decode_cuda_graph_runner=None,
        )
        self.verify_out = types.SimpleNamespace(
            logits_output=types.SimpleNamespace(
                next_token_logits="shard", hidden_states=torch.zeros(8, 4)
            ),
            can_run_cuda_graph=True,
            routed_experts_output=None,
            indexer_topk_output=None,
            kv_weight_version_record=None,
        )
        self.bindings = {
            "block_size": self.BLOCK,
            "device": "cpu",  # the worker holds the server arg
            "mask_token_id": 3,
            "noise_embed_scale": 1.0,
            "batched_small_copy": False,
            "draft_model": types.SimpleNamespace(
                candidate_selector=types.SimpleNamespace(top_k=16),
                draft_config=types.SimpleNamespace(is_domino=False),
            ),
            "draft_model_runner": types.SimpleNamespace(
                runner_ids=types.SimpleNamespace(space=lambda kind: None),
                token_to_kv_pool="draft pool",
                forward=lambda fb: (
                    log("draft_forward") or types.SimpleNamespace(can_run_graph=True)
                ),
            ),
            "draft_parallel_layout": None,
            "draft_block_spec_info": None,
            "target_worker": types.SimpleNamespace(
                model_runner=runner,
                forward_batch_generation=lambda **kw: log("verify") or self._verified(),
            ),
            "target_logits_processor": lp,
            "sim_acc_rng": None,
            "need_mamba_verify_commit": True,
            "compute_compact_draft_seq_lens": lambda lens: log("compact_lens") or lens,
            "fill_compact_seq_lens_cpu_bound": lambda **kw: log("compact_bound"),
            "rebuild_compact_draft_cache": lambda **kw: log("compact_rebuild"),
            "accept_block": lambda **kw: (
                log(("accept_block", kw["target_predict"]))
                or (
                    torch.tensor([1]),
                    torch.tensor([2]),
                    torch.tensor([7]),
                    torch.zeros(1, 8),
                    None,
                    None,
                )
            ),
            # SGLang's own phases
            "draft_sampler": types.SimpleNamespace(
                out=torch.arange(8 * 7),
                candidate_out=torch.zeros(8, 7, 16),
                q_out=torch.zeros(8, 7, 16),
                sampling_enabled=True,
                stage_sampling_params=lambda **kw: log("stage_sglang_sampler"),
            ),
            "append_target_hidden_decode": lambda **kw: log(
                ("sglang_aux", kw["swa_cache_loc"])
            ),
            "aux_overlap": False,
            "join_aux": lambda: None,
            "aux_done": "aux event",
            "selector_sampling_accept": lambda **kw: (
                log("sglang_sampled_accept")
                or self.accept_inputs.append(kw["draft_input"])
                or (torch.tensor([2], dtype=torch.int32), torch.tensor([9]), None)
            ),
            "update_target_mamba_state_after_verify": lambda **kw: log("sglang_commit"),
            # no corrector draft (K31DFlashRuntimeCorrector binds one)
            "corrector": None,
            "corrector_context": None,
            "corrector_cold_start": False,
        }
        self.graphs = graphs = types.SimpleNamespace(
            graph=types.SimpleNamespace(
                cuda_graph_config=types.SimpleNamespace(
                    decode=types.SimpleNamespace(bs=[1])
                )
            )
        )
        # The measured setup's server args; a test changes one before building.
        self.spec = types.SimpleNamespace(
            speculative_draft_window_size=1024,
            speculative_dflash_draft_kv_ring=False,
            speculative_use_block_verification=False,
        )
        self.kda_state = ("linear", "speculative state")
        self.swa_loc = None  # no sliding-window draft sub-pool
        self.hidden_rows = self.BLOCK  # bs 1 x block
        kda_state = patch.object(rt.KdaCommit, "_kda_state", lambda kda: self.kda_state)
        kda_state.start()
        self.addCleanup(kda_state.stop)
        self.accept_inputs = []
        self.mk_aux_window = False  # K31DFlashRuntimeCorrector: log the window locs too

        # SGLang's prepare_for_verify makes the verify input the batch's spec_info.
        def prepare_for_verify(batch, *a, **kw):
            log("prepare_verify")
            batch.spec_info = verify_input
            return "fb", True

        verify_input = types.SimpleNamespace(prepare_for_verify=prepare_for_verify)
        for name, value in {
            "megakernel_agree": lambda value, what: log(("agree", what)),
            "built_megakernel": lambda model: self.chain,
            "get_parallel": lambda: types.SimpleNamespace(tp_rank=0),
            "get_exec": lambda: graphs,
            "get_spec": lambda: self.spec,
            "_prepare_dflash_draft_block_unchecked": lambda **kw: log("prepare_block"),
            "ForwardBatch": lambda **kw: log("forward_batch") or kw,
            "DFlashVerifyInput": lambda **kw: verify_input,
            "draft_tp_context": lambda layout: contextlib.nullcontext(),
            "apply_dflash_simulated_acceptance": lambda **kw: (
                log("simulate") or torch.tensor([11])
            ),
            "SIMULATE_ACC_LEN": 3.69,
            "enable_num_token_non_padded": lambda: False,
            "GenerationBatchResult": lambda **kw: kw,
        }.items():
            mocked = patch.object(rt, name, value)
            mocked.start()
            self.addCleanup(mocked.stop)

    def _verified(self):
        """The verify's output; a round consumes its hidden states."""
        out = self.verify_out.logits_output
        if out.hidden_states is None:
            out.hidden_states = torch.zeros(self.hidden_rows, 4)
        if out.next_token_logits is None:
            out.next_token_logits = "shard"
        return self.verify_out

    def _plan(self, **kw):
        log = self.calls.append
        return types.SimpleNamespace(
            reads_from=lambda *a, **kw: types.SimpleNamespace(
                bind=lambda fb, translator: log("bind")
            ),
            bind=lambda fb, translator: log("bind (shared mapping)"),
            write_ids=lambda reader, kind=None: (
                torch.zeros(self.hidden_rows, dtype=torch.int64)
                if kind is None
                else self.swa_loc
            ),
        )

    def _binding(self, bindings=None):
        bindings = bindings or self.bindings
        return types.SimpleNamespace(pull=lambda name: bindings[name])

    def _runtime(self):
        runtime = self.rt.K31DFlashRuntime(self._binding(), self.target)
        log = self.calls.append
        runtime.draft_sampler(lm_head="lm_head")
        runtime._kda._megakernel_kda_commit = lambda **kw: log("kda_commit") or True
        runtime._aux._append_target_hidden_megakernel = lambda **kw: log(
            ("draft_aux", kw.get("corrector_locs") is not None)
            if self.mk_aux_window
            else "draft_aux"
        )
        return runtime

    def _batch(self, **sampling):
        info = dict(
            is_all_greedy=False,
            need_top_k_sampling=False,
            need_top_p_sampling=False,
            need_min_p_sampling=False,
            temperatures=torch.ones(1, 1),
            top_ks=torch.tensor([20]),
            penalizer_orchestrator=None,
            has_custom_logit_processor=False,
            step_penalties=None,
            logit_bias=None,
            watermark=None,
            sampling_mask_batch_indices=None,
        )
        info.update(sampling)
        return types.SimpleNamespace(
            seq_lens=torch.tensor([5]),
            seq_lens_cpu=torch.tensor([5]),
            seq_lens_sum=5,
            req_pool_indices=torch.tensor([0]),
            spec_info=types.SimpleNamespace(
                bonus_tokens=torch.tensor([4]), nxt_kv_lens_cpu=None
            ),
            sampling_info=types.SimpleNamespace(**info),
            has_grammar=False,
            return_logprob=False,
            can_run_decode_cuda_graph=True,
            forward_mode=types.SimpleNamespace(is_idle=lambda: False),
        )

    def _round(self, runtime, batch):
        published = []

        def publish(new_seq_lens):
            self.calls.append("publish")
            published.append(new_seq_lens)

        with patch.object(torch.Tensor, "record_stream"):
            out = runtime.decode_round(batch, on_publish=publish, grammar_barrier=None)
        return out, published

    def test_init_builds_the_sampled_accept_and_arms_the_deferral_before_capture(self):
        runtime = self._runtime()
        self.assertEqual(
            self.calls,
            [
                ("agree", "DFlash draft chain offers"),
                "prepare_sampled",
                "prepare_bcast",
                "attach_head",
            ],
        )
        self.assertTrue(self.bindings["target_logits_processor"].defer_plain_gather)
        self.assertEqual(runtime._round_bs, {1})
        self.assertEqual(runtime._aux._draft_kv_pool, "draft pool")
        self.assertEqual(runtime._kda._target_attn_backend, "target attention")

    def test_a_sampled_round_runs_the_measured_order(self):
        runtime = self._runtime()
        del self.calls[:]
        out, published = self._round(runtime, self._batch())
        self.assertEqual(
            self.calls,
            [
                "prepare_block",
                "embed",
                "compact_lens",
                "compact_bound",
                "compact_rebuild",
                "forward_batch",
                "bind",
                "stage_head",
                "draft_forward",
                "prepare_verify",
                "verify",
                "is_deferred_shard",
                "sampled_accept",
                "simulate",
                "kda_commit",
                "publish",
                "draft_aux",
            ],
        )
        # published once, between the KDA commit and the aux, with the simulated lengths
        self.assertEqual([t.tolist() for t in published], [[11]])
        self.assertEqual(out["new_seq_lens"].tolist(), [11])
        self.assertEqual(out["accept_lens"].tolist(), [3])
        self.assertIsNone(out["side_stream_done"])
        self.assertIsNone(self.verify_out.logits_output.next_token_logits)

    def test_a_greedy_round_takes_sglangs_accept_on_the_shard_argmax(self):
        runtime = self._runtime()
        del self.calls[:]
        self._round(runtime, self._batch(is_all_greedy=True))
        accepts = [c for c in self.calls if c[0] in ("accept_block", "sampled_accept")]
        self.assertEqual([c[0] for c in accepts], ["accept_block"])
        self.assertIn("deferred_argmax", self.calls)
        self.assertNotIn("simulate", self.calls)  # SGLang's accept simulates itself

    def test_the_verify_metadata_is_staged_beside_the_draft(self):
        """A target verify runner that stages its metadata early gets the block's own
        verify inputs right after the draft launch, before the verify, and the callable
        that rebuilds the track indices (run by the stage on its side stream); the event
        it waits on is recorded once the block is prepared."""
        log = self.calls.append
        staged = []
        self.bindings[
            "target_worker"
        ].model_runner.decode_cuda_graph_runner = types.SimpleNamespace(
            stages_verify_metadata_early=True,
            # The stage runs the track build on its side stream (here: at once).
            discard_verify_metadata_early=lambda: log("discard"),
            stage_verify_metadata_early=lambda **kw: (
                log("stage")
                or staged.append(
                    dict(
                        kw,
                        mamba_track_indices=kw["mamba_track_build"]()
                        if kw.get("mamba_track_build")
                        else None,
                    )
                )
                or True
            ),
        )

        class _Event:
            def record(self):
                log("inputs_ready")

        track = torch.tensor([7])

        def prepare_track(batch):
            log("track")
            batch.mamba_track_indices = track

        with (
            mock.patch.object(torch.cuda, "Event", _Event),
            mock.patch.object(self.rt, "prepare_mamba_track_for_verify", prepare_track),
        ):
            runtime = self._runtime()
            del self.calls[:]
            batch = self._batch(is_all_greedy=True)
            self._round(runtime, batch)
        names = [c for c in self.calls if isinstance(c, str)]
        # The stage rebuilds the track indices (once), after the draft launch.
        self.assertLess(names.index("stage"), names.index("track"))
        self.assertEqual(names.count("track"), 1)
        self.assertIs(staged[0]["mamba_track_indices"], track)
        self.assertLess(names.index("inputs_ready"), names.index("draft_forward"))
        self.assertLess(names.index("draft_forward"), names.index("stage"))
        self.assertLess(names.index("stage"), names.index("verify"))
        (kw,) = staged
        self.assertIs(kw["seq_lens"], batch.seq_lens)
        self.assertIs(kw["req_pool_indices"], batch.req_pool_indices)
        self.assertEqual(kw["max_seq_len"], int(batch.seq_lens_cpu.max()))
        # Without host lengths the verify (and so the stage) reads the reserved ones.
        with (
            mock.patch.object(torch.cuda, "Event", _Event),
            mock.patch.object(self.rt, "prepare_mamba_track_for_verify", prepare_track),
        ):
            batch = self._batch(is_all_greedy=True)
            batch.seq_lens_cpu = None
            batch.spec_info.nxt_kv_lens_cpu = torch.tensor([21])
            batch.spec_info.nxt_kv_lens_sum = 21
            self._round(runtime, batch)
        self.assertEqual(staged[-1]["max_seq_len"], 21 - self.BLOCK)
        # An idle batch rebuilds no track indices early (as prepare_for_verify): the
        # stage carries none and the verify input rebuilds as usual.
        inputs, verify_input_of = [], self.rt.DFlashVerifyInput
        del self.calls[:]
        with (
            mock.patch.object(torch.cuda, "Event", _Event),
            mock.patch.object(self.rt, "prepare_mamba_track_for_verify", prepare_track),
            mock.patch.object(
                self.rt,
                "DFlashVerifyInput",
                lambda **kw: inputs.append(kw) or verify_input_of(**kw),
            ),
        ):
            batch = self._batch(is_all_greedy=True)
            batch.forward_mode = types.SimpleNamespace(is_idle=lambda: True)
            self._round(runtime, batch)
        self.assertNotIn("track", self.calls)
        self.assertIsNone(staged[-1]["mamba_track_indices"])
        self.assertFalse(inputs[-1]["mamba_track_prepared"])
        # A staged build tells the verify input to skip its rebuild.
        with (
            mock.patch.object(torch.cuda, "Event", _Event),
            mock.patch.object(self.rt, "prepare_mamba_track_for_verify", prepare_track),
            mock.patch.object(
                self.rt,
                "DFlashVerifyInput",
                lambda **kw: inputs.append(kw) or verify_input_of(**kw),
            ),
        ):
            self._round(runtime, self._batch(is_all_greedy=True))
        self.assertTrue(inputs[-1]["mamba_track_prepared"])
        self.assertNotIn("discard", self.calls)
        # A verify that falls back to eager after the stage never takes it: the round
        # orders the main stream after the stage before the verify reads its track ids.
        verify_input = self.rt.DFlashVerifyInput()
        graph_prepare = verify_input.prepare_for_verify
        verify_input.prepare_for_verify = lambda *a, **k: (
            graph_prepare(*a, **k)[0],
            False,
        )
        del self.calls[:]
        try:
            with (
                mock.patch.object(torch.cuda, "Event", _Event),
                mock.patch.object(
                    self.rt, "prepare_mamba_track_for_verify", prepare_track
                ),
            ):
                self._round(runtime, self._batch(is_all_greedy=True))
        finally:
            verify_input.prepare_for_verify = graph_prepare
        names = [c for c in self.calls if isinstance(c, str)]
        self.assertLess(names.index("stage"), names.index("discard"))
        self.assertLess(names.index("discard"), names.index("verify"))

    def test_rounds_it_does_not_serve_go_to_sglang_before_any_launch(self):
        runtime = self._runtime()
        cases = {
            "grammar": dict(has_grammar=True),
            "logprob": dict(return_logprob=True),
            "bs 2": dict(seq_lens=torch.tensor([5, 6])),
        }
        sampling = {
            "penalties": dict(step_penalties=object()),
            "logit bias": dict(logit_bias=torch.zeros(1)),
            "custom logit processor": dict(has_custom_logit_processor=True),
            "watermark": dict(watermark=object()),
            "sampling mask": dict(sampling_mask_batch_indices=[0]),
        }
        for name, fields in [*cases.items(), *sampling.items()]:
            with self.subTest(name):
                batch = self._batch(**(fields if name in sampling else {}))
                if name in cases:
                    batch.__dict__.update(fields)
                del self.calls[:]
                out, published = self._round(runtime, batch)
                self.assertIsNone(out)
                self.assertEqual((self.calls, published), ([], []))

    def test_the_decode_graph_flag_counts_only_under_mlp_sync(self):
        """SGLang sets can_run_decode_cuda_graph only under MLP sync; without it the
        flag stays False and the round still runs here."""
        for mlp_sync, served in ((False, True), (True, False)):
            with (
                self.subTest(mlp_sync=mlp_sync),
                patch.object(self.rt, "require_mlp_sync", return_value=mlp_sync),
            ):
                runtime = self._runtime()
                batch = self._batch()
                batch.can_run_decode_cuda_graph = False
                del self.calls[:]
                out, published = self._round(runtime, batch)
                self.assertEqual(out is not None, served)
                self.assertEqual(bool(self.calls), served)

    def test_sampled_rounds_the_megakernel_accept_does_not_serve_take_sglangs(self):
        """Top-k/top-p, block verification, no sampled-accept build: SGLang's sampled
        accept on the gathered logits, then the megakernel rank-0 broadcast of its
        decision; the greedy accept is SGLang's as before."""
        for name, change, sampling in (
            ("top-p", lambda: None, dict(need_top_p_sampling=True)),
            ("top-k", lambda: None, dict(need_top_k_sampling=True)),
            (
                "block verification",
                lambda: setattr(self.spec, "speculative_use_block_verification", True),
                {},
            ),
            (
                "no sampled accept",
                lambda: setattr(
                    self.target, "prepare_sampled_accept", lambda **kw: False
                ),
                {},
            ),
        ):
            with (
                self.subTest(name),
                patch.object(self, "spec", copy.copy(self.spec)),
                patch.object(self, "target", copy.copy(self.target)),
            ):
                change()
                self.verify_out.logits_output.next_token_logits = "shard"
                self.verify_out.logits_output.hidden_states = torch.zeros(8, 4)
                runtime = self._runtime()
                del self.calls[:]
                out, _ = self._round(runtime, self._batch(**sampling))
                self.assertIsNotNone(out)
                accept = self.calls[self.calls.index("verify") + 1 :]
                self.assertEqual(
                    accept[:5],
                    [
                        "is_deferred_shard",
                        "gather",
                        "adjust",
                        "sglang_sampled_accept",
                        "rank0_broadcast",
                    ],
                )
                self.assertNotIn("sampled_accept", self.calls)
                out, _ = self._round(runtime, self._batch(is_all_greedy=True))
                self.assertIsNotNone(out)
                self.assertIn("kda_commit", self.calls)
        # A block-verification setup never builds the per-token megakernel accept.
        self.spec.speculative_use_block_verification = True
        del self.calls[:]
        self._runtime()
        self.assertNotIn("prepare_sampled", self.calls)

    def _layout_cases(self):
        bindings = self.bindings
        return {
            "decode graphs [1, 2, 4]": lambda: setattr(
                self.graphs.graph.cuda_graph_config.decode, "bs", [1, 2, 4]
            ),
            "block 5": lambda: (
                bindings.__setitem__("block_size", 5),
                setattr(self, "hidden_rows", 5),
            ),
            "no aux": lambda: setattr(self.chain, "draft_aux_rows", ()),
            "ring": lambda: setattr(
                self.spec, "speculative_dflash_draft_kv_ring", True
            ),
            "sliding window": lambda: setattr(
                bindings["draft_model_runner"].runner_ids, "space", lambda kind: "swa"
            ),
            "KDA state": lambda: setattr(self, "kda_state", None),
        }

    @contextlib.contextmanager
    def _changed(self, change):
        bindings = self.bindings
        saved = (
            dict(self.chain.__dict__),
            dict(self.spec.__dict__),
            dict(bindings),
            dict(bindings["draft_model_runner"].runner_ids.__dict__),
            self.kda_state,
            self.hidden_rows,
        )
        change()
        try:
            yield
        finally:
            self.chain.__dict__.update(saved[0])
            self.spec.__dict__.update(saved[1])
            bindings.update(saved[2])
            bindings["draft_model_runner"].runner_ids.__dict__.update(saved[3])
            self.kda_state, self.hidden_rows = saved[4:]
            self.graphs.graph.cuda_graph_config.decode.bs = [1]

    def test_only_the_draft_kv_ring_sends_every_round_to_sglang(self):
        """The ring's block locations are written by SGLang's round inline: every round
        runs SGLang's, logged once. Every other layout the megakernel does not serve
        takes SGLang's phase inside the round."""
        for name, change in self._layout_cases().items():
            with self.subTest(name), self._changed(change):
                with self.assertLogs(self.rt.logger, "INFO") as logs:
                    runtime = self._runtime()
                    del self.calls[:]
                    out, published = self._round(runtime, self._batch())
                    self._round(runtime, self._batch())
                warnings = [r for r in logs.records if r.levelname == "WARNING"]
                if name == "ring":
                    self.assertEqual((out, self.calls, published), (None, [], []))
                    (warning,) = warnings
                    self.assertIn("every round runs SGLang's round", warning.message)
                    continue
                self.assertEqual(warnings, [])
                self.assertIsNotNone(out)
                self.assertEqual(len(published), 1)

    def test_the_shared_draft_mapping_without_a_draft_window(self):
        self.spec.speculative_draft_window_size = None
        runtime = self._runtime()
        del self.calls[:]
        out, _ = self._round(runtime, self._batch())
        self.assertIsNotNone(out)
        self.assertNotIn("compact_lens", self.calls)
        self.assertIn("bind (shared mapping)", self.calls)

    def test_gathered_logits_of_a_greedy_batch_take_the_adjusted_argmax(self):
        """SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER=0: no sampled accept is built, sampled
        rounds take SGLang's accept, a greedy round accepts on the gathered logits."""
        lp = self.bindings["target_logits_processor"]
        lp.is_deferred_shard = lambda x: self.calls.append("is_deferred_shard") or False
        plain = types.SimpleNamespace(is_set=lambda: True, get=lambda: False)
        with patch.object(
            self.rt,
            "envs",
            types.SimpleNamespace(SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER=plain),
        ):
            runtime = self._runtime()
        self.assertNotIn("prepare_sampled", self.calls)
        self.assertFalse(lp.defer_plain_gather)
        del self.calls[:]
        self.assertIsNotNone(self._round(runtime, self._batch())[0])
        self.assertIn("sglang_sampled_accept", self.calls)
        self.assertNotIn("gather", self.calls)  # already gathered
        logits = torch.zeros(8, 32)
        logits[:, 5] = 1.0
        self.verify_out.logits_output.next_token_logits = logits
        del self.calls[:]
        self._round(runtime, self._batch(is_all_greedy=True))
        ((_, target_predict),) = [c for c in self.calls if c[0] == "accept_block"]
        self.assertEqual(target_predict.tolist(), [5] * 8)
        self.assertLess(
            self.calls.index("adjust"),
            self.calls.index(("accept_block", target_predict)),
        )

    def test_no_recurrent_commit_and_a_domino_draft_follow_sglangs_round(self):
        if not self.STOCK:
            self.skipTest(
                "without SGLang's phases a draft off the chain's head runs SGLang's round"
            )
        self.bindings["need_mamba_verify_commit"] = False
        # A GRU Domino draft has no selector, so no MK head; its own sampler proposes
        # greedy picks and draws no q.
        self.bindings["draft_model"].draft_config.is_domino = True
        self.chain.draft_head_requests = ()
        self.bindings["draft_sampler"].sampling_enabled = False
        runtime = self._runtime()
        del self.calls[:]
        # SGLang's round verifies a sampled batch of such a draft with its target-only
        # sampled verify (no bound member): handed back before any launch.
        out, _ = self._round(runtime, self._batch())
        self.assertIsNone(out)
        self.assertEqual(self.calls, [])
        # A greedy batch takes the greedy accept here, with no KDA commit.
        out, _ = self._round(runtime, self._batch(is_all_greedy=True))
        self.assertIsNotNone(out)
        self.assertNotIn("kda_commit", self.calls)
        self.assertNotIn("sampled_accept", self.calls)
        self.assertIn("deferred_argmax", self.calls)

    def test_the_sampled_accept_is_built_where_a_round_can_run_it(self):
        """The sampled accept (a collective build out of the KV budget) serves rounds
        with or without the chain once SGLang's phases are bound; without them, only
        rounds on a chain with its aux and head."""
        for name, offer in {
            "no aux": "draft_aux_rows",
            "no head": "draft_head_requests",
        }.items():
            with self.subTest(name):
                saved = dict(self.chain.__dict__)
                setattr(self.chain, offer, ())
                del self.calls[:]
                self._runtime()
                self.assertEqual("prepare_sampled" in self.calls, self.STOCK)
                self.chain.__dict__.update(saved)
        del self.calls[:]
        self._runtime()
        self.assertIn("prepare_sampled", self.calls)

    def _phases(self):
        with self.assertLogs(self.rt.logger, "INFO") as logs:
            runtime = self._runtime()
        (line,) = [m for m in logs.output if "DFLASH round phases" in m]
        return runtime, line.split("DFLASH round phases: ")[1]

    def _tp8_q5(self):
        """TP8/DCP8 Q5: no draft on the chain (its spec declines TP8), block 5, decode
        graphs 1..8, block verification."""
        self.bindings["block_size"] = 5
        self.graphs.graph.cuda_graph_config.decode.bs = list(range(1, 9))
        self.spec.speculative_use_block_verification = True
        self.addCleanup(setattr, self.graphs.graph.cuda_graph_config.decode, "bs", [1])
        built = patch.object(self.rt, "built_megakernel", lambda model: None)
        built.start()
        self.addCleanup(built.stop)
        self.hidden_rows = 5
        self.verify_out.logits_output.hidden_states = None

    def test_each_setup_picks_its_phases_once(self):
        """TP16 measured: every phase on the megakernel; TP16 with decode graphs
        [1, 2, 4]: SGLang's draft (the head serves bs 1 only), the megakernel aux at bs
        1; TP8 Q5: SGLang's draft, aux and accept beside the megakernel verify,
        broadcast and KDA commit."""
        _, line = self._phases()
        self.assertEqual(
            line,
            "draft=mk aux=mk accept=mk broadcast=mk kda_commit=mk (batch sizes [1])",
        )
        self.graphs.graph.cuda_graph_config.decode.bs = [1, 2, 4]
        runtime, line = self._phases()
        self.assertEqual(
            line,
            "draft=sglang aux=mk at batch sizes [1], else sglang accept=mk "
            "broadcast=mk kda_commit=mk (batch sizes [1, 2, 3, 4])",
        )
        self.assertIsNone(runtime._sampler)  # the worker folds its own sampler in
        self._tp8_q5()
        del self.calls[:]
        runtime, line = self._phases()
        self.assertEqual(
            line,
            "draft=sglang aux=sglang accept=sglang broadcast=mk kda_commit=mk "
            "(batch sizes [1, 2, 3, 4, 5, 6, 7, 8])",
        )
        self.assertNotIn("attach_head", self.calls)

    def test_the_head_and_aux_serve_only_their_sizes(self):
        """Decode graphs [1, 2, 4]: the head runs no graph unless it serves every one,
        even where the chain runs the rows; the aux is picked per round, on the
        megakernel only at the rows the chain offers."""
        self.graphs.graph.cuda_graph_config.decode.bs = [1, 2, 4]
        self.addCleanup(setattr, self.graphs.graph.cuda_graph_config.decode, "bs", [1])
        self.chain.widths = (8, 16, 32)
        runtime, line = self._phases()
        self.assertTrue(line.startswith("draft=sglang "), line)
        for bs, aux in ((1, "draft_aux"), (2, ("sglang_aux", None))):
            with self.subTest(bs=bs):
                self.hidden_rows = bs * self.BLOCK
                self.verify_out.logits_output.hidden_states = None
                batch = self._batch(is_all_greedy=True)
                batch.seq_lens = torch.arange(bs) + 5
                del self.calls[:]
                out, _ = self._round(runtime, batch)
                self.assertIsNotNone(out)
                self.assertEqual(self.calls[-1], aux)

    def test_a_tp8_round_composes_sglangs_phases_with_the_megakernel(self):
        runtime = self._runtime()
        self._tp8_q5()
        runtime = self._runtime()
        del self.calls[:]
        batch = self._batch(need_top_p_sampling=True)
        draft_input = batch.spec_info
        out, published = self._round(runtime, batch)
        # SGLang's accept reads the round's draft input, not the verify's
        self.assertEqual(self.accept_inputs, [draft_input])
        self.assertEqual(
            self.calls,
            [
                "prepare_block",
                "embed",
                "compact_lens",
                "compact_bound",
                "compact_rebuild",
                "forward_batch",
                "bind",
                "stage_sglang_sampler",
                "draft_forward",
                "prepare_verify",
                "verify",
                "is_deferred_shard",
                "gather",
                "adjust",
                "sglang_sampled_accept",
                "rank0_broadcast",
                "simulate",
                "kda_commit",
                "publish",
                ("sglang_aux", None),
            ],
        )
        self.assertEqual([t.tolist() for t in published], [[11]])
        self.assertIsNone(out["side_stream_done"])
        # greedy: SGLang's accept on the shard's argmax, no broadcast
        del self.calls[:]
        self._round(runtime, self._batch(is_all_greedy=True))
        self.assertIn("deferred_argmax", self.calls)
        self.assertNotIn("rank0_broadcast", self.calls)

    def test_sglangs_aux_on_its_side_stream_is_joined_and_reported(self):
        joins = []
        self.bindings["aux_overlap"] = True
        self.bindings["join_aux"] = lambda: joins.append(len(self.calls))
        self._tp8_q5()
        runtime = self._runtime()
        del self.calls[:]
        out, _ = self._round(runtime, self._batch())
        # joined right before the draft forward, which reads the draft KV
        self.assertEqual(joins, [self.calls.index("draft_forward")])
        self.assertEqual(out["side_stream_done"], "aux event")
        # a sliding-window draft hands SGLang's aux its locations
        self.swa_loc = "swa locations"
        self._round(runtime, self._batch())
        self.assertIn(("sglang_aux", "swa locations"), self.calls)

    def test_a_kda_state_the_kernel_does_not_fold_takes_sglangs_commit(self):
        """kda_commit_serves: the kernel folds at most 8 steps (Q16 does not fit)."""
        self.target.kda_commit_serves = lambda state: False
        runtime, line = self._phases()
        self.assertIn("kda_commit=sglang", line)
        del self.calls[:]
        self._round(runtime, self._batch())
        self.assertIn("sglang_commit", self.calls)
        self.assertNotIn("kda_commit", self.calls)

    def test_tp8_rounds_no_phase_serves_go_to_sglang_before_any_launch(self):
        self._tp8_q5()
        runtime = self._runtime()
        cases = {
            "bs 9": dict(seq_lens=torch.arange(9)),
            "grammar": dict(has_grammar=True),
            "logprob": dict(return_logprob=True),
        }
        for name, fields in cases.items():
            with self.subTest(name):
                batch = self._batch()
                batch.__dict__.update(fields)
                del self.calls[:]
                out, published = self._round(runtime, batch)
                self.assertIsNone(out)
                self.assertEqual((self.calls, published), ([], []))
        with patch.object(self.rt, "require_mlp_sync", return_value=True):
            runtime = self._runtime()
        batch = self._batch()
        batch.can_run_decode_cuda_graph = False
        del self.calls[:]
        self.assertEqual(self._round(runtime, batch), (None, []))
        self.assertEqual(self.calls, [])


class K31DFlashRuntimeCorrector(K31DFlashRuntimeRound):
    """A Domino transformer-corrector draft (no selector) on the draft chain: the draft
    layers on the megakernel inside SGLang's draft graph with the corrector's own
    rollout; SGLang's aux, which also appends the committed rows to the corrector's
    window; SGLang's sampled accept with the rollout's candidates and q (the megakernel
    accept serves only 16 or 32 candidates), then the megakernel's rank-0 broadcast;
    the megakernel KDA commit."""

    def setUp(self):
        super().setUp()
        if not self.rt._SERVES_CORRECTOR:
            self.skipTest("this SGLang binds no corrector state")
        log = self.calls.append
        self.chain.draft_head_requests = ()  # the chain's head serves selectors only
        self.spec.speculative_domino_candidate_pool_size = 2048
        self.bindings["draft_model"] = types.SimpleNamespace(
            candidate_selector=None,
            draft_config=types.SimpleNamespace(is_domino=True),
        )
        self.bindings["corrector"] = object()
        self.bindings["corrector_context"] = types.SimpleNamespace(
            verify_locs=lambda req_pool_indices, positions, commit_lens: (
                log(("corrector_locs", tuple(positions.shape)))
                or torch.zeros(positions.numel(), dtype=torch.int64)
            ),
            start_windows=lambda reqs, generation: log("start_windows"),
        )
        self.bindings["append_target_hidden_decode"] = lambda **kw: log(
            ("sglang_aux", kw["corrector_locs"] is not None)
        )
        self.mk_aux_window = (
            True  # _runtime's MK aux fake logs whether the window rides along
        )
        self.bindings["draft_sampler"].candidate_out = torch.zeros(8, 7, 2048)
        self.bindings["draft_sampler"].q_out = torch.zeros(8, 7, 2048)

    def test_init_builds_no_megakernel_accept_for_the_pool(self):
        """The pool's 2048 candidates are not a width the megakernel accept serves:
        it declines; the broadcast is built for SGLang's accept; no head attaches."""
        self.target.prepare_sampled_accept = lambda **kw: (
            self.calls.append(("prepare_sampled", kw["topk"])) or False
        )
        runtime = self._runtime()
        self.assertEqual(
            self.calls,
            [
                ("agree", "DFlash draft chain offers"),
                ("prepare_sampled", 2048),
                "prepare_bcast",
            ],
        )
        self.assertIsNone(runtime._megakernel_sampled)
        # The megakernel aux serves the rows and appends the corrector's window too.
        self.assertEqual(runtime._aux_rows, frozenset({self.BLOCK}))
        self.assertIsNotNone(runtime._broadcast)

    def test_a_sampled_corrector_round(self):
        self.target.prepare_sampled_accept = lambda **kw: False
        runtime = self._runtime()
        del self.calls[:]
        self._round(runtime, self._batch())
        self.assertEqual(
            self.calls,
            [
                "prepare_block",
                "embed",
                "compact_lens",
                "compact_bound",
                "compact_rebuild",
                "forward_batch",
                "bind",
                "stage_sglang_sampler",
                "draft_forward",
                "prepare_verify",
                "verify",
                "is_deferred_shard",
                "gather",
                "adjust",
                "sglang_sampled_accept",
                "rank0_broadcast",
                "simulate",
                "kda_commit",
                "publish",
                ("corrector_locs", (1, self.BLOCK)),
                ("draft_aux", True),
            ],
        )

    def test_a_greedy_corrector_round_takes_the_greedy_accept(self):
        self.target.prepare_sampled_accept = lambda **kw: False
        runtime = self._runtime()
        del self.calls[:]
        self._round(runtime, self._batch(is_all_greedy=True))
        self.assertIn("deferred_argmax", self.calls)
        self.assertNotIn("sglang_sampled_accept", self.calls)
        self.assertEqual(self.calls[-1], ("draft_aux", True))

    def test_a_sampled_round_whose_draft_draws_no_q_goes_to_sglang(self):
        """A corrector with no candidate pool draws no q: no megakernel accept is asked
        for; SGLang's round verifies a sampled batch with its target-only sampled
        verify, so the runtime hands the round back before any launch; greedy rounds
        stay here."""
        self.spec.speculative_domino_candidate_pool_size = 0
        self.bindings["draft_sampler"].sampling_enabled = False
        runtime = self._runtime()
        self.assertNotIn("prepare_sampled", self.calls)
        self.assertIsNone(runtime._megakernel_sampled)
        del self.calls[:]
        out, _ = self._round(runtime, self._batch())
        self.assertIsNone(out)
        self.assertEqual(self.calls, [])
        out, _ = self._round(runtime, self._batch(is_all_greedy=True))
        self.assertIsNotNone(out)
        self.assertIn("deferred_argmax", self.calls)

    def test_the_window_is_bound_after_the_kv_pools(self):
        """The worker allocates the corrector's window with the KV pools, after the
        runtime's __init__ and before the graphs capture (draft_sampler)."""
        context = self.bindings["corrector_context"]
        self.bindings["corrector_context"] = None
        runtime = self.rt.K31DFlashRuntime(self._binding(), self.target)
        self.assertIsNone(runtime._corrector_context)
        self.bindings["corrector_context"] = context
        runtime.draft_sampler(lm_head="lm_head")
        self.assertIs(runtime._corrector_context, context)

    def test_a_missing_window_fails_before_capture(self):
        self.bindings["corrector_context"] = None
        runtime = self.rt.K31DFlashRuntime(self._binding(), self.target)
        with self.assertRaisesRegex(RuntimeError, "without its window"):
            runtime.draft_sampler(lm_head="lm_head")

    def test_a_pd_decode_server_starts_windows_before_the_draft(self):
        self.bindings["corrector_cold_start"] = True
        runner = self.bindings["target_worker"].model_runner
        runner.req_to_token_pool.req_generation = None
        self.target.prepare_sampled_accept = lambda **kw: False
        runtime = self._runtime()
        del self.calls[:]
        batch = self._batch()
        batch.reqs = []
        self._round(runtime, batch)
        self.assertLess(
            self.calls.index("start_windows"), self.calls.index("draft_forward")
        )


# The round fixtures are shared; the selector draft's expectations are not.
for _name in dir(K31DFlashRuntimeRound):
    if _name.startswith("test_") and _name not in vars(K31DFlashRuntimeCorrector):
        setattr(K31DFlashRuntimeCorrector, _name, None)


class K31DFlashRuntimeRoundOnOlderSGLang(K31DFlashRuntimeRound):
    """Against an SGLang that binds none of its own phases the runtime is main's: every
    phase on the megakernel, and the rest handed back to SGLang's round."""

    STOCK = False

    def setUp(self):
        super().setUp()
        self.bindings = {
            name: value
            for name, value in self.bindings.items()
            if name not in self.rt.DFLASH_STOCK_BINDINGS
        }

    def test_init_builds_the_sampled_accept_and_arms_the_deferral_before_capture(self):
        self._runtime()
        self.assertEqual(
            self.calls,
            [("agree", "DFlash draft chain offers"), "prepare_sampled", "attach_head"],
        )

    def test_sampled_rounds_the_megakernel_accept_does_not_serve_take_sglangs(self):
        """Top-k/top-p and a block-verification or no sampled-accept build hand
        sampled rounds back; greedy rounds still run here."""
        for name, change, sampling in (
            ("top-p", lambda: None, dict(need_top_p_sampling=True)),
            ("top-k", lambda: None, dict(need_top_k_sampling=True)),
            (
                "block verification",
                lambda: setattr(self.spec, "speculative_use_block_verification", True),
                {},
            ),
            (
                "no sampled accept",
                lambda: setattr(
                    self.target, "prepare_sampled_accept", lambda **kw: False
                ),
                {},
            ),
        ):
            with (
                self.subTest(name),
                patch.object(self, "spec", copy.copy(self.spec)),
                patch.object(self, "target", copy.copy(self.target)),
            ):
                change()
                runtime = self._runtime()
                del self.calls[:]
                out, _ = self._round(runtime, self._batch(**sampling))
                self.assertEqual((out, self.calls), (None, []))
                out, _ = self._round(runtime, self._batch(is_all_greedy=True))
                self.assertIsNotNone(out)
                self.assertIn("kda_commit", self.calls)

    def test_only_the_draft_kv_ring_sends_every_round_to_sglang(self):
        """Every layout the megakernel does not serve sends every round to SGLang."""
        for name, change in self._layout_cases().items():
            with self.subTest(name), self._changed(change):
                with self.assertLogs(self.rt.logger, "WARNING") as logs:
                    runtime = self._runtime()
                    del self.calls[:]
                    out, published = self._round(runtime, self._batch())
                    self._round(runtime, self._batch())
                self.assertEqual((out, self.calls, published), (None, [], []))
                (warning,) = logs.output  # once, at the draft graph's capture
                self.assertIn("every round runs SGLang's round", warning)
        # The head stays off the draft graph only where it cannot serve it.
        self.graphs.graph.cuda_graph_config.decode.bs = [1, 2, 4]
        runtime = self.rt.K31DFlashRuntime(self._binding(), self.target)
        self.assertIsNone(runtime.draft_sampler(lm_head="lm_head"))
        self.graphs.graph.cuda_graph_config.decode.bs = [1]
        # Without a draft graph (cuda graphs off) the worker never asks for the head.
        runtime = self.rt.K31DFlashRuntime(self._binding(), self.target)
        out, _ = self._round(runtime, self._batch())
        self.assertIsNone(out)

    def test_gathered_logits_of_a_greedy_batch_take_the_adjusted_argmax(self):
        lp = self.bindings["target_logits_processor"]
        lp.is_deferred_shard = lambda x: False
        plain = types.SimpleNamespace(is_set=lambda: True, get=lambda: False)
        with patch.object(
            self.rt,
            "envs",
            types.SimpleNamespace(SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER=plain),
        ):
            runtime = self._runtime()
        self.assertIsNone(self._round(runtime, self._batch())[0])

    def test_each_setup_picks_its_phases_once(self):
        _, line = self._phases()
        self.assertEqual(
            line,
            "draft=mk aux=mk accept=mk broadcast=- kda_commit=mk (batch sizes [1])",
        )

    def test_a_tp8_round_composes_sglangs_phases_with_the_megakernel(self):
        self._tp8_q5()
        runtime = self._runtime()
        self.assertEqual(self._round(runtime, self._batch()), (None, []))

    test_sglangs_aux_on_its_side_stream_is_joined_and_reported = None
    test_the_head_and_aux_serve_only_their_sizes = None
    test_a_kda_state_the_kernel_does_not_fold_takes_sglangs_commit = None
    test_tp8_rounds_no_phase_serves_go_to_sglang_before_any_launch = None


class K31DFlashRuntimeGuard(unittest.TestCase):
    """SGLang's guard (sglang.srt.kernel_plugins.nvidia.kimi_k31_dflash_binding) against
    the runtime's declared bindings and guards, on the measured server arguments
    (G0/G2: TP16, page 64, block 8, FP8 draft KV, draft window 1024, decode graph bs
    [1]) and on setups it does not serve."""

    PATH = "sgl_nvidia_mega.kimi_k31.dflash.runtime_dcp1:K31DFlashRuntime"

    def setUp(self):
        try:
            from sglang.srt.kernel_plugins.nvidia import kimi_k31_dflash_binding
        except ImportError:
            self.skipTest("this SGLang has no DFlash runtime binding")
        from sglang.srt.kernel_plugins.nvidia import binding
        from sglang.srt.runtime_context import get_parallel, reset_context

        from sgl_nvidia_mega.kimi_k31.dflash.runtime_dcp1 import K31DFlashRuntime

        self.sgl, self.runtime = kimi_k31_dflash_binding, K31DFlashRuntime
        self.addCleanup(reset_context)
        self._publish()
        for patched in (
            get_parallel().override(tp_rank=0),
            patch.object(self.sgl, "is_cuda", return_value=True),
            patch.object(self.sgl, "mambaish_config", return_value=object()),
            patch.object(binding, "_gather_tp", side_effect=lambda v, group=None: [v]),
            patch.object(self.sgl, "built_megakernel"),
        ):
            patched.__enter__()
            self.addCleanup(patched.__exit__, None, None, None)
        self.sgl.built_megakernel.return_value = types.SimpleNamespace(
            dflash_runtime=self.PATH
        )
        config = types.SimpleNamespace(dtype=torch.bfloat16)
        self.worker = types.SimpleNamespace(
            model_runner=types.SimpleNamespace(model_config=config),
            draft_model_runner=types.SimpleNamespace(
                model_config=types.SimpleNamespace(
                    hf_config=types.SimpleNamespace(architectures=["DFlash2DraftModel"])
                )
            ),
            block_size=8,
            use_compact_draft_cache=True,
            draft_kv_ring=None,
            selector=object(),
            _selector_sampling_enabled=True,
            lilicorr=None,
            corrector=None,
            _is_domino=False,
            _block_verification=False,
            _full_embed_gpu=None,
            _use_aux_graph=True,
        )

    def _publish(self, tp_size=16, graph_bs=(1,)):
        from sglang.srt.model_executor.cuda_graph_config import (
            default_cuda_graph_config,
            with_phase,
        )
        from sglang.srt.runtime_context import publish
        from sglang.srt.server_args import ServerArgs

        publish(
            ServerArgs(
                model_path="dummy",
                tp_size=tp_size,
                page_size=64,
                kv_cache_dtype="fp8_e4m3",
                speculative_algorithm="DFLASH",
                speculative_num_draft_tokens=8,
                speculative_draft_kv_cache_dtype="fp8_e4m3",
                speculative_draft_window_size=1024,
                enable_nvidia_megakernel=True,
                cuda_graph_config=with_phase(
                    default_cuda_graph_config(), "decode", bs=list(graph_bs)
                ),
            ),
            role="test",
        )

    def test_no_setup_declines_the_runtime(self):
        """The runtime declares no setup guard it declines on: SGLang binds it on the
        measured setup, at TP8 and with decode graphs [1, 2, 4] alike, with or without a
        corrector draft (it serves both where SGLang binds the corrector's state); the
        target build and the draft chain decide what runs (K31DFlashRuntimeRound)."""
        serves_corrector = {
            "corrector",
            "corrector_cold_start",
        } <= self.sgl.BINDINGS.keys()
        self.assertEqual(
            self.runtime.guards,
            {"corrector": frozenset({False, True})} if serves_corrector else {},
        )
        correctors = (None, object()) if serves_corrector else (None,)
        for tp_size, graph_bs in ((16, (1,)), (8, (1,)), (16, (1, 2, 4))):
            for corrector in correctors:
                with self.subTest(
                    tp_size=tp_size, graph_bs=graph_bs, corrector=corrector
                ):
                    self._publish(tp_size=tp_size, graph_bs=graph_bs)
                    self.worker.corrector = corrector
                    # As bind_dflash_runtime: corrector drafts are declined by default.
                    expected = {"corrector": False, **self.runtime.guards}
                    guard = self.sgl.DFlashGuard(expected)
                    self.assertEqual(guard.unmet(self.worker), [])
                    self.sgl.DFlashBinding(
                        self.worker, frozenset(self.runtime.bindings)
                    )

    def test_a_single_value_guard_still_declines_the_other_value(self):
        if "corrector" not in self.sgl.GUARDS:
            self.skipTest("this SGLang has no corrector guard")
        self.worker.corrector = object()
        unmet = self.sgl.DFlashGuard({"corrector": False}).unmet(self.worker)
        self.assertEqual(unmet, ["corrector is True, expected False"])


