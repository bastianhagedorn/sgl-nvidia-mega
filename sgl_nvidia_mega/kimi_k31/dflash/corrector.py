# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The megakernel rollout of a transformer-corrector draft (sglang#52165).

``K31DFlashRuntime.draft_sampler`` returns ``MegakernelCorrectorDraftSampler`` for a
corrector draft whose rollout ``ClusterRollout`` serves (``rollout_refusals``). It is
SGLang's ``CorrectorDraftSampler`` (built through the ``corrector_sampler`` binding: the
token table, the context window, the head and the output buffers) with the head and the
rollout replaced inside the draft graph:

* the candidate pool on ``CorrectorPoolHead`` (one multimem all-gather of each rank's top
  candidates instead of SGLang's NCCL rings), where its refusals allow, else SGLang's
  ``corrector_unary_scores``;
* SGLang's window gather and the two input projections;
* the whole block's rollout in one CuTe launch (one 8-CTA cluster per request) instead
  of ~30 launches per slot.

The eager draft (a batch past the captured graphs) keeps SGLang's sampler.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F
from sglang.srt.speculative.domino_utils import corrector_unary_scores

from ..sm103.draft.corrector_cluster import ClusterRollout
from .head import CorrectorPoolHead

# The SGLang names this module reads, by file under the sglang package; test/unit/test_contract.py pins them.
# (tp_group is SGLang's GroupCoordinator: world_size, rank_in_group, device_group, cpu_group.)
SGLANG_READS = {
    "srt/speculative/domino_utils.py": ("corrector_unary_scores",),
    "srt/speculative/domino_corrector.py": (
        "CorrectorDraftSampler",
        "corrector",
        "block_size",
        "context",
        "token_inputs",
        "lm_head",
        "embed_proj",
        "tp_group",
        "vocab_size",
        "num_unary_slots",
        "candidate_pool_size",
        "sampling_enabled",
        "max_bs",
        "out",
        "temperatures",
        "greedy_mask",
        "candidate_out",
        "q_out",
        "stage_sampling_params",
        "eager_sampling",
        "propose",
        "gather",
        "_rollout_plan",
        "input_token",
        "input_hidden",
        "context_window",
        "head_dim",
        "output_norm",
    ),
}

def rollout_refusals(stock: Any, *, graph_bs) -> list[str]:
    """Why the megakernel rollout cannot run this corrector draft's captured graphs."""
    corrector = stock.corrector
    width = int(corrector.input_token.weight.shape[0])
    slots = int(stock.block_size) - 1
    pool = min(int(stock.candidate_pool_size), int(stock.vocab_size))
    reasons = []
    if int(stock.num_unary_slots) != 0:
        reasons.append(f"{stock.num_unary_slots} uncorrected draft slots")
    if not 0 < pool < int(stock.vocab_size):
        reasons.append(f"no candidate pool (size {stock.candidate_pool_size})")
    if corrector.input_token.weight.dtype != torch.bfloat16:
        reasons.append(f"corrector weights in {corrector.input_token.weight.dtype}")
    reasons += ClusterRollout.refusals(
        width=width,
        heads=width // int(corrector.head_dim),
        head_dim=int(corrector.head_dim),
        slots=slots,
        pool=pool,
        window=int(corrector.context_window),
        emb=int(stock.embed_proj[0].weight.shape[0]),
        max_bs=max(graph_bs),
        sms=torch.cuda.get_device_properties(stock.out.device).multi_processor_count
        if stock.out.is_cuda
        else 160,
    )
    return reasons


class MegakernelCorrectorDraftSampler:
    """SGLang's corrector sampler with the megakernel rollout inside the draft graph."""

    def __init__(self, stock: Any, head: Optional[CorrectorPoolHead] = None):
        self._stock = stock
        # The candidate pool on one NVLink hop, or None: SGLang's head (its collectives).
        self._head = head
        corrector = stock.corrector
        self.block_size = int(stock.block_size)
        self.slots = self.block_size - 1
        self.pool = min(int(stock.candidate_pool_size), int(stock.vocab_size))
        self.sampling_enabled = bool(stock.sampling_enabled)
        self.max_bs = stock.max_bs
        # the buffers the worker and the round read after a replay
        self.out = stock.out
        self.candidate_out = stock.candidate_out
        self.q_out = stock.q_out
        embed_proj = stock.embed_proj
        width = int(corrector.input_token.weight.shape[0])
        hidden = int(embed_proj[0].weight.shape[1]) - width
        # SGLang's output head runs in FP32 on the projector's hidden columns.
        self._hidden_head = embed_proj[0].weight[:, :hidden].float().contiguous()
        self._rollout = ClusterRollout(
            plan=corrector._rollout_plan(self.slots),
            corrector=corrector,
            embed_proj=embed_proj,
            token_inputs=stock.token_inputs,
            slots=self.slots,
            pool=self.pool,
            sampled=self.sampling_enabled,
        )
        # Exp(1) noise of each slot's draw, [slots, bs, pool] for the replay's bs.
        self._noise = torch.empty(
            (self.slots * int(stock.max_bs) * self.pool if self.sampling_enabled else 1,),
            dtype=torch.float32,
            device=stock.out.device,
        )

    # ---- SGLang's sampler interface

    def stage_sampling_params(self, *, bs: int, sampling_info) -> None:
        self._stock.stage_sampling_params(bs=bs, sampling_info=sampling_info)

    def eager_sampling(self, *, bs: int, sampling_info):
        return self._stock.eager_sampling(bs=bs, sampling_info=sampling_info)

    def propose(self, **kwargs):
        """An eager block: SGLang's rollout."""
        return self._stock.propose(**kwargs)

    def capture_hook(self, runner, out, forward_batch, num_tokens) -> None:
        """Draft graph tail hook: the block's proposals (and, sampled, each slot's q over
        the pool) into ``out`` / ``candidate_out`` / ``q_out``."""
        del runner, num_tokens
        stock = self._stock
        block, slots, pool = self.block_size, self.slots, self.pool
        bs = out.hidden_states.shape[0] // block
        hidden = out.hidden_states.view(bs, block, -1)[:, 1:]
        context_kv, context_mask = stock.context.gather(
            forward_batch.req_pool_indices,
            forward_batch.positions.view(bs, block)[:, 0],
        )
        if self._head is not None:
            unary_scores, candidate_ids = self._head(hidden)
        else:
            _, unary_scores, candidate_ids = corrector_unary_scores(
                hidden,
                stock.lm_head,
                tp_group=stock.tp_group,
                vocab_size=stock.vocab_size,
                num_unary_slots=0,
                candidate_pool_size=stock.candidate_pool_size,
                in_cuda_graph=True,
            )
        corrector = stock.corrector
        hidden_query = corrector.input_hidden(hidden)
        hidden_part = F.linear(hidden.to(torch.float32), self._hidden_head)
        noise = None
        if self.sampling_enabled:
            # The draws SGLang's rollout makes, one [bs, pool] Exp(1) tensor per slot.
            noise = self._noise[: slots * bs * pool].view(slots, bs, pool)
            for slot in range(slots):
                noise[slot].exponential_()
        self._rollout.run(
            # A block's first id is its anchor; the kernel reads [bs] at unit stride (a
            # [1] view keeps its block stride through .contiguous()).
            anchors=forward_batch.input_ids.view(bs, block)[:, 0].clone(
                memory_format=torch.contiguous_format
            ),
            hidden_query=hidden_query,
            hidden_part=hidden_part,
            context=context_kv,
            valid=context_mask.to(torch.uint8),
            base=unary_scores.contiguous(),
            candidate_ids=candidate_ids.contiguous(),
            noise=noise,
            temperatures=stock.temperatures[:bs],
            greedy=stock.greedy_mask[:bs].view(torch.uint8),
            out=stock.out[: bs * slots],
            q_out=stock.q_out[:bs],
        )
        if self.sampling_enabled:
            stock.candidate_out[:bs].copy_(candidate_ids[:, None, :].expand(-1, slots, -1))


def build_corrector_sampler(
    build_stock: Any, *, graph_bs
) -> tuple[Optional[MegakernelCorrectorDraftSampler], list[str], list[str]]:
    """The megakernel corrector sampler over SGLang's (``build_stock(max_bs=...)``), or
    None, and why not; then why its head stays SGLang's (empty: the one-hop pool head).
    Collective (the head's rendezvous); every decision is the same on every rank."""
    stock = build_stock(max_bs=max(graph_bs))
    reasons = rollout_refusals(stock, graph_bs=graph_bs)
    if reasons:
        return None, reasons, []
    head, head_why = CorrectorPoolHead.build(
        lm_head=stock.lm_head,
        tp_group=stock.tp_group,
        vocab_size=stock.vocab_size,
        pool=min(int(stock.candidate_pool_size), int(stock.vocab_size)),
        slots=int(stock.block_size) - 1,
        max_bs=max(graph_bs),
    )
    return MegakernelCorrectorDraftSampler(stock, head), [], head_why
