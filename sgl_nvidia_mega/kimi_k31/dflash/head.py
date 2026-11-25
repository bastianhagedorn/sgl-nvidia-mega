# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The corrector draft's candidate pool on one NVLink hop (sglang#52165's head).

SGLang's ``corrector_unary_scores`` scores a block's draft slots on the vocab-sharded
lm_head and builds one block-shared pool of ``K`` candidates: at one request it
all-gathers the full vocabulary's logits (an NCCL ring) and takes the top ``K`` of their
max over the slots; at more it takes each shard's top ``K``, all-gathers their scores and
ids (two NCCL rings), takes the top ``K`` of those, and all-reduces the chosen
candidates' slot logits.

``CorrectorPoolHead`` does the same selection at every batch size with one collective:
each rank takes its shard's top ``K`` of the max over the slots and publishes those
candidates' slot logits and global ids in one multimem all-gather (SGLang's
``triton_symm_mem_ag``, one NVLink multicast store per rank); every rank then takes the
same top ``K`` of the gathered candidates and reads their slot logits from the gathered
rows. Both selections are one CuTe launch each (``pool_select``: an 8-CTA cluster per
request, radix select on the BF16 keys). Per request: the shard's lm_head GEMM, select,
one multimem all-gather, select.

Numerics (declared): the pool's set and its base logits are SGLang's (the logits are the
same BF16 products, gathered rather than all-reduced, and the global top ``K`` of the
shards' top ``K`` is the global top ``K``), except where candidates tie at the pool's
boundary (either may enter). The pool's order is the selection's own; SGLang's order is
unspecified too (``torch.topk(sorted=False)``) and differs between its two paths, and the
corrector's picks read the pool by candidate, so only exact score ties and the draw's
noise-to-candidate pairing depend on it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    all_gather_inner,
    create_state,
)

from ..sm103.draft.pool_select import CTAS, THREADS, select_pool, select_rank

# The SGLang names this module reads, by file under the sglang package; test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/distributed/device_communicators/triton_symm_mem_ag.py": (
        "all_gather_inner",
        "create_state",
    ),
}


class CorrectorPoolHead:
    """``head(hidden [bs, slots, H])`` -> (base [bs, slots, K] BF16, candidate ids
    [bs, K] int64), the same on every rank of ``group``. Collective at construction (the
    symmetric buffer's rendezvous) and at every call."""

    @classmethod
    def build(cls, *, lm_head, tp_group, vocab_size, pool, slots, max_bs):
        """The head over SGLang's TP ``tp_group`` (a GroupCoordinator), or None and why
        not. Collective; the decision is the same on every rank (multicast agreed)."""
        shard = getattr(lm_head, "shard_indices", None)
        world = int(tp_group.world_size)
        if shard is None:
            return None, ["an lm_head without vocab shards"]
        reasons = cls.refusals(
            world=world,
            vocab_size=int(vocab_size),
            pool=int(pool),
            num_org=int(shard.num_org_elements),
            padded=int(shard.num_org_elements_padded),
            slots=int(slots),
        )
        if int(getattr(shard, "num_added_elements", 0)):
            reasons.append("added vocabulary")
        if reasons:
            return None, reasons
        head = cls(
            lm_head=lm_head,
            group=tp_group.device_group,
            rank=tp_group.rank_in_group,
            world=world,
            vocab_size=vocab_size,
            pool=pool,
            slots=slots,
            max_bs=max_bs,
        )
        # Every rank gathers on the same path, or none does.
        multicast = torch.tensor([int(head.state.symm_mem_hdl.multicast_ptr != 0)])
        torch.distributed.all_reduce(
            multicast, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
        )
        if not multicast.item():
            return None, ["a TP group without NVLink multicast"]
        return head, []

    def __init__(self, *, lm_head, group, rank, world, vocab_size, pool, slots, max_bs):
        shard = lm_head.shard_indices
        self.weight = lm_head.weight[: int(shard.num_org_elements_padded)]
        self.num_org = int(shard.num_org_elements)
        self.vocab_start = int(shard.org_vocab_start_index)
        self.world, self.slots = int(world), int(slots)
        self.pool = min(int(pool), int(vocab_size))
        self.local_k = min(self.pool, self.num_org)
        # a request's published row: its slot logits [slots, k], then its ids [k] int32
        self.width = (self.slots + 2) * self.local_k
        self.state = create_state(
            group, int(rank), max_tokens=int(max_bs), hidden_size=self.world * self.width
        )
        dev = self.weight.device
        self.row = torch.empty((int(max_bs), self.width), dtype=torch.bfloat16, device=dev)
        self.base = torch.empty((int(max_bs), self.slots, self.pool), dtype=torch.bfloat16, device=dev)
        self.cand = torch.empty((int(max_bs), self.pool), dtype=torch.int64, device=dev)

    @staticmethod
    def refusals(*, world, vocab_size, pool, num_org, padded, slots) -> list[str]:
        reasons = []
        if world < 2:
            reasons.append("one rank (no exchange)")
        if pool > world * min(pool, num_org):
            reasons.append(f"shards of {num_org} cannot cover a pool of {pool}")
        if ((slots + 2) * min(pool, num_org)) % 8:
            reasons.append("a published row of a width not a multiple of 8")
        if padded % (CTAS * THREADS):
            reasons.append(f"a shard of {padded} (the select splits {CTAS * THREADS} ways)")
        if (world * min(pool, num_org)) % (CTAS * THREADS):
            reasons.append(f"{world} x {min(pool, num_org)} gathered candidates (split {CTAS * THREADS} ways)")
        if padded * world < vocab_size:
            reasons.append("shards that do not cover the vocabulary")
        return reasons

    def __call__(self, hidden: torch.Tensor):
        bs, slots, _ = hidden.shape
        k, world = self.local_k, self.world
        local = F.linear(hidden.reshape(bs * slots, -1), self.weight).view(bs, slots, -1)
        row = self.row[:bs]
        select_rank(local, row, num_org=self.num_org, vocab_start=self.vocab_start, k=k)
        gathered = all_gather_inner(self.state, row, world * self.width, safe=False)
        base, cand = self.base[:bs], self.cand[:bs]
        select_pool(gathered, base, cand, world=world, slots=slots, k=k, pool=self.pool)
        return base, cand
