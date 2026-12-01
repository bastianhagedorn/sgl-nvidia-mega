# Kimi K3.1 AgentX (GB300 x16, TP16, concurrency 1): RadixArk branches

Two branches carry everything needed to reproduce the measurement below:

| Repository | Branch | Contents |
| --- | --- | --- |
| [Oasis-Git/sglang](https://github.com/Oasis-Git/sglang/tree/k31-agentx/radixark) | `k31-agentx/radixark` | sglang `main` at `972a1ae0` + [sgl-project/sglang#52165](https://github.com/sgl-project/sglang/pull/52165) (Domino transformer corrector, head `aa6743ce`) + the 9 SGLang PRs below |
| [sgl-project/sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega/tree/k31-agentx/radixark) | `k31-agentx/radixark` | sgl-nvidia-mega `main` at `f46f47d8` + [sgl-project/sgl-nvidia-mega#87](https://github.com/sgl-project/sgl-nvidia-mega/pull/87) (branch `kimi-k31-dflash-round-per-phase` at `5a0fa817`) + the 24 sgl-nvidia-mega PRs below + three commits listed under "Combined-tree commits" + this directory |

Each PR (or stack of PRs) is one merge commit, in the order below; conflicts between PRs are resolved in those merge
commits and described in their messages. The trees are exactly the ones that were measured.

## Results

Kimi K3.1 (`moonshotai/Kimi-K3.1-Pro@d9e99b07`), DFlash with the Domino corrector drafter
(`RadixArk/Kimi-K3.1-Dflash2-Preview-v2@cc843662`), GB300, 4 nodes x 4 GPUs, TP16, DCP 1, concurrency 1, AgentX
(`semianalysis_cc_traces_weka_062126`, seed 42, agentx-harness 1.0.12), plain SGLang server (`serve.sh`).
**Simulated speculative acceptance 4.01** (`SGLANG_SIMULATE_ACC_LEN=4.01`, a measurement setting): every verify step
accepts as if the mean acceptance length were 4.01.

Metric: **1000 / P90 of the per-request `full_response_inter_token_latency` (ms)** over the profiling-phase requests
(warm-up excluded), i.e. the P10 of per-request tokens per second ("P90 interactivity"); `p90.py` computes it from
aiperf's `profile_export.jsonl`. The same statistic over aiperf's `inter_token_latency` is shown as a variant.

| Window | Requests | 1000 / P90 FR-ITL | 1000 / P50 FR-ITL | 1000 / P90 ITL (variant) | 1000 / P50 ITL (variant) |
| --- | --- | --- | --- | --- | --- |
| 900 s | 123 | **532.0** | 555.1 | 533.9 | 556.3 |
| 3600 s | 309 | **534.0** | 545.7 | 534.2 | 546.7 |

Single runs each. Between separate runs of the same code, the 900 s P90 moved by about +-10 in our measurements.

## Files

- `serve.sh`: the server, run on each of the 4 nodes (`NODE_RANK` 0..3). Server arguments as measured, including
  `--mamba-ssm-dtype float32`, `--enable-linear-replayssm-spec`, `--dcp-size 1`, CUDA graphs at batch size 1, and
  `SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION=1`. `SIM_ACC_LEN` (default 4.01) sets the simulated acceptance;
  `SIM_ACC_LEN=0` serves with real acceptance.
- `agentx.sh`: the AgentX client at concurrency 1 (`DURATION` 900 or 3600), then `p90.py`.
- `p90.py`: the metric (Python standard library only).

## Setup

1. Container with SGLang's runtime dependencies (measured with torch 2.14.1 + CUDA 13.0 and flashinfer 0.7.4).
2. Check out both branches and install them editable on every node: `pip install -e sglang/python` and
   `pip install -e sgl-nvidia-mega`.
3. Download the two model revisions above to the same path on every node; set `MODEL` and `DRAFT`.
4. Start `serve.sh` on the 4 nodes, wait for rank 0 to report ready, then run `agentx.sh` on rank 0.

## SGLang PRs (sgl-project/sglang)

| PR | Title |
| --- | --- |
| [#52165](https://github.com/sgl-project/sglang/pull/52165) | Domino transformer corrector heads (prerequisite, not ours) |
| [#53966](https://github.com/sgl-project/sglang/pull/53966) | [Perf] model_executor: Stage DFlash target-verify metadata and mamba track ids beside the draft |
| [#53967](https://github.com/sgl-project/sglang/pull/53967) | [Perf] attention: trtllm MLA draft target-verify metadata inside the draft graph |
| [#53968](https://github.com/sgl-project/sglang/pull/53968) | [Feat] kernel_plugins: K3.1 sparse-verify binding (MLA + DSA query front, split DCP merge), topk_v2 entry trigger |
| [#53969](https://github.com/sgl-project/sglang/pull/53969) | [Perf] logits: Skip the logit scale when it is 1.0 |
| [#53970](https://github.com/sgl-project/sglang/pull/53970) | [Feat] kernel_plugins: K3.1 verify lm_head through the megakernel binding |
| [#53971](https://github.com/sgl-project/sglang/pull/53971) | [Feat] kernel_plugins: K3.1 DFlash binding entry points for corrector rounds |
| [#54251](https://github.com/sgl-project/sglang/pull/54251) | [Perf] speculative: Domino corrector rollout in one launch |
| [#54252](https://github.com/sgl-project/sglang/pull/54252) | [Perf] speculative: Domino corrector host work beside the draft graph |
| [#54253](https://github.com/sgl-project/sglang/pull/54253) | [Perf] speculative: DFlash draft graph tail hook for the runtime; graph buffer fill skips a same-view source |

## sgl-nvidia-mega PRs (sgl-project/sgl-nvidia-mega)

| PR | Title |
| --- | --- |
| [#87](https://github.com/sgl-project/sgl-nvidia-mega/pull/87) | Compose the K3.1 DFlash round per phase (prerequisite, not ours) |
| [#105](https://github.com/sgl-project/sgl-nvidia-mega/pull/105) | [Test] kimi_k31: Paired accuracy and performance tests against native SGLang at GB300 TP16 |
| [#106](https://github.com/sgl-project/sgl-nvidia-mega/pull/106) | [Perf] common: Persistent content-keyed disk cache for CuTe compiles |
| [#107](https://github.com/sgl-project/sgl-nvidia-mega/pull/107) | [Perf] [GB300] kimi_k31: KDA in-projection late release and early ReplaySSM verify |
| [#108](https://github.com/sgl-project/sgl-nvidia-mega/pull/108) | [Perf] [GB300] kimi_k31: AttnRes final norm from the quadratic identity (one exchange) |
| [#109](https://github.com/sgl-project/sgl-nvidia-mega/pull/109) | [Perf] [GB300] kimi_k31: Fused side-stream AuxMixture, no mid-step joins |
| [#110](https://github.com/sgl-project/sgl-nvidia-mega/pull/110) | [Perf] [GB300] kimi_k31: Verify lm_head as one megakernel split-K GEMM |
| [#111](https://github.com/sgl-project/sgl-nvidia-mega/pull/111) | [Perf] [GB300] kimi_k31: Sparse verify MLA + DSA at DCP1 on one stream (real heads, query front) |
| [#112](https://github.com/sgl-project/sgl-nvidia-mega/pull/112) | [Perf] [GB300] kimi_k31: Long-context split DSA on one stream, candidates-only local top-k, merge on 32-bit ordered scores |
| [#113](https://github.com/sgl-project/sgl-nvidia-mega/pull/113) | [Perf] [GB300] kimi_k31: Index query prefetches the paged logits' index-K pages into L2; wider loads |
| [#114](https://github.com/sgl-project/sgl-nvidia-mega/pull/114) | [Feat] kimi_k31: DFlash runtime serves corrector rounds (Domino drafter) |
| [#115](https://github.com/sgl-project/sgl-nvidia-mega/pull/115) | [Perf] kimi_k31: Stage the DFlash verify metadata and mamba track ids beside the draft |
| [#116](https://github.com/sgl-project/sgl-nvidia-mega/pull/116) | [Perf] kimi_k31: DFlash draft attention on a head-space window cache |
| [#124](https://github.com/sgl-project/sgl-nvidia-mega/pull/124) | [Perf] [GB300] kimi_k31: Fused o-proj re-arms fenced only with x_moe, x staged in shared memory |
| [#125](https://github.com/sgl-project/sgl-nvidia-mega/pull/125) | [Perf] [GB300] kimi_k31: Corrector scores as a megakernel pool head |
| [#126](https://github.com/sgl-project/sgl-nvidia-mega/pull/126) | [Perf] [GB300] kimi_k31: Corrector rollout products on megakernel split-K GEMMs |
| [#127](https://github.com/sgl-project/sgl-nvidia-mega/pull/127) | [Perf] [GB300] kimi_k31: Megakernel sampled accept for the corrector's block-shared pool |
| [#128](https://github.com/sgl-project/sgl-nvidia-mega/pull/128) | [Perf] [GB300] kimi_k31: Committed block in one launch after the sampled accept |
| [#129](https://github.com/sgl-project/sgl-nvidia-mega/pull/129) | [Perf] kimi_k31: DFlash draft block's embedding inside the draft graph |
| [#130](https://github.com/sgl-project/sgl-nvidia-mega/pull/130) | [Perf] [GB300] kimi_k31: MK aux writes the corrector window inside its graph |
| [#131](https://github.com/sgl-project/sgl-nvidia-mega/pull/131) | [Perf] kimi_k31: DFlash post_verify and pre_verify launches folded into the MK kernels and the draft graph |
| [#132](https://github.com/sgl-project/sgl-nvidia-mega/pull/132) | [Perf] [GB300] kimi_k31: Experts prefetch the next layer's attention weights into L2 |
| [#133](https://github.com/sgl-project/sgl-nvidia-mega/pull/133) | [Perf] [GB300] kimi_k31: Published MoE tail and split-K shared down peer-stored into the tail mailboxes |
| [#134](https://github.com/sgl-project/sgl-nvidia-mega/pull/134) | [Perf] [GB300] kimi_k31: MoE shared down as a persistent peer-storing GEMM on the SMs the experts leave |
| [#135](https://github.com/sgl-project/sgl-nvidia-mega/pull/135) | [Perf] [GB300] kimi_k31: RouteSitu without re-arm fences or bounded-radix fallback |

## Combined-tree commits (sgl-nvidia-mega)

- `kimi_k31: Split merge with 256 candidates per rank (was 384)`: the follow-up commit on #112.
- `[Fix] kimi_k31: CommitAccept build-time compile reads the device index from a str device`: the follow-up commit
  on #128.
- `kimi_k31: Fixes for the combined tree`:
  - #116's draft attention compiles go through #106's CuTe cache (#116 carries an equivalent fix for any merge order);
  - #87's stock sampled-accept fallback uses current `main`'s sampling pipeline (`plan_verify(...).adjust`).
