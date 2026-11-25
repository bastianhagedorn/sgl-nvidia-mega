# Kimi K3.1 (packed MXFP4)

| GPU | Tensor parallel | Coverage |
| --- | --- | --- |
| GB300 (SM103); 148-SM B300 (SM103) and B200/GB200 (SM100) with `sm148` | 16 (one NVLink domain); 8 | DFlash target verify steps of 8 rows a request (7 drafted tokens and the anchor) at 1 to 8 requests, without DCP or with DCP equal to TP, also as the decode role of a PD-disaggregated deployment; the DFlash2 draft decoder layers at one request. Served and measured end to end at TP16, one request; on GB200 (TP16 over four trays, `sm148`) served and measured end to end at one to four requests |

The Kimi K3.1 megakernel (`sgl_nvidia_mega/kimi_k31`) runs the DFlash target verify
step and the DFlash2 draft's decoder layers. It needs an SGLang with the Kimi K3.1
host bindings (sgl-project/sglang#48414); on an older SGLang its spec refuses every
configuration with that reason. It builds on its own
copy of the Kimi K3 base (`kimi_k31/k3` and its kernels in `kimi_k31/sm103/k3`), so
`sgl_nvidia_mega/kimi_k3` and the Kimi K3 path are unchanged.

The verify needs SGLang's KDA ReplaySSM spec rings (`--enable-linear-replayssm-spec`).
Their raw k / v records are stored in the dtype SGLang's pool declares for them, BF16
or FP32 (the same for both); the verify kernel writes that dtype and the KDA commit
folds it, so FP32 records keep the FP32 conv outputs exactly. Any other record dtype
refuses the setup at startup, with every reason.

Under DCP the verify's DSA top-k runs as one push and one merge per layer
(`dsa/exchange.py`, `sm103/dsa/topk_exchange.cuh`, adapted from radixark/sglang-k31#307):
each rank's local top-384 is multicast into every rank's symmetric slot, and one CTA
per row, launched early by PDL, takes the global top-2048 with SGLang's certificate
and exact fallback and writes this rank's KV rows and their count. It replaces
SGLang's candidate top-k, `DcpTopKMerge` and the localize step, and selects the same
set (the order of a row's keys differs). It serves DCP 8 or 16 over one NVLink domain
with multicast and contexts up to 2^24 - 1 tokens; elsewhere the verify logs why once
and keeps SGLang's chain.

Under DCP with the q mailbox, up to one wave of rows the verify's sparse attention runs
TcsDecode (4 CTAs a row), then TcsDecodePair
(2 CTAs a row), (`sm103/dsa/tcs_decode.py`, from vLLM's specialized K3.1 decode): a
cluster of CTAs per row on tcgen05 that pushes the merged rows and LSEs straight into
the head owners' mailboxes and re-arms the q mailbox, so DcpSparseValue, launched early
by PDL, only merges. It needs 96 gathered heads (DCP x heads per rank) and at most 16
owners; elsewhere the trtllm-gen core runs, its KV split sized from the rank's share
of the top-k (`dsa/mla.py` `cp_split_window`: ceil(2048 / DCP) keys, one CTA pair a
row at DCP8). The choice is logged once per width.

A transformer-corrector draft (sgl-project/sglang#52165, e.g. the Domino projector and
2-layer corrector of Kimi-K3.1-Dflash2-Preview-v2) keeps SGLang's draft forward; inside
its draft CUDA graph the DFlash runtime replaces the corrector's head and rollout when
SGLang binds `corrector_sampler`. The block's candidate pool is selected on one NVLink
multimem all-gather of each rank's top candidates (two CuTe cluster selects, the same
pool set and base logits as SGLang's NCCL path, ties at the pool's boundary aside), and
the whole block's rollout runs as one CuTe launch, one 8-CTA cluster per request,
instead of ~30 launches per slot. The rollout's arithmetic is SGLang's with its own
summation order (tolerance numerics); a setup either kernel does not serve keeps
SGLang's head or rollout, logged once on TP rank 0.
