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

Under DCP the verify's sparse attention core (trtllm-gen sparse MLA over the keys this
rank owns) sizes its KV split from the rank's share of the top-k (`dsa/mla.py`
`cp_split_window`: ceil(2048 / DCP) keys), so a DCP8 row runs one CTA pair and no
split reduction.
