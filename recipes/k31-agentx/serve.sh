#!/bin/bash
# Kimi K3.1 + DFlash (Domino corrector drafter) on the NVIDIA megakernel: one TP16 server over 4 GB300 x4 nodes.
# Run on every node with its own NODE_RANK (0..3); rank 0 serves HTTP on PORT.
#
#   MODEL=/path/to/Kimi-K3.1-Pro DRAFT=/path/to/Kimi-K3.1-Dflash2-Preview-v2 \
#   MASTER_ADDR=<rank-0 address> NODE_RANK=0 bash serve.sh
#
# Measured with: moonshotai/Kimi-K3.1-Pro at revision MODEL_REVISION and
# RadixArk/Kimi-K3.1-Dflash2-Preview-v2 at revision DRAFT_REVISION (download those revisions to MODEL / DRAFT).
# SGLang and sgl-nvidia-mega: the k31-agentx/radixark branches, installed editable (see README.md).
set -euo pipefail

MODEL_REVISION=${MODEL_REVISION:-d9e99b07}
DRAFT_REVISION=${DRAFT_REVISION:-cc843662}
MODEL=${MODEL:?set MODEL to a local copy of moonshotai/Kimi-K3.1-Pro@$MODEL_REVISION}
DRAFT=${DRAFT:?set DRAFT to a local copy of RadixArk/Kimi-K3.1-Dflash2-Preview-v2@$DRAFT_REVISION}
MASTER_ADDR=${MASTER_ADDR:?set MASTER_ADDR to the rank-0 node address}
NODE_RANK=${NODE_RANK:?set NODE_RANK (0..3)}
NNODES=${NNODES:-4}
DIST_PORT=${DIST_PORT:-20000}
PORT=${PORT:-30000}
# Simulated speculative acceptance (measurement setting): every verify accepts as if the mean acceptance length
# were SIM_ACC_LEN. Set SIM_ACC_LEN=0 for real acceptance (accuracy runs).
SIM_ACC_LEN=${SIM_ACC_LEN:-4.01}

export SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION=1
export NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1
export CUDA_MODULE_LOADING=EAGER PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "$SIM_ACC_LEN" != 0 ]; then
  export SGLANG_SIMULATE_ACC_LEN=$SIM_ACC_LEN
  export SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi

exec python3 -m sglang.launch_server \
  --enable-nvidia-megakernel --no-enable-megamoe-for-layernorm-sp \
  --model-path "$MODEL" --tokenizer-path "$MODEL" --trust-remote-code --served-model-name kimi-k3.1 \
  --dtype bfloat16 --language-only --load-format auto \
  --tp-size 16 --dp-size 1 --nnodes "$NNODES" --node-rank "$NODE_RANK" --dist-init-addr "$MASTER_ADDR:$DIST_PORT" \
  --context-length 1048576 --max-running-requests 1 \
  --kv-cache-dtype fp8_e4m3 --page-size 64 \
  --attention-backend dsa --dsa-prefill-backend trtllm --dsa-decode-backend trtllm \
  --moe-runner-backend flashinfer_mxfp4 --dcp-size 1 --ep-size 1 --mamba-ssm-dtype float32 \
  --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 --mem-fraction-static 0.88 \
  --watchdog-timeout 1800 --dist-timeout 3600 --host 127.0.0.1 --port "$PORT" --random-seed 42 \
  --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT" --speculative-num-draft-tokens 8 \
  --speculative-draft-kv-cache-dtype fp8_e4m3 --speculative-draft-attention-backend cutedsl_mla \
  --speculative-draft-model-quantization unquant --speculative-draft-window-size 1024 \
  --mamba-radix-cache-strategy extra_buffer --enable-linear-replayssm-spec \
  --hybrid-cache-checkpoints-level 3 \
  --weight-loader-prefetch-checkpoints --model-loader-extra-config '{"enable_multithread_load": true}'
