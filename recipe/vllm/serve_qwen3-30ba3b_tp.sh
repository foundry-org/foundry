#!/bin/bash
# Usage: bash serve_qwen3-30ba3b_tp.sh <tp_size> [--save|--load]
#
# Qwen3-30B-A3B-FP8 with tensor parallelism on stock vLLM 0.34.x or 0.36.x (V2 model runner).
# --save captures the CUDA graphs through Foundry and archives them under
# $VLLM_CACHE_ROOT/foundry/archive/<key> (foundry.toml), then serves; the first
# --save of an engine only records its memory plan and serves natively.
# --load restores them; no flag runs plain vLLM.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TP_SIZE=${1:?Usage: $0 <tp_size> [--save|--load]}
MODEL_NAME="Qwen/Qwen3-30B-A3B-FP8"
HOST="0.0.0.0"
PORT=12000

case "$2" in
--save) export FOUNDRY_VLLM_MODE=save ;;
--load) export FOUNDRY_VLLM_MODE=load ;;
"") ;;
*)
    echo "Usage: $0 <tp_size> [--save|--load]"
    exit 1
    ;;
esac
if [[ -n "$FOUNDRY_VLLM_MODE" ]]; then
    export FOUNDRY_VLLM_CONFIG="${SCRIPT_DIR}/foundry.toml"
    echo "Foundry ${FOUNDRY_VLLM_MODE^^}: ${FOUNDRY_VLLM_CONFIG}"
else
    unset FOUNDRY_VLLM_CONFIG
    echo "Running without Foundry (baseline vLLM)"
fi

# The same flags with and without Foundry, so the baseline is comparable:
# Foundry needs torch.compile off and the extensible KV cache off.
ARGS=(
    --host "$HOST"
    --port "$PORT"
    --tensor-parallel-size "$TP_SIZE"
    --compilation-config '{"mode": 0}'
    --no-enable-extensible-kv-cache
)

exec vllm serve "$MODEL_NAME" "${ARGS[@]}"
