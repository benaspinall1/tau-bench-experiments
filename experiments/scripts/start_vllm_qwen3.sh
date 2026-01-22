#!/usr/bin/env bash
# Start vLLM with a Qwen3-*B model for TOOL-CALLING AGENT.
# The USER AGENT is always Qwen3-32B (on OpenAI-compatible vLLM).

set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <size: 4B|8B|14B|32B>"
  exit 1
fi

SIZE="$1"

case "$SIZE" in
  4B)  MODEL_ID="Qwen/Qwen3-4B-Instruct" ;;
  8B)  MODEL_ID="Qwen/Qwen3-8B-Instruct" ;;
  14B) MODEL_ID="Qwen/Qwen3-14B-Instruct" ;;
  32B) MODEL_ID="Qwen/Qwen3-32B-Instruct" ;;
  *)   echo "Error: size must be one of 4B, 8B, 14B, 32B"; exit 1 ;;
esac

echo "Starting vLLM with TOOL model: $MODEL_ID"
echo "NOTE: User model is always Qwen3-32B inside τ-Bench"

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_ID" \
  --dtype auto \
  --port 8000 \
  --max-model-len 8192

