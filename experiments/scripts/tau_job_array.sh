#!/bin/bash
#
# SLURM job array to run τ-Bench across Qwen3-{4B,8B,14B,32B}
# in parallel. Each array task selects one model.

#########################################
# SLURM SETTINGS
#########################################
#SBATCH -J qwen3_array
#SBATCH --array=0-3                   # 4 models = 4 jobs
#SBATCH --partition=gpu               # adjust to your cluster
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH -o qwen3_array_%A_%a.out
#SBATCH -e qwen3_array_%A_%a.err
#SBATCH --export=NONE

#########################################
# ARGUMENT CHECKS
#########################################
if [ "$#" -lt 1 ]; then
  echo "Usage: sbatch qwen3_job_array.sbatch <env: retail|airline> [task-ids...]"
  exit 1
fi

ENV_NAME="$1"
shift
TASK_IDS=("$@")

if [[ "$ENV_NAME" != "retail" && "$ENV_NAME" != "airline" ]]; then
  echo "Error: environment must be 'retail' or 'airline'"
  exit 1
fi

echo "Array job index: $SLURM_ARRAY_TASK_ID"
echo "Environment:     $ENV_NAME"
echo "Task IDs:        ${TASK_IDS[*]:-(all)}"
echo

#########################################
# MAP ARRAY INDEX → QWEN3 MODEL SIZE
#########################################
SIZES=("4B" "8B" "14B" "32B")
SIZE="${SIZES[$SLURM_ARRAY_TASK_ID]}"

case "$SIZE" in
  4B)  TOOL_MODEL="Qwen/Qwen3-4B-Instruct" ;;
  8B)  TOOL_MODEL="Qwen/Qwen3-8B-Instruct" ;;
  14B) TOOL_MODEL="Qwen/Qwen3-14B-Instruct" ;;
  32B) TOOL_MODEL="Qwen/Qwen3-32B-Instruct" ;;
  *)   echo "Invalid array index: $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac

echo "Selected TOOL MODEL: $TOOL_MODEL"
echo

#########################################
# MICROMAMBA + ENVIRONMENT
#########################################

# Load micromamba if a module exists (SOL uses modules)
module load mamba/latest 2>/dev/null || true

# Initialize shell hook
eval "$(micromamba shell hook --shell bash)"

# Activate your env
micromamba activate agentic-ai

echo "Python in use: $(which python)"
python --version

#########################################
# LAUNCH vLLM SERVER
#########################################
export OPENAI_API_KEY="dummy"
export OPENAI_API_BASE="http://127.0.0.1:8000/v1"

echo "Starting vLLM server for TOOL MODEL: $TOOL_MODEL"
python -m vllm.entrypoints.openai.api_server \
  --model "$TOOL_MODEL" \
  --dtype auto \
  --port 8000 \
  --max-model-len 8192 \
  > vllm_${ENV_NAME}_${SIZE}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log 2>&1 &

VLLM_PID=$!

echo "Sleeping 60 seconds for vLLM warm-up..."
sleep 60

#########################################
# RUN τ-BENCH
#########################################
cd ~/code/agents/tau-bench

# USER AGENT = fixed Qwen3-32B
USER_MODEL="Qwen/Qwen3-32B-Instruct"
USER_PROVIDER="openai"
USER_STRATEGY="llm"

BASE_CMD=(
  python run.py
  --agent-strategy tool-calling
  --env "$ENV_NAME"
  --model "$TOOL_MODEL"
  --model-provider openai
  --user-model "$USER_MODEL"
  --user-model-provider "$USER_PROVIDER"
  --user-strategy "$USER_STRATEGY"
  --max-concurrency 2
)

# Append task-ids if provided
if [ "${#TASK_IDS[@]}" -gt 0 ]; then
  BASE_CMD+=( --task-ids "${TASK_IDS[@]}" )
fi

echo "Running τ-Bench:"
printf "Command: "; echo "${BASE_CMD[@]}"
echo

"${BASE_CMD[@]}"
TB_EXIT_CODE=$?

#########################################
# SHUT DOWN vLLM
#########################################
echo "Shutting down vLLM server (PID: $VLLM_PID)"
kill "$VLLM_PID" 2>/dev/null || true
wait "$VLLM_PID" 2>/dev/null || true

echo "Finished with exit code: $TB_EXIT_CODE"
exit "$TB_EXIT_CODE"

