#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash code/final_project/scripts/serve_vllm.sh [e4b|e2b]

Launches an OpenAI-compatible vLLM server for Gemma 4 QAT (w4a16-ct) using the
isolated .venv-vllm environment. All key flags are tunable via env vars.

Environment variables:
  VLLM_VENV_DIR             Virtualenv path (default: <repo>/.venv-vllm)
  VLLM_MODEL                Model repo override
  VLLM_HOST                 Bind host (default: 127.0.0.1)
  VLLM_PORT                 Bind port (default: 8000)
  VLLM_MAX_MODEL_LEN        Max context length (default: 8192)
  VLLM_GPU_MEM_UTIL         GPU memory utilization (default: 0.85)
  VLLM_CPU_OFFLOAD_GB       CPU offload GiB (default: 5 for e4b, 2 for e2b)
  VLLM_LIMIT_MM_PER_PROMPT  JSON limit for multimodal inputs (default: {"image":0,"audio":0})
  VLLM_ENFORCE_EAGER        1 to pass --enforce-eager, 0 to omit (default: 1)
  VLLM_ENABLE_PREFIX_CACHE  1 to pass --enable-prefix-caching, 0 to omit (default: 1)
  VLLM_TOOL_CALL_PARSER     Tool call parser (default: gemma4)
  VLLM_REASONING_PARSER     Reasoning parser (default: gemma4; empty to disable)
  VLLM_MIN_FREE_GIB         Minimum free disk space in GiB (default: 15)
  VLLM_EXTRA_ARGS           Optional extra CLI arguments for vllm serve
EOF
}

PROFILE="${1:-${VLLM_PROFILE:-e4b}}"
case "$PROFILE" in
  -h|--help)
    usage
    exit 0
    ;;
  e4b)
    DEFAULT_MODEL="google/gemma-4-E4B-it-qat-w4a16-ct"
    DEFAULT_CPU_OFFLOAD_GB="5"
    ;;
  e2b)
    DEFAULT_MODEL="google/gemma-4-E2B-it-qat-w4a16-ct"
    DEFAULT_CPU_OFFLOAD_GB="2"
    ;;
  *)
    echo "ERROR: Invalid profile '$PROFILE'. Expected 'e4b' or 'e2b'." >&2
    usage >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
VLLM_VENV_DIR="${VLLM_VENV_DIR:-$REPO_ROOT/.venv-vllm}"
VLLM_BIN="$VLLM_VENV_DIR/bin/vllm"

if [[ ! -x "$VLLM_BIN" ]]; then
  echo "ERROR: $VLLM_BIN not found. Run: bash code/final_project/scripts/install_vllm.sh" >&2
  exit 1
fi

MIN_FREE_GIB="${VLLM_MIN_FREE_GIB:-15}"
FREE_GIB="$(df -Pk "$HOME" | awk 'NR==2 {print int($4 / 1024 / 1024)}')"
if [[ -z "$FREE_GIB" || "$FREE_GIB" -lt "$MIN_FREE_GIB" ]]; then
  echo "ERROR: Insufficient free disk space at $HOME (${FREE_GIB:-unknown} GiB < ${MIN_FREE_GIB} GiB)." >&2
  exit 1
fi

# Work around hf-xet==1.8.2 os error 17 during HF downloads.
export HF_HUB_DISABLE_XET=1

MODEL="${VLLM_MODEL:-$DEFAULT_MODEL}"
HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.85}"
CPU_OFFLOAD_GB="${VLLM_CPU_OFFLOAD_GB:-$DEFAULT_CPU_OFFLOAD_GB}"
LIMIT_MM="${VLLM_LIMIT_MM_PER_PROMPT:-{\"image\":0,\"audio\":0}}"
ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-1}"
ENABLE_PREFIX_CACHE="${VLLM_ENABLE_PREFIX_CACHE:-1}"
TOOL_CALL_PARSER="${VLLM_TOOL_CALL_PARSER:-gemma4}"
REASONING_PARSER="${VLLM_REASONING_PARSER:-gemma4}"

CMD=(
  "$VLLM_BIN" serve "$MODEL"
  --host "$HOST"
  --port "$PORT"
  --limit-mm-per-prompt "$LIMIT_MM"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --cpu-offload-gb "$CPU_OFFLOAD_GB"
  --enable-auto-tool-choice
)

if [[ "$ENFORCE_EAGER" == "1" ]]; then
  CMD+=(--enforce-eager)
fi
if [[ "$ENABLE_PREFIX_CACHE" == "1" ]]; then
  CMD+=(--enable-prefix-caching)
fi
if [[ -n "$TOOL_CALL_PARSER" ]]; then
  CMD+=(--tool-call-parser "$TOOL_CALL_PARSER")
fi
if [[ -n "$REASONING_PARSER" ]]; then
  CMD+=(--reasoning-parser "$REASONING_PARSER")
fi
if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${VLLM_EXTRA_ARGS})
  CMD+=("${EXTRA_ARR[@]}")
fi

echo "==> Starting vLLM (profile=$PROFILE, model=$MODEL, host=$HOST:$PORT, ctx=$MAX_MODEL_LEN, gpu_util=$GPU_MEM_UTIL, cpu_offload_gb=$CPU_OFFLOAD_GB)"
echo "==> Command: ${CMD[*]}"
exec "${CMD[@]}"
