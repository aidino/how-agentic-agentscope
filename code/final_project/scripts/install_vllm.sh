#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash code/final_project/scripts/install_vllm.sh

Creates an isolated Python 3.12 virtualenv (.venv-vllm by default), installs
vLLM and Hugging Face Hub download utilities ONLY into that virtualenv, and
verifies the repo .venv remains pinned to agentscope==2.0.13.

Environment variables:
  VLLM_VENV_DIR   Target virtualenv path (default: <repo>/.venv-vllm)
  VLLM_VERSION    Optional pinned vLLM version (default: latest compatible)
  MIN_FREE_GIB    Minimum free disk space required in GiB (default: 25)
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if [[ $# -gt 0 ]]; then
  echo "ERROR: Unexpected argument(s): $*" >&2
  usage >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
VLLM_VENV_DIR="${VLLM_VENV_DIR:-$REPO_ROOT/.venv-vllm}"
MIN_FREE_GIB="${MIN_FREE_GIB:-25}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. An NVIDIA GPU driver is required for vLLM." >&2
  exit 1
fi
echo "==> GPU detected:"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv not found. Install uv first (https://docs.astral.sh/uv/)." >&2
  exit 1
fi

FREE_GIB="$(df -Pk "$REPO_ROOT" | awk 'NR==2 {print int($4 / 1024 / 1024)}')"
echo "==> Free disk space at $REPO_ROOT: ${FREE_GIB} GiB (minimum: ${MIN_FREE_GIB} GiB)"
if [[ -z "$FREE_GIB" || "$FREE_GIB" -lt "$MIN_FREE_GIB" ]]; then
  echo "ERROR: Insufficient disk space (${FREE_GIB:-unknown} GiB < ${MIN_FREE_GIB} GiB)." >&2
  exit 1
fi

if [[ -n "${VLLM_VERSION:-}" ]]; then
  VLLM_PKG="vllm==${VLLM_VERSION}"
else
  VLLM_PKG="vllm"
fi

echo "==> Creating isolated virtualenv at $VLLM_VENV_DIR (Python 3.12)"
uv venv --allow-existing --python 3.12 "$VLLM_VENV_DIR"

echo "==> Installing ${VLLM_PKG}, huggingface_hub, hf-transfer into $VLLM_VENV_DIR"
export HF_HUB_DISABLE_XET=1
uv pip install --python "$VLLM_VENV_DIR/bin/python" "$VLLM_PKG" huggingface_hub hf-transfer

echo "==> Installed vLLM environment summary:"
"$VLLM_VENV_DIR/bin/python" - <<'PY'
import torch
import vllm
print("python:", __import__("sys").version.split()[0])
print("vllm:", getattr(vllm, "__version__", "unknown"))
print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available(), "cuda:", torch.version.cuda)
PY
"$VLLM_VENV_DIR/bin/vllm" --version || true

echo "==> Verifying repo .venv remains intact (agentscope==2.0.13):"
if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  "$REPO_ROOT/.venv/bin/python" -c "import agentscope; assert agentscope.__version__ == '2.0.13', agentscope.__version__; print('repo .venv intact: agentscope==' + agentscope.__version__)"
else
  env -u VIRTUAL_ENV uv run --no-sync --directory "$REPO_ROOT" python -c "import agentscope; assert agentscope.__version__ == '2.0.13', agentscope.__version__; print('repo .venv intact: agentscope==' + agentscope.__version__)"
fi

echo "==> Done. Start local serving with:"
echo "    bash code/final_project/scripts/serve_vllm.sh e4b"
echo "    # or GGUF fallback:"
echo "    bash code/final_project/scripts/serve_llama_gguf.sh e4b"
