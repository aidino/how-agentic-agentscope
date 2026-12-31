#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash code/final_project/scripts/serve_llama_gguf.sh [e4b|e2b]

Decision 2B fallback: downloads official Gemma 4 QAT Q4_0 GGUF weights and
serves them via llama.cpp llama-server on an OpenAI-compatible endpoint.
If llama-server is missing, downloads a prebuilt Linux x64 release into
.venv-vllm/llama-cpp/.

Environment variables:
  LLAMA_SERVER_BIN      Explicit path to llama-server executable
  LLAMA_CPP_DIR         Install dir for prebuilt llama.cpp (default: <repo>/.venv-vllm/llama-cpp)
  LLAMA_VARIANT         Prebuilt asset variant: cuda-12.8 | cuda-13.5 | vulkan | cpu (default: cuda-12.8)
  LLAMA_RELEASE_TAG     Optional llama.cpp release tag (e.g. b13843; default: latest b* release)
  LLAMA_CACHE_DIR       Local directory for GGUF weights (default: ~/.cache/huggingface/gemma4-gguf)
  LLAMA_FORCE_DOWNLOAD  1 to re-run hf download even if file exists (default: 0)
  LLAMA_HOST            Bind host (default: 127.0.0.1)
  LLAMA_PORT            Bind port (default: 8000)
  LLAMA_CTX_SIZE        Context window size (default: 12288)
  LLAMA_NGL             GPU layers to offload (default: 99)
  LLAMA_MIN_FREE_GIB    Minimum free disk space in GiB (default: 8)
  LLAMA_EXTRA_ARGS      Optional extra CLI arguments for llama-server
EOF
}

PROFILE="${1:-${VLLM_PROFILE:-e4b}}"
case "$PROFILE" in
  -h|--help)
    usage
    exit 0
    ;;
  e4b)
    GGUF_REPO="google/gemma-4-E4B-it-qat-q4_0-gguf"
    GGUF_FILE="gemma-4-E4B_q4_0-it.gguf"
    ;;
  e2b)
    GGUF_REPO="google/gemma-4-E2B-it-qat-q4_0-gguf"
    GGUF_FILE="gemma-4-E2B_q4_0-it.gguf"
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
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$VLLM_VENV_DIR/llama-cpp}"
LLAMA_VARIANT="${LLAMA_VARIANT:-cuda-12.8}"
LLAMA_CACHE_DIR="${LLAMA_CACHE_DIR:-$HOME/.cache/huggingface/gemma4-gguf}"
LLAMA_FORCE_DOWNLOAD="${LLAMA_FORCE_DOWNLOAD:-0}"
HOST="${LLAMA_HOST:-127.0.0.1}"
PORT="${LLAMA_PORT:-8000}"
CTX_SIZE="${LLAMA_CTX_SIZE:-12288}"
NGL="${LLAMA_NGL:-99}"
MIN_FREE_GIB="${LLAMA_MIN_FREE_GIB:-8}"

# Work around hf-xet==1.8.2 os error 17 during HF downloads.
export HF_HUB_DISABLE_XET=1

FREE_GIB="$(df -Pk "$HOME" | awk 'NR==2 {print int($4 / 1024 / 1024)}')"
if [[ -z "$FREE_GIB" || "$FREE_GIB" -lt "$MIN_FREE_GIB" ]]; then
  echo "ERROR: Insufficient free disk space at $HOME (${FREE_GIB:-unknown} GiB < ${MIN_FREE_GIB} GiB)." >&2
  exit 1
fi

find_llama_server() {
  if [[ -n "${LLAMA_SERVER_BIN:-}" ]]; then
    if [[ -x "$LLAMA_SERVER_BIN" ]]; then
      echo "$LLAMA_SERVER_BIN"
      return 0
    fi
    echo "ERROR: LLAMA_SERVER_BIN='$LLAMA_SERVER_BIN' is not executable." >&2
    exit 1
  fi
  if command -v llama-server >/dev/null 2>&1; then
    command -v llama-server
    return 0
  fi
  if [[ -d "$LLAMA_CPP_DIR" ]]; then
    local found
    found="$(find "$LLAMA_CPP_DIR" -type f -name 'llama-server' -executable 2>/dev/null | head -n 1 || true)"
    if [[ -n "$found" ]]; then
      echo "$found"
      return 0
    fi
  fi
  return 1
}

install_llama_server() {
  if ! command -v curl >/dev/null 2>&1 || ! command -v tar >/dev/null 2>&1; then
    echo "ERROR: curl and tar are required to auto-install llama-server." >&2
    exit 1
  fi
  mkdir -p "$LLAMA_CPP_DIR"
  echo "==> Downloading prebuilt llama.cpp (variant=$LLAMA_VARIANT) into $LLAMA_CPP_DIR"

  local urls
  urls="$(python3 - "$LLAMA_VARIANT" "${LLAMA_RELEASE_TAG:-}" <<'PY'
import json
import re
import sys
import urllib.request

variant = sys.argv[1]
requested_tag = sys.argv[2].strip()

if requested_tag:
    api_url = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{requested_tag}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "agentscope-consultant"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        releases = [json.loads(resp.read())]
else:
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
    req = urllib.request.Request(api_url, headers={"User-Agent": "agentscope-consultant"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        releases = json.loads(resp.read())

if variant == "cpu":
    main_pat = re.compile(r"^llama-b\d+-bin-ubuntu-x64\.tar\.gz$")
    rt_pat = None
else:
    esc = re.escape(variant)
    main_pat = re.compile(rf"^llama-b\d+-bin-ubuntu-{esc}-x64\.tar\.gz$")
    rt_pat = re.compile(rf"^cudart-llama-b\d+-bin-ubuntu-{esc}-x64\.tar\.gz$") if variant.startswith("cuda-") else None

for rel in releases:
    assets = rel.get("assets", [])
    main_asset = next((a for a in assets if main_pat.match(a.get("name", ""))), None)
    if main_asset is None:
        continue
    selected = [(main_asset["name"], main_asset["browser_download_url"])]
    if rt_pat is not None:
        rt_asset = next((a for a in assets if rt_pat.match(a.get("name", ""))), None)
        if rt_asset is None:
            continue
        selected.append((rt_asset["name"], rt_asset["browser_download_url"]))
    print(rel.get("tag_name", "unknown"))
    for name, url in selected:
        print(f"{name}\t{url}")
    sys.exit(0)

raise SystemExit(f"No matching llama.cpp Linux x64 release asset found for variant={variant!r} tag={requested_tag!r}")
PY
)"

  local tag
  tag="$(echo "$urls" | head -n 1)"
  echo "==> Selected llama.cpp release: $tag"
  _LLAMA_TMP_DIR="$(mktemp -d "$LLAMA_CPP_DIR/.dl.XXXXXX")"
  trap 'rm -rf "${_LLAMA_TMP_DIR:-}"' EXIT

  while IFS=$'\t' read -r asset_name asset_url; do
    [[ -z "$asset_name" ]] && continue
    echo "==> Fetching $asset_name"
    curl -fSL --retry 3 --retry-delay 2 -o "$_LLAMA_TMP_DIR/$asset_name" "$asset_url"
    echo "==> Extracting $asset_name"
    tar -xzf "$_LLAMA_TMP_DIR/$asset_name" -C "$LLAMA_CPP_DIR"
  done <<< "$(echo "$urls" | tail -n +2)"

  rm -rf "$_LLAMA_TMP_DIR"
  _LLAMA_TMP_DIR=""
  trap - EXIT
}

if ! SERVER_BIN="$(find_llama_server)"; then
  install_llama_server
  SERVER_BIN="$(find_llama_server)" || {
    echo "ERROR: llama-server still not found after extraction under $LLAMA_CPP_DIR." >&2
    exit 1
  }
fi

SERVER_DIR="$(cd "$(dirname "$SERVER_BIN")" && pwd)"
LIB_DIRS="$SERVER_DIR"
while IFS= read -r so_dir; do
  if [[ "$so_dir" != "$SERVER_DIR" ]]; then
    LIB_DIRS="${LIB_DIRS}:$so_dir"
  fi
done < <(find "$LLAMA_CPP_DIR" -type f -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u || true)
export LD_LIBRARY_PATH="${LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

MODEL_PATH="$LLAMA_CACHE_DIR/$GGUF_FILE"
if [[ "$LLAMA_FORCE_DOWNLOAD" == "1" || ! -s "$MODEL_PATH" ]]; then
  HF_BIN=""
  if command -v hf >/dev/null 2>&1; then
    HF_BIN="$(command -v hf)"
  elif [[ -x "$VLLM_VENV_DIR/bin/hf" ]]; then
    HF_BIN="$VLLM_VENV_DIR/bin/hf"
  elif [[ -x "$REPO_ROOT/.venv/bin/hf" ]]; then
    HF_BIN="$REPO_ROOT/.venv/bin/hf"
  else
    echo "ERROR: 'hf' CLI not found. Install huggingface_hub or run install_vllm.sh." >&2
    exit 1
  fi
  mkdir -p "$LLAMA_CACHE_DIR"
  echo "==> Downloading $GGUF_REPO/$GGUF_FILE into $LLAMA_CACHE_DIR"
  "$HF_BIN" download "$GGUF_REPO" "$GGUF_FILE" --local-dir "$LLAMA_CACHE_DIR"
fi

if [[ ! -s "$MODEL_PATH" ]]; then
  echo "ERROR: Expected GGUF file not found at $MODEL_PATH" >&2
  exit 1
fi

CMD=(
  "$SERVER_BIN"
  -m "$MODEL_PATH"
  --jinja
  -c "$CTX_SIZE"
  -ngl "$NGL"
  --host "$HOST"
  --port "$PORT"
)
if [[ -n "${LLAMA_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${LLAMA_EXTRA_ARGS})
  CMD+=("${EXTRA_ARR[@]}")
fi

echo "==> Starting llama-server (profile=$PROFILE, model=$MODEL_PATH, host=$HOST:$PORT, ctx=$CTX_SIZE, ngl=$NGL)"
echo "==> Command: ${CMD[*]}"
exec "${CMD[@]}"
