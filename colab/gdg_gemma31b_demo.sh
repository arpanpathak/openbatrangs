#!/usr/bin/env bash
# Single ready-to-install Google Colab script for Gemma 4 31B Dense + openBatarangs.
# Designed for the GDG live demo (works on Colab A100 80 GB, H100 80 GB, or G4 96 GB).
#
# Usage in Google Colab Terminal:
#   bash gdg_gemma31b_demo.sh
#   bash gdg_gemma31b_demo.sh https://github.com/arpanpathak/openbatrangs
#
# Optional env vars:
#   HF_TOKEN=...           export if Hugging Face requires auth for gated weights
#   MAX_MODEL_LEN=262144   context window (default: 262144; lower to 131072 if needed)
#   SERVED_NAME=gemma-4-31b
#   OPENBATRANGS_NO_TUI=1  start vLLM and exit without opening the TUI (for notebook cells)
set -euo pipefail

REPO="${1:-}"
PROJECT="/content/project"
SERVED_NAME="${SERVED_NAME:-gemma-4-31b}"
DRAFT_MODEL="${DRAFT_MODEL:-google/gemma-4-31B-it-assistant}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
SERVER="http://127.0.0.1:8000/v1"
LOG="/content/vllm-gemma31b.log"
PID_FILE="/content/vllm-gemma31b.pid"

bold() { printf '\033[1;36m==>\033[0m \033[1m%s\033[0m\n' "$1"; }
warn() { printf '\033[1;33mwarn:\033[0m %s\n' "$1" >&2; }
fail() { printf '\033[1;31merror:\033[0m %s\n' "$1" >&2; exit 1; }

server_up() {
    curl -fsS "$SERVER/models" > /dev/null 2>&1
}

server_running() {
    [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2> /dev/null
}

detect_gpu_profile() {
    if ! command -v nvidia-smi > /dev/null 2>&1; then
        fail "No NVIDIA GPU detected. In Colab: Runtime -> Change runtime type -> A100 (80 GB) or G4 (96 GB)."
    fi

    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
    GPU_MEM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"

    bold "Detected GPU: ${GPU_NAME} (${GPU_MEM_MIB} MiB)"

    if [ "${GPU_MEM_MIB}" -lt 70000 ]; then
        fail "Gemma 4 31B Dense needs an 80 GB+ GPU (A100 80 GB, H100 80 GB, or G4 96 GB). Found ${GPU_MEM_MIB} MiB."
    fi

    # Blackwell / G4 (RTX PRO 6000 96 GB) runs NVFP4 natively; A100/H100 80 GB uses online FP8 (31 GB weights).
    if printf '%s' "${GPU_NAME}" | grep -qiE 'RTX PRO|B200|B100|Blackwell|GB200'; then
        MODEL="${MODEL_OVERRIDE:-nvidia/Gemma-4-31B-IT-NVFP4}"
        QUANT_FLAGS=()
        bold "Profile: Native NVFP4 (${MODEL}) + MTP 3-token draft"
    else
        MODEL="${MODEL_OVERRIDE:-google/gemma-4-31B-it}"
        QUANT_FLAGS=(--quantization fp8)
        bold "Profile: Online FP8 31 GB (${MODEL}) + MTP 3-token draft"
    fi
}

install_tools() {
    if ! command -v openbatrangs > /dev/null 2>&1; then
        bold "Installing openBatarangs release binary (SHA-256 verified)"
        curl -fsSL https://github.com/arpanpathak/openbatrangs/releases/latest/download/install.sh | sh
    else
        bold "openBatarangs already installed: $(openbatrangs --version)"
    fi

    if ! command -v vllm > /dev/null 2>&1; then
        bold "Installing vLLM (takes 2-4 minutes on a fresh Colab runtime)"
        pip install -q --upgrade vllm
    else
        bold "vLLM already installed"
    fi
}

start_server() {
    local draft="{\"method\": \"mtp\", \"model\": \"${DRAFT_MODEL}\", \"num_speculative_tokens\": 3}"

    bold "Starting vLLM in detached session (log: ${LOG})"
    echo "    Model:       ${MODEL}"
    echo "    Draft (MTP): ${DRAFT_MODEL} (3 speculative tokens)"
    echo "    Context:     ${MAX_MODEL_LEN} tokens"
    echo "    Endpoint:    ${SERVER}"
    echo "    Watch logs:  tail -f ${LOG}"

    setsid nohup vllm serve "${MODEL}" \
        --served-model-name "${SERVED_NAME}" \
        "${QUANT_FLAGS[@]}" \
        --speculative-config "${draft}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        --gpu-memory-utilization 0.95 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --reasoning-parser gemma4 \
        --enable-auto-tool-choice \
        --tool-call-parser gemma4 \
        > "${LOG}" 2>&1 < /dev/null &

    echo $! > "${PID_FILE}"
}

wait_for_server() {
    local elapsed=0
    bold "Waiting for Gemma 4 31B Dense to load (first download takes ~10-15 min; warm start ~90s)"
    until server_up; do
        if ! server_running; then
            echo ""
            tail -n 40 "${LOG}" || true
            fail "vLLM exited unexpectedly. Full log at ${LOG}."
        fi

        local last_line=""
        last_line="$(tail -n 1 "${LOG}" 2>/dev/null | tr '\r' '\n' | tail -n 1 || true)"
        printf '  [%3ds] %s\n' "${elapsed}" "${last_line:0:100}"
        sleep 10
        elapsed=$((elapsed + 10))
    done

    bold "Gemma 4 31B Dense is LIVE on ${SERVER}!"
}

prepare_project() {
    if [ -d "${PROJECT}" ]; then
        bold "Using existing workspace: ${PROJECT}"
        return
    fi

    if [ -n "${REPO}" ]; then
        bold "Cloning ${REPO} into ${PROJECT}"
        git clone --depth 1 "${REPO}" "${PROJECT}"
        return
    fi

    bold "Creating clean demo workspace in ${PROJECT}"
    mkdir -p "${PROJECT}"
    cat > "${PROJECT}/README.md" <<'EOF'
# GDG Sovereign AI Demo Workspace

Running **openBatarangs** against **Gemma 4 31B Dense** (vLLM + MTP speculative decoding, 262K context) on Google Colab.

Try asking openBatarangs:
1. "Build a fast Python CLI that renders an animated Mandelbrot / Julia set as an SVG and write pytest tests verifying the geometry and SVG validity, then run the tests."
2. "Create a mini HTTP rate-limiter library in Python with token-bucket + sliding-window strategies, benchmarks, and full unit tests, then run pytest."
EOF
}

detect_gpu_profile
install_tools

if ! server_up; then
    server_running || start_server
    wait_for_server
else
    bold "Reusing already-running vLLM server on ${SERVER}"
fi

prepare_project
cd "${PROJECT}"

if [ "${OPENBATRANGS_NO_TUI:-0}" = "1" ]; then
    bold "Server ready. Run openBatarangs anytime with:"
    echo "  openbatrangs --no-sandbox --no-update-check --openai-url ${SERVER} --model ${SERVED_NAME}"
    exit 0
fi

bold "Launching openBatarangs TUI -> Gemma 4 31B Dense"
exec openbatrangs --no-sandbox --no-update-check --openai-url "${SERVER}" --model "${SERVED_NAME}" < /dev/tty
