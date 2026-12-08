#!/usr/bin/env bash
# Universal one-command Google Colab / Linux GPU launcher for openBatarangs + Gemma 4.
# Automatically adapts to whichever GPU Colab assigns (no A100 luck required):
#   - G4 (96 GB, Blackwell)     -> vLLM:   nvidia/Gemma-4-31B-IT-NVFP4 + MTP 3-tok draft (262K ctx)
#   - A100 / H100 (80 GB)       -> vLLM:   google/gemma-4-31B-it (FP8, 31 GB) + MTP draft (262K ctx)
#   - A100 (40 GB) / A6000 48GB -> Ollama: gemma4:26b (17.4 GiB MoE, --max-ctx 65536, 100% GPU)
#   - L4 (24 GB) / RTX 4090     -> Ollama: gemma4:26b (17.4 GiB MoE, --max-ctx 32768, 100% GPU)
#   - T4 / V100 / P100 (16 GB)  -> Ollama: gemma4:12b (7.5 GiB Dense, --max-ctx 32768, 100% GPU)
#   - <= 12 GB GPU or CPU       -> Ollama: gemma4:e4b (6.1 GiB Edge,  --max-ctx 16384)
#
# Usage in Google Colab Terminal (or any Linux GPU terminal):
#   curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/gdg_gemma31b_demo.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/gdg_gemma31b_demo.sh | bash -s -- https://github.com/arpanpathak/openbatrangs
#
# Optional env vars:
#   FORCE_OLLAMA=1         skip vLLM on 80 GB GPUs and boot Ollama gemma4:31b (~90s pull)
#   MODEL_OVERRIDE=...     force a specific Ollama tag or Hugging Face model ID
#   HF_TOKEN=...           export if Hugging Face requires auth for gated weights
#   MAX_MODEL_LEN=262144   vLLM context window (default: 262144)
#   OLLAMA_CTX=...         override Ollama --max-ctx cap
#   OPENBATRANGS_NO_TUI=1  start the backend and exit without opening the TUI (for notebook cells)
set -euo pipefail

REPO="${1:-}"
if [ -d "/content" ]; then
    DEFAULT_PROJECT="/content/project"
    LOG_DIR="/content"
else
    DEFAULT_PROJECT="${PWD}/openbatrangs-demo"
    LOG_DIR="/tmp"
fi
PROJECT="${PROJECT_DIR:-${DEFAULT_PROJECT}}"
SERVED_NAME="${SERVED_NAME:-gemma-4-31b}"
DRAFT_MODEL="${DRAFT_MODEL:-google/gemma-4-31B-it-assistant}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
VLLM_SERVER="http://127.0.0.1:8000/v1"
OLLAMA_SERVER="http://127.0.0.1:11434"
VLLM_LOG="${LOG_DIR}/vllm-gemma31b.log"
VLLM_PID="${LOG_DIR}/vllm-gemma31b.pid"
OLLAMA_LOG="${LOG_DIR}/ollama.log"

bold() { printf '\033[1;36m==>\033[0m \033[1m%s\033[0m\n' "$1"; }
fail() { printf '\033[1;31merror:\033[0m %s\n' "$1" >&2; exit 1; }

vllm_up() { curl -fsS "$VLLM_SERVER/models" > /dev/null 2>&1; }
vllm_running() { [ -f "$VLLM_PID" ] && kill -0 "$(cat "$VLLM_PID")" 2> /dev/null; }
ollama_up() { curl -fsS "$OLLAMA_SERVER/api/version" > /dev/null 2>&1; }

detect_gpu_profile() {
    GPU_NAME="CPU-only (no NVIDIA GPU detected)"
    GPU_MEM_MIB=0

    if command -v nvidia-smi > /dev/null 2>&1; then
        local detected_name detected_mem
        detected_name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
        detected_mem="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || true)"
        if [ -n "${detected_name}" ] && printf '%s' "${detected_mem}" | grep -qE '^[0-9]+$'; then
            GPU_NAME="${detected_name}"
            GPU_MEM_MIB="${detected_mem}"
        fi
    fi

    bold "Detected hardware: ${GPU_NAME} (${GPU_MEM_MIB} MiB VRAM)"

    if [ "${GPU_MEM_MIB}" -ge 70000 ] && [ "${FORCE_OLLAMA:-0}" != "1" ]; then
        ENGINE="vllm"
        if printf '%s' "${GPU_NAME}" | grep -qiE 'RTX PRO|B200|B100|Blackwell|GB200'; then
            MODEL="${MODEL_OVERRIDE:-nvidia/Gemma-4-31B-IT-NVFP4}"
            QUANT_FLAGS=()
            bold "Selected tier: vLLM native NVFP4 (${MODEL}) + MTP 3-token draft (${MAX_MODEL_LEN} ctx)"
        else
            MODEL="${MODEL_OVERRIDE:-google/gemma-4-31B-it}"
            QUANT_FLAGS=(--quantization fp8)
            bold "Selected tier: vLLM online FP8 31 GB (${MODEL}) + MTP 3-token draft (${MAX_MODEL_LEN} ctx)"
        fi
    elif [ "${GPU_MEM_MIB}" -ge 70000 ]; then
        ENGINE="ollama"
        MODEL="${MODEL_OVERRIDE:-gemma4:31b}"
        CTX="${OLLAMA_CTX:-65536}"
        bold "Selected tier: Ollama ${MODEL} (FORCE_OLLAMA=1, --max-ctx ${CTX}, 100% GPU)"
    elif [ "${GPU_MEM_MIB}" -ge 36000 ]; then
        ENGINE="ollama"
        MODEL="${MODEL_OVERRIDE:-gemma4:26b}"
        CTX="${OLLAMA_CTX:-65536}"
        bold "Selected tier: Ollama ${MODEL} (MoE 26B-A4B, --max-ctx ${CTX}, 100% GPU on 40-48 GB)"
    elif [ "${GPU_MEM_MIB}" -ge 21000 ]; then
        ENGINE="ollama"
        MODEL="${MODEL_OVERRIDE:-gemma4:26b}"
        CTX="${OLLAMA_CTX:-32768}"
        bold "Selected tier: Ollama ${MODEL} (MoE 26B-A4B, --max-ctx ${CTX}, 100% GPU on 24 GB L4/RTX)"
    elif [ "${GPU_MEM_MIB}" -ge 12000 ]; then
        ENGINE="ollama"
        MODEL="${MODEL_OVERRIDE:-gemma4:12b}"
        CTX="${OLLAMA_CTX:-32768}"
        bold "Selected tier: Ollama ${MODEL} (7.5 GiB Dense, --max-ctx ${CTX}, 100% GPU on free T4/V100 16 GB)"
    else
        ENGINE="ollama"
        MODEL="${MODEL_OVERRIDE:-gemma4:e4b}"
        CTX="${OLLAMA_CTX:-16384}"
        bold "Selected tier: Ollama ${MODEL} (6.1 GiB Edge, --max-ctx ${CTX}, <= 12 GB GPU or CPU fallback)"
    fi
}

install_openbatrangs() {
    if ! command -v openbatrangs > /dev/null 2>&1; then
        bold "Installing openBatarangs release binary (SHA-256 verified)"
        curl -fsSL https://github.com/arpanpathak/openbatrangs/releases/latest/download/install.sh | sh
        export PATH="${HOME}/.local/bin:${PATH}"
    else
        bold "openBatarangs already installed: $(openbatrangs --version)"
    fi
}

setup_vllm() {
    if ! command -v vllm > /dev/null 2>&1; then
        bold "Installing vLLM (takes 2-4 minutes on a fresh Colab runtime)"
        pip install -q --upgrade vllm
    fi

    if ! vllm_up; then
        if ! vllm_running; then
            local draft="{\"method\": \"mtp\", \"model\": \"${DRAFT_MODEL}\", \"num_speculative_tokens\": 3}"
            bold "Starting detached vLLM server (log: ${VLLM_LOG})"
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
                > "${VLLM_LOG}" 2>&1 < /dev/null &
            echo $! > "${VLLM_PID}"
        fi

        local elapsed=0
        bold "Waiting for Gemma 4 31B Dense to load (tail -f ${VLLM_LOG})"
        until vllm_up; do
            if ! vllm_running; then
                tail -n 40 "${VLLM_LOG}" || true
                fail "vLLM stopped unexpectedly. See ${VLLM_LOG}."
            fi
            local last_line=""
            last_line="$(tail -n 1 "${VLLM_LOG}" 2>/dev/null | tr '\r' '\n' | tail -n 1 || true)"
            printf '  [%3ds] %s\n' "${elapsed}" "${last_line:0:100}"
            sleep 10
            elapsed=$((elapsed + 10))
        done
        bold "Gemma 4 31B Dense is LIVE on ${VLLM_SERVER}"
    else
        bold "Reusing running vLLM server on ${VLLM_SERVER}"
    fi
}

setup_ollama() {
    if ! command -v ollama > /dev/null 2>&1; then
        bold "Installing Ollama"
        if command -v apt-get > /dev/null 2>&1; then
            apt-get -qq update > /dev/null && apt-get -qq install -y zstd pciutils > /dev/null
        fi
        curl -fsSL https://ollama.com/install.sh | sh
    fi

    if ! ollama_up; then
        bold "Starting detached Ollama server (log: ${OLLAMA_LOG})"
        setsid nohup ollama serve > "${OLLAMA_LOG}" 2>&1 < /dev/null &
        for _ in $(seq 1 60); do
            ollama_up && break
            sleep 1
        done
        ollama_up || fail "Ollama did not start. See ${OLLAMA_LOG}."
    fi

    bold "Pulling ${MODEL} (fast on Colab network)"
    ollama pull "${MODEL}"
    bold "${MODEL} is ready on ${OLLAMA_SERVER}"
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
    bold "Creating demo workspace in ${PROJECT}"
    mkdir -p "${PROJECT}"
    cat > "${PROJECT}/README.md" <<'EOF'
# GDG Sovereign AI Demo Workspace

Running **openBatarangs** against **Gemma 4** on Google Colab.
EOF
}

detect_gpu_profile
install_openbatrangs

if [ "${ENGINE}" = "vllm" ]; then
    setup_vllm
else
    setup_ollama
fi

prepare_project
cd "${PROJECT}"

if [ "${OPENBATRANGS_NO_TUI:-0}" = "1" ] || [ ! -e /dev/tty ]; then
    if [ "${ENGINE}" = "vllm" ]; then
        echo "Ready: openbatrangs --no-sandbox --no-update-check --openai-url ${VLLM_SERVER} --model ${SERVED_NAME}"
    else
        echo "Ready: openbatrangs --no-sandbox --no-update-check --model ${MODEL} --max-ctx ${CTX}"
    fi
    exit 0
fi

if [ "${ENGINE}" = "vllm" ]; then
    bold "Launching openBatarangs TUI -> ${SERVED_NAME} (vLLM)"
    exec openbatrangs --no-sandbox --no-update-check --openai-url "${VLLM_SERVER}" --model "${SERVED_NAME}" < /dev/tty
else
    bold "Launching openBatarangs TUI -> ${MODEL} (Ollama, --max-ctx ${CTX})"
    exec openbatrangs --no-sandbox --no-update-check --model "${MODEL}" --max-ctx "${CTX}" < /dev/tty
fi
