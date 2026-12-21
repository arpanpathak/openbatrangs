#!/usr/bin/env bash
# Universal one-command vLLM Google Colab launcher for openBatarangs + Tigress Cub v2.1.
# Automatically selects the right Tigress Cub precision for your GPU:
#   - Blackwell (G4 96 GB / B200 / RTX 50-series) -> arpanpathak/tigress_cub (NVFP4, 17.6 GiB, 262K ctx)
#   - H100 (80 GB, sm_90)                         -> arpanpathak/tigress_cub-FP8 (~28 GiB, 262K ctx)
#   - A100 (80 GB, sm_80)                         -> arpanpathak/tigress_cub-BF16 (~49 GiB, 131K ctx)
#   - A100 (40 GB) / L40S / A6000 (48 GB)         -> arpanpathak/tigress_cub-FP8 (~28 GiB, 64K ctx)
#   - L4 (24 GB) / RTX 4090 (24 GB)               -> arpanpathak/tigress_cub (NVFP4 Marlin, 17.6 GiB, 32K ctx)
#
# Usage in Google Colab Terminal (or any Linux NVIDIA GPU terminal):
#   curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/tigress_cub_demo.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/tigress_cub_demo.sh | bash -s -- https://github.com/arpanpathak/openbatrangs
#
# Optional env vars:
#   MODEL_OVERRIDE=...     override the auto-selected Hugging Face model ID
#   MAX_MODEL_LEN=...      override the auto-selected vLLM context window
#   HF_TOKEN=...           export if Hugging Face requires auth
#   DISABLE_MTP=1          disable MTP speculative decoding
#   OPENBATRANGS_NO_TUI=1  start vLLM and exit without opening the TUI (for notebook cells)
set -euo pipefail

REPO="${1:-}"
if [ -d "/content" ]; then
    DEFAULT_PROJECT="/content/project"
    LOG_DIR="/content"
else
    DEFAULT_PROJECT="${PWD}/tigress-cub-demo"
    LOG_DIR="/tmp"
fi
PROJECT="${PROJECT_DIR:-${DEFAULT_PROJECT}}"
VLLM_SERVER="http://127.0.0.1:8000/v1"
VLLM_LOG="${LOG_DIR}/vllm-tigress-cub.log"
VLLM_PID="${LOG_DIR}/vllm-tigress-cub.pid"

bold() { printf '\033[1;36m==>\033[0m \033[1m%s\033[0m\n' "$1"; }
fail() { printf '\033[1;31merror:\033[0m %s\n' "$1" >&2; exit 1; }

vllm_up() { curl -fsS "$VLLM_SERVER/models" > /dev/null 2>&1; }
vllm_running() { [ -f "$VLLM_PID" ] && kill -0 "$(cat "$VLLM_PID")" 2> /dev/null; }

detect_gpu_profile() {
    if ! command -v nvidia-smi > /dev/null 2>&1; then
        fail "No NVIDIA GPU detected. In Colab: Runtime -> Change runtime type -> L4, A100, H100, or G4."
    fi

    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
    GPU_MEM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
    GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' ' || echo "8.0")"
    GPU_CC_MAJOR="${GPU_CC%%.*}"
    GPU_CC_MINOR="${GPU_CC#*.}"
    GPU_CC_INT=$(( GPU_CC_MAJOR * 10 + GPU_CC_MINOR ))

    bold "Detected GPU: ${GPU_NAME} (${GPU_MEM_MIB} MiB VRAM, sm_${GPU_CC/./})"

    SERVED_NAME="${SERVED_NAME:-tigress_cub}"
    DRAFT_MODEL="google/gemma-4-26B-A4B-it-assistant"
    MTP_TOKENS="3"
    EXTRA_FLAGS=()

    if [ "${GPU_CC_INT}" -ge 100 ] || printf '%s' "${GPU_NAME}" | grep -qiE 'RTX PRO|B200|B100|Blackwell|GB200|RTX 50'; then
        MODEL="${MODEL_OVERRIDE:-arpanpathak/tigress_cub}"
        CTX="${MAX_MODEL_LEN:-262144}"
        GPU_UTIL="0.92"
        MTP_TOKENS="5"
        EXTRA_FLAGS+=(--kv-cache-dtype fp8)
        bold "vLLM tier: Blackwell native NVFP4 (${MODEL}) + MTP-5 (${CTX} ctx)"
    elif [ "${GPU_MEM_MIB}" -ge 70000 ]; then
        GPU_UTIL="0.93"
        if [ "${GPU_CC_INT}" -ge 89 ]; then
            MODEL="${MODEL_OVERRIDE:-arpanpathak/tigress_cub-FP8}"
            CTX="${MAX_MODEL_LEN:-262144}"
            EXTRA_FLAGS+=(--kv-cache-dtype fp8)
            bold "vLLM tier: Hopper/Ada FP8 (${MODEL}) + MTP-3 (${CTX} ctx)"
        else
            MODEL="${MODEL_OVERRIDE:-arpanpathak/tigress_cub-BF16}"
            CTX="${MAX_MODEL_LEN:-131072}"
            bold "vLLM tier: Ampere 80 GB BF16 (${MODEL}) + MTP-3 (${CTX} ctx)"
        fi
    elif [ "${GPU_MEM_MIB}" -ge 36000 ]; then
        MODEL="${MODEL_OVERRIDE:-arpanpathak/tigress_cub-FP8}"
        CTX="${MAX_MODEL_LEN:-65536}"
        GPU_UTIL="0.93"
        if [ "${GPU_CC_INT}" -ge 89 ]; then
            EXTRA_FLAGS+=(--kv-cache-dtype fp8)
        fi
        bold "vLLM tier: 40-48 GB FP8 (${MODEL}) + MTP-3 (${CTX} ctx)"
    elif [ "${GPU_MEM_MIB}" -ge 21000 ]; then
        MODEL="${MODEL_OVERRIDE:-arpanpathak/tigress_cub}"
        CTX="${MAX_MODEL_LEN:-32768}"
        GPU_UTIL="0.92"
        if [ "${GPU_CC_INT}" -ge 89 ]; then
            EXTRA_FLAGS+=(--kv-cache-dtype fp8)
        fi
        bold "vLLM tier: 24 GB NVFP4/Marlin (${MODEL}) + MTP-3 (${CTX} ctx)"
    else
        fail "Detected GPU has only ${GPU_MEM_MIB} MiB VRAM; Tigress Cub 26B-A4B requires at least a 24 GB GPU (L4, A100, H100, or G4)."
    fi

    if [ -n "${DRAFT_MODEL}" ] && [ "${DISABLE_MTP:-0}" != "1" ]; then
        local draft_json="{\"method\": \"mtp\", \"model\": \"${DRAFT_MODEL}\", \"num_speculative_tokens\": ${MTP_TOKENS}}"
        EXTRA_FLAGS+=(--speculative-config "${draft_json}")
    fi
}

install_openbatrangs() {
    if ! command -v openbatrangs > /dev/null 2>&1; then
        if [ -n "${OPENBATRANGS_BRANCH:-}" ]; then
            bold "Installing openBatarangs from branch ${OPENBATRANGS_BRANCH}"
            curl -fsSL "https://raw.githubusercontent.com/arpanpathak/openbatrangs/${OPENBATRANGS_BRANCH}/install.sh" | OPENBATRANGS_BRANCH="${OPENBATRANGS_BRANCH}" sh
        else
            bold "Installing openBatarangs release binary (SHA-256 verified)"
            curl -fsSL https://github.com/arpanpathak/openbatrangs/releases/latest/download/install.sh | sh
        fi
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
            bold "Starting detached vLLM server (log: ${VLLM_LOG})"
            setsid nohup vllm serve "${MODEL}" \
                --served-model-name "${SERVED_NAME}" \
                --max-model-len "${CTX}" \
                --gpu-memory-utilization "${GPU_UTIL}" \
                --enable-chunked-prefill \
                --enable-prefix-caching \
                --reasoning-parser gemma4 \
                "${EXTRA_FLAGS[@]}" \
                > "${VLLM_LOG}" 2>&1 < /dev/null &
            echo $! > "${VLLM_PID}"
        fi

        local elapsed=0
        bold "Waiting for ${SERVED_NAME} to load in vLLM (tail -f ${VLLM_LOG})"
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
        bold "${SERVED_NAME} is LIVE on ${VLLM_SERVER}"
    else
        bold "Reusing running vLLM server on ${VLLM_SERVER}"
    fi
}

configure_default_provider() {
    local cfg_dir="${HOME}/.config/openbatrangs"
    local cfg_file="${cfg_dir}/config.toml"
    if [ ! -f "${cfg_file}" ]; then
        mkdir -p "${cfg_dir}"
        cat > "${cfg_file}" <<EOF
[colab-vllm]
url = "${VLLM_SERVER}"
EOF
        chmod 600 "${cfg_file}"
        bold "Saved default vLLM provider to ${cfg_file}"
    fi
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
# Tigress Cub + openBatarangs Demo Workspace

Running **openBatarangs** against **Tigress Cub v2.1** on **vLLM**.
EOF
}

detect_gpu_profile
install_openbatrangs
configure_default_provider
setup_vllm
prepare_project
cd "${PROJECT}"

if [ "${OPENBATRANGS_NO_TUI:-0}" = "1" ] || [ ! -e /dev/tty ]; then
    echo "Ready: openbatrangs --no-sandbox --no-update-check --openai-url ${VLLM_SERVER} --model ${SERVED_NAME}"
    exit 0
fi

bold "Launching openBatarangs TUI -> ${SERVED_NAME} (vLLM)"
export TERM="${OPENBATRANGS_TERM:-xterm-256color}"
exec openbatrangs --no-sandbox --no-update-check --openai-url "${VLLM_SERVER}" --model "${SERVED_NAME}" < /dev/tty
