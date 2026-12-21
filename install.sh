#!/bin/sh
# Install or update openbatrangs on macOS or Linux.
#
# Latest release (prebuilt SHA-256 verified binary):
#   curl -fsSL https://github.com/arpanpathak/openbatrangs/releases/latest/download/install.sh | sh
#
# From a git branch (builds from source into the same install dir):
#   curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/<branch>/install.sh \
#     | OPENBATRANGS_BRANCH=<branch> sh
#
# OPENBATRANGS_VERSION      release tag to install, such as v0.5.18 (default: latest)
# OPENBATRANGS_BRANCH       git branch to build and install from source instead of a release
# OPENBATRANGS_INSTALL_DIR  folder for the binary (default: ~/.local/bin, or
#                           /usr/local/bin for root)
set -eu

REPO="arpanpathak/openbatrangs"
VERSION="${OPENBATRANGS_VERSION:-latest}"
BRANCH="${OPENBATRANGS_BRANCH:-}"

if [ "${VERSION}" = "latest" ]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

fail() {
  printf '\033[31merror:\033[0m %s\n' "$1" >&2
  exit 1
}

step() {
  printf '\033[36m==>\033[0m %s\n' "$1"
}

# The release target for this system, such as aarch64-apple-darwin.
target() {
  case "$(uname -s)" in
    Linux) suffix="unknown-linux-gnu" ;;
    Darwin) suffix="apple-darwin" ;;
    *) fail "no release binary for $(uname -s); build from source with cargo" ;;
  esac

  case "$(uname -m)" in
    aarch64 | arm64) echo "aarch64-${suffix}" ;;
    x86_64 | amd64) echo "x86_64-${suffix}" ;;
    *) fail "no release binary for $(uname -m); build from source with cargo" ;;
  esac
}

# The folder for the binary: the override, /usr/local/bin for root, or ~/.local/bin.
install_dir() {
  if [ -n "${OPENBATRANGS_INSTALL_DIR:-}" ]; then
    echo "${OPENBATRANGS_INSTALL_DIR}"
    return
  fi

  if [ "$(id -u)" -eq 0 ]; then
    echo "/usr/local/bin"
    return
  fi

  echo "${HOME}/.local/bin"
}

# The SHA-256 digest of a file, with whichever tool this system has.
digest() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
    return
  fi

  shasum -a 256 "$1" | cut -d' ' -f1
}

# Compare the download with its line in the release's SHA256SUMS.
verify() {
  expected="$(curl -fsSL --connect-timeout 15 --max-time 30 --retry 3 --retry-delay 2 "${BASE_URL}/SHA256SUMS" | grep "openbatrangs-$2\$" | cut -d' ' -f1)"
  [ -n "${expected}" ] || fail "SHA256SUMS has no entry for openbatrangs-$2"

  actual="$(digest "$1")"
  [ "${actual}" = "${expected}" ] || fail "checksum mismatch for openbatrangs-$2"
}

# Install binary from a release archive with SHA-256 verification.
install_release() {
  TARGET="$(target)"
  TMP_BIN="$(mktemp "${BIN_DIR}/.openbatrangs.XXXXXX")"
  trap 'rm -f "${TMP_BIN}"' EXIT HUP INT TERM

  if [ -t 2 ]; then
    CURL_PROGRESS="--progress-bar"
  else
    CURL_PROGRESS="-sS"
  fi

  step "Downloading openbatrangs for ${TARGET}"
  curl -fL ${CURL_PROGRESS} \
    --connect-timeout 15 \
    --speed-time 20 \
    --speed-limit 10240 \
    --retry 3 \
    --retry-delay 2 \
    -o "${TMP_BIN}" "${BASE_URL}/openbatrangs-${TARGET}" ||
    fail "download failed from ${BASE_URL}"

  step "Verifying the SHA-256 checksum"
  verify "${TMP_BIN}" "${TARGET}"

  step "Installing to ${BIN_DIR}/openbatrangs"
  chmod 755 "${TMP_BIN}"
  mv -f "${TMP_BIN}" "${BIN_DIR}/openbatrangs"
  trap - EXIT HUP INT TERM
}

# Build and install directly from a git branch into BIN_DIR.
install_branch() {
  command -v git >/dev/null 2>&1 || fail "git is required to build from branch ${BRANCH}"

  if [ -f "${HOME}/.cargo/env" ]; then
    # shellcheck source=/dev/null
    . "${HOME}/.cargo/env"
  fi

  if ! command -v cargo >/dev/null 2>&1; then
    step "Installing Rust toolchain via rustup"
    curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path
    # shellcheck source=/dev/null
    . "${HOME}/.cargo/env"
  fi

  TMP_SRC="$(mktemp -d "${TMPDIR:-/tmp}/openbatrangs-build.XXXXXX")"
  trap 'rm -rf "${TMP_SRC}"' EXIT HUP INT TERM

  step "Cloning ${REPO} (${BRANCH})"
  git clone --depth 1 --branch "${BRANCH}" "https://github.com/${REPO}.git" "${TMP_SRC}"

  step "Building release binary"
  (cd "${TMP_SRC}" && cargo build --release --locked)

  step "Installing to ${BIN_DIR}/openbatrangs"
  TMP_BIN="$(mktemp "${BIN_DIR}/.openbatrangs.XXXXXX")"
  cp "${TMP_SRC}/target/release/openbatrangs" "${TMP_BIN}"
  chmod 755 "${TMP_BIN}"
  mv -f "${TMP_BIN}" "${BIN_DIR}/openbatrangs"
  rm -rf "${TMP_SRC}"
  trap - EXIT HUP INT TERM
}

command -v curl >/dev/null 2>&1 || fail "curl is required"

BIN_DIR="$(install_dir)"
mkdir -p "${BIN_DIR}"

if [ -n "${BRANCH}" ]; then
  install_branch
else
  install_release
fi

if [ "$(uname -s)" = "Darwin" ] && command -v xattr >/dev/null 2>&1; then
  xattr -d com.apple.quarantine "${BIN_DIR}/openbatrangs" 2>/dev/null || true
fi

case ":${PATH}:" in
  *":${BIN_DIR}:"*) ;;
  *)
    if [ "$(uname -s)" = "Darwin" ]; then
      printf '\n%s is not on your PATH. Add it to ~/.zshrc with:\n  echo '\''export PATH="%s:$PATH"'\'' >> ~/.zshrc && source ~/.zshrc\n' "${BIN_DIR}" "${BIN_DIR}"
    else
      printf '\n%s is not on your PATH. Add it with:\n  export PATH="%s:$PATH"\n' "${BIN_DIR}" "${BIN_DIR}"
    fi
    ;;
esac

printf '\n\033[32mopenbatrangs %s is installed.\033[0m Connect it to your model server:\n' \
  "$("${BIN_DIR}/openbatrangs" --version | cut -d' ' -f2)"
printf '  openbatrangs --openai-url http://127.0.0.1:8000/v1     # TensorRT-LLM, vLLM, SGLang, llama.cpp\n'
printf '  openbatrangs                                            # Ollama on localhost:11434\n'
