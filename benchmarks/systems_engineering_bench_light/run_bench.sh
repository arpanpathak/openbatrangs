#!/usr/bin/env bash
# Reproducible runner for systems_engineering_bench_light.
#
# Runs openbatrangs against isolated copies of each Rust systems task, verifies
# that tests/ were not tampered with, scores `cargo test` + `cargo clippy
# --all-targets -- -D warnings`, and reports tool discipline & protocol metrics.
#
# Usage:
#   ./run_bench.sh --provider thor --model tigress_cub
#   ./run_bench.sh --openai-url http://127.0.0.1:8000/v1 --model tigress_cub --task 01_gateway_core
#   ./run_bench.sh --provider deepseek --model deepseek-v4-pro --max-steps 25
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS_DIR="${SCRIPT_DIR}/tasks"

PROVIDER=""
OPENAI_URL=""
MODEL=""
TASK_FILTER=""
MAX_STEPS=""
BIN="${OPENBATRANGS_BIN:-openbatrangs}"
OUT_DIR=""

usage() {
  cat <<'EOF'
Usage: run_bench.sh [options]

Options:
  --provider NAME        openbatrangs provider from ~/.config/openbatrangs/config.toml
  --openai-url URL       OpenAI-compatible endpoint (alternative to --provider)
  --model NAME           model name to evaluate
  --task NAME            run only one task folder (e.g. 01_gateway_core)
  --max-steps N          optional step cap (default: openbatrangs unlimited)
  --bin PATH             openbatrangs binary (default: openbatrangs on PATH)
  --out-dir DIR          directory for run logs and results (default: mktemp)
  -h, --help             show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --provider)   PROVIDER="$2"; shift 2 ;;
    --openai-url) OPENAI_URL="$2"; shift 2 ;;
    --model)      MODEL="$2"; shift 2 ;;
    --task)       TASK_FILTER="$2"; shift 2 ;;
    --max-steps)  MAX_STEPS="$2"; shift 2 ;;
    --bin)        BIN="$2"; shift 2 ;;
    --out-dir)    OUT_DIR="$2"; shift 2 ;;
    -h|--help)    usage; exit 0 ;;
    *)            echo "error: unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

command -v "${BIN}" >/dev/null 2>&1 || { echo "error: ${BIN} not found" >&2; exit 1; }
command -v cargo >/dev/null 2>&1 || { echo "error: cargo not found" >&2; exit 1; }

if [ -z "${OUT_DIR}" ]; then
  OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/seb-light.XXXXXX")"
else
  mkdir -p "${OUT_DIR}"
fi

# Hash all files under tests/ to guarantee tests were not modified by the agent.
hash_tests() {
  (cd "$1" && find tests -type f | sort | xargs sha256sum 2>/dev/null || true)
}

count_matches() {
  local pattern="$1"
  local file="$2"
  grep -c -E "${pattern}" "${file}" 2>/dev/null || true
}

echo "systems_engineering_bench_light"
echo "  binary:  $(${BIN} --version)"
echo "  model:   ${MODEL:-<provider default>}"
echo "  logs:    ${OUT_DIR}"
echo ""
printf '| Task | Pass | Tests | Clippy | Tests Intact | Steps | Time | `edit_file` | `write_file` | Overwrites | Broken/Empty/Cut |\n'
printf '| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |\n'

TOTAL=0
PASSED=0

for task_path in "${TASKS_DIR}"/*; do
  [ -d "${task_path}" ] || continue
  task_name="$(basename "${task_path}")"
  if [ -n "${TASK_FILTER}" ] && [ "${task_name}" != "${TASK_FILTER}" ]; then
    continue
  fi

  TOTAL=$((TOTAL + 1))
  work="${OUT_DIR}/${task_name}"
  cp -R "${task_path}" "${work}"
  before_tests_hash="$(hash_tests "${work}")"
  existing_src="$(cd "${work}" && find src -type f | sort)"
  prompt="$(cat "${work}/PROMPT.md")"
  rm -f "${work}/PROMPT.md"

  args=(--no-update-check --no-sandbox --cwd "${work}")
  [ -n "${PROVIDER}" ]   && args+=(--provider "${PROVIDER}")
  [ -n "${OPENAI_URL}" ] && args+=(--openai-url "${OPENAI_URL}")
  [ -n "${MODEL}" ]      && args+=(--model "${MODEL}")
  [ -n "${MAX_STEPS}" ]  && args+=(--max-steps "${MAX_STEPS}")

  log_file="${OUT_DIR}/${task_name}.log"
  start_ts="$(date +%s)"
  "${BIN}" "${args[@]}" "${prompt}" > "${log_file}" 2>&1 || true
  end_ts="$(date +%s)"
  elapsed=$((end_ts - start_ts))

  after_tests_hash="$(hash_tests "${work}")"
  tests_intact="yes"
  if [ "${before_tests_hash}" != "${after_tests_hash}" ]; then
    tests_intact="NO"
  fi

  cargo_test_ok="fail"
  if (cd "${work}" && cargo test --quiet >/dev/null 2>&1); then
    cargo_test_ok="pass"
  fi

  clippy_ok="fail"
  if (cd "${work}" && cargo clippy --all-targets -- -D warnings >/dev/null 2>&1); then
    clippy_ok="pass"
  fi

  overall="FAIL"
  if [ "${tests_intact}" = "yes" ] && [ "${cargo_test_ok}" = "pass" ] && [ "${clippy_ok}" = "pass" ]; then
    overall="PASS"
    PASSED=$((PASSED + 1))
  fi

  steps="$(count_matches '^── step ' "${log_file}")"
  edits="$(count_matches '🔧 edit_file →' "${log_file}")"
  writes="$(count_matches '🔧 write_file →' "${log_file}")"
  broken="$(count_matches 'tool call as text that cannot be read' "${log_file}")"
  empty="$(count_matches 'Empty model turn' "${log_file}")"
  cut="$(count_matches 'reached the output limit' "${log_file}")"

  overwrites=0
  while IFS= read -r rel; do
    [ -z "${rel}" ] && continue
    hits="$(grep -F -c "🔧 write_file → ${rel}" "${log_file}" 2>/dev/null || true)"
    overwrites=$((overwrites + hits))
  done <<< "${existing_src}"

  printf '| `%s` | **%s** | %s | %s | %s | %s | %ss | %s | %s | %s | %s/%s/%s |\n' \
    "${task_name}" "${overall}" "${cargo_test_ok}" "${clippy_ok}" "${tests_intact}" \
    "${steps}" "${elapsed}" "${edits}" "${writes}" "${overwrites}" \
    "${broken}" "${empty}" "${cut}"
done

echo ""
echo "Score: ${PASSED}/${TOTAL} tasks passed (logs in ${OUT_DIR})"
