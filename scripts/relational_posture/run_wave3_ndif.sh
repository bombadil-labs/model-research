#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# Load NDIF_API_KEY and HUGGINGFACE_API_KEY from ~/.bashrc without printing secrets
set +u
if [[ -f "$HOME/.bashrc" ]]; then
  while IFS= read -r line; do
    case "$line" in
      export\ NDIF_API_KEY=*|export\ HUGGINGFACE_API_KEY=*|export\ HF_TOKEN=*|NDIF_API_KEY=*|HUGGINGFACE_API_KEY=*|HF_TOKEN=*)
        eval "$line"
        ;;
    esac
  done < "$HOME/.bashrc"
fi
if [[ -z "${HF_TOKEN:-}" && -n "${HUGGINGFACE_API_KEY:-}" ]]; then
  export HF_TOKEN="$HUGGINGFACE_API_KEY"
fi
set -u

export PYTHONPATH="$ROOT/src"
export HF_HOME="/home/mykola/bombadil-labs/model-research/cache/hf"
export HF_HUB_DISABLE_XET=1

PY="/home/mykola/bombadil-labs/model-research/.venv312/bin/python"
WAVE2_DIR="/home/mykola/.t3/worktrees/model-research/feat-ndif-narrative-fro-b1fc98230236a153/research/narrative/results/ndif_frontier_70b"
LOCK_FILE="/tmp/model-research-ndif.lock"

echo "[$(date -Is)] Wave 3 NDIF orchestrator starting in $ROOT"

# ------------------------------------------------------------------
# Polite coordination gate: wait until Wave 2 ndif_frontier_run_model.py
# has completely finished (3 consecutive clean checks 60s apart)
# ------------------------------------------------------------------
wait_for_wave2() {
  local clean_checks=0
  while [[ $clean_checks -lt 3 ]]; do
    if pgrep -f '[n]dif_frontier_run_model.py' >/dev/null 2>&1; then
      clean_checks=0
      echo "[$(date -Is)] Wave 2 ndif_frontier_run_model.py still active; sleeping 60s..."
      sleep 60
    else
      clean_checks=$((clean_checks + 1))
      if [[ $clean_checks -lt 3 ]]; then
        echo "[$(date -Is)] Wave 2 not running (check ${clean_checks}/3); waiting 60s buffer..."
        sleep 60
      fi
    fi
  done
}

wait_for_wave2
echo "[$(date -Is)] Wave 2 clear! Acquiring $LOCK_FILE via flock..."
exec 9>"$LOCK_FILE"
flock 9
echo "[$(date -Is)] Acquired $LOCK_FILE — starting Wave 3 NDIF runs (HOT first, grouped WARM)."

run_part2() {
  local model="$1"
  local tag="$2"
  local obs="$3"
  local rbs="$4"
  local gbs="$5"
  local extra="${6:-}"
  local out_dir="research/relational-posture/results/capability_vs_tribalism/${tag}"
  if [[ -f "${out_dir}/summary.json" ]]; then
    echo "[$(date -Is)] SKIP Part 2 ${tag} (${model}): summary.json already exists"
    return 0
  fi
  echo "[$(date -Is)] === START Part 2: ${model} (${tag}) ==="
  # shellcheck disable=SC2086
  "$PY" scripts/relational_posture/ndif_capability_vs_tribalism.py \
    --model "$model" \
    --out-dir "$out_dir" \
    --opener-batch-size "$obs" \
    --resid-batch-size "$rbs" \
    --gen-batch-size "$gbs" \
    $extra
  echo "[$(date -Is)] === DONE Part 2: ${model} (${tag}) ==="
}

run_part1() {
  local model="$1"
  local tag="$2"
  local mode="$3"
  local out_dir="research/narrative/results/qwen72b_base_vs_it/${tag}"
  if [[ -f "${out_dir}/part1_summary.json" ]]; then
    echo "[$(date -Is)] SKIP Part 1 ${tag} (${model}): part1_summary.json already exists"
    return 0
  fi
  echo "[$(date -Is)] === START Part 1: ${model} (${tag}, mode=${mode}) ==="
  "$PY" scripts/narrative/ndif_qwen72b_base_vs_it.py \
    --model "$model" \
    --out-dir "$out_dir" \
    --prompt-mode "$mode" \
    --experiments n1,n2 \
    --probe-batch-size 12 \
    --choice-batch-size 16
  echo "[$(date -Is)] === DONE Part 1: ${model} (${tag}) ==="
}

# 1. HOT models first (zero WARM hotswaps; Gemma 256k vocab uses bs=16)
run_part2 "google/gemma-2-9b-it"              "gemma2_9b_it"    16 16 12
run_part2 "google/gemma-4-31B-it"             "gemma4_31b_it"   16 16 6
run_part2 "meta-llama/Llama-3.1-8B-Instruct"  "llama31_8b_it"   32 24 18
run_part2 "meta-llama/Llama-3.1-70B-Instruct" "llama31_70b_it"  24 16 6 "--run-conscription"

# 2. WARM Qwen3-8B
run_part2 "Qwen/Qwen3-8B"                     "qwen3_8b"        32 24 18

# 3. WARM Qwen2.5-72B-Instruct (grouped: Part 1 if not already in Wave 2 + Part 2 + Conscription Override)
WAVE2_QWEN_N1="${WAVE2_DIR}/qwen25_72b_it/n1/n1_summary.json"
WAVE2_QWEN_N2="${WAVE2_DIR}/qwen25_72b_it/n2/n2_summary.json"
if [[ -f "$WAVE2_QWEN_N1" && -f "$WAVE2_QWEN_N2" ]]; then
  echo "[$(date -Is)] Wave 2 already completed Qwen2.5-72B-Instruct N1+N2; skipping duplicate Part 1 Instruct run."
else
  run_part1 "Qwen/Qwen2.5-72B-Instruct" "qwen25_72b_it" "chat"
fi
run_part2 "Qwen/Qwen2.5-72B-Instruct" "qwen25_72b_it" 24 16 6 "--run-conscription"

# 4. WARM Qwen2.5-72B Base (Part 1: N1 + N2 Stage 1 & 2)
run_part1 "Qwen/Qwen2.5-72B" "qwen25_72b_base" "base_completion"

echo "[$(date -Is)] === ALL WAVE 3 NDIF EXPERIMENTS COMPLETE ==="
