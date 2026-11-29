#!/usr/bin/env bash
# Run the steps of one experiment on one GPU, one process at a time, and write the results into its results directory.
# Mirrors ../202611_pairwise_distance_benchmarking/run.sh.
#
# Usage: [EXPERIMENT=NAME] ./run.sh GPU_INDEX [STEP...]
#   GPU_INDEX   The nvidia-smi index of the GPU to use. No other compute process must be on it.
#   STEP        check, sweep_square, sweep_grid, plot or ir. The default is all steps in this order.
#               ir runs experiments/triton_ir.py. All other steps run experiments/$EXPERIMENT.py.
#   EXPERIMENT  The name of a script in experiments/ that calls benchmark.main. The default is all_variants.
#               Each experiment writes into results/$EXPERIMENT/. The script must use the same directory, because
#               this script writes the logs of the steps there. The ir step writes into results/triton_ir/.
#               The default steps of an experiment other than all_variants do not include ir.
#
# For each GPU step, the script:
#   - waits until no compute process is on the GPU,
#   - uses a new, empty Inductor cache directory, so no autotune choice of an earlier run changes a compiled variant,
#   - logs power, clock, temperature and throttle reasons each 200 ms to smi_<step>.csv in the results directory,
#   - logs the compute processes of the GPU each 3 s to apps_<step>.txt in the results directory,
#   - stops with exit code 3 if a process of another owner was on the GPU during the step. Discard that step and run it again.
#
# Use the Python environment of this workspace.
set -euo pipefail

cd "$(dirname "$0")"

if [[ $# -lt 1 ]]; then
  echo "usage: [EXPERIMENT=NAME] $0 GPU_INDEX [STEP...]" >&2
  exit 2
fi
gpu="$1"
shift
steps=("$@")
experiment="${EXPERIMENT:-all_variants}"
if [[ ! -f "experiments/$experiment.py" || "$experiment" == triton_ir ]]; then
  echo "error: EXPERIMENT '$experiment' is not an experiment script; supported: $(cd experiments && ls *.py | grep -v triton_ir | sed 's/\.py$//' | xargs)" >&2
  exit 2
fi
out="results/$experiment"
default_steps=(check sweep_square sweep_grid plot)
if [[ "$experiment" == all_variants ]]; then
  default_steps+=(ir)
fi
if [[ ${#steps[@]} -eq 0 ]]; then
  steps=("${default_steps[@]}")
fi
if ! command -v uv >/dev/null; then
  echo "error: uv is not installed. See README.md for setup commands." >&2
  exit 1
fi
UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --locked --no-active
python="$PWD/.venv/bin/python"
uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$gpu")"
mkdir -p "$out"

apps_on_gpu() {
  nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,used_memory,name --format=csv,noheader | grep "$uuid" || true
}

# run_gpu_step STEP OUT_DIR SCRIPT [ARG...]: run "python SCRIPT ARG..." on the GPU, with the logs of STEP in OUT_DIR.
run_gpu_step() {
  local step="$1" out_dir="$2"
  shift 2
  mkdir -p "$out_dir"
  while [[ -n "$(apps_on_gpu)" ]]; do
    echo "waiting: GPU $gpu has a compute process: $(apps_on_gpu)"
    sleep 60
  done
  nvidia-smi --query-gpu=timestamp,power.draw,clocks.gr,temperature.gpu,clocks_throttle_reasons.active \
    --format=csv -lms 200 -i "$gpu" > "$out_dir/smi_$step.csv" &
  local smi=$!
  CUDA_VISIBLE_DEVICES="$gpu" TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" "$python" -u "$@" > "$out_dir/$step.log" 2>&1 &
  local bench=$!
  trap "kill $smi $bench 2>/dev/null" EXIT
  : > "$out_dir/apps_$step.txt"
  local foreign=""
  while kill -0 "$bench" 2>/dev/null; do
    local apps
    apps="$(apps_on_gpu)"
    if [[ -n "$apps" ]]; then
      echo "$apps" >> "$out_dir/apps_$step.txt"
      foreign+="$(echo "$apps" | grep -v ", $bench, " || true)"
    fi
    sleep 3
  done
  local status=0
  wait "$bench" || status=$?
  kill "$smi"
  tail -n 3 "$out_dir/$step.log"
  if [[ -n "$foreign" ]]; then
    echo "error: step $step is POLLUTED. A process of another owner was on GPU $gpu: $foreign" >&2
    echo "Discard $out_dir/*$step* and run the step again." >&2
    exit 3
  fi
  if [[ $status -ne 0 ]]; then
    echo "error: step $step failed with status $status; see $out_dir/$step.log" >&2
    exit "$status"
  fi
}

for step in "${steps[@]}"; do
  echo "== $step"
  case "$step" in
    check)
      run_gpu_step check "$out" "experiments/$experiment.py" check
      cp "$out/check.log" "$out/check.txt"  # Git ignores *.log. The check result must be in the repository.
      ;;
    ir) run_gpu_step ir results/triton_ir experiments/triton_ir.py ;;
    sweep_square | sweep_grid)
      run_gpu_step "$step" "$out" "experiments/$experiment.py" sweep --sweeps "${step#sweep_}"
      ;;
    plot) "$python" "experiments/$experiment.py" plot ;;
    *)
      echo "error: unknown step '$step'; supported: check, sweep_square, sweep_grid, plot, ir" >&2
      exit 2
      ;;
  esac
done
