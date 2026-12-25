#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/Documents/DLSTG/proj"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 MPLBACKEND=Agg
py="$PWD/.venv/bin/python"
worker="$PWD/controls_v2/ds006171_runner/run_robo_controls.py"
base="$PWD/controls_v2/batch_runs"
home_run="$base/final_5273"
nb="$PWD/ds005273/notebooks"
mkdir -p "$home_run" "$nb/executed"
stages=(25_handcrafted_readout_audit 26_prediction_ensembles 27_waveform_channel_readout 28_trial_graph_smoothing 29_covariance_decoding)
mode=${1:-priority}
case "$mode" in priority|all|covariance|check) ;; *) echo "Use priority, all, covariance, or check."; exit 2;; esac
test -s "$worker"
for s in "${stages[@]}"; do test -s "$nb/$s.ipynb"; done
"$py" -c 'import nbformat, nbclient, ipykernel, sklearn, numpy, pandas, scipy'
if [[ "$mode" != covariance ]]; then
    "$py" -c 'import torch; assert torch.cuda.is_available(); print("GPU:",torch.cuda.get_device_name(0))'
fi
if [[ "$mode" == check ]]; then exit 0; fi
exec 8>"$home_run/queue.lock"
flock -n 8 || { echo "Final queue already running"; exit 1; }
start=$SECONDS
run_one() (
    set -eu
    s=$1
    device=$2
    d="$home_run/$s"
    src="$nb/$s.ipynb"
    mkdir -p "$d"
    if [[ -s "$d/DONE" && -s "$d/executed.ipynb" ]] && sha256sum -c --status "$d/DONE"; then
        echo "$(date) SKIP $s"
        exit 0
    fi
    if [[ "$device" == gpu ]]; then
        echo "$(date) WAIT GPU $s"
        exec 9>"$base/queue.lock"
        flock 9
    else
        export CUDA_VISIBLE_DEVICES=""
    fi
    echo "$(date) START $s ($device)"
    if "$py" -u "$worker" --worker "$src" "$d/executed.ipynb" >>"$d/run.log" 2>&1; then
        cp "$d/executed.ipynb" "$nb/executed/$s.ipynb.tmp" || exit 1
        mv "$nb/executed/$s.ipynb.tmp" "$nb/executed/$s.ipynb" || exit 1
        sha256sum "$src" > "$d/DONE" || exit 1
        echo "$(date) DONE $s"
    else
        echo "$(date) FAILED $s; see $d/run.log"
        exit 1
    fi
)
if [[ "$mode" == covariance ]]; then run_one "${stages[4]}" cpu; exit; fi
run_one "${stages[2]}" gpu &
gpu_pid=$!
status=0
for i in 0 1 3; do run_one "${stages[i]}" cpu || status=1; done
if [[ "$mode" == all ]]; then
    budget=${BUDGET_HOURS:-8}
    [[ "$budget" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid BUDGET_HOURS"; wait "$gpu_pid"; exit 2; }
    if (( budget*3600 - (SECONDS-start) >= 3*3600 )); then
        run_one "${stages[4]}" cpu || status=1
    else
        echo "DEFER covariance: under 3 hours remain in the planning budget."
    fi
fi
wait "$gpu_pid" || status=1
echo "$(date) Queue ended with status $status"
exit "$status"
