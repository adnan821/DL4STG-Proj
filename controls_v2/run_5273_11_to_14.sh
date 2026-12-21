#!/usr/bin/env bash
set -eu
unset PYTHONPATH PYTHONHOME
project="$HOME/Documents/DLSTG/proj"
root="$(cd "$(dirname "$0")" && pwd)"
py="$project/.venv/bin/python"
runner="$root/run_robo_controls.py"
results="$root/batch_runs/ds005273"
stages=(11_eog_only 12_temporal_shuffle 13_third_seed 14_channel_readout)
for file in "$py" "$runner" "${stages[@]/#/$root/ds005273/notebooks/}"; do
    if [[ "$file" == "$root/ds005273/notebooks/"* ]]; then file="$file.ipynb"; fi
    [[ -f "$file" ]] || { echo "Missing $file"; exit 1; }
done
mkdir -p "$results"
exec 9>"$root/batch_runs/queue.lock"
flock -n 9 || { echo "Another queue is running"; exit 1; }
"$py" -c 'import nbclient, nbformat, ipykernel, torch; print("GPU:", torch.cuda.get_device_name(0), flush=True)'
failed=()
for stage in "${stages[@]}"; do
    dest="$results/$stage"
    mkdir -p "$dest"
    echo "$(date '+%F %T') START $stage"
    if "$py" -u "$runner" --worker "$root/ds005273/notebooks/$stage.ipynb" "$dest/executed.ipynb" >> "$dest/run.log" 2>&1; then
        echo "$(date '+%F %T') DONE $stage"
    else
        echo "$(date '+%F %T') FAILED $stage | $dest/run.log"
        failed+=("$stage")
    fi
done
if (( ${#failed[@]} )); then echo "Failed: ${failed[*]}"; exit 1; fi
echo "All four notebooks completed successfully."
