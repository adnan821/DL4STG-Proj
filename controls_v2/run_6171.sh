#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME
cd "$HOME/Documents/DLSTG/proj"
py="$PWD/.venv/bin/python"
worker="$PWD/controls_v2/ds006171_runner/run_robo_controls.py"
dir="$PWD/ds006171/notebooks"
state="$PWD/controls_v2/batch_runs/ds006171"
first=8
check=false
for arg in "$@"; do
    case "$arg" in
        --from-11) first=11 ;;
        --check) check=true ;;
        *) echo "Usage: bash controls_v2/run_6171.sh [--from-11] [--check]" >&2; exit 2 ;;
    esac
done
stages=(08_participant_spread 09_g2_controls 10_label_shuffle 11_eog_only 12_temporal_shuffle 13_third_seed 14_channel_readout)
selected=("${stages[@]:first-8}")
for stage in "${selected[@]}"; do
    test -s "$dir/$stage.ipynb" || { echo "Missing $dir/$stage.ipynb"; exit 1; }
done
test -s "$worker" || { echo "Missing $worker"; exit 1; }
"$py" - <<'PY'
import json
from pathlib import Path
import nbclient, nbformat, ipykernel, torch, mne, scipy, sklearn, pandas
root = Path("ds006171")
manifest = json.loads((root/"eeg_cache_nocue/46fed52750962004/manifest.json").read_text())
runs = list((root/"eeg_results"/manifest["id"]).glob("full_graph_code_sample/*/all_oof_predictions.csv"))
if len(runs) != 1:
    raise SystemExit(f"Expected one complete notebook 05 prediction table, found {runs}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable")
print("GPU:", torch.cuda.get_device_name(0), "| Saved folds:", len(manifest["folds"]), "| Reference run:", runs[0].parent)
PY
printf 'Queue: %s\n' "${selected[*]}"
if "$check"; then exit 0; fi
mkdir -p "$state"
exec 9>"$PWD/controls_v2/batch_runs/queue.lock"
flock -n 9 || { echo "Another controls queue is active"; exit 1; }
for stage in "${selected[@]}"; do
    dest="$state/$stage"
    mkdir -p "$dest"
    nb="$dir/$stage.ipynb"
    stamp="$dest/published.sha256"
    if [[ -s "$stamp" ]] && sha256sum --status -c "$stamp"; then
        echo "$(date '+%F %T') SKIP $stage (verified completed copy)"
        continue
    fi
    echo "$(date '+%F %T') START $stage | $dest/run.log"
    before=$(sha256sum "$nb")
    if ! "$py" -u "$worker" --worker "$nb" "$dest/executed.ipynb" >> "$dest/run.log" 2>&1; then
        echo "$(date '+%F %T') FAILED $stage | see $dest/run.log"
        exit 1
    fi
    if [[ "$(sha256sum "$nb")" != "$before" ]]; then
        echo "Source changed during execution. Review $dest/executed.ipynb before publishing."
        exit 1
    fi
    cp -p --backup=numbered "$nb" "$dest/before_run.ipynb"
    tmp=$(mktemp "$dir/.$stage.XXXXXX")
    cp -p "$dest/executed.ipynb" "$tmp"
    mv -f "$tmp" "$nb"
    sha256sum "$nb" > "$stamp.tmp"
    mv "$stamp.tmp" "$stamp"
    echo "$(date '+%F %T') DONE $stage"
done
echo "Selected ds006171 notebooks completed."
