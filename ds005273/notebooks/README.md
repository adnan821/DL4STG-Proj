# AI651 · Single-trial EEG baselines

Extract this folder beside `dataset/` in `~/Documents/DLSTG/proj/`. Keep the three Python modules beside the notebooks. Commands below assume Ubuntu and Python 3.11 or 3.12.

```bash
cd ~/Documents/DLSTG/proj
python3 -m venv .venv-eeg
source .venv-eeg/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r notebooks_final/requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
python -m jupyterlab notebooks_final
```

Select the Python kernel from this environment. The first two notebooks run on CPU. The GRUs select CUDA automatically and use batch size 8. If you reduce batch size for memory, use the same setting for both neural models.

1. **01_verified_trial_extraction.ipynb** inventories incomplete downloads, verifies target markers, decodes reports, filters trial EEG and builds fixed participant splits. Review the two example traces and event counts before running the cohort cell. Ambiguous trials, missing inputs and the participant QC outcome are recorded separately. Subjects with more than 400 eligible events are held out for inspection and have an event_review.csv. Re-run after restoring missing inputs.
2. **02_time_resolved_linear.ipynb** fits L2 logistic regression on voltages and saves participant AUROC curves, predictions and a figure.
3. **01b_extra_cache.ipynb** adds beta/gamma analytic signals and catch trials to the cohort in notebook 01.
4. **05_graph_comparison.ipynb** trains no-graph, distance G1, static G2, dynamic G3, learned G4 and EEGNet. Run the one-epoch smoke cell first. The full grid runs five folds × two seeds × six models. The default uses training-only scaling and batch size 8. Finished fold/seed predictions are reused. For shuffled-label neural controls set SHUFFLE=True and rerun 05; the real-label outputs have a separate directory. Notebook 02 includes its own deterministic shuffle.

If you already completed the original 01 or 01b, reuse their complete caches under the same project. Restart the notebook kernel after replacing the helpers. New wPLI and neural results use trial_dwpli_v2. Set EEG_PROJECT to the project root if installing this folder elsewhere.

The voltage pipeline uses a 0.5 Hz high-pass and peak-to-peak artifact rejection. Offline zero-phase filters and full-epoch bidirectional models limit timing interpretation. Catch-trial scores are descriptive and are aggregated per participant. Sub-17, sub-37 and sub-41 lacked required files in the supplied inventory. Inspect the QC table before training.
