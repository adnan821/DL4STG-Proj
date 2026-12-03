"""Shared paths, event decoding and cached dataset access."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("EEG_PROJECT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "dataset"
CACHE = ROOT / "eeg_cache_v1"
RESULTS = ROOT / "eeg_results"
FS = 256
TIMES = np.arange(-51, 180) / FS   # inclusive, nearest samples to [-.2, .7]
WINDOW = 38
STEP = 6


def read_events(path, subject):
    """Use S numbers in trial_type. BIDS 'value' is a different enumeration."""
    events = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    events = events.loc[events.trial_type.str.startswith("Stimulus/", na=False)].reset_index(drop=True)
    events["sample"] = pd.to_numeric(events["sample"], errors="raise")
    codes = events.trial_type.str.extract(r"^Stimulus/S\s*(\d+)\s*$")[0].fillna(-1).astype(int).to_numpy()
    if not events['sample'].is_monotonic_increasing:
        raise ValueError(f"{subject}: events out of order")
    starts = np.flatnonzero(codes == 10)
    rows = []
    for i, (start, end) in enumerate(zip(starts, np.r_[starts[1:], len(events)])):
        seq = codes[start:end]
        blocks = seq[np.isin(seq, [70, 71])]
        outcomes = seq[np.isin(seq, [55, 56, 57, 59])]
        tilts = seq[np.isin(seq, [74, 75])]
        mask_idx = np.flatnonzero(seq == 5)
        outcome = int(outcomes[0]) if len(outcomes) == 1 else -1
        block = int(blocks[0]) if len(blocks) == 1 else -1
        reason = "eligible"
        if block != 71:
            reason = "localizer" if block == 70 else "ambiguous block"
        elif outcome == -1:
            reason = "missing or ambiguous report"
        elif outcome in (56, 57):
            reason = "catch"
        elif len(tilts) != 1:
            reason = "missing or ambiguous tilt"
        rows.append(dict(subject=subject, trial=i+1, sample=int(events['sample'].iat[start]),
                         onset=events.onset.iat[start], block=block, outcome=outcome,
                         tilt=int(tilts[0]) if len(tilts)==1 else -1,
                         mask_delay=events.onset.iat[start+mask_idx[0]]-events.onset.iat[start]
                         if len(mask_idx)==1 else np.nan,
                         y={55:1,59:0}.get(outcome,-1), reason=reason))
    frame = pd.DataFrame(rows)
    if frame.empty or (frame.reason == "eligible").sum() == 0:
        raise ValueError(f"{subject}: no eligible trials. Inspect event schema.")
    return frame


def load_dataset(key):
    manifest = json.loads((CACHE / "manifest.json").read_text())
    frames, arrays = [], []
    for subject in manifest["subjects"]:
        folder = CACHE / subject
        frame = pd.read_csv(folder / "audit.csv").query("reason == 'kept'").reset_index(drop=True)
        data = np.load(folder / f"{key}.npy")
        assert len(frame) == len(data)
        arrays.append(data)
        frames.append(frame)
    return np.concatenate(arrays), pd.concat(frames, ignore_index=True), manifest


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
