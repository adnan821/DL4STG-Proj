"""Additions on top of eeg_data.py and eeg_train.py (which are used unchanged).

- extract():        same per-trial preprocessing as notebook 01, also returning beta/gamma analytic signals
- wPLI graphs:      debiased wPLI per window, estimated across training participants' trials
- encoders:         FlatEncoder (no graph), GraphEncoder (g1/g2/g3), LearnedGraphEncoder (g4), EEGNet
- run2():           one training harness for every model, with optional per-participant
                    normalisation, label shuffling and catch-trial predictions
"""
import random
from sklearn.preprocessing import StandardScaler

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.spatial.distance import cdist
from torch import nn

from eeg_data import CACHE, RESULTS, TIMES, WINDOW, STEP, load_dataset
from eeg_train import TrialDecoder, scores

VERSION = "trial_dwpli_v2"
N_WINDOWS = (len(TIMES) - WINDOW) // STEP + 1
STARTS = np.arange(N_WINDOWS) * STEP
CENTRES = TIMES[STARTS + WINDOW // 2]                       # window centre, seconds
N_PRE = int((TIMES[STARTS + WINDOW - 1] < 0).sum())         # windows that end before onset
BANDS = dict(theta=(4, 8), alpha=(8, 13), beta=(13, 30), gamma=(30, 45))


# --------------------------------------------------------------------------- extraction

def extract(folder, rows, names):
    """Mirror of notebook 01's per-trial pipeline for the trials in `rows` (needs a `sample` column).

    Returns (arrays, status). arrays has voltage [n,C,S], features [n,T,C,5], beta and gamma
    [n,C,S] complex64 for the trials whose status is 'kept'. status has one entry per row.
    """
    subject = folder.parent.name
    prefix = folder / f"{subject}_task-1"
    raw = mne.io.read_raw_brainvision(str(prefix) + "_eeg.vhdr", preload=False, verbose="ERROR")
    try:
        if "Iz" in names and "Iz" not in raw.ch_names:
            raw.rename_channels({"FCz": "Iz"})              # same correction as notebook 01
        idx = [raw.ch_names.index(n) for n in names]
        rate = raw.info["sfreq"]
        sos_v = butter(4, (0.5, 40), fs=rate, btype="bandpass", output="sos")
        sos_b = {k: butter(4, span, fs=rate, btype="bandpass", output="sos") for k, span in BANDS.items()}
        out = dict(voltage=[], features=[], beta=[], gamma=[])
        status = []
        for row in rows.itertuples():
            begin = max(0, row.sample - round(5 * rate))
            end = min(raw.n_times, row.sample + round(5 * rate))
            if row.sample - begin < rate or end - row.sample < 1.5 * rate:
                status.append("boundary")
                continue
            eeg = raw.get_data(picks=idx, start=begin, stop=end) * 1e6
            eeg -= eeg.mean(axis=0, keepdims=True)
            positions = row.sample - begin + TIMES * rate
            left = np.floor(positions).astype(int)
            frac = positions - left

            def sample(signal):
                return signal[:, left] * (1 - frac) + signal[:, left + 1] * frac

            def window_mean(a):
                return sliding_window_view(a, WINDOW, axis=-1)[:, ::STEP].mean(axis=-1).T

            v = sample(sosfiltfilt(sos_v, eeg, axis=-1))
            if not np.isfinite(v).all() or np.ptp(v, axis=1).max() > 150:
                status.append("artifact")
                continue
            v -= v[:, TIMES < 0].mean(axis=1, keepdims=True)
            f = [window_mean(v)]
            for name, sos in sos_b.items():
                z = hilbert(sosfiltfilt(sos, eeg, axis=-1), axis=-1)
                f.append(np.log(np.maximum(window_mean(sample(np.abs(z) ** 2)), 1e-12)))
                if name in ("beta", "gamma"):
                    out[name].append(sample(z).astype("complex64"))
            out["features"].append(np.stack(f, axis=-1).astype("float32"))
            out["voltage"].append(v.astype("float32"))
            status.append("kept")
        c, s = len(names), len(TIMES)
        empty = dict(voltage=(0, c, s), features=(0, N_WINDOWS, c, 5), beta=(0, c, s), gamma=(0, c, s))
        arrays = {k: (np.asarray(v) if v else np.zeros(empty[k], dtype="complex64" if k in ("beta", "gamma") else "float32"))
                  for k, v in out.items()}
        return arrays, status
    finally:
        raw.close()


# --------------------------------------------------------------------------- wPLI graphs

def wpli_sums(z, device):
    """z: complex [n, C, S], one participant, one band. One window-mean imaginary cross-product per trial; sums over trials:
    sum(im), sum(|im|), sum(im^2), each [T, C, C], where im = Im(z_i * conj(z_j))."""
    z = torch.as_tensor(z, device=device)
    z = z - z.mean(0, keepdim=True)          # remove the stimulus-locked average (uses no labels)
    zr = z.real.clone().unfold(-1, WINDOW, STEP)
    zi = z.imag.clone().unfold(-1, WINDOW, STEP)          # [n, C, T, W]
    c = z.shape[1]
    acc = [torch.zeros(N_WINDOWS, c, c, dtype=torch.float64, device=device) for _ in range(3)]
    for b in range(0, z.shape[0], 64):
        for t in range(N_WINDOWS):
            r, i = zr[b:b + 64, :, t], zi[b:b + 64, :, t]
            im = i[:, :, None, :] * r[:, None, :, :] - r[:, :, None, :] * i[:, None, :, :]
            q = im.mean(-1).double()
            acc[0][t] += q.sum(0)
            acc[1][t] += q.abs().sum(0)
            acc[2][t] += q.square().sum(0)
    return [a.cpu() for a in acc]


def all_sums(manifest, device):
    """Per-participant wPLI sums, computed once and stored beside the cache."""
    out = {}
    for s in manifest["subjects"]:
        path = CACHE / s / f"wpli_{VERSION}_{manifest['signatures'][s]}.pt"
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            torch.save({b: wpli_sums(np.load(CACHE / s / f"analytic_{b}.npy"), device)
                        for b in ("beta", "gamma")}, tmp)
            tmp.replace(path)
        out[s] = torch.load(path)
    return out


def dwpli(s_im, s_abs, s_sq):
    """Debiased squared wPLI from the three sums."""
    return ((s_im ** 2 - s_sq) / (s_abs ** 2 - s_sq).clamp_min(1e-20)).clamp(0, 1).float()


def wpli_matrices(sums, train_subjects):
    """Mean of beta and gamma. Returns (static [C,C] averaged over all dense window matrices, dynamic [T,C,C])."""
    dynamic = 0
    for band in ("beta", "gamma"):
        total = [sum(sums[s][band][k] for s in train_subjects) for k in range(3)]
        dynamic = dynamic + dwpli(*total) / 2
    return dynamic.mean(dim=0), dynamic


def top_edges(w, frac=0.15):
    """Keep exactly the top `frac` of channel pairs. Weights scaled to (0, 1]; self-loops = 1."""
    n = w.shape[-1]
    iu = torch.triu_indices(n, n, 1)
    vals = w[..., iu[0], iu[1]]
    k = round(frac * vals.shape[-1])
    keep = torch.zeros_like(vals).scatter_(-1, vals.topk(k, -1).indices, 1.0)
    vals = keep * (vals / vals.amax(-1, keepdim=True).clamp_min(1e-12)).clamp_min(1e-3)
    a = torch.zeros_like(w)
    a[..., iu[0], iu[1]] = vals
    return a + a.transpose(-1, -2) + torch.eye(n)


def wpli_graphs(sums, train_subjects, frac=0.15):
    """(g2, g3), each [T, C, C]. g2 is the same graph repeated for every window."""
    static, dynamic = wpli_matrices(sums, train_subjects)
    return top_edges(static, frac).expand(N_WINDOWS, -1, -1).contiguous(), top_edges(dynamic, frac)


def to_neighbours(a):
    """Dense weights [T, C, C] -> neighbour lists [T, C, D] and log-weight priors (-inf = padding)."""
    d = int((a > 0).sum(-1).max())
    w, nbr = a.topk(d, dim=-1)
    return nbr, torch.where(w > 0, w.clamp_min(1e-12).log(), torch.full_like(w, float("-inf")))


def positions(names):
    pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    return np.stack([pos[n] for n in names])


def distance_graph(names, k=8):
    """Notebook 04's scalp graph (k nearest neighbours, Gaussian log prior), repeated for every window."""
    xyz = positions(names)
    dist = cdist(xyz, xyz)
    np.fill_diagonal(dist, np.inf)
    nearest = np.argsort(dist, axis=1)[:, :k]
    edges = np.zeros(dist.shape, dtype=bool)
    edges[np.arange(len(names))[:, None], nearest] = True
    edges |= edges.T.copy()
    sigma = np.median(dist[edges])
    np.fill_diagonal(dist, 0)
    np.fill_diagonal(edges, True)
    width = edges.sum(axis=1).max()
    nbr = np.zeros((len(names), width), dtype=np.int64)
    prior = np.full(nbr.shape, -np.inf, dtype=np.float32)
    for i, allowed in enumerate(edges):
        j = np.flatnonzero(allowed)
        nbr[i, :len(j)] = j
        prior[i, :len(j)] = -(dist[i, j] / sigma) ** 2 / 2
    nbr, prior = torch.from_numpy(nbr), torch.from_numpy(prior)
    return nbr.expand(N_WINDOWS, -1, -1).contiguous(), prior.expand(N_WINDOWS, -1, -1).contiguous()


# --------------------------------------------------------------------------- encoders

class FlatEncoder(nn.Module):
    """No graph: notebook 03's encoder."""
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Sequential(nn.Flatten(start_dim=2), nn.Linear(len(channels) * 5, 128),
                                     nn.LayerNorm(128), nn.ELU(), nn.Dropout(.3))

    def forward(self, x):
        return self.project(x)


class PriorAttention(nn.Module):
    """Notebook 04's GATv2 layer, with a neighbour list per graph so the graph may differ per window."""
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.heads, self.depth = heads, width // heads
        self.target = nn.Linear(width, width, bias=False)
        self.source = nn.Linear(width, width, bias=False)
        self.score = nn.Parameter(torch.empty(heads, self.depth))
        nn.init.xavier_uniform_(self.score)
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(.1)

    def forward(self, x, nbr, prior):
        # x [G, N, width]; nbr [G, N, D] neighbour indices (self included); prior [G, N, D] log weights
        q = self.target(x).unflatten(-1, (self.heads, self.depth))
        v = self.source(x).unflatten(-1, (self.heads, self.depth))
        g = torch.arange(x.shape[0], device=x.device)[:, None, None]
        v = v[g, nbr]                                                        # [G, N, D, heads, depth]
        logits = (F.leaky_relu(q.unsqueeze(2) + v, .2) * self.score).sum(-1)
        weights = self.drop((logits + prior.unsqueeze(-1)).softmax(dim=2))
        msg = (weights.unsqueeze(-1) * v).sum(2).flatten(-2)
        return F.elu(self.norm(x + msg))


class GraphEncoder(nn.Module):
    """Fixed graph per window, given as neighbour lists [T, N, D] and log-weight priors. Used for g1, g2, g3."""
    def __init__(self, channels, nbr=None, prior=None):
        super().__init__()
        xyz = positions(channels)
        xyz = (xyz - xyz.mean(0)) / xyz.std(0)
        self.register_buffer("xyz", torch.tensor(xyz, dtype=torch.float32))
        self.register_buffer("nbr", nbr)
        self.register_buffer("prior", prior)
        self.identity = nn.Parameter(torch.randn(len(channels), 16) * .02)
        self.embed = nn.Linear(5 + 3 + 16, 32)
        self.layers = nn.ModuleList([PriorAttention(), PriorAttention()])
        self.project = nn.Sequential(nn.Linear(64, 128), nn.LayerNorm(128), nn.ELU(), nn.Dropout(.3))

    def neighbours(self, x):
        b, t = x.shape[:2]
        assert t == self.nbr.shape[0], "graph has a different number of windows than the features"
        return (self.nbr.expand(b, -1, -1, -1).flatten(0, 1),
                self.prior.expand(b, -1, -1, -1).flatten(0, 1))

    def forward(self, x):
        b, t, n, f = x.shape
        nbr, prior = self.neighbours(x)
        identity = torch.cat([self.xyz, self.identity], dim=-1).expand(b * t, -1, -1)
        h = self.embed(torch.cat([x.reshape(b * t, n, f), identity], dim=-1))
        for layer in self.layers:
            h = layer(h, nbr, prior)
        return self.project(torch.cat([h.mean(1), h.amax(1)], dim=-1)).reshape(b, t, 128)


class LearnedGraphEncoder(GraphEncoder):
    """g4: neighbours chosen from the features of each trial and window (top-k learned similarity)."""
    def __init__(self, channels, k=9):
        super().__init__(channels)
        self.k = k
        self.node = nn.Parameter(torch.randn(len(channels), 16) * .1)
        self.feat = nn.Linear(5, 16)
        self.register_buffer("eye", torch.eye(len(channels), dtype=torch.bool))

    def neighbours(self, x):
        b, t, n, f = x.shape
        e = self.node + self.feat(x.reshape(b * t, n, f))
        score = F.relu(e @ e.transpose(1, 2)).masked_fill(self.eye, -1.0)
        vals, idx = score.topk(self.k, dim=-1)
        own = torch.arange(n, device=x.device).expand(b * t, n).unsqueeze(-1)
        prior = torch.cat([torch.zeros_like(vals[..., :1]), vals.clamp_min(1e-4).log()], dim=-1)
        return torch.cat([own, idx], dim=-1), prior


class EEGNet(nn.Module):
    """EEGNet-8,2 on the voltage epoch [B, C, S]. Use with key='voltage'."""
    def __init__(self, channels, samples=len(TIMES), f1=8, d=2, f2=16, p=.25):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv2d(1, f1, (1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d, (channels, 1), groups=f1, bias=False), nn.BatchNorm2d(f1 * d), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(p),
            nn.Conv2d(f1 * d, f1 * d, (1, 16), padding=(0, 8), groups=f1 * d, bias=False),
            nn.Conv2d(f1 * d, f2, 1, bias=False), nn.BatchNorm2d(f2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(p))
        self.eval()
        with torch.no_grad():
            width = self.feat(torch.zeros(1, 1, channels, samples)).numel()
        self.train()
        self.fc = nn.Linear(width, 1)

    def forward(self, x):
        return self.fc(self.feat(x.unsqueeze(1)).flatten(1)).squeeze(-1)


# --------------------------------------------------------------------------- training

def load_catch(key, manifest):
    arrays, frames = [], []
    for s in manifest["subjects"]:
        path = CACHE / s / f"catch_{key}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Run notebook 01b first: {path}")
        arrays.append(np.load(path))
        frame = pd.read_csv(CACHE / s / "catch_audit.csv")
        if len(frame) != len(arrays[-1]) or not frame.outcome.isin([56,57]).all():
            raise ValueError(f"{s}: catch audit and cache disagree")
        frames.append(frame)
    return np.concatenate(arrays), pd.concat(frames, ignore_index=True)


def subject_stats(d, key):
    """Label-free statistics from one participant's own trials."""
    if key == "features":                                   # [n, T, C, 5]: pre-stimulus windows only
        pre = d[:, :N_PRE]
        return pre.mean((0, 1)), pre.std((0, 1)) + 1e-6
    pre = d[:, :, TIMES < 0]
    return pre.mean((0, 2))[:, None], pre.std((0, 2))[:, None] + 1e-6


def run2(name, make_model, key="features", normalize="train", shuffle=False, seeds=(651, 652),
         fold_ids=range(5), batch_size=32, epochs=60, patience=10):
    """Same optimiser, early stopping and scoring as eeg_train.run, for any model.

    make_model(manifest, fold_id) -> nn.Module mapping a batch to logits.
    normalize: 'train'   = training-participant statistics only (as in notebooks 03/04)
               'subject' = first z-score each participant with their own pre-stimulus data, then as 'train'
    shuffle:   permute labels within each participant (leakage check; must give AUROC near 0.5)
    Finished fold/seed runs are skipped, so this can be restarted.
    """
    data, meta, manifest = load_dataset(key)
    cdata, cmeta = load_catch(key, manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_np = meta.y.to_numpy().astype("float32")
    groups = meta.groupby("subject").indices
    if shuffle:
        rng = np.random.default_rng(651)
        for idx in groups.values():
            y_np[idx] = rng.permutation(y_np[idx])
        meta = meta.assign(y=y_np.astype(int))
    if normalize == "subject":
        for s, idx in groups.items():
            mu, sd = subject_stats(data[idx], key)
            data[idx] = (data[idx] - mu) / sd
            if cdata is not None:
                c = np.flatnonzero((cmeta.subject == s).to_numpy())
                cdata[c] = (cdata[c] - mu) / sd
    tag = f"{normalize}norm_epochs{epochs}_patience{patience}_batch{batch_size}" + ("_shuffled" if shuffle else "")
    results = RESULTS / manifest["id"] / VERSION / tag / name
    results.mkdir(parents=True, exist_ok=True)
    x = torch.from_numpy(data)
    y = torch.from_numpy(y_np)
    cx = torch.from_numpy(cdata) if cdata is not None else None
    axes = (0, 1) if key == "features" else (0, 2)

    def predict(model, source, idx, mean, scale):
        model.eval()
        out = []
        with torch.inference_mode():
            for b in range(0, len(idx), batch_size):
                out.append(model((source[idx[b:b + batch_size]].to(device) - mean) / scale).sigmoid())
        return torch.cat(out).cpu().numpy() if out else np.zeros(0)

    for fold_id in fold_ids:
        fold = manifest["folds"][fold_id]
        where = {k: np.flatnonzero(meta.subject.isin(fold[k]).to_numpy()) for k in ("train", "val", "test")}
        ids = {k: torch.from_numpy(v) for k, v in where.items()}
        scaler = StandardScaler()
        for start in range(0, len(where["train"]), 32):
            chunk = data[where["train"][start:start+32]]
            if key == "features":
                chunk = chunk.reshape(-1, data.shape[2] * data.shape[3])
            else:
                chunk = chunk.transpose(0,2,1).reshape(-1,data.shape[1])
            scaler.partial_fit(chunk)
        shape = data.shape[2:] if key == "features" else (data.shape[1],1)
        mean = torch.as_tensor(scaler.mean_.reshape(shape), dtype=torch.float32, device=device)
        scale = torch.as_tensor(scaler.scale_.reshape(shape), dtype=torch.float32, device=device)
        train_y = y[ids["train"]]
        criterion = nn.BCEWithLogitsLoss(pos_weight=(1 - train_y).sum() / train_y.sum()).to(device)
        val_rows = meta.iloc[where["val"]][["subject", "trial", "y"]]
        for seed in seeds:
            stem = str(results / f"fold{fold_id}_seed{seed}")
            if (results / f"fold{fold_id}_seed{seed}.csv").exists():
                continue
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            model = make_model(manifest, fold_id).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
            generator = torch.Generator().manual_seed(seed)
            best, stale, best_state, best_epoch = -np.inf, 0, None, 0
            for epoch in range(epochs):
                model.train()
                order = ids["train"][torch.randperm(len(ids["train"]), generator=generator)]
                for b in range(0, len(order), batch_size):
                    idx = order[b:b + batch_size]
                    if len(idx) < 2:
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model((x[idx].to(device) - mean) / scale), y[idx].to(device))
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                auc = scores(val_rows.assign(p=predict(model, x, ids["val"], mean, scale))).auroc.mean()
                if auc > best:
                    best, stale, best_epoch = auc, 0, epoch + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    stale += 1
                    if stale >= patience:
                        break
            model.load_state_dict(best_state)
            torch.save(dict(state=best_state, mean=mean.cpu(), scale=scale.cpu(), fold=fold, seed=seed,
                            best_epoch=best_epoch, manifest=manifest["id"]), stem + ".pt")
            if cx is not None:
                c = np.flatnonzero(cmeta.subject.isin(fold["test"]).to_numpy())
                p = predict(model, cx, torch.from_numpy(c), mean, scale)
                cmeta.iloc[c][["subject", "trial", "outcome"]].assign(p=p, fold=fold_id, seed=seed).to_csv(
                    stem + "_catch.csv", index=False)
            rows = meta.iloc[where["test"]][["subject", "trial", "y"]].assign(
                p=predict(model, x, ids["test"], mean, scale), fold=fold_id, seed=seed)
            from pathlib import Path
            tmp = Path(stem + ".csv.tmp")
            rows.to_csv(tmp, index=False)
            tmp.replace(stem + ".csv")          # written last: marks the run as finished
            print(name, f"fold{fold_id} seed{seed}", "best epoch", best_epoch, "validation", round(best, 3),
                  "test mean subject AUROC", round(scores(rows).auroc.mean(), 3), flush=True)
    frames = [pd.read_csv(results / f"fold{f}_seed{s}.csv") for f in fold_ids for s in seeds]
    metrics = pd.concat([scores(d).assign(fold=d.fold.iat[0], seed=d.seed.iat[0]) for d in frames],
                        ignore_index=True)
    return metrics, results
