"""Identical participant splits, optimization and held-out scoring for both GRUs."""
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from eeg_data import RESULTS, load_dataset


class TrialDecoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.gru = nn.GRU(128, 64, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=.1)
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        _, hidden = self.gru(self.encoder(x))
        return self.head(torch.cat([hidden[-2], hidden[-1]], dim=-1)).squeeze(-1)


def scores(rows):
    output = []
    for subject, trials in rows.groupby("subject"):
        y, p = trials.y.to_numpy(), trials.p.to_numpy()
        output.append(dict(subject=subject, auroc=roc_auc_score(y,p),
                           auprc=average_precision_score(y,p),
                           balanced_accuracy=balanced_accuracy_score(y,p>=.5),
                           macro_f1=f1_score(y,p>=.5,average="macro")))
    return pd.DataFrame(output)


def run(name, make_encoder, seeds=(651,652), fold_ids=range(5), batch_size=8,
        epochs=60, patience=10):
    data, meta, manifest = load_dataset("features")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device, torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU training")
    budget = f"epochs{epochs}_patience{patience}_batch{batch_size}"
    results = RESULTS/manifest["id"]/budget/name
    results.mkdir(parents=True,exist_ok=True)
    y = torch.tensor(meta.y.to_numpy(),dtype=torch.float32)
    x = torch.from_numpy(data)
    outputs = []
    for fold_id in fold_ids:
        fold = manifest["folds"][fold_id]
        ids = {k: np.flatnonzero(meta.subject.isin(v)) for k,v in fold.items()}
        # Per-channel, per-feature scaling using training trials and windows only.
        scaler = StandardScaler()
        for chunk in np.array_split(ids["train"], max(1,len(ids["train"])//64)):
            scaler.partial_fit(data[chunk].reshape(-1,data.shape[2]*data.shape[3]))
        shape = data.shape[2:]
        mean = torch.tensor(scaler.mean_.reshape(shape),dtype=torch.float32,device=device)
        scale = torch.tensor(scaler.scale_.reshape(shape),dtype=torch.float32,device=device)
        train_y = y[ids["train"]]
        criterion = nn.BCEWithLogitsLoss(pos_weight=((1-train_y).sum()/train_y.sum()).to(device))
        for seed in seeds:
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            model = TrialDecoder(make_encoder(manifest["channels"])).to(device)
            optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
            batches = DataLoader(ids["train"],batch_size=batch_size,shuffle=True,
                                 generator=torch.Generator().manual_seed(seed))
            def predict(part):
                model.eval()
                probabilities = []
                with torch.inference_mode():
                    for idx in DataLoader(ids[part],batch_size=batch_size):
                        logits = model((x[idx].to(device)-mean)/scale)
                        probabilities.extend(logits.sigmoid().cpu().tolist())
                rows = meta.iloc[ids[part]][["subject","trial","y"]].copy()
                rows["p"] = probabilities
                return rows
            best, stale, best_state = -np.inf, 0, None
            for epoch in range(epochs):
                model.train()
                for idx in batches:
                    optimizer.zero_grad(set_to_none=True)
                    logits = model((x[idx].to(device)-mean)/scale)
                    loss = criterion(logits,y[idx].to(device))
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step()
                auc = scores(predict("val")).auroc.mean()
                if auc > best:
                    best, stale, best_epoch = auc, 0, epoch+1
                    best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else:
                    stale += 1
                    if stale >= patience:
                        break
            model.load_state_dict(best_state)
            stem = f"fold{fold_id}_seed{seed}"
            torch.save(dict(state=best_state,mean=mean.cpu(),scale=scale.cpu(),channels=manifest["channels"],
                            fold=fold,seed=seed,best_epoch=best_epoch,manifest=manifest["id"]),
                       results/f"{stem}.pt")
            rows = predict("test").assign(fold=fold_id,seed=seed)
            rows.to_csv(results/f"{stem}.csv",index=False)
            metric = scores(rows).assign(fold=fold_id,seed=seed)
            outputs.append(metric)
            print(stem, "best epoch",best_epoch,"validation",round(best,3),
                  "test mean subject AUROC",round(metric.auroc.mean(),3),flush=True)
    metrics = pd.concat(outputs,ignore_index=True)
    # Save exactly the requested fold/seed subset; pilot scores stay distinct.
    tag = "folds" + "-".join(map(str,fold_ids))+"_seeds"+"-".join(map(str,seeds))
    metrics.to_csv(results/f"metrics_{tag}.csv", index=False)
    return metrics, results, tag
