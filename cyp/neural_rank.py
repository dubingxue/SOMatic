"""Listwise pooled-CYP ranker. Each target is a distribution within a molecule."""
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from local_rank import targets


def nx(g):
    # Local context, normalized atom features and a small neighbor summary.
    return np.column_stack(
        [g["desc"], g["env"][:, :768], g["env"][:, 768:1536:4], g["env"][:, 1536::6]]
    )


def network(p):
    return nn.Sequential(
        nn.Dropout(0.15),
        nn.Linear(p, 96),
        nn.LayerNorm(96),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(96, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )


def train_nn(tr, data, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    ws = []
    for t in tr:
        g = data[t["eid"]]
        x = nx(g)
        y = targets(t, len(x))
        ys.append((y / y.sum(1, keepdims=True)).mean(0))
        xs.append(x)
        ws.extend([1.0 / len(x)] * len(x))
    x = np.vstack(xs)
    scaler = StandardScaler().fit(x, sample_weight=np.asarray(ws))
    X = torch.from_numpy(np.clip(scaler.transform(x), -5, 5).astype("float32"))
    assert torch.isfinite(X).all()
    Y = torch.from_numpy(np.concatenate(ys))
    counts = np.array([len(xx) for xx in xs])
    offset = np.r_[0, np.cumsum(counts)]
    model = network(x.shape[1])
    optim = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    batch = 48
    # Fixed schedule, no label-based checkpoint selection.
    epochs = 18
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=0.0002)
    for ep in range(epochs):
        model.train()
        ix = rng.permutation(len(xs))
        for start in range(0, len(ix), batch):
            idx = ix[start : start + batch]
            # Flatten first to avoid applying the network to padding.
            take = np.concatenate([np.arange(offset[i], offset[i + 1]) for i in idx])
            group = torch.from_numpy(np.repeat(np.arange(len(idx)), counts[idx]))
            optim.zero_grad(set_to_none=True)
            z = model(X[take]).flatten()
            vmax = torch.full((len(idx),), -torch.inf).scatter_reduce_(
                0, group, z.detach(), reduce="amax"
            )
            zz = z - vmax[group]
            norm = torch.zeros(len(idx)).index_add_(0, group, zz.exp())
            loss = -(Y[take] * (zz - torch.log(norm[group]))).sum() / len(idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optim.step()
        scheduler.step()
    model.eval()
    return scaler, model


def predict_nn(fit, rows, data):
    sc, model = fit
    torch.set_num_threads(1)
    model.eval()
    out = {}
    with torch.no_grad():
        for t in rows:
            xx = nx(data[t["eid"]])
            x = torch.from_numpy(sc.transform(xx).clip(-5, 5).astype("float32"))
            out[t["eid"]] = torch.softmax(model(x).flatten(), dim=0).numpy().astype(float)
    return out
