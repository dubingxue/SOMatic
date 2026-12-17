"""Matched neural ablations with a shared atom term and nine centered CYP deviations."""
import sys, time, json
import torch
from torch import nn
import numpy as np
from sklearn.preprocessing import StandardScaler
from joint_cyp import E, F, M, W, PUBLIC, seeds, features, nx, targets, spec, load

torch.set_num_threads(1)


def make_data(s):
    g = features(s)
    arr = nx(g)
    idx = g["idx"]
    size = g["size"]
    x = np.zeros((len(size), arr.shape[1]), dtype=np.float64)
    np.add.at(x, idx, arr)
    return dict(idx=idx, size=size, x=(x / size[:, None]).astype("float32"))


def network(d):
    return nn.Sequential(
        nn.Dropout(0.15),
        nn.Linear(d, 96),
        nn.LayerNorm(96),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(96, 32),
        nn.SiLU(),
        nn.Linear(32, E + 1),
    )


def organize(rows, src, data):
    X = []
    Y = []
    weights = []
    sizes = []
    for t in rows:
        g = data[t["s"]]
        x = g["x"]
        n = len(x)
        X.append(x)
        sizes.append(g["size"])
        y, enz = targets(t, src, g)
        Y.append(y.T / len(enz))
        weights.extend([1.0 / n] * n)
    x = np.vstack(X)
    sc = StandardScaler().fit(x, sample_weight=np.array(weights))
    x = np.clip(sc.transform(x), -5, 5).astype("float32")
    counts = np.array([len(v) for v in X])
    return (
        sc.mean_,
        sc.scale_,
        torch.from_numpy(x),
        torch.tensor(np.vstack(Y), dtype=torch.float32),
        np.r_[0, np.cumsum(counts)],
        torch.tensor(np.log(np.concatenate(sizes)), dtype=torch.float32),
    )


def solve_plans(z, group, target, n):
    """Scale on annotated classes only. Unannotated rows and columns have zero mass."""
    valid = target.sum(1) > 0
    y = target[valid]
    g = group[valid]
    z = z[valid]
    r = torch.zeros(n, E, dtype=z.dtype).index_add_(0, g, y)
    c = y.sum(1, keepdim=True)
    ker = torch.exp(z - z.amax(1, keepdim=True))
    v = c
    for it in range(64):
        u = r / torch.zeros_like(r).index_add_(0, g, ker * v).clamp_min(1e-20)
        a = ker * u[g]
        v = c / a.sum(1, keepdim=True).clamp_min(1e-20)
        if it % 4 == 3:
            q = v * a
            error = (torch.zeros_like(r).index_add_(0, g, q) - r).abs().max().item()
            if error < 2e-6:
                break
    if error > 5.0e-5:
        raise ArithmeticError("allocation did not converge " + str(error))
    res = torch.zeros_like(target)
    res[valid] = q - y
    return res


def output(model, x):
    y = model(x)
    common = y[:, :1]
    delta = 2.0 * torch.tanh(y[:, 1:] / 2.0)
    return common, delta - delta.mean(1, keepdim=True)


def train(pack, seed, weight):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd, X, Y, offset, sizes = pack
    model = network(X.shape[1])
    optim = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=20, eta_min=0.0002)
    for epoch in range(20):
        indices = rng.permutation(len(offset) - 1)
        model.train()
        for start in range(0, len(indices), 48):
            ids = indices[start : start + 48]
            n = len(ids)
            take = np.concatenate([np.arange(offset[i], offset[i + 1]) for i in ids])
            groups = torch.from_numpy(np.repeat(np.arange(n), np.diff(offset)[ids]))
            optim.zero_grad(set_to_none=True)
            common, d = output(model, X[take])
            z = (common + d) + sizes[take, None]
            y = Y[take]
            group = groups[:, None].expand(-1, E)
            vmax = torch.full((n, E), -torch.inf).scatter_reduce_(
                0, group, z.detach(), reduce="amax"
            )
            zz = z - vmax[groups]
            norm = torch.zeros(n, E).index_add_(0, groups, zz.exp())
            loss = -(y * (zz - torch.log(norm[groups]))).sum() / n
            if weight:
                with torch.no_grad():
                    grad = solve_plans(d.detach(), groups, y, n)
                # Envelope theorem, no backpropagation through scaling iterations.
                loss = loss + weight * (grad * d).sum() / n
            loss = loss + 0.003 * d.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optim.step()
        scheduler.step()
    model.eval()
    return model


def predict_net(g, mu, sd, model):
    with torch.no_grad():
        x = np.clip((g["x"].astype(float) - mu) / sd, -5, 5).astype("float32")
        common, delta = output(model, torch.from_numpy(x))
        median = common[:, 0][g["idx"]]
        p = torch.softmax(median, dim=0).double().numpy()
        return np.vstack([p, delta.double().numpy()[g["idx"]].T])


def restore(name, seed, arm):
    z = load(M / f"{name}_{arm}_{seed}.npz")
    mu, sd = z.pop("mu"), z.pop("sd")
    model = network(len(mu))
    model.load_state_dict({k: torch.from_numpy(v) for k, v in z.items()})
    return mu, sd, model.eval()


def run(names, arm):
    src = json.loads((F / "public.json").read_text())
    all_s = set(src)
    for name in names:
        te = spec(name)[1]
        all_s.update(r["s"] for r in te)
    data = {s: make_data(s) for s in sorted(all_s)}
    print("features", arm, len(data), flush=True)
    for name in names:
        t0 = time.time()
        tr, te = spec(name)
        assert not {t["eid"] for t in tr} & {t["eid"] for t in te}
        pack = organize(tr, {t["s"]: src[t["s"]] for t in tr}, data)
        for seed in seeds:
            model = train(pack, seed, 0.5 if arm == "joint" else 0.0)
            if name in ("deployment", "public_scaffold"):
                np.savez_compressed(
                    M / f"{name}_{arm}_{seed}.npz",
                    mu=pack[0],
                    sd=pack[1],
                    **{k: v.detach().numpy() for k, v in model.state_dict().items()},
                )
            if te:
                preds = {t["eid"]: predict_net(data[t["s"]], *pack[:2], model) for t in te}
                np.savez_compressed(W / f"{name}_{arm}_{seed}.npz", **preds)
            print(name, arm, seed, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    assert sys.argv[1] in ("joint", "ordinary")
    run(sys.argv[2:] or PUBLIC + ["deployment"], sys.argv[1])
