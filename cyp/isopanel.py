"""IsoPanel. Separate propensity and CYP selectivity networks, projected onto fixed atom ranks."""
from collections import defaultdict
from itertools import combinations
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as fn
from torch.nn.utils import clip_grad_norm_
from sklearn.preprocessing import StandardScaler
from cyp_model import ENZ, E, IX, training_labels, seeds
from baseline import inputs
from local_rank import descriptors
from neural_rank import nx
from split import digest

torch.set_num_threads(1)


def atom(s):
    """Canonical rank equivalence classes, retaining atom order on expansion."""
    g = descriptors(s, *inputs(s))
    idx = g["idx"]
    x = collapse(nx(g).T, idx).T.astype("f")
    if x.shape != (len(g["size"]), 1240):
        raise ValueError("Unexpected atom descriptors")
    return dict(x=x, idx=idx, size=g["size"])


def center(z):
    a = z - z.mean(axis=-1, keepdims=True)
    return a - a.mean(axis=-2, keepdims=True)


def collapse(x, idx):
    a = np.eye(idx.max() + 1)[idx]
    return (x @ a) / a.sum(0)


def network(d, out):
    return nn.Sequential(
        nn.Dropout(0.12),
        nn.Linear(d, 80),
        nn.LayerNorm(80),
        nn.SiLU(),
        nn.Dropout(0.24),
        nn.Linear(80, 32),
        nn.SiLU(),
        nn.Linear(32, out),
    )


def label_arrays(tr, data, src):
    # P and A are probability masses on equivalence classes (not arbitrary atom indices).
    ys = []
    sizes = []
    valid = []
    ranges = []
    seen = []
    off = 0
    for t in tr:
        g = data[digest(t["s"])]
        n = len(g["size"])
        labs = training_labels(t, src, g)
        y = np.zeros((2, n, E), float)
        for e, p, a in labs:
            for k, sites in enumerate((p, a)):
                y[k, list(sites), e] = 1.0 / len(sites)
        seen.append([e for e, p, a in labs])
        ys.append(y)
        sizes.extend(g["size"])
        ranges.append(np.arange(off, off + n))
        off += n
    return ys, seen, np.log(np.array(sizes, dtype="f")), ranges


def pairs(ys, seen, ranges, shuffle=False):
    rng = np.random.default_rng(49013)
    # Each term is a quadruple (site i, site j, enzyme e, enzyme f).
    # Each stratum is balanced independently across substrates, pairs and sites.
    tmp = defaultdict(list)
    for k, (y, meas, ind) in enumerate(zip(ys, seen, ranges)):
        eids = list(meas)
        if shuffle:
            rng.shuffle(eids)
        for lev in [0, 1]:
            blocks = defaultdict(list)
            for a, b in combinations(range(len(meas)), 2):
                u, v = [set(np.where(y[lev, :, meas[c]] > 0)[0]) for c in [a, b]]
                for h, (l, r) in enumerate([(u, v), (u - v, v - u)]):
                    if not l or not r:
                        continue
                    block = [
                        (ind[i], ind[j], eids[a], eids[b])
                        for i in sorted(l)
                        for j in sorted(r)
                        if i != j
                    ]
                    if block:
                        blocks[h].append(block)
            for h, values in blocks.items():
                tmp[lev, h].append((k, values))
    if len(tmp) != 4:
        raise ValueError("Training data lack one or more site contrast strata")
    values = []
    weights = []
    keys = []
    for (lev, h), lst in tmp.items():
        for k, blocks in lst:
            for block in blocks:
                values.extend(block)
                keys.extend([k] * len(block))
                weights.extend(
                    [(0.6 if lev == 0 else 0.4) * 0.5 / len(lst) / len(blocks) / len(block)]
                    * len(block)
                )
    assert np.isclose(sum(weights), 1.0)
    return (
        np.array(values, dtype=np.int64),
        torch.tensor(weights, dtype=torch.float32),
        np.array(keys),
        [len(tmp[k]) for k in [(0, 0), (0, 1), (1, 0), (1, 1)]],
    )


def organize(tr, data):
    with open("cache/public.json") as file:
        src = json.load(file)
    src = {t["s"]: src[t["s"]] for t in tr}
    ys, seen, logsize, ranges = label_arrays(tr, data, src)
    x = np.vstack([data[digest(t["s"])]["x"] for t in tr])
    wt = np.concatenate([np.full(len(v), 1.0 / len(v)) for v in ranges])
    scale = StandardScaler().fit(x, sample_weight=wt)
    mu = scale.mean_
    sd = scale.scale_
    x = torch.from_numpy(np.clip((x - mu) / sd, -5, 5).astype("f"))
    y = np.vstack([(0.6 * v[0] + 0.4 * v[1]) / len(es) for v, es in zip(ys, seen)])
    assert all(abs(y[r].sum() - 1) < 1.0e-8 for r in ranges)
    return dict(
        x=x,
        y=torch.tensor(y, dtype=torch.float32),
        mu=mu,
        sd=sd,
        sizes=torch.from_numpy(logsize),
        ranges=ranges,
        pairs=pairs(ys, seen, ranges),
        shuffled=pairs(ys, seen, ranges, True),
    )


def standardize(g, pack):
    return torch.from_numpy(np.clip((g["x"] - pack["mu"]) / pack["sd"], -5, 5).astype("f"))


def log_mass(z, groups, n):
    indices = groups[:, None].expand_as(z)
    top = z.new_full((n, z.shape[1]), -torch.inf).scatter_reduce_(
        0, indices, z.detach(), reduce="amax"
    )
    a = z - top[groups]
    norm = z.new_zeros(top.shape).index_add_(0, groups, a.exp())
    return a - norm[groups].log()


def delta(z):
    v = 2.0 * torch.tanh(z / 2.0)
    return v - v.mean(1, keepdim=True)


def train_list(pack, seed, kind):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y, logsize, ranges = [pack[k] for k in ("x", "y", "sizes", "ranges")]
    net = network(x.shape[1], 1 if kind == "common" else E + 1 if kind == "multitask" else E)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.02)
    epochs = 18
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(len(ranges))
        for start in range(0, len(order), 56):
            ids = order[start : start + 56]
            rows = [ranges[j] for j in ids]
            take = np.concatenate(rows)
            groups = torch.from_numpy(np.repeat(np.arange(len(ids)), list(map(len, rows))))
            opt.zero_grad(set_to_none=True)
            v = net(x[take])
            size = logsize[take, None]
            target = y[take]
            if kind == "common":
                z = v + size
                target = target.sum(1, keepdim=True)
                reg = 0.0
            elif kind == "multitask":
                r = delta(v[:, 1:])
                z = v[:, :1] + r + size
                reg = 0.003 * r.square().mean()
            else:
                # No pair supervision. A separate encoder estimates each enzyme's marginal ranking.
                z = v + size
                reg = 0.001 * v.square().mean()
            loss = -(target * log_mass(z, groups, len(ids))).sum() / len(ids) + reg
            loss.backward()
            clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        sch.step()
    assert torch.isfinite(loss)
    return net.eval()


def train_pair(pack, seed, shuffle=False):
    torch.manual_seed(seed + 1709)
    rng = np.random.default_rng(seed + 1709)
    x = pack["x"]
    v, w, keys, counts = pack["shuffled" if shuffle else "pairs"]
    net = network(x.shape[1], E)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.04)
    epochs = 22
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00018)
    ids = np.unique(keys)
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(ids)
        for subset in np.array_split(order, max(1, len(order) // 32)):
            mask = np.flatnonzero(np.isin(keys, subset))
            rows, inv = np.unique(v[mask, :2].reshape(-1), return_inverse=True)
            i, j = inv.reshape(-1, 2).T
            e, f = v[mask, 2:].T
            opt.zero_grad(set_to_none=True)
            r = delta(net(x[rows]))
            d = (r[i, e] - r[j, e]) - (r[i, f] - r[j, f])
            loss = (w[mask] * fn.softplus(-d)).sum() * (
                len(ids) / len(subset)
            ) + 0.035 * r.square().mean()
            loss.backward()
            clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sch.step()
    assert torch.isfinite(loss)
    return net.eval()


def pave(ref, z, eps=1.0e-4):
    # Weighted pool-adjacent-violators over the exact tied blocks.
    from scipy.optimize import isotonic_regression

    ref = np.broadcast_to(ref, z.shape)
    n = z.shape[-1]
    order = np.argsort(-ref, axis=-1, kind="stable")
    a = np.take_along_axis(ref, order, axis=-1).reshape(-1, n)
    b = np.take_along_axis(z, order, axis=-1).reshape(-1, n)
    c = np.empty_like(b)
    levels = np.arange(n)
    for i, (v, s) in enumerate(zip(a, b)):
        if (np.diff(v) == 0).any():
            starts = np.r_[0, 1 + np.flatnonzero(np.diff(v))]
            weights = np.diff(np.r_[starts, len(v)])
            mu = np.add.reduceat(s, starts) / weights
            add = eps * levels[: len(mu)]
            fit = isotonic_regression(mu + add, weights=weights, increasing=False).x - add
            c[i] = np.repeat(fit, weights)
        else:
            c[i] = isotonic_regression(s + eps * levels, increasing=False).x - eps * levels
    result = np.empty_like(z)
    np.put_along_axis(result, order, c.reshape(z.shape), axis=-1)
    return result


def panel(ref, z):
    # Alternating projection and updates to the common substrate term.
    # PAVA on all ranks can be vectorized by the min-max formula, but the
    # exact tie-block implementation is retained here for numerical auditing.
    v = pave(ref, z)
    for _ in range(8):
        v = pave(ref, z + 0.9 * (v - z).mean(-2, keepdims=True))
    return v


def train(tr, data, tests):
    pack = organize(tr, data)
    values = []
    batch = torch.cat([standardize(g, pack) for g in tests])
    for seed in seeds:
        common = train_list(pack, seed, "common")
        select = train_pair(pack, seed)
        with torch.no_grad():
            u = common(batch).double().numpy().T
            r = delta(select(batch)).double().numpy().T
            values.append(np.vstack([u, r]))
    offsets = np.cumsum([0] + [len(g["size"]) for g in tests])
    for l, h in zip(offsets, offsets[1:]):
        block = np.stack([v[:, l:h] for v in values])
        mu = block[:, :1]
        yield ((mu - mu.mean(-1, keepdims=True)) + center(block[:, 1:])).mean(0)


def rescore(ref, logits, idx):
    """Input shapes are CYP x atom, CYP x class and atom. Return log probabilities."""
    from scipy.special import log_softmax
    z = panel(ref, logits[:, idx])
    p = log_softmax(z, axis=-1)
    rank = np.argsort(-ref, axis=-1, kind="stable")
    def gaps(a):
        return np.sign(np.diff(np.take_along_axis(a, rank, -1), axis=-1))
    if not np.array_equal(gaps(p), gaps(ref)):
        raise ArithmeticError("A reference rank or tie changed")
    return p
