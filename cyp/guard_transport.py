"""Match the conditional scores while keeping the first-place tie block."""
import numpy as np
from guard_scores import protect


def transfer(ref, joint):
    """Largest feasible mixture with the conditional tail along the uniform-to-joint line."""
    peak = ref.max(-1, keepdims=True)
    rest = ref != peak
    n = rest.sum(-1, keepdims=True)
    saved = ref * rest
    mass = saved.sum(-1, keepdims=True)
    flat = mass / np.maximum(1, n)
    prop = joint * rest
    norm = prop.sum(-1, keepdims=True)
    prop = np.divide(prop * mass, norm, out=saved.copy(), where=norm > 0)
    upper = np.minimum(0.5 * (peak + saved.max(-1, keepdims=True)), np.nextafter(peak, 0))
    radius = prop.max(-1, keepdims=True) - flat
    alpha = np.divide(upper - flat, radius, out=np.ones_like(upper), where=radius > 0)
    alpha = np.clip(alpha, 0.0, 1.0)
    proposal = np.where(alpha == 1, prop, flat + alpha * (prop - flat))
    # On numerically degenerate inputs the original distribution remains feasible.
    out = np.where(rest, proposal, ref)
    invalid = (rest & (out >= peak)).any(-1, keepdims=True)
    out = np.where(invalid, ref, out)
    # Preserve the existing ranker's exact tie convention even at the last bit.
    template = protect(ref, joint)
    rank = np.argsort(-template, axis=-1, kind="stable")
    a = np.take_along_axis(template, rank, -1)
    b = np.take_along_axis(out, rank, -1)
    bad = np.any(np.sign(np.diff(a, axis=-1)) != np.sign(np.diff(b, axis=-1)), axis=-1)
    if bad.any():
        b = b.copy()
        for pos in np.argwhere(bad):
            u = tuple(pos)
            for j in range(1, len(a[u])):
                if a[u][j] == a[u][j - 1]:
                    b[u][j] = b[u][j - 1]
                elif b[u][j] >= b[u][j - 1]:
                    b[u][j] = np.nextafter(b[u][j - 1], 0.0)
            if (
                not np.array_equal(np.sign(np.diff(a[u])), np.sign(np.diff(b[u])))
                or abs(b[u].sum() - 1) > 1e-12
            ):
                # Degenerate candidates can fall back to the original distribution.
                b[u] = ref[u][rank[u]]
        np.put_along_axis(out, rank, b, axis=-1)
    assert np.array_equal(out == peak, ~rest)
    assert np.allclose(out.sum(-1), ref.sum(-1), atol=1e-12, rtol=0)
    return out, alpha[..., 0]
