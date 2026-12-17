"""Independent consistency checks that stop the run when mappings or splits drift."""
from prepare import *
from split import digest
import numpy as np


def verify(protocol):
    tr, te = json.loads((F / (protocol + ".json")).read_text())
    assert protocol == "public_scaffold"
    public = True
    assert len(tr) == (540 if public else 577)
    assert len(te) == (136 if public else 234)
    assert len({t["eid"] for t in tr + te}) == len(tr) + len(te)
    assert (
        sum(len(t["records"]) for t in tr)
        == dict(scaffold=1704, substrate=1702, public_scaffold=1583)[protocol]
    )
    assert len({(t["g"], t["fold"]) for t in tr}) == len({t["g"] for t in tr})
    if "scaffold" in protocol:
        assert not {sk(Chem.MolFromSmiles(t["s"])) for t in te if t["panel"] == protocol} & {
            t["g"] for t in tr
        }
    assert not {key(Chem.MolFromSmiles(t["s"])) for t in te} & {
        key(Chem.MolFromSmiles(t["s"])) for t in tr
    }
    for t in tr + te:
        m = Chem.MolFromSmiles(t["s"])
        idx = np.load(F / ("one_" + digest(t["s"]) + ".npy"))
        assert idx.shape == (m.GetNumAtoms(), 768) and np.isfinite(idx).all()
        for r in t["records"]:
            assert len(r["sites"]) > 0 and set(r["sites"]) <= set(range(len(idx)))
    print(protocol, "split, graph and feature checks passed")


if __name__ == "__main__":
    import sys

    for protocol in sys.argv[1:]:
        verify(protocol)
