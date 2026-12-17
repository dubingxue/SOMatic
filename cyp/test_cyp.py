"""Offline tests. Run with python -m unittest -v test_cyp from cyp/."""
import unittest
import numpy as np
from isopanel import IX, E, center, rescore
from scalehalf import masked, pocket_basis, geometry, predict
from evaluate import contrasts
from guard_transport import transfer


class CYPTests(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(42)
        ref = np.tile([0.6, 0.15, 0.15, 0.1], (E, 1))
        z = rng.normal(size=(E, 3))
        p = rescore(ref, z, np.array([0, 1, 1, 2]))
        np.testing.assert_allclose(np.exp(p).sum(1), 1)
        self.assertTrue(np.all(p[:, 0] > p[:, 1]))
        self.assertTrue(np.all(p[:, 1] == p[:, 2]))
        self.assertTrue(np.all(p[:, 2] > p[:, 3]))
        y, _ = transfer(ref, rng.random(size=ref.shape))
        np.testing.assert_equal(y[:, 0], ref[:, 0])

    def test_margin(self):
        y = np.array([[3., 0.], [1., 2.]])
        ann = {0: {0}, 1: {1}}
        a = list(contrasts(y, ann))
        self.assertEqual(a[0][0], 1.)
        np.testing.assert_allclose(a, list(contrasts(center(y), ann)))
        self.assertEqual(next(contrasts(np.zeros_like(y), ann))[0], 0.5)
        self.assertFalse(list(contrasts(y, {0: {0}, 1: {0, 1}})))

    def test_exclusions(self):
        tr = [{"s": "a", "records": [{"en": "1A2"}, {"en": "2C9"}]},
              {"s": "b", "records": [{"en": "2D6"}]}]
        keep, sub = masked(tr, {"a": {"2C9": {}}}, {IX["1A2"], IX["2D6"]})
        self.assertEqual([t["s"] for t in keep], ["a"])
        self.assertEqual(set(sub["a"]), {"2C9"})

    def test_protein_basis(self):
        rng = np.random.default_rng(6)
        k = np.arange(7)
        h = rng.normal(size=(9, 320))
        phi, w = pocket_basis(k, h)
        np.testing.assert_allclose(w.sum(1), 1.)
        h[7:] *= 10
        np.testing.assert_allclose(phi[k], pocket_basis(k, h)[0][k], atol=1e-10)
        b = rng.normal(size=(9, 22, 236))
        keys, _ = geometry(tuple(k), b)
        coef = rng.normal(size=(1240, 32))
        m = (keys, np.ones((9, 22), bool), coef, rng.normal(size=(9, 1240)), w)
        p = dict(keep=k, mu=np.zeros(1240), sd=np.ones(1240))
        g = dict(x=rng.normal(size=(8, 1240)))
        z, terms, pocket = predict(p, m, g, (7, 8))
        np.testing.assert_allclose(terms.sum(-1).T + pocket, z)
        np.testing.assert_allclose(z[k].mean(0), 0., atol=1e-10)


if __name__ == "__main__":
    unittest.main()
