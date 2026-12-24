"""Offline checks of carbon mapping, fusion and paired assignment."""
import unittest

import numpy as np
from rdkit import Chem

from steroid import _maps, _skeleton, fuse, geometry


class TestSteroid(unittest.TestCase):
    def test_alignment(self):
        graph = _skeleton(27)
        maps = _maps(graph)
        self.assertEqual(len(maps), 2)
        self.assertEqual({m[26] for m in maps}, {26, 27})
        self.assertTrue(all(m[11] == 11 for m in maps))

    def test_no_template(self):
        mol = Chem.MolFromSmiles("CCO")
        g = geometry(mol, [0, 1, 2], ["11B2"], {}, 1.)
        np.testing.assert_array_equal(g, [[0, 0, 0]])
        with self.assertRaises(ValueError):
            geometry(mol, [0, 0, 2], ["11B2"], {}, 1.)

    def test_projection_and_margin(self):
        g = np.array([[1., -1., 0.], [0., 0., 0.]])
        r = np.array([[3., 1., -4.], [1., 2., -3.]])
        score, residual = fuse([3., 2., 0.], g, r)
        np.testing.assert_allclose((residual * g).sum(1), 0)
        np.testing.assert_allclose(residual[0], [2., 2., -4.])
        np.testing.assert_allclose(residual[1], r[1])
        np.testing.assert_allclose(score[0] - score[1], (g + residual)[0] - r[1])
        with self.assertRaises(ValueError):
            fuse([np.nan, 1., 2.], g, r)


if __name__ == "__main__":
    unittest.main()
