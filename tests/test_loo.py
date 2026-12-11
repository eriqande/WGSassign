"""Numerical regression checks for LOO using the actual compiled routines.

Run in the WGSassign environment from the repository root:
    python -m unittest discover -s tests -p 'test_loo.py'
"""
import unittest

import numpy as np

from WGSassign import emMAF, glassy


def frequencies(L, IDs):
    """Independent population fits with the CLI's existing clipping rule."""
    columns = []
    for pop in np.unique(IDs[:, 1]):
        indices = np.flatnonzero(IDs[:, 1] == pop)
        cols = np.array([[2 * i, 2 * i + 1] for i in indices]).ravel()
        values = emMAF.emMAF(np.ascontiguousarray(L[:, cols]), 300, 1e-6, 1)
        bound = 1 / (2 * (len(indices) + 1))
        columns.append(np.clip(values, bound, 1 - bound))
    return np.ascontiguousarray(np.column_stack(columns), dtype=np.float32)


def manual_scores(L, af, IDs, evaluation=None):
    """Refit each focal population independently; evaluate log mixtures in NumPy."""
    evaluation = L if evaluation is None else evaluation
    output = []
    for i in range(len(IDs)):
        remaining = np.arange(len(IDs)) != i
        cols = np.flatnonzero(np.repeat(remaining, 2))
        fits = frequencies(L[:, cols], IDs[remaining])
        # Alternative populations are fixed to the original complete-reference
        # estimates, making the intended rule explicit in this independent check.
        focal = list(np.unique(IDs[:, 1])).index(IDs[i, 1])
        fits[:, np.arange(af.shape[1]) != focal] = af[:, np.arange(af.shape[1]) != focal]
        g0 = evaluation[:, 2 * i].astype(float)
        g1 = evaluation[:, 2 * i + 1].astype(float)
        g2 = 1 - g0 - g1
        p = fits.astype(float)
        likelihood = g0[:, None] * (1 - p)**2 + g1[:, None] * 2 * p * (1 - p) + g2[:, None] * p**2
        output.append(np.log(likelihood).sum(axis=0))
    return np.array(output)


class LeaveOneOutTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(420)
        triples = rng.dirichlet([0.7, 0.8, 0.6], size=(17, 9)).astype(np.float32)
        self.L = np.ascontiguousarray(triples[:, :, :2].reshape(17, 18))
        self.IDs = np.array([[f"s{i}", pop] for i, pop in enumerate(["B", "A", "C"] * 3)])
        self.af = frequencies(self.L, self.IDs)

    def test_scores_match_independent_fits_and_preserve_input(self):
        before = self.af.copy()
        self.af.flags.writeable = False
        scores, parts = glassy.loo(self.L, self.af, self.IDs, 1, 300, 1e-6, num_partitions=3)
        np.testing.assert_array_equal(self.af, before)
        np.testing.assert_allclose(scores, manual_scores(self.L, before, self.IDs), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(parts.reshape(9, 3, 3).sum(axis=1), scores, rtol=1e-6, atol=1e-5)

    def test_sample_order_invariance(self):
        scores, _ = glassy.loo(self.L, self.af, self.IDs, 1, 300, 1e-6)
        permutation = np.array([8, 4, 0, 7, 3, 2, 6, 1, 5])
        reordered = np.ascontiguousarray(self.L.reshape(17, 9, 2)[:, permutation].reshape(17, 18))
        alternative, _ = glassy.loo(reordered, self.af, self.IDs[permutation], 1, 300, 1e-6)
        np.testing.assert_allclose(alternative[np.argsort(permutation)], scores, rtol=1e-6, atol=1e-5)

    def test_downsampled_evaluation_uses_full_depth_training(self):
        low_depth = np.ascontiguousarray(0.3 * self.L + 0.7 / 3, dtype=np.float32)
        before = self.af.copy()
        scores, _ = glassy.loo(self.L, self.af, self.IDs, 1, 300, 1e-6, downsampled_L=low_depth)
        np.testing.assert_allclose(scores, manual_scores(self.L, before, self.IDs, evaluation=low_depth), rtol=1e-6, atol=1e-5)
        np.testing.assert_array_equal(self.af, before)

    def test_single_reference_population_member_rejected(self):
        IDs = self.IDs.copy()
        IDs[0, 1] = "D"
        with self.assertRaisesRegex(ValueError, "at least two"):
            glassy.loo(self.L, np.column_stack([self.af, self.af[:, 0]]), IDs, 1, 300, 1e-6)


if __name__ == "__main__":
    unittest.main()
