import unittest
from unittest.mock import patch

import numpy as np

from dMRItools import bvalue_from_sequence as bs


class TotalBValueTests(unittest.TestCase):
    def test_reference_is_only_used_for_timing(self):
        dt = 1e-3
        gradient = np.tile([1e-3, 2e-3, 0.0], (5, 1))
        seq = bs.SequenceSet(dt, ["b0_1", "weighted"],
                             np.stack([gradient, 2 * gradient]))
        with patch.object(bs, "detect_excitation_time", return_value=(0.0, {})) as detect:
            results = bs.compute_b_set(seq, reference="b0_1", t180=0.002, te=0.004)
        np.testing.assert_array_equal(detect.call_args.args[0], gradient)

        # A constant gradient with a central refocusing pulse produces triangular q.
        expected = 2 * (bs.GAMMA * 0.002) ** 2 * 0.002 / 3
        np.testing.assert_allclose(results[1].B,
                                   expected * np.outer(2 * gradient[0], 2 * gradient[0]))
        np.testing.assert_allclose(results[1].B, 4 * results[0].B)
        table = bs.results_to_dataframe(seq, results)
        self.assertTrue({"b", "Bxx", "Byy", "Bzz", "Bxy", "Bxz", "Byz"}.issubset(table.columns))
        self.assertTrue({"b_img", "b_diff", "b_cross"}.isdisjoint(table.columns))
        self.assertFalse(any(hasattr(results[1], name) for name in ("B_img", "B_diff", "B_cross")))

    def test_removed_reference_argument_is_not_silently_ignored(self):
        gradient = np.zeros((5, 3))
        timings = bs.Timings(0.0, 0.002, 0.004)
        with self.assertRaisesRegex(TypeError, "gwf_ref"):
            bs.compute_b(gradient, 1e-3, timings=timings, gwf_ref=gradient)


if __name__ == "__main__":
    unittest.main()
