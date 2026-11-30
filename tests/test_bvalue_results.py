import unittest
from unittest.mock import patch
import warnings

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

    def test_timing_and_residual_warnings_can_be_adjusted(self):
        gradient = np.tile([0.01, 0.0, 0.0], (7, 1))
        timings = bs.Timings(0.0, 0.002, 0.006)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = bs.compute_b(gradient, 1e-3, timings=timings)
        self.assertTrue(any("echo timing differs" in str(w.message) for w in caught))
        self.assertTrue(any("residual |q|" in str(w.message) for w in caught))
        self.assertGreater(np.linalg.norm(result.q_end), 100)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            equal_limits = bs.compute_b(
                gradient, 1e-3, timings=timings,
                timing_tolerance=abs(timings.te - 2 * timings.t180 + timings.t_exc),
                q_tolerance=np.linalg.norm(result.q_end))
        self.assertEqual(len(caught), 0)
        np.testing.assert_array_equal(result.B, equal_limits.B)

    def test_batch_warnings_identify_waveform(self):
        gradient = np.tile([0.01, 0.0, 0.0], (7, 1))
        seq = bs.SequenceSet(1e-3, ["weighted"], gradient[None, :, :])
        for mode in ("each", "reference"):
            with self.subTest(mode=mode), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                bs.compute_b_set(seq, timings_from=mode, t_exc=0.0, t180=0.002, te=0.006)
                self.assertEqual(len(caught), 2)
                self.assertTrue(all("weighted" in str(w.message) for w in caught))

    def test_invalid_warning_tolerances_are_rejected(self):
        gradient = np.zeros((5, 3))
        timings = bs.Timings(0.0, 0.002, 0.004)
        for name in ("timing_tolerance", "q_tolerance"):
            for value in (-1, float("nan"), float("inf")):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    bs.compute_b(gradient, 1e-3, timings=timings, **{name: value})

    def test_echo_search_boundary_warns(self):
        gradient = np.zeros((7, 3))
        gradient[:3, 0] = 1e-3
        gradient[5:, 0] = 1e-3
        with self.assertWarnsRegex(UserWarning, "window boundary"):
            timings = bs.detect_timings(gradient, 1e-3, t_exc=0.0, t180=0.002)
        self.assertEqual(timings.te, 0.005)


if __name__ == "__main__":
    unittest.main()
