import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dMRItools.bvalue_from_sequence import Timings, compute_b, find_axis_columns, load_sequence_csv


class SequenceColumnTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "gradients.csv"

    def write_csv(self, columns):
        with self.path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows([[0, 3, 1, 2], [4, 6, 4, 5], [8, 9, 7, 8]])

    def test_xyz_default_orders_axes(self):
        self.write_csv(["time", "b0_1_Z", "b0_1_X", "b0_1_Y"])
        self.assertEqual(find_axis_columns(["b0_1_Z", "b0_1_X", "b0_1_Y"]),
                         {"b0_1": ("b0_1_X", "b0_1_Y", "b0_1_Z")})
        seq = load_sequence_csv(self.path)
        self.assertEqual(seq.names, ["b0_1"])
        np.testing.assert_allclose(seq["b0_1"][0], [0.001, 0.002, 0.003])
        self.assertAlmostEqual(seq.dt, 4e-6)

    def test_non_xyz_columns_are_rejected(self):
        self.write_csv(["time", "scan_a", "scan_b", "scan_c"])
        with self.assertRaisesRegex(ValueError, "_X, _Y, and _Z"):
            load_sequence_csv(self.path)
        with self.assertRaisesRegex(ValueError, "_X, _Y, _Z"):
            load_sequence_csv(
                self.path, columns={"scan": ("scan_a", "scan_b", "scan_c")}
            )

    def test_explicit_columns_must_be_in_xyz_order(self):
        self.write_csv(["time", "scan_Z", "scan_X", "scan_Y"])
        seq = load_sequence_csv(
            self.path, columns={"scan": ("scan_X", "scan_Y", "scan_Z")}
        )
        np.testing.assert_allclose(seq["scan"][0], [0.001, 0.002, 0.003])
        for columns in [("scan_Y", "scan_X", "scan_Z"), ("scan_X", "scan_Y")]:
            with self.subTest(columns=columns):
                with self.assertRaisesRegex(ValueError, "_X, _Y, _Z"):
                    load_sequence_csv(self.path, columns={"scan": columns})

    def test_explicit_dwell_time_matches_time_column(self):
        self.write_csv(["time", "scan_Z", "scan_X", "scan_Y"])
        seq = load_sequence_csv(self.path, time_col="time", dt=4e-6)
        self.assertEqual(seq.dt, 4e-6)
        with self.assertRaisesRegex(ValueError, "spacing does not match"):
            load_sequence_csv(self.path, time_col="time", dt=10e-6)

    def test_missing_time_column_uses_supplied_dwell_time(self):
        with self.path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["scan_X", "scan_Y", "scan_Z"])
            writer.writerows([[1, 0, 0]] * 5)
        with self.assertRaisesRegex(ValueError, "dt is required"):
            load_sequence_csv(self.path, time_col=False)
        values = []
        for dt in (4e-6, 10e-6):
            seq = load_sequence_csv(self.path, time_col=False, dt=dt)
            np.testing.assert_allclose(seq.t, np.arange(5) * dt)
            values.append(compute_b(seq["scan"], dt, timings=Timings(0, 2 * dt, 4 * dt)).b)
        self.assertAlmostEqual(values[1] / values[0], (10 / 4) ** 3)

    def test_invalid_dwell_time_is_rejected(self):
        self.write_csv(["time", "scan_Z", "scan_X", "scan_Y"])
        for dt in (0, -1, float("nan"), float("inf")):
            with self.subTest(dt=dt), self.assertRaisesRegex(ValueError, "finite positive"):
                load_sequence_csv(self.path, dt=dt)

    def test_published_template_loads_and_calculates_with_explicit_timings(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "sequence_template.csv"
        seq = load_sequence_csv(path, time_col="t_us", time_unit="us",
                                grad_unit="mT/m", dt=6.4e-6)
        self.assertEqual(seq.names, ["b0_1", "b150_dir1", "b500_dir1", "b500_dir2"])
        timings = Timings(t_exc=6.4e-6, t180=25.6e-6, te=44.8e-6)
        for waveform in seq.gwf:
            self.assertEqual(compute_b(waveform, seq.dt, timings=timings).b, 0)


if __name__ == "__main__":
    unittest.main()
