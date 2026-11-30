import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dMRItools.bvalue_from_sequence import find_axis_columns, load_sequence_csv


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


if __name__ == "__main__":
    unittest.main()
