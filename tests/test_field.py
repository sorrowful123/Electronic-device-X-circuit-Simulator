import unittest

import numpy as np

from device import Field, Mesh1D


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.mesh = Mesh1D([0, 1, 3])
        self.args = dict(mesh=self.mesh, name="phi", unit="V", location="vertex",
                         role="unknown", values=[0, 1, 9])

    def test_vertex_and_edge(self):
        phi = Field(**self.args)
        eps = Field(self.mesh, "eps", unit="F/m", location="edge",
                    role="parameter", values=[2, 4])
        self.assertEqual(phi.values.shape, (3,))
        self.assertEqual(eps.values.shape, (2,))
        self.assertIs(phi.mesh, self.mesh)
        self.assertEqual((eps.name, eps.unit, eps.location, eps.role),
                         ("eps", "F/m", "edge", "parameter"))
        # Nonuniform edge lengths (1, 2) give slopes (1, 4).
        np.testing.assert_array_equal(eps.values * np.diff(phi.values) /
                                      self.mesh.edge_lengths, [2, 16])

    def test_input_is_copied_and_reassignment_preserves_shape(self):
        source = np.arange(6, dtype=np.float32)[::2]
        field = Field(**{**self.args, "values": source})
        source[1] = -1
        np.testing.assert_array_equal(field.values, [0, 2, 4])
        self.assertEqual(field.values.dtype, np.float64)
        self.assertTrue(field.values.flags.c_contiguous)
        field.assign([1, 2, 3])
        np.testing.assert_array_equal(field.values, [1, 2, 3])
        with self.assertRaises(AttributeError):
            field.location = "edge"
        with self.assertRaises(ValueError):
            field.values[0] = np.nan

    def test_failed_update_preserves_old_data(self):
        phi = Field(**self.args)
        for bad in ([1], [1, 2, np.nan], [0, np.inf, 3], [[1, 2, 3]], 1):
            with self.subTest(values=bad), self.assertRaises(ValueError):
                phi.assign(bad)
            np.testing.assert_array_equal(phi.values, [0, 1, 9])

    def test_reject_bad_input(self):
        for bad in (dict(mesh=1), dict(location="face"), dict(name=" "),
                    dict(unit=""), dict(role="solver"), dict(location="edge"),
                    dict(values=[1, 2]), dict(values=[0, np.inf, 2]),
                    dict(values=[0, "1", 2]), dict(values=[0, 1j, 2]),
                    dict(values=[0, False, 2])):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                Field(**{**self.args, **bad})

    def test_reject_missing_and_temporal_values_before_cast(self):
        phi = Field(**self.args)
        for bad in (np.ma.array([0, 99, 9], mask=[False, True, False]),
                    np.array([1, 2, 3], dtype="timedelta64[D]"),
                    [0, np.timedelta64(1, "ns"), 2]):
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    phi.assign(bad)
                np.testing.assert_array_equal(phi.values, [0, 1, 9])
