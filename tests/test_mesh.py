import math
import unittest

import numpy as np

from device import Mesh1D


class MeshTests(unittest.TestCase):
    def test_nonuniform_box(self):
        mesh = Mesh1D([0, 1, 3], regions=["p", "n"], contacts=("anode", "cathode"))
        self.assertEqual((mesh.n_vertices, mesh.n_edges), (3, 2))
        self.assertEqual(mesh.edge_vertices(1), (1, 2))
        self.assertEqual(mesh.edge_lengths, (1., 2.))
        self.assertEqual(mesh.control_lengths, (.5, 1.5, 1.))
        self.assertEqual(mesh.contacts, ("anode", "cathode"))
        self.assertEqual(mesh.regions, ("p", "n"))

    def test_single_edge(self):
        mesh = Mesh1D((-2e-6, 2e-6))
        self.assertEqual(mesh.control_lengths, (2e-6, 2e-6))
        self.assertEqual(mesh.edge_vertices(np.int64(0)), (0, 1))
        self.assertEqual(mesh.contacts, ("left", "right"))
        self.assertEqual(mesh.regions, ("bulk",))

    def test_control_lengths_cover_device(self):
        mesh = Mesh1D(np.array([-1.0, -.9, .01, .75, 3.0]))
        self.assertAlmostEqual(math.fsum(mesh.control_lengths), 4.0)
        self.assertEqual(mesh.regions, ("bulk",) * 4)

    def test_half_edges_must_preserve_total_length(self):
        u = math.ulp(0.0)
        self.assertEqual(Mesh1D([0., 2*u]).control_lengths, (u, u))
        with self.assertRaises(ValueError):
            Mesh1D([0., 3*u])  # Each half rounds to 2*u, so the sum would be 4*u.

    def test_geometry_is_a_snapshot(self):
        x = np.array([0., 1.])
        regions = ["Si"]
        mesh = Mesh1D(x, regions=regions)
        x[1], regions[0] = 0., "oxide"
        self.assertEqual(mesh.x, (0., 1.))
        self.assertEqual(mesh.regions, ("Si",))
        with self.assertRaises(AttributeError):
            mesh.x = (0., 2.)

    def test_reject_bad_coordinates(self):
        for x in ([], [0], [1, 1], [0, 2, 1], [0, math.inf], [math.nan, 1],
                  [-1e308, 1e308], [0, 5e-324], [False, 1], [0, "1"], [[0], [1]]):
            with self.subTest(x=x), self.assertRaises((TypeError, ValueError)):
                Mesh1D(x)

    def test_reject_missing_or_ambiguous_labels(self):
        for opts in (dict(regions=[]), dict(regions=["Si", " "]), dict(regions="Si"),
                     dict(contacts=("a",)), dict(contacts=("a", "a")),
                     dict(contacts=("a", "")), dict(contacts=("a", 1))):
            with self.subTest(opts=opts), self.assertRaises((TypeError, ValueError)):
                Mesh1D([0, 1, 2], **opts)

    def test_durations_cannot_be_coordinates_or_indices(self):
        duration = np.timedelta64(1, "ns")
        with self.assertRaises(TypeError):
            Mesh1D([0, duration])
        with self.assertRaises(TypeError):
            Mesh1D([0, 1, 2]).edge_vertices(duration)

    def test_edge_indices_do_not_wrap(self):
        mesh = Mesh1D([0, 1, 2])
        for i in (-1, 2):
            with self.assertRaises(IndexError):
                mesh.edge_vertices(i)
        for i in (False, 0.0):
            with self.assertRaises(TypeError):
                mesh.edge_vertices(i)
