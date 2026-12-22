import unittest

import numpy as np

from ADEngine import ADContext
from device import DofMap, Field, Mesh1D


class DofTests(unittest.TestCase):
    def setUp(self):
        self.mesh = Mesh1D([0, 1, 3])
        self.phi = Field(self.mesh, "phi", location="vertex", role="unknown",
                         unit="V", values=[0, 1, 9])
        self.eps = Field(self.mesh, "eps", location="edge", role="parameter",
                         unit="F/m", values=[1, 1])

    def test_contacts_retain_columns(self):
        derived = Field(self.mesh, "E", location="edge", role="derived",
                        unit="V/m", values=[-1, -4])
        dofs = DofMap([self.eps, self.phi, derived])
        self.assertEqual(dofs.size, 3)
        self.assertEqual(dofs.index("phi", 0), 0)
        self.assertEqual(dofs.index("phi", 2), 2)
        for name in ("eps", "E", "absent"):
            with self.assertRaises(KeyError):
                dofs.index(name, 0)
        self.assertEqual(DofMap([self.eps]).size, 0)

    def test_local_order(self):
        n, p = (Field(self.mesh, name, location="vertex", role="unknown",
                      unit="m^-3", values=[1, 1, 1]) for name in ("n", "p"))
        dofs = DofMap((self.phi, self.eps, n, p))
        keys = [(name, i) for i in self.mesh.edge_vertices(1)
                for name in ("phi", "n", "p")]
        columns = dofs.local(keys)
        self.assertEqual(columns, (1, 4, 7, 2, 5, 8))
        self.assertEqual([dofs.key(j) for j in columns], keys)
        self.assertEqual(dofs.size, 9)

    def test_mixed_location_update(self):
        flow = Field(self.mesh, "flux", location="edge", role="unknown",
                     unit="A/m^2", values=[1, 2])
        dofs = DofMap([flow, self.phi])
        self.phi.assign([1, 2, 4])
        self.assertEqual(dofs.size, 5)
        self.assertEqual(dofs.key(1), ("flux", 1))
        self.assertEqual(dofs.index("phi", np.int64(0)), 2)
        self.assertEqual(dofs.local([("phi", 2), ("flux", 0), ("phi", 2)]),
                         (4, 0, 4))
        with self.assertRaises(IndexError):
            dofs.index("flux", 2)

    def test_shared_vertex_local_ad_columns(self):
        dofs = DofMap([self.phi])
        ctx = ADContext("dense", size=2)
        # Each edge has local slots 0 and 1, even when their global IDs differ.
        for edge, expected in enumerate(((0, 1), (1, 2))):
            ends = self.mesh.edge_vertices(edge)
            cols = dofs.local(("phi", v) for v in ends)
            left, right = (ctx.Var(self.phi.values[v], k) for k, v in enumerate(ends))
            slope = (right - left) / self.mesh.edge_lengths[edge]
            self.assertEqual(cols, expected)
            self.assertEqual(slope.getVal(), (1., 4.)[edge])
            self.assertEqual(tuple(slope.getDeriv(k) for k in range(2)),
                             ((-1., 1.), (-.5, .5))[edge])

    def test_reject_name_collisions_and_foreign_mesh(self):
        other = Field(Mesh1D([0, 1, 3]), "n", location="vertex",
                      role="unknown", unit="m^-3", values=[1, 2, 3])
        for fields in ([], [self.phi, self.phi], [self.eps, self.eps],
                       [self.phi, other]):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                DofMap(fields)
        with self.assertRaises(TypeError):
            DofMap([self.mesh])

    def test_no_index_wrap_or_coercion(self):
        dofs = DofMap([self.phi])
        for i, error in ((-1, IndexError), (3, IndexError), (True, TypeError),
                         (np.bool_(False), TypeError), (0.5, TypeError),
                         (np.timedelta64(1, "ns"), TypeError)):
            with self.subTest(index=i):
                with self.assertRaises(error):
                    dofs.index("phi", i)
                with self.assertRaises(error):
                    dofs.key(i)
