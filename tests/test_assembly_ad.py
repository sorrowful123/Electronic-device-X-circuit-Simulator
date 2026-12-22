import unittest

import numpy as np

from ADEngine import ADContext
from ADEngine.DenseADVar import ADVar
from ADEngine.SparseADVar import SparseADVar
from assembly import Assembly
from assembly.ad import ADAdapter


class ADAdapterTests(unittest.TestCase):
    def test_duplicate_dense_columns(self):
        a = Assembly(3)
        ADAdapter(a).add_ad(1, ADVar(4, deriv=[1, 2, 3]), [2, 0, 2])
        r, j = a.finish()
        np.testing.assert_array_equal(r, [0, 4, 0])
        np.testing.assert_array_equal(j.toarray()[1], [2, 0, 4])

    def test_sparse_global_keys_and_snapshot(self):
        a = Assembly(10001)
        ctx = ADContext("sparse")
        expr = 3 * ctx.Var(4, 10000) - ctx.Var(1, 2)
        ADAdapter(a).add_ad(7, expr)
        expr.getDeriv().clear()
        expr.setVal(-1)
        r, j = a.finish()
        self.assertEqual(r[7], 11)
        self.assertEqual(j.nnz, 2)
        self.assertEqual(j[7, 2], -1)
        self.assertEqual(j[7, 10000], 3)

    def test_empty_derivatives_contribute_values(self):
        a = Assembly(1)
        adapter = ADAdapter(a)
        adapter.add_ad(0, ADVar(2), [])
        adapter.add_ad(0, SparseADVar(3))
        r, j = a.finish()
        self.assertEqual(r[0], 5)
        self.assertEqual(j.nnz, 0)

    def test_invalid_mapping_rejected_before_write(self):
        a = Assembly(2)
        adapter = ADAdapter(a)
        dense = ADVar(3, deriv=[1, 2])
        for expr, columns in (
            (dense, None), (ADVar(4), None), (dense, [0]), (dense, [0, 1, 0]),
            (dense, [0, True]), (dense, [1, 2]), (ADVar(1, deriv=[np.nan]), [0]),
            (SparseADVar(1), []), (SparseADVar(2, deriv={2: 1}), None),
            (SparseADVar(1, deriv={False: 1}), None),
            (SparseADVar(1, deriv={1: np.inf}), None), (1.0, None),
        ):
            with self.subTest(expr=expr, columns=columns):
                with self.assertRaises((ValueError, TypeError, IndexError)):
                    adapter.add_ad(0, expr, columns)
        r, j = a.finish()
        np.testing.assert_array_equal(r, [0, 0])
        self.assertEqual(j.nnz, 0)
