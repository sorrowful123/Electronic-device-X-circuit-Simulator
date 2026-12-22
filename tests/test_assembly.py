import unittest

import numpy as np
from scipy.sparse import isspmatrix_csr

from ADEngine import ADContext
from assembly import Assembly


class AssemblyTests(unittest.TestCase):
    def test_repeated_indices(self):
        a = Assembly(np.int64(3))
        a.add_block([0, 0], [2, 0, 2], [2, 3], [[1, 2, 3], [4, 5, 6]])
        r, j = a.finish()
        self.assertTrue(isspmatrix_csr(j))
        self.assertEqual(r.dtype, np.float64)
        self.assertEqual(j.dtype, np.float64)
        np.testing.assert_array_equal(r, [5, 0, 0])
        np.testing.assert_array_equal(j.toarray(), [[7, 0, 14], [0, 0, 0], [0, 0, 0]])

    def test_cross_block_accumulation_and_empty_columns(self):
        blocks = [
            ([1], [0], [2], [[3]]),
            ([0, 1], [1, 0], [4, 5], [[1, 2], [3, 4]]),
            (range(2), [], [0, -1], np.empty((2, 0))),
        ]
        for order in (blocks, reversed(blocks)):
            a = Assembly(2)
            for block in order:
                a.add_block(*block)
            r, j = a.finish()
            np.testing.assert_array_equal(r, [4, 6])
            np.testing.assert_array_equal(j.toarray(), [[2, 1], [7, 3]])

    def test_snapshots_do_not_alias_inputs_or_outputs(self):
        a = Assembly(2)
        rows, cols = np.array([0]), np.array([1])
        values, matrix = np.array([5.]), np.array([[3.]])
        a.add_block(rows, cols, values, matrix)
        rows[0], cols[0], values[0], matrix[0, 0] = 1, 0, 99, 77
        r, j = a.finish()
        r[:] = 0
        j.data[:] = 0
        r, j = a.finish()
        np.testing.assert_array_equal(r, [5, 0])
        self.assertEqual(j[0, 1], 3)
        a.add_block([0], [], [1], [[]])
        np.testing.assert_array_equal(a.finish()[0], [6, 0])

    def test_size_and_indices_reject_silent_casts_and_wraparound(self):
        for bad in (0, -1, 1., True, np.bool_(True), np.timedelta64(1), "2"):
            with self.subTest(size=bad), self.assertRaises((ValueError, TypeError)):
                Assembly(bad)
        a = Assembly(2)
        for bad in (-1, 2, True, np.bool_(False), 1., np.timedelta64(1), "0"):
            for rows, cols in (([0, bad], [1]), ([0, 1], [bad])):
                with self.subTest(index=bad), self.assertRaises((TypeError, IndexError)):
                    a.add_block(rows, cols, [1, 2], [[1], [2]])
        r, j = a.finish()
        np.testing.assert_array_equal(r, [0, 0])
        self.assertEqual(j.nnz, 0)

    def test_reject_wrong_shapes_including_ragged_and_broadcastable_blocks(self):
        a = Assembly(2)
        for args in (
            ([], [], [], []),
            ([0], [], [1], []),
            ([0], [], [1], np.empty((1, 0, 1))),
            ([0], [1], 2, [[1]]),
            ([0], [1], [[2]], [[1]]),
            ([0], [1], [2], [1]),
            ([0, 1], [1], [2], [[1], [1]]),
            ([0, 1], [1], [2, 3], [[1], []]),
            ([0, 1], [1, 0], [2, 3], [[1], [1]]),
        ):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                a.add_block(*args)
        self.assertEqual(a.finish()[1].nnz, 0)

    def test_invalid_last_value_does_not_partially_write(self):
        a = Assembly(2)
        a.add_block([1], [1], [1], [[2]])
        for bad in (None, np.nan, np.inf, -np.inf, True, np.timedelta64(1), "2",
                    1j, np.ma.masked, ADContext().Var(1, 0)):
            for r, k in (([1, bad], [[1], [2]]), ([1, 2], [[1], [bad]])):
                with self.subTest(value=bad), self.assertRaises((TypeError, ValueError)):
                    a.add_block([0, 1], [0], r, k)
        with self.assertRaises((TypeError, ValueError)):
            a.add_block([0], [0], [5], np.ma.array([[1]], mask=True))
        r, j = a.finish()
        np.testing.assert_array_equal(r, [0, 1])
        np.testing.assert_array_equal(j.toarray(), [[0, 0], [0, 2]])

    def test_malformed_empty_columns_and_unordered_inputs_cannot_write(self):
        a = Assembly(2)
        for args in (
            ([0], np.empty((0, 1), dtype=int), [1], [[]]),
            ({0, 1}, [0], [1, 2], [[3], [4]]),
            ([0], {0: 1}, [2], [[3]]),
            ([0], [0], {9: 20}, [[3]]),
            ([0], [0], [1], [{3: 4}]),
            ([0], [0], [1], {(3,): 4}),
        ):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                a.add_block(*args)
        r, j = a.finish()
        np.testing.assert_array_equal(r, [0, 0])
        self.assertEqual(j.nnz, 0)

    def test_accumulation_overflow_identifies_row(self):
        for value, derivative in ((1e308, 0), (0, 1e308)):
            a = Assembly(2)
            for _ in range(2):
                a.add_block([1], [0], [value], [[derivative]])
            with self.assertRaisesRegex(ValueError, "row 1"):
                a.finish()
