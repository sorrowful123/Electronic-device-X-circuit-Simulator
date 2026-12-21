import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from ADEngine import ADContext, ADEngine as AD


ROOT = Path(__file__).resolve().parents[1]


class TestImports(unittest.TestCase):
    def check_default(self, directory):
        result = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-c",
             "from ADEngine import ADEngine as AD\n"
             "d = AD.Var(2., 3).getDeriv()\n"
             "assert isinstance(d, dict) and d == {3: 1.}"],
            cwd=directory, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((result.stdout, result.stderr), ("", ""))

    def test_package_default(self):
        self.check_default(ROOT)

    def test_legacy_default(self):
        self.check_default(ROOT / "ADEngine")


class TestFactories(unittest.TestCase):
    def tearDown(self):
        AD.initialize()

    def test_interleaved_contexts(self):
        dense = ADContext("dense", size=2)
        sparse = ADContext()
        AD.initialize("sparse")
        x = dense.Var(2., 0)
        AD.initialize("dense", size=1)
        y = dense.Var(3., 1)
        f = x*x + x*y
        self.assertEqual((f.getVal(), *f.getDeriv()), (10., 7., 2.))
        self.assertEqual(sparse.Var(1., 40).getDeriv(), {40: 1.})
        with self.assertRaises(AttributeError):
            dense.size = 1

    def test_invalid_mode_preserves_previous_context(self):
        AD.initialize("dense", size=2)
        with self.assertRaises(ValueError):
            AD.initialize("typo")
        self.assertEqual(tuple(AD.Var(3., 1).getDeriv()), (0., 1.))

    def test_invalid_dense_size_rejected_at_initialization(self):
        with self.assertRaises(ValueError):
            AD.initialize("dense", size=-1)

    def test_invalid_settings_do_not_replace_default(self):
        for mode, size in ((np.array("dense"), 2), ("dense", True)):
            with self.subTest(mode=mode, size=size):
                AD.initialize("dense", size=np.int64(2))
                with self.assertRaises(ValueError):
                    AD.initialize(mode, size)
                self.assertEqual(tuple(AD.Var(3., 1).getDeriv()), (0., 1.))

    def test_existing_polynomial(self):
        for mode in ("dense", "sparse"):
            with self.subTest(mode=mode):
                AD.initialize(mode, size=2)
                x, y = AD.Var(2., 0), AD.Var(3., 1)
                f = x*x + x*y
                self.assertEqual((f.getVal(), f.getDeriv(0), f.getDeriv(1)), (10., 7., 2.))
