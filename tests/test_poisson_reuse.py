"""Exercise M5's three refresh policies against the same physical line."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from examples import poisson_reuse as lab
from device.poisson_scan import defect


class ReuseTests(unittest.TestCase):
    def test_global_stencil_applies_A_not_negative_A_and_resets_between_calls(self):
        # The host tiled defect and CUDA kernel both implement q - A*x.
        g = np.array([1., 2., 4., 8.])
        def tiled(g, q, padded):
            return defect(g, q, padded, block_size=2)

        apply = lab._operator(g, np, tiled)
        np.testing.assert_allclose(apply(np.array([1., 2., 3.])), [-1., -2., 28.])
        np.testing.assert_array_equal(apply(np.zeros(3)), 0.)

    def test_local_interface_error_can_fail_even_when_global_balance_is_good(self):
        # Equal and opposite row errors near a charged interface cancel globally.
        batch = lab.line(4096, 0.)
        ref = lab.reference(batch)
        trial = ref.copy()
        trial[0, 2048] += 1.e-12
        with self.assertRaises(ValueError):
            lab.checks(batch, trial, ref)

    def test_cli_keeps_rejected_work_and_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'run.json'
            cmd = [sys.executable, '-B', '-W', 'error', '-m', 'examples.poisson_reuse',
                   '--edges', '128', '--width', '32', '--gpu', 'off', '--out', str(path)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text())['cpu']['always']['accepted'], 6)
            run = subprocess.run(cmd+['--maxiter', '1'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            rows = json.loads(path.read_text())['cpu']
            self.assertEqual(rows['always']['accepted'], 0)
            self.assertEqual(rows['always']['iterations'], 6)

    def test_sheet_and_material_jump_stay_fixed_when_partition_moves(self):
        case = lab.line(64, 0.)
        g, q, _ = case.arrays
        self.assertEqual(g[31], 64.)
        self.assertEqual(g[32], 256.)
        self.assertAlmostEqual(q[0, 31], .25+1/64)
        for width in (15, 16, 17):
            report = lab.compare(64, width, gpu='off', schedule=(0., .5))
            self.assertEqual(report['gpu']['status'], 'off')
            self.assertNotIn('cuda', report)
            for result in report['cpu'].values():
                self.assertEqual(result['accepted'], 2)
                for point in result['points']:
                    self.assertLess(point['error_V'], 2e-8)
                    self.assertLess(point['interface_error_C_m2'], 1e-8)
                    self.assertLessEqual(point['max_tolerance_ratio'], 1.)
                    self.assertLess(abs(point['imbalance_C_m2']), 1e-7)
            json.dumps(report, allow_nan=False)

    def test_threshold_on_previous_solve_and_current_matrix_on_every_step(self):
        report = lab.compare(128, 32, gpu='off', threshold=1, schedule=(0., .001, .5))
        rows = report['cpu']
        self.assertEqual(rows['always']['builds'], 3)
        self.assertEqual(rows['frozen']['builds'], 1)
        self.assertEqual(rows['on_demand']['builds'], 3)
        self.assertEqual(rows['on_demand']['points'][1]['attempts'][0]['setup'], 'threshold')
        for run in rows.values():
            self.assertEqual(run['accepted'], 3)
            self.assertGreater(run['matvecs'], run['iterations'])
            self.assertEqual(run['block_solves'], 4*run['iterations'])
            for point in run['points']:
                self.assertLess(point['error_V'], 2e-8)
        reuse = lab.compare(128, 32, gpu='off', threshold=100, schedule=(0., .001))
        self.assertEqual(reuse['cpu']['on_demand']['builds'], 1)

    def test_failed_reuse_retries_once_and_accounts_for_both_attempts(self):
        rows = lab.compare(128, 32, gpu='off', threshold=100,
                           schedule=(0., .5), maxiter=10)['cpu']
        self.assertEqual(rows['always']['accepted'], 2)
        self.assertEqual(rows['frozen']['accepted'], 1)
        self.assertNotIn('error_V', rows['frozen']['points'][1])
        result = rows['on_demand']
        self.assertEqual(result['accepted'], 2)
        fail, retry = result['points'][1]['attempts']
        self.assertEqual(fail['iterations'], 10)
        self.assertEqual(fail['status'], 'failed')
        self.assertEqual(retry['setup'], 'retry')
        self.assertEqual(result['iterations'], rows['always']['iterations']+10)

    def test_limits_and_empty_schedule_are_not_results(self):
        for opts in (dict(edges=3), dict(width=0), dict(threshold=0),
                     dict(schedule=()), dict(schedule=(np.nan,)), dict(gpu='pretend')):
            with self.assertRaises(ValueError):
                lab.compare(**opts)
