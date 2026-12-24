"""Benchmark acceptance tests. CPU results never fill CUDA columns."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from device import Mesh1D
from device.poisson_scan import LineBatch, scan
from examples import poisson_benchmark as bench


class BenchmarkTests(unittest.TestCase):
    def test_large_single_system_reports_raw_error_and_corrected_solution(self):
        report = bench.benchmark([(524288, 1)], repeats=1, gpu='off')
        for stats in report['cases'][0]['solvers'].values():
            self.assertTrue(np.isfinite(stats['raw_discrete_error_V']))
            self.assertLess(stats['max_discrete_error_V'], 2e-8)
            self.assertGreater(stats['median_ms']['direct'], 0.)
            self.assertGreater(stats['median_ms']['correction'], 0.)

    def test_default_is_one_large_system_at_a_time(self):
        self.assertIn((1048576, 1), bench.DEFAULT_CASES)
        self.assertTrue(all(b == 1 for n, b in bench.DEFAULT_CASES))

    def test_cpu_comparators_preserve_both_boundary_terms_and_batch_order(self):
        for n in (2, 3, 9):
            x = np.linspace(0., 1., n+1)**2
            rho = np.arange(3*(n+1), dtype=float).reshape(3, -1)
            batch = LineBatch(Mesh1D(x), 1+x[:-1], rho, [[0., 1.], [-1., -2.], [3., 0.]])
            expected = scan(*batch.arrays)
            for name in ('banded', 'sparse'):
                with self.subTest(n=n, solver=name):
                    result = bench.cpu_system(batch, name)()
                    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)

    def test_manufactured_batch_has_distinct_problems_and_checks_every_row(self):
        data = bench.manufactured(32, 4)
        batch = LineBatch(*data)
        phi = scan(*batch.arrays)
        self.assertEqual(np.unique(phi, axis=0).shape[0], 4)
        self.assertEqual(np.unique(data[2], axis=0).shape[0], 4)
        x = np.linspace(0, 1, 33)
        factor = (math.pi/(64*math.sin(math.pi/64)))**2
        np.testing.assert_allclose(phi[0], factor*np.sin(math.pi*x), rtol=0, atol=2e-14)
        phi[-1, -2] += .001
        with self.assertRaises(ValueError):
            bench.check_solution(data, batch, phi)

    def test_convergence_and_measured_stages_without_cuda(self):
        report = bench.benchmark([(8, 1), (16, 1), (32, 1), (64, 5)], repeats=3, gpu='off')
        json.dumps(report, allow_nan=False)
        self.assertEqual(report['gpu']['status'], 'off')
        errors = []
        for case in report['cases']:
            self.assertIsNone(case['speedup'])
            self.assertEqual(set(case['solvers']), {'banded', 'sparse', 'numpy'})
            for stats in case['solvers'].values():
                self.assertLessEqual(stats['max_tolerance_ratio'], 1.)
                self.assertLess(stats['max_discrete_error_V'], 1e-12)
                self.assertGreater(stats['systems_per_s'], 0)
                self.assertGreater(stats['first_ms']['total'], 0.)
                self.assertGreater(stats['median_ms']['assemble'], 0.)
                self.assertGreater(stats['median_ms']['solve'], 0.)
                self.assertEqual(len(stats['samples_ms']), 3)
                for s in stats['samples_ms']:
                    self.assertGreaterEqual(s['total'], s['solve'])
                    self.assertEqual(s['h2d']+s['d2h'], 0.)
            errors.append(case['solvers']['numpy']['max_rms_V'])
        self.assertGreater(math.log2(errors[1]/errors[2]), 1.8)

    def test_cli_writes_parseable_report_and_refuses_invalid_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'report.json'
            cmd = [sys.executable, '-B', '-W', 'error', '-m', 'examples.poisson_benchmark',
                   '--gpu', 'off', '--out', str(path), '--repeats', '2', '--case']
            run = subprocess.run(cmd+['16x3'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            before = path.read_bytes()
            self.assertEqual(json.loads(before)['cases'][0]['batch'], 3)
            self.assertNotEqual(subprocess.run(cmd+['0x3'], capture_output=True).returncode, 0)
            self.assertEqual(path.read_bytes(), before)

    def test_cuda_required_returns_failure_or_measures_device_without_substitution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'report.json'
            run = subprocess.run([sys.executable, '-B', '-m', 'examples.poisson_benchmark',
                                  '--gpu', 'required', '--case', '32x4', '--out', str(path),
                                  '--repeats', '2'], capture_output=True, text=True)
            report = json.loads(path.read_text(encoding='utf-8'))
            case = report['cases'][0]
            if report['gpu']['status'] == 'unavailable':
                self.assertNotEqual(run.returncode, 0)
                self.assertTrue(report['gpu']['reason'])
                self.assertNotIn('cuda', case['solvers'])
                self.assertIsNone(case['speedup'])
            else:
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(report['gpu']['status'], 'measured')
                self.assertTrue(report['gpu']['name'])
                for key in ('cuda', 'cuda_ghost'):
                    self.assertLess(case['solvers'][key]['max_discrete_error_V'], 1e-10)
                    self.assertGreater(case['solvers'][key]['median_ms']['h2d'], 0)
                    self.assertGreater(case['solvers'][key]['median_ms']['d2h'], 0)
                self.assertEqual([s['width'] for s in case['stencils']], [128, 256, 512])
                for s in case['stencils']:
                    self.assertEqual(s['last_active'], 31)
                    self.assertEqual(s['blocks'], 1)
                    self.assertEqual(set(s['trials']), {'cuda', 'cuda_ghost'})
                self.assertGreater(case['speedup']['banded']['total'], 0)
