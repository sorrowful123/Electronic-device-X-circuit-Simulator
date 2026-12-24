"""Independent checks on the two prescribed contacts and interior flux balance."""

import unittest

import numpy as np

from device import Field, Mesh1D, assemble_poisson, solve_poisson
from device.poisson_scan import LineBatch, scan, verify


class ScanTests(unittest.TestCase):
    def test_ghost_seams_match_m2_flux_residual_and_jacobian_with_partial_tail(self):
        from device.poisson_scan import defect
        mesh = Mesh1D([0, .1, .2, .6, .8, 1., 2., 2.3, 3.])
        x = np.array(mesh.x)
        g = np.array([1., 3., 1., 15., 2., 2., 8., 9.])
        eps = Field(mesh, 'eps', location='edge', role='parameter', unit='F/m',
                    values=g*np.diff(x))
        rho = Field(mesh, 'rho', location='vertex', role='parameter', unit='C/m^3',
                    values=np.cos(x))
        phi = Field(mesh, 'phi', location='vertex', role='unknown', unit='V', values=x**2)
        residual, jac = assemble_poisson(phi, eps, rho, [0, 9], mode='analytic')
        batch = LineBatch(mesh, eps.values, rho.values[None, :], [[0., 9.]])
        for size in (1, 2, 3, 7, 8, 128):
            with self.subTest(size=size):
                candidate = phi.values[None, :]
                r = defect(batch.g, batch.q, candidate, size)
                np.testing.assert_allclose(r[0], -residual[1:-1], atol=1e-13, rtol=0)
                # Probing every column catches dropped couplings across both block boundaries.
                columns = defect(batch.g, np.zeros((len(x), len(x)-2)), np.eye(len(x)), size)
                np.testing.assert_allclose(columns.T, -jac.toarray()[1:-1], atol=1e-13, rtol=0)
                # Summing the row balances from the left contact recovers every edge flux.
                flux = -g*np.diff(candidate[0])
                np.testing.assert_allclose(flux[0]+np.cumsum(batch.q[0]-r[0]), flux[1:],
                                           atol=1e-13, rtol=0)

    def test_ghost_tiles_multiple_rows_and_no_halo_outside_contacts(self):
        from device.poisson_scan import defect
        for n in (2, 128, 129, 130, 258, 4099):
            g = np.arange(1., n+1)
            phi = np.arange(2*(n+1), dtype=float).reshape(2, -1)**2
            q = np.full((2, n-1), 2.)
            expected = q+np.diff(g*np.diff(phi, axis=1), axis=1)
            for size in (128, 256, 512):
                np.testing.assert_array_equal(defect(g, q, phi, size), expected)

    def test_nonuniform_two_materials_and_independent_contacts(self):
        # Conductances 2 and 1, interior charge +3 or -3. Charges on contacts
        # must not leak into the interior row. 3*phi[1] = 2*left + right + q.
        batch = LineBatch(Mesh1D([0, 1, 3]), [2, 2],
                          [[27, 2, 9], [-5, -2, 1]], [[1, 4], [-1, 2]])
        phi = scan(*batch.arrays)
        np.testing.assert_allclose(phi, [[1, 3, 4], [-1, -1, 2]], rtol=0, atol=1e-14)
        self.assertLess(verify(batch, phi)['max_residual_C_m2'], 1e-13)
        jump = LineBatch(Mesh1D([0, 1, 3]), [1, 4], [[0, 0, 0]], [[0, 3]])
        np.testing.assert_allclose(scan(*jump.arrays), [[0, 2, 3]])

    def test_against_existing_solver_with_signed_charge_and_permittivity_jump(self):
        mesh = Mesh1D(np.array([0, .005, .2, .5, .7, .72, 1])*1e-6)
        eps = np.array([3.9, 3.9, 3.9, 7.5, 7.5, 7.5])*8.8541878128e-12
        rho = np.arange(21, dtype=float).reshape(3, 7)-8
        voltages = [[0., -1.], [0., 0.], [.1, .9]]
        batch = LineBatch(mesh, eps, rho, voltages)
        result = scan(*batch.arrays)
        self.assertEqual(result.dtype, np.float64)
        for row, density, contact in zip(result, rho, voltages, strict=True):
            phi = Field(mesh, 'phi', location='vertex', role='unknown', unit='V',
                        values=np.zeros(mesh.n_vertices))
            epsilon = Field(mesh, 'eps', location='edge', role='parameter', unit='F/m', values=eps)
            q = Field(mesh, 'rho', location='vertex', role='parameter', unit='C/m^3', values=density)
            solve_poisson(phi, epsilon, q, contact, mode='analytic')
            np.testing.assert_allclose(row, phi.values, atol=2e-13, rtol=0)
        self.assertLessEqual(verify(batch, result)['max_tolerance_ratio'], 1.)

    def test_contacts_only_and_failed_verification(self):
        case = LineBatch(Mesh1D([0, 1]), [2], [[1, 2]], [[3, 4]])
        phi = scan(*case.arrays)
        np.testing.assert_array_equal(phi, [[3., 4.]])
        self.assertEqual(verify(case, phi)['max_residual_C_m2'], 0.)
        case = LineBatch(Mesh1D([0, 1, 2]), [1, 1], [[0, 0, 0]], [[0, 2]])
        for bad in ([[0, 1, 3]], [[0, 0, 2]], [[0, np.nan, 2]], [[0, 1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify(case, np.array(bad, dtype=float))

    def test_invalid_inputs_cannot_be_broadcast_as_another_case(self):
        mesh = Mesh1D([0, 1, 2])
        for eps, rho, bc in (([1, 0], [[0, 0, 0]], [[0, 1]]),
                             ([1], [[0, 0, 0]], [[0, 1]]),
                             ([1, 1], [[0, 0, np.inf]], [[0, 1]]),
                             ([1, 1], [[0, 0, 0]]*2, [[0, 1]]),
                             ([1, 1], [[0, 0, 0]], [[0, np.nan]]),
                             ([1, 1], [[0, 0]], [[0, 1]]),
                             ([1, 1], [], [])):
            with self.subTest(eps=eps, rho=rho, bc=bc), self.assertRaises(ValueError):
                LineBatch(mesh, eps, rho, bc)
