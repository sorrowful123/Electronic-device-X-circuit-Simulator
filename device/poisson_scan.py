"""Fixed 1-D Poisson benchmark, per unit cross section, with two voltage contacts.

The same FP64 prefix-sum algorithm runs on NumPy or on device-resident CuPy
arrays. Use verify on the host before accepting a candidate. This specialised
linear solver does not change the Field/AD solver or any nonlinear iteration.
"""

import numpy as np

from .mesh import Mesh1D, is_real_scalar


def _array(value, label):
    raw = value if isinstance(value, np.ndarray) else np.asarray(value, dtype=object)
    if np.ma.is_masked(raw) or (raw.dtype.kind not in 'iuf' and not (
            raw.dtype.kind == 'O' and all(map(is_real_scalar, raw.flat)))):
        raise ValueError(f"{label} requires real values")
    data = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(data).all():
        raise ValueError(f"non-finite {label}")
    return data


class LineBatch:
    """Independent sources [B,N+1] in C/m³ and contacts [B,2] in V.

    All rows share one Mesh1D with N edges and one epsilon [N] in F/m.
    Only interior charges enter the system with prescribed contact voltages.
    """

    def __init__(self, mesh: Mesh1D, epsilon, rho, contacts):
        if not isinstance(mesh, Mesh1D):
            raise TypeError("expected Mesh1D")
        eps = _array(epsilon, 'epsilon')
        density = _array(rho, 'rho')
        boundary = _array(contacts, 'contacts')
        if eps.shape != (mesh.n_edges,) or (eps <= 0).any():
            raise ValueError("expected positive epsilon on every edge")
        if density.ndim != 2 or not len(density) or density.shape[1] != mesh.n_vertices:
            raise ValueError("one density per vertex per case required")
        if boundary.shape != (len(density), 2):
            raise ValueError("expected two contact voltages per case")
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            self.g = eps / mesh.edge_lengths
            self.q = density[:, 1:-1] * np.asarray(mesh.control_lengths)[1:-1]
        if (self.g <= 0).any():
            raise ValueError("edge conductance underflow")
        self.contacts = boundary.copy(order='C')

    @property
    def arrays(self):
        return self.g, self.q, self.contacts


def scan(g, q, contacts, *, xp=np):
    """Return trial voltages for LineBatch.arrays, with no host-device copies.

    F_i = g_i * (V_i - V_{i+1}), F_i - F_{i-1} = q_i.
    Prefix sums give all F_i up to F_0. The total drop fixes F_0.
    """
    if g.size == 1:
        return contacts.copy()
    resistance = 1. / g
    relative_flux = xp.empty((contacts.shape[0], g.size), dtype=g.dtype)
    relative_flux[:, 0] = 0.
    relative_flux[:, 1:] = xp.cumsum(q, axis=1)
    drop = contacts[:, :1] - contacts[:, 1:]
    offset = (drop - xp.sum(relative_flux * resistance, axis=1, keepdims=True)) / xp.sum(resistance)
    voltage = xp.empty((contacts.shape[0], g.size + 1), dtype=g.dtype)
    voltage[:, 0] = contacts[:, 0]
    voltage[:, -1] = contacts[:, 1]
    steps = (relative_flux[:, :-1] + offset) * resistance[:-1]
    voltage[:, 1:-1] = contacts[:, :1] - xp.cumsum(steps, axis=1)
    return voltage


def verify(batch, phi):
    """Check the original M2 row-wise tolerances independently of the solver."""
    g, q, bc = batch.arrays
    v = _array(phi, 'voltage')
    if v.shape != (len(bc), g.size+1):
        raise ValueError("wrong solution shape")
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        contact = v[:, [0, -1]]
        end_error = np.abs(contact - bc)
        end_ratio = end_error / (1e-12 + 1e-10*(np.abs(contact) + np.abs(bc)))
        flux = g * (v[:, :-1] - v[:, 1:])
        residual = np.abs(np.diff(flux, axis=1) - q)
        edge_scale = g * (np.abs(v[:, :-1]) + np.abs(v[:, 1:]))
        scale = np.abs(q) + edge_scale[:, :-1] + edge_scale[:, 1:]
        ratio = residual / (1e-12 + 1e-10*scale)
        worst = max(float(end_ratio.max()), float(ratio.max(initial=0)))
    if worst > 1:
        raise ValueError(f"Poisson residual exceeds M2 row tolerance by a factor of {worst:.6g}")
    return dict(max_residual_C_m2=float(residual.max(initial=0)),
                max_contact_error_V=float(end_error.max()), max_tolerance_ratio=worst)


def defect(g, q, phi, block_size=None):
    """Compute q - A*phi on interior vertices, optionally reading one halo per side.

    Each tile owns B consecutive interior rows. Its read-only window includes
    the adjacent potentials, even if those are the two physical contacts.
    No conditions are imposed at artificial block boundaries.
    """
    if block_size is None:
        return q - np.diff(g * (phi[:, :-1]-phi[:, 1:]), axis=1)
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    out = np.empty_like(q)
    for start in range(0, q.shape[1], block_size):
        stop = min(start+block_size, q.shape[1])
        tile = phi[:, start:stop+2]
        flux = g[start:stop+1] * (tile[:, :-1]-tile[:, 1:])
        out[:, start:stop] = q[:, start:stop] - np.diff(flux, axis=1)
    return out
