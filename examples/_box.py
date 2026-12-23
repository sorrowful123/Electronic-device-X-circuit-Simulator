"""Shared vertex-centred Box stencil for the rectangular CPU benchmarks."""

from assembly import Assembly
from device import Mesh1D


def box_matrix(x: Mesh1D, y: Mesh1D, epsilon):
    """Stiffness in F/m, ordered [y, x], with one permittivity per row of cells."""
    width = x.n_vertices
    assembly = Assembly(width*y.n_vertices)
    for j, h in enumerate(y.edge_lengths):
        e = epsilon[j]
        for i, w in enumerate(x.edge_lengths):
            k = j*width + i
            nodes = (k, k+1, k+1+width, k+width)
            # Each rectangular cell supplies half a dual face to each edge.
            a, b = e*h/(2*w), e*w/(2*h)
            c = a+b
            assembly.add_block(nodes, nodes, (0, 0, 0, 0), (
                ( c, -a,  0, -b), (-a,  c, -b,  0),
                ( 0, -b,  c, -a), (-b,  0, -a,  c),
            ))
    return assembly.finish()[1]
