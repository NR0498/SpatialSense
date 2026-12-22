"""Distance diagnostics must use actual triangles, not their convex hull."""
import numpy as np
from control.sim.contact_audit import distance


def test_triangle_distance_handles_interior_projection_edges_and_vertices():
    triangles = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=float)
    assert abs(distance([.2, .2, .01], triangles) - .01) < 1e-12
    assert abs(distance([.5, -.2, 0], triangles) - .2) < 1e-12
    assert abs(distance([-1, -1, 0], triangles) - np.sqrt(2)) < 1e-12


def test_concave_mesh_distance_does_not_fill_empty_space_and_is_rigid_invariant():
    tris = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 1]],
                     [[1, 0, 0], [1, 1, 0], [1, 0, 1]]], dtype=float)
    point = np.array([.5, .2, .2])
    assert abs(distance(point, tris) - .5) < 1e-12
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    translation = np.array([.1, -.2, 1.])
    assert abs(distance(point @ rotation + translation, tris @ rotation + translation) - .5) < 1e-12
