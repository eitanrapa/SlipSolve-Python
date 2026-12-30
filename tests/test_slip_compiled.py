"""The compiled kernels (`slipsolve._tde_numba`) against the numpy code they replace, and the threading around them.

`SLIPSOLVE_NUMBA=0` gives the numpy code, which the other tests pin against independent closed forms. The kernels must
agree with it to round-off, with the same pattern of finite values, on the geometries that exercise its branches:
vertical and horizontal elements, sides at the surface, points on the extensions of sides and above vertices.
"""

import numpy as np
import pytest

from slipsolve import _tde
from slipsolve._threads import map_parallel
from slipsolve.rectangle import okada_surface

pytestmark = pytest.mark.skipif(_tde.compiled() is None, reason="numba is not installed, or SLIPSOLVE_NUMBA=0")

_SPECIAL = np.array([
    [[0, 0, 0], [3e3, 0, 0], [0, 0, -2e3]],                  # vertical, its top side at the surface
    [[3e3, 0, 0], [3e3, 0, -2e3], [0, 0, -2e3]],
    [[0, 0, -1e3], [2e3, 0, -1e3], [1e3, 0, -3e3]],          # vertical, buried
    [[0, 0, -500], [1e3, 1e3, -500], [1e3, 1e3, -2500]],     # vertical at 45 degrees, with a vertical side
    [[0, 0, 0], [2e3, 0, 0], [1e3, 800, -1500]],             # dipping, a side at the surface
    [[0, 0, -2e3], [2e3, 0, -2e3], [0, 2e3, -2e3]],          # horizontal, both windings
    [[0, 0, -2e3], [0, 2e3, -2e3], [2e3, 0, -2e3]],
    [[0, 0, -100], [5e3, 1, -101], [2.5e3, 0.5, -110]],      # skinny
    [[0, 0, 0], [1e3, 0, 0], [0, 1e3, 0]],                   # in the surface: radiates nothing
], dtype=float)


def _triangles(n=12, seed=3):
    rng = np.random.default_rng(seed)
    centre = np.column_stack([rng.uniform(-8e3, 8e3, n), rng.uniform(-8e3, 8e3, n), -rng.uniform(1e3, 10e3, n)])
    tris = centre[:, None, :] + rng.normal(0.0, 1.2e3, (n, 3, 3))
    tris[:, :, 2] = np.minimum(tris[:, :, 2], -10.0)
    return np.concatenate([_SPECIAL, tris])


def _points(tris, seed=4):
    """Surface and buried points, and the awkward places: above vertices, on the sides' extensions and midpoints."""
    rng = np.random.default_rng(seed)
    out = [np.column_stack([rng.uniform(-15e3, 15e3, 200), rng.uniform(-15e3, 15e3, 200), np.zeros(200)]),
           np.column_stack([rng.uniform(-8e3, 8e3, 60), rng.uniform(-8e3, 8e3, 60), -rng.uniform(0.0, 7e3, 60)])]
    vertices = tris.reshape(-1, 3)
    out.append(vertices * [1.0, 1.0, 0.0])
    out.append(np.column_stack([vertices[:, 0] + 1.0, vertices[:, 1], np.minimum(vertices[:, 2], 0.0)]))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        beyond = 2.0 * tris[:, a] - tris[:, b]
        out.append(beyond[beyond[:, 2] <= 0.0])
        out.append(0.5 * (tris[:, a] + tris[:, b]) * [1.0, 1.0, 0.0])
    xyz = np.concatenate(out)
    return xyz[:, 0], xyz[:, 1], xyz[:, 2]


def _assert_same(compiled, reference, element_point_axes, rtol=1e-8):
    """Equal to round-off: relative to the largest entry of each element at each point, and finite in the same places."""
    np.testing.assert_array_equal(np.isfinite(compiled), np.isfinite(reference))
    difference = np.where(np.isfinite(reference), np.abs(compiled - reference), 0.0)
    size = np.where(np.isfinite(reference), np.abs(reference), 0.0).max(axis=element_point_axes, keepdims=True)
    assert np.max(difference / np.maximum(size, 1e-12)) < rtol


def _numpy(monkeypatch, function, *args, **kwargs):
    with monkeypatch.context() as patch:
        patch.setenv("SLIPSOLVE_NUMBA", "0")
        with np.errstate(divide="ignore", invalid="ignore"):
            return function(*args, **kwargs)


def test_half_space_dislocations_match_numpy(monkeypatch):
    tris = _triangles()
    x, y, z = _points(tris)
    fast = _tde.tde_disp_hs_unit_many(x, y, z, tris)
    slow = _numpy(monkeypatch, _tde.tde_disp_hs_unit_many, x, y, z, tris)
    _assert_same(fast, slow, (1, 2))                          # (triangles, slips, components, points)


def test_full_space_dislocations_at_their_own_points_match_numpy(monkeypatch):
    """The form the topography assembly uses: each triangle has points of its own."""
    tris = _triangles()[:-1]
    rng = np.random.default_rng(5)
    own = tris.mean(axis=1)[:, None, :] + rng.normal(0.0, 3e3, (len(tris), 50, 3))
    x, y, z = own[..., 0], own[..., 1], own[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        fast = _tde._disp_fs_many(x, y, z, tris, 0.25)
    slow = _numpy(monkeypatch, _tde._disp_fs_many, x, y, z, tris, 0.25)
    _assert_same(fast, slow, (1, 2))


def test_rectangles_match_numpy(monkeypatch):
    rng = np.random.default_rng(6)
    x = np.concatenate([rng.uniform(-20e3, 30e3, 300), [0.0, 5e3, 10e3, 12e3]])     # some on a side's line
    y = np.concatenate([rng.uniform(-20e3, 20e3, 300), [0.0, 0.0, 0.0, 0.0]])
    dip = np.radians([90.0, 90.0, 0.0, 30.0, 60.0, 80.0, 89.9999999])[:, None]
    length, width = 10e3, 5e3
    depth = np.array([5e3, 8e3, 2e3, 5e3, 6e3, 5e3 * np.sin(np.radians(80.0)), 7e3])[:, None]
    fast = okada_surface(x[None], y[None], length, width, depth, np.sin(dip), np.cos(dip))
    slow = _numpy(monkeypatch, okada_surface, x[None], y[None], length, width, depth, np.sin(dip), np.cos(dip))
    _assert_same(fast, slow, (0, 1))                          # (slips, components, rectangles, points)


def test_point_sources_under_a_dem_match_numpy(monkeypatch):
    """`topography._fields`: distant triangles as point sources, near ones from the exact displacement."""
    from slipsolve.topography import NEAR, _fields

    rng = np.random.default_rng(8)
    sources = np.delete(_triangles(20), 7, axis=0)           # without the sliver, whose numerical strain is noise
    xy = rng.uniform(-12e3, 12e3, (300, 2))
    receivers = np.column_stack([xy, 400.0 * np.sin(xy[:, 0] / 3e3) - 5.0])
    normals = np.tile([0.1, -0.05, 1.0], (300, 1)) / np.linalg.norm([0.1, -0.05, 1.0])
    sizes = np.full(300, 500.0)
    fast = _fields(sources, receivers, normals, sizes, 0.25)
    slow = _numpy(monkeypatch, _fields, sources, receivers, normals, sizes, 0.25)
    longest = np.linalg.norm(sources - sources[:, [1, 2, 0]], axis=2).max(axis=1)
    far = np.linalg.norm(receivers[:, None] - sources.mean(axis=1), axis=2) >= NEAR * longest      # point sources
    assert far.any() and not far.all()
    for one, other in zip(fast, slow):                        # (3 receivers, 3 sources): each pair's 3 x 3
        one, other = (a.reshape(3, 300, 3, -1).transpose(0, 2, 1, 3) for a in (one, other))
        _assert_same(one[..., far], other[..., far], (0, 1), rtol=1e-10)
        _assert_same(one, other, (0, 1), rtol=1e-5)          # near pairs: strain is a difference of displacements


def test_the_thread_count_does_not_change_the_result(monkeypatch):
    tris = _triangles()
    x, y, z = _points(tris)                                  # enough pairs to be split among threads
    monkeypatch.setenv("SLIPSOLVE_THREADS", "1")
    one = _tde.tde_disp_hs_unit_many(x, y, z, tris)
    monkeypatch.setenv("SLIPSOLVE_THREADS", "4")
    four = _tde.tde_disp_hs_unit_many(x, y, z, tris)
    many_points = _tde.tde_disp_hs_unit_many(x, y, z, tris[:3])     # split by points rather than triangles
    np.testing.assert_allclose(four, one, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(many_points, one[:3], rtol=1e-12, atol=0.0)


def test_parallel_map_keeps_the_order(monkeypatch):
    monkeypatch.setenv("SLIPSOLVE_THREADS", "4")
    assert map_parallel(lambda i: i * i, range(25)) == [i * i for i in range(25)]
    with pytest.raises(ZeroDivisionError):
        map_parallel(lambda i: 1 // i, range(5))
