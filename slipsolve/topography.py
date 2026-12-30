"""Ground that is not flat: a DEM as the traction-free surface of the elastic medium.

The half-space solutions put the free surface at ``z = 0``. Here the surface is the DEM
itself. It is meshed with triangular dislocations whose slip and opening are solved for so
that no traction acts on it: a displacement-discontinuity boundary-element solution in a
full space (Crouch & Starfield, 1983), with Nikkhoo & Walter's (2015) dislocations for the
surface and for the source alike.

`TopographyTDE` is a Green's-function engine, so the inversions take it as they take any
other::

    engine = TopographyTDE("dem.grd", frame, trace=trace, depth=15e3)
    model = SlipInversion(mesh, obs, engine=engine).solve(smoothing=0.3)

**How the answer is assembled.** The boundary elements are used only for what topography
changes. They are solved twice on the same triangles, draped on the DEM and flat, and the
difference is added to the analytic half-space solution. A flat DEM therefore gives the
half-space answer exactly, and most of the discretisation error cancels.

**Depths** are measured from ``datum``, the elevation ``z = 0`` stands for. A fault that
breaks the surface along ``trace`` follows the ground: its top is on the DEM, and what lies
below is shifted so that a planar fault stays planar through the mapped trace.

**Cost.** The surface system is dense, three unknowns a triangle, and is factorised once
per engine: about a second for 1000 triangles, and growing as the cube of their number.
"""

import hashlib
import os
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse
from scipy.interpolate import LinearNDInterpolator
from scipy.linalg import lu_factor, lu_solve
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import Delaunay, cKDTree

from ._tde import _contiguous, _disp_fs_many, _element_basis_many, compiled
from ._threads import run_blocks, thread_count
from .greens import HalfSpaceTDE, _slip_vector

__all__ = ["Topography", "TopographyTDE"]

#: Source-to-receiver distance, in longest source edges, within which the exact dislocation is
#: used; beyond it a triangle is three point sources, good to a few parts in ten thousand.
NEAR = 3.0
#: How far below the surface the surface itself is evaluated, in element sizes.
OFFSET = 1e-3
#: Most surface triangles by default.
MAX_ELEMENTS = 2500
_QUADRATURE = np.array([[4.0, 1.0, 1.0], [1.0, 4.0, 1.0], [1.0, 1.0, 4.0]]) / 6.0
_PAIRS = 60_000           # source-receiver pairs evaluated at once


class _Lowered:
    """A mesh with its triangles moved, for the half-space solution."""

    def __init__(self, mesh, vertices):
        self.vertices, self.n_elements = vertices, len(vertices)
        self.nodes = getattr(mesh, "nodes", vertices.reshape(-1, 3))


# -- the ground ------------------------------------------------------------------------------------------------------
class Topography:
    """Ground elevation (m), sampled anywhere and averaged to the scale asked for.

    Args:
        source: A DEM grid file (GMT ``.grd``, netCDF or GeoTIFF; lon/lat or projected), an
            ``xarray.DataArray`` with ``x``/``y`` coordinates, or a function ``f(x, y)`` of local
            frame metres returning metres. Heights are metres, positive up; sea floor, if the
            DEM has it, is negative. Gaps are filled from the nearest pixel, and the edge value
            is used beyond the grid.
        crs: The grid's coordinate system, where the file does not say (``"EPSG:32611"``).
    """

    def __init__(self, source, crs=None):
        self.function = source if callable(source) else None
        self.levels = {}
        self.lock = threading.Lock()
        if self.function is not None:
            return
        if isinstance(source, (str, os.PathLike)):
            from ._geo import read_grd

            source = read_grd(source)
        crs = crs or (source.rio.crs if hasattr(source, "rio") else None)
        x, y = (np.asarray(source[name].values, dtype=float) for name in ("x", "y"))
        z = np.asarray(source.transpose("y", "x").values, dtype=float)
        if x[0] > x[-1]:
            x, z = x[::-1], z[:, ::-1]
        if y[0] > y[-1]:
            y, z = y[::-1], z[::-1]
        if crs is None:
            if not (np.abs(x).max() <= 360.0 and np.abs(y).max() <= 90.0):
                raise ValueError("the DEM does not say its coordinate system: pass crs=")
            crs = "EPSG:4326"
        from pyproj import CRS, Transformer

        self.crs = CRS.from_user_input(crs)
        self.project = None if self.crs.is_geographic else Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        missing = ~np.isfinite(z)
        if missing.all():
            raise ValueError("the DEM has no finite value")
        if missing.any():
            z = z[tuple(distance_transform_edt(missing, return_distances=False, return_indices=True))]
        self.x, self.y, self.z = x, y, z
        metres = 111_200.0 if self.crs.is_geographic else 1.0
        east = metres * (np.cos(np.radians(np.mean(y))) if self.crs.is_geographic else 1.0)
        self.pixel = float(min(np.diff(x).mean() * east, np.diff(y).mean() * metres))

    def _level(self, factor):
        """The grid averaged over `factor` by `factor` blocks: `(x0, dx, y0, dy, z)`."""
        with self.lock:
            if factor not in self.levels:
                ny, nx = self.z.shape
                z = np.pad(self.z, ((0, -ny % factor), (0, -nx % factor)), mode="edge")
                z = z.reshape(z.shape[0] // factor, factor, z.shape[1] // factor, factor).mean(axis=(1, 3))
                dx = (self.x[-1] - self.x[0]) / (nx - 1)
                dy = (self.y[-1] - self.y[0]) / (ny - 1)
                self.levels[factor] = (self.x[0] + 0.5 * (factor - 1) * dx, factor * dx,
                                       self.y[0] + 0.5 * (factor - 1) * dy, factor * dy, z)
            return self.levels[factor]

    def __call__(self, x, y, frame=None, scale=0.0):
        """Elevation (m) at local `(x, y)`, averaged over about `scale` metres (a number, or one a point)."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if self.function is not None:
            return np.broadcast_to(np.asarray(self.function(x, y), dtype=float), x.shape).copy()
        lon, lat = frame.to_lonlat(x.ravel(), y.ravel())
        if self.project is None:
            qx, qy = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
            qx = self.x.mean() + (qx - self.x.mean() + 180.0) % 360.0 - 180.0       # either longitude range
        else:
            qx, qy = (np.asarray(v, dtype=float) for v in self.project.transform(lon, lat))
        largest = max(1, min(self.z.shape) // 2)
        ratio = np.broadcast_to(np.asarray(scale, dtype=float), x.shape).ravel() / (3.0 * self.pixel)
        factors = np.minimum(2 ** np.floor(np.log2(np.maximum(ratio, 1.0))).astype(int), largest)
        out = np.empty(qx.size)
        for factor in np.unique(factors):
            at = factors == factor
            x0, dx, y0, dy, z = self._level(int(factor))
            index = [(qy[at] - y0) / dy, (qx[at] - x0) / dx]
            out[at] = map_coordinates(z, index, order=1, mode="nearest")
        return out.reshape(x.shape)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["lock"], state["levels"] = None, {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.lock = threading.Lock()


# -- the dislocations of the surface and of the source ---------------------------------------------------------------
def _point_moments(sources, nu):
    """Each triangle's quadrature points `(n_s, 3, 3)` and its moment tensor per point `(3, 3, 3 modes, n_s)` for unit
    strike slip, dip slip and opening."""
    vnorm, vstrike, vdip = _element_basis_many(sources, image=True)
    areas = 0.5 * np.linalg.norm(np.cross(sources[:, 1] - sources[:, 0], sources[:, 2] - sources[:, 0]), axis=1)
    slips = np.stack([vstrike, vdip, vnorm], axis=1)                                    # (n_s, 3 modes, 3)
    lam = 2.0 * nu / (1.0 - 2.0 * nu)
    outer = slips[:, :, :, None] * vnorm[:, None, None, :]
    moment = outer + np.swapaxes(outer, 2, 3)
    moment += lam * np.einsum("smk,sk->sm", slips, vnorm)[:, :, None, None] * np.eye(3)
    moment *= (areas / 3.0 / (16.0 * np.pi * (1.0 - nu)))[:, None, None, None]          # per quadrature point
    points = np.stack([np.einsum("k,ski->si", weights, sources) for weights in _QUADRATURE], axis=1)
    return points, np.ascontiguousarray(np.transpose(moment, (2, 3, 1, 0)))              # (i, j, mode, n_s)


def _point_fields(sources, receivers, normals, nu):
    """Traction and displacement of triangles taken as three point sources: two `(3, n_r, 3, n_s)` arrays.

    The first axis is the component (east, north, up), the third the source's mode (strike slip, dip slip,
    opening). Shear modulus 1, so traction is per metre of slip. A triangle's point sources are moment
    tensors `M = A (lambda (b.n) I + b n + n b)`.
    """
    points, m_ij = _point_moments(sources, nu)
    trace = m_ij[0, 0] + m_ij[1, 1] + m_ij[2, 2]                                        # (mode, n_s)
    on_normal = np.einsum("ijms,rj->imrs", m_ij, normals, optimize=True)                # (i, mode, n_r, n_s)
    n_r, n_s = len(receivers), len(sources)
    traction = np.zeros((3, 3, n_r, n_s))                                               # (i, mode, n_r, n_s)
    displacement = np.zeros((3, 3, n_r, n_s))
    nx, ny, nz = (normals[:, i][:, None] for i in range(3))
    a1, a2, a4 = 2.0 * (1.0 - 2.0 * nu), 12.0 * nu, 4.0 * (1.0 - 2.0 * nu)
    for point in np.moveaxis(points, 1, 0):
        gx, gy, gz = (receivers[:, i][:, None] - point[:, i] for i in range(3))
        inv2 = 1.0 / (gx * gx + gy * gy + gz * gz)
        inv = np.sqrt(inv2)
        gx *= inv
        gy *= inv
        gz *= inv
        inv3 = inv2 * inv
        gn = gx * nx + gy * ny + gz * nz
        for mode in range(3):
            mg = [m_ij[i, 0, mode] * gx + m_ij[i, 1, mode] * gy + m_ij[i, 2, mode] * gz for i in range(3)]
            m = mg[0] * gx + mg[1] * gy + mg[2] * gz
            excess = 3.0 * m - trace[mode]
            along_normal = a1 * excess
            along_mg = a2 * gn
            along_g = (6.0 * trace[mode] - 30.0 * m) * gn
            along_g += a2 * (on_normal[0, mode] * gx + on_normal[1, mode] * gy + on_normal[2, mode] * gz)
            for i, (g, n) in enumerate(((gx, nx), (gy, ny), (gz, nz))):
                t = a4 * on_normal[i, mode]
                t += along_normal * n
                t += along_mg * mg[i]
                t += along_g * g
                t *= inv3
                traction[i, mode] += t
                u = a1 * mg[i]
                u += excess * g
                u *= inv2
                displacement[i, mode] += u
    return np.transpose(traction, (0, 2, 1, 3)), np.transpose(displacement, (0, 2, 1, 3))


def _exact_fields(sources, receivers, normals, steps, nu):
    """Traction and displacement of each triangle at its own receivers, `(n_s, k, 3)`: two `(n_s, 3, 3, k)` arrays,
    modes by components. The strain is the difference of the full-space displacement over `steps` `(n_s, k)`."""
    n_s, k = receivers.shape[:2]
    stencil = np.vstack([np.zeros(3), np.eye(3)])
    points = receivers[:, None, :, :] + steps[:, None, :, None] * stencil[None, :, None, :]
    points = points.reshape(n_s, 4 * k, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = _disp_fs_many(points[:, :, 0], points[:, :, 1], points[:, :, 2], sources, np.full(n_s, nu))
    u = u.reshape(n_s, 3, 3, 4, k)                                                  # (source, mode, component, stencil)
    gradient = np.stack([(u[:, :, :, 1 + axis] - u[:, :, :, 0]) / steps[:, None, None, :]
                         for axis in range(3)], axis=3)                             # du_i / dx_j
    lam = 2.0 * nu / (1.0 - 2.0 * nu)
    dilatation = np.trace(gradient, axis1=2, axis2=3)                               # (n_s, 3, k)
    n = np.transpose(normals, (0, 2, 1))[:, None]                                   # (n_s, 1, 3, k)
    traction = (lam * dilatation[:, :, None, :] * n
                + np.einsum("smijk,smjk->smik", gradient, np.broadcast_to(n, (n_s, 3, 3, k)))
                + np.einsum("smjik,smjk->smik", gradient, np.broadcast_to(n, (n_s, 3, 3, k))))
    return traction, u[:, :, :, 0]


def _run(task, items):
    """`task` over `items`, on threads when called from the main one (NumPy releases the GIL)."""
    items = list(items)
    workers = min(thread_count(), 8, len(items))
    if workers > 1 and threading.current_thread() is threading.main_thread():
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(task, items))
    else:
        for item in items:
            task(item)


def _fields(sources, receivers, normals, sizes, nu, dtype=float):
    """What unit strike slip, dip slip and opening of the triangles `sources` `(n_s, 3, 3)` do at `receivers`.

    Returns the traction on the planes with `normals`, and the displacement, each `(3 n_r, 3 n_s)`: rows
    component by component (all east, all north, all up), columns mode by mode (all strike, dip, tensile).
    `sizes` are the receivers' element sizes, which set the step of the numerical strain.
    """
    n_s, n_r = sources.shape[0], receivers.shape[0]
    traction = np.empty((3, n_r, 3, n_s), dtype)
    displacement = np.empty((3, n_r, 3, n_s), dtype)
    kernels = compiled()
    if kernels is not None:
        points, m_ij = _point_moments(sources, nu)
        moment = m_ij[(0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]                    # (6, mode, n_s): the upper triangle
        arguments = _contiguous(receivers, normals, points, np.transpose(moment, (2, 1, 0)))
        factors = (2.0 * (1.0 - 2.0 * nu), 12.0 * nu, 4.0 * (1.0 - 2.0 * nu))
        run_blocks(lambda r0, r1, s0, s1: kernels.point_fields(*arguments, *factors, r0, r1, s0, s1, traction,
                                                              displacement), n_r, n_s)
    else:
        chunk = max(1, _PAIRS // n_r)

        def far(start):
            part = slice(start, start + chunk)
            with np.errstate(divide="ignore", invalid="ignore"):
                traction[..., part], displacement[..., part] = _point_fields(sources[part], receivers, normals, nu)

        _run(far, range(0, n_s, chunk))

    # the pairs too close for point sources, done exactly, the sources with most receivers first
    longest = np.max(np.linalg.norm(sources - sources[:, [1, 2, 0]], axis=2), axis=1)
    near = cKDTree(receivers).query_ball_point(sources.mean(axis=1), NEAR * longest)
    counts = np.array([len(v) for v in near])
    order = np.argsort(-counts, kind="stable")
    order = order[counts[order] > 0]
    steps = 0.25 * OFFSET * sizes
    groups = []
    start = 0
    while start < order.size:
        groups.append(order[start:start + max(1, _PAIRS // (4 * counts[order[start]]))])
        start += groups[-1].size

    def close(group):
        k = counts[group[0]]
        index = np.full((group.size, k), -1)
        for row, j in enumerate(group):
            index[row, :counts[j]] = near[j]
        at = np.where(index < 0, index[:, :1], index)                               # pad with a real receiver
        t, u = _exact_fields(sources[group], receivers[at], normals[at], steps[at], nu)
        row, col = np.nonzero(index >= 0)
        receiver, source = index[row, col], group[row]
        for mode in range(3):
            traction[:, receiver, mode, source] = t[row, mode, :, col].T
            displacement[:, receiver, mode, source] = u[row, mode, :, col].T

    _run(close, groups)
    if not (np.isfinite(traction).all() and np.isfinite(displacement).all()):
        raise ValueError("a dislocation solution is singular on the surface: a source edge touches a surface point")
    return traction.reshape(3 * n_r, 3 * n_s), displacement.reshape(3 * n_r, 3 * n_s)


class _Surface:
    """A free surface as dislocation elements, ready to answer any source beneath it."""

    def __init__(self, vertices, triangles, nu):
        tris = vertices[triangles]
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        double = np.linalg.norm(cross, axis=1)
        self.normals = cross / double[:, None]                                      # upward: the winding is anticlockwise
        self.sizes = np.sqrt(double)
        self.centroids = tris.mean(axis=1)
        self.receivers = self.centroids - (OFFSET * self.sizes)[:, None] * self.normals
        self.nu = nu
        self.m = len(triangles)
        # single precision is ample for this well-conditioned system, and halves its memory
        traction, self.influence = _fields(tris, self.receivers, self.normals, self.sizes, nu, np.float32)
        self.scale = np.tile(self.sizes, 3).astype(np.float32)
        traction *= self.scale[:, None]
        self.lu = lu_factor(traction.T, overwrite_a=True, check_finite=False)     # of the transpose: no copy

    def of_source(self, sources):
        """Traction and displacement the sources alone give at this surface's points: `(3 m, 3 n)` each."""
        return _fields(sources, self.receivers, self.normals, self.sizes, self.nu)

    def respond(self, traction):
        """The displacement the surface adds when it cancels `traction` `(3 m, k)`."""
        rhs = (traction * self.scale[:, None]).astype(np.float32)
        slip = -lu_solve(self.lu, rhs, trans=1, overwrite_b=True, check_finite=False)
        return np.asarray(self.influence @ slip, dtype=float)

    def adjoint(self, operator):
        """`operator @ influence @ inverse`, so that what `operator` `(rows, 3 m)` sees of `respond` is one product."""
        seen = np.asarray(operator.astype(np.float32) @ self.influence, order="F")
        return -lu_solve(self.lu, seen.T, overwrite_b=True, check_finite=False).T


# -- meshing the ground ------------------------------------------------------------------------------------------------
def _segment_distance(points, line):
    """Each point's distance to the polyline, the nearest point on it, the unit normal of that segment, and
    the nearest point's arc length."""
    a, b = line[:-1], line[1:]
    ab = b - a
    length2 = np.maximum((ab**2).sum(axis=1), 1e-12)
    start = np.concatenate([[0.0], np.cumsum(np.sqrt(length2))])
    best = np.full(len(points), np.inf)
    nearest = np.zeros((len(points), 2))
    normal = np.zeros((len(points), 2))
    along = np.zeros(len(points))
    for i in range(len(a)):
        t = np.clip((points - a[i]) @ ab[i] / length2[i], 0.0, 1.0)
        foot = a[i] + t[:, None] * ab[i]
        d = np.linalg.norm(points - foot, axis=1)
        closer = d < best
        best[closer] = d[closer]
        nearest[closer] = foot[closer]
        normal[closer] = np.array([-ab[i, 1], ab[i, 0]]) / np.sqrt(length2[i])
        along[closer] = start[i] + t[closer] * np.sqrt(length2[i])
    return best, nearest, normal, along


def _subdivision(n):
    """Barycentric weights `(n**2, 3, 3)` of the vertices of a triangle cut into `n**2`, same winding."""
    pieces = []
    for i in range(n):
        for j in range(n - i):
            pieces.append([(i, j), (i + 1, j), (i, j + 1)])
            if i + j < n - 1:
                pieces.append([(i + 1, j), (i + 1, j + 1), (i, j + 1)])
    pieces = np.array(pieces, dtype=float) / n
    return np.stack([1.0 - pieces[:, :, 0] - pieces[:, :, 1], pieces[:, :, 0], pieces[:, :, 1]], axis=2)


def _digest(*arrays):
    return hashlib.sha1(b"".join(np.ascontiguousarray(v).tobytes() for v in arrays)).digest()


def _resample(line, spacing):
    """The polyline with points no farther apart than `spacing`, its own vertices kept."""
    out = [line[:1]]
    for a, b in zip(line[:-1], line[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / spacing)), 1)
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)


def _thinned(line, spacing):
    """The polyline `line` as a mesh of triangles `spacing` across can follow it: within a twentieth of that where its
    bends allow, with its points half to one `spacing` apart. All the points of a finely digitised trace would make
    needles of the triangles along it, on which the free surface cannot be solved for."""
    kept, parts = [0, len(line) - 1], [(0, len(line) - 1)]
    while parts:                                                                          # Douglas & Peucker (1973)
        a, b = parts.pop()
        if b - a > 1:
            away = _segment_distance(line[a + 1:b], line[[a, b]])[0]
            middle = a + 1 + int(np.argmax(away))
            if away.max() > 0.05 * spacing:
                kept.append(middle)
                parts += [(a, middle), (middle, b)]
    line = line[np.sort(kept)]
    while len(line) > 2:
        legs = np.linalg.norm(np.diff(line, axis=0), axis=1)
        k = int(np.argmin(legs))
        if legs[k] >= 0.5 * spacing:
            break
        # of the two ends of the shortest leg, the one the line needs less goes
        inner = [j for j in (k, k + 1) if 0 < j < len(line) - 1]
        away = [_segment_distance(line[[j]], line[[j - 1, j + 1]])[0][0] for j in inner]
        line = np.delete(line, inner[int(np.argmin(away))], axis=0)
    return _resample(line, spacing)


def _crossed(line, other):
    """The polyline `line` with a point of its own wherever it crosses the polyline `other`."""
    a, ab, c, cd = line[:-1], np.diff(line, axis=0), other[:-1], np.diff(other, axis=0)
    det = ab[:, None, 0] * cd[None, :, 1] - ab[:, None, 1] * cd[None, :, 0]
    ac = c[None] - a[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (ac[..., 0] * cd[None, :, 1] - ac[..., 1] * cd[None, :, 0]) / det
        t = (ac[..., 0] * ab[:, None, 1] - ac[..., 1] * ab[:, None, 0]) / det
    leg, at = np.nonzero((s > 0.0) & (s < 1.0) & (t >= 0.0) & (t <= 1.0))
    s = s[leg, at]
    order = np.lexsort((s, leg))
    return np.insert(line, leg[order] + 1, (a[leg] + s[:, None] * ab[leg])[order], axis=0)


def _joined(lines, spacing):
    """The polylines `lines` as edges of one mesh of triangles `spacing` across: where one crosses another before it,
    or comes within half a `spacing` of it, it goes through a point of that. Two lines closer than that would leave
    no room for the triangles between them."""
    out = []
    for line in lines:
        moved = line
        for other in out:
            moved = _crossed(moved, other)
            near = _segment_distance(moved, other)[0] < 0.5 * spacing
            moved[near] = other[cKDTree(other).query(moved[near])[1]]
            moved = moved[np.concatenate([[True], np.any(np.diff(moved, axis=0) != 0.0, axis=1)])]
        out.append(_resample(moved if len(moved) > 1 else line, spacing))
    return out


def _surface_mesh(footprint, size, core, growth, half, traces=()):
    """A triangulation of the square of half side `half` about the footprint, `(points, triangles)`.

    Triangle legs are about `size` within `core` of the footprint `(n, 2)` and grow by `growth` per metre
    beyond. The points of the `traces` are vertices and their segments edges; the first trace's points come
    first, then the next one's.
    """
    centre = 0.5 * (footprint.min(axis=0) + footprint.max(axis=0))
    levels = max(int(np.ceil(np.log2(2.0 * half / size))), 1)
    top = 2**levels                                                  # the square, in finest cells
    tree = cKDTree(footprint)
    cells = np.array([[0, 0, top]])
    leaves = []
    while cells.size:
        middle = centre + (cells[:, :2] + 0.5 * cells[:, 2:] - 0.5 * top) * size
        reach = np.maximum(tree.query(middle)[0] - 0.71 * cells[:, 2] * size - core, 0.0)
        split = (cells[:, 2] > 1) & (cells[:, 2] * size > size + growth * reach)
        leaves.append(cells[~split])
        parents = cells[split]
        h = parents[:, 2] // 2
        cells = np.vstack([np.column_stack([parents[:, 0] + i * h, parents[:, 1] + j * h, h])
                           for i in (0, 1) for j in (0, 1)]) if len(parents) else parents
    leaves = np.vstack(leaves)
    corners = np.vstack([leaves[:, :2] + leaves[:, 2:] * np.array([i, j]) for i in (0, 1) for j in (0, 1)])
    corners, first = np.unique(corners, axis=0, return_index=True)
    local = np.tile(leaves[:, 2], 4)[first] * size
    points = centre + (corners - 0.5 * top) * size
    if len(traces):
        keep = np.ones(len(points), dtype=bool)
        for trace in traces:
            keep &= _segment_distance(points, trace)[0] > 0.6 * np.minimum(local, size)
        points = np.vstack([*(_resample(trace, size) for trace in traces), points[keep]])
    triangles = Delaunay((points - centre) / size).simplices
    a, b, c = (points[triangles[:, i]] for i in range(3))
    area = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    triangles[area < 0] = triangles[area < 0][:, ::-1]               # anticlockwise: normals up
    return points, triangles[np.abs(area) > 1e-3 * size**2]


# -- the engine ------------------------------------------------------------------------------------------------------
class TopographyTDE(HalfSpaceTDE):
    """Triangular dislocations under real ground: a half-space whose free surface is a DEM.

    Args:
        dem: The ground: a `Topography`, or anything one is made from (a grid file, a function).
        frame: The `LocalFrame` of the mesh and the observations.
        trace: The `FaultTrace` along which the source breaks the surface, or a list of them for several
            faults. A fault then follows the ground there, and the surface mesh has its edges on the trace,
            in as much detail as its triangles can follow.
            Leave it None for buried sources.
        footprint: `(n, 2)` local x, y of the source's outline in map view; needed without a trace.
        depth: Depth of the source's bottom below the datum, m. Sets the mesh's size and reach.
        top_depth: Depth of a buried source's top, m; sets the element size.
        datum: The elevation (m) that depth is measured from; by default the median ground height
            around the source.
        members: With several sources, `[(points, k), ...]`: points `(n, 3)` on each fault (model
            coordinates) and the trace `k` it breaks the surface along, or None for a buried one. Each
            source triangle is draped as the fault of its nearest point. Without it, every triangle
            follows the only trace.
        element_size: Surface triangle legs near the source, m; by default from the depths.
        max_elements: The element size is enlarged until there are no more surface triangles.
        nu: Poisson's ratio.
        bem_only: Solve the whole problem with boundary elements instead of adding their correction to
            the half-space solution. A check on the method; less accurate.

    Points are on the ground: the engine takes each one's height from the DEM, and any elevations the
    observations carry are not used.
    """

    name = "topography_tde"
    supports_tensile = True
    #: The free surface is the engine's own: the inversions must not add the elevation shift.
    own_surface = True

    def __init__(self, dem, frame, trace=None, *, footprint=None, depth=15e3, top_depth=None, datum=None,
                 element_size=None, max_elements=MAX_ELEMENTS, nu=0.25, bem_only=False, core=None, growth=0.3,
                 reach=None, members=None):
        super().__init__(nu)
        if frame is None:
            raise ValueError("the topography needs the local frame of the mesh and data")
        self.topography = dem if isinstance(dem, Topography) else Topography(dem)
        self.frame = frame
        self.bem_only = bool(bem_only)
        depth = float(depth)
        if not depth > 0:
            raise ValueError("depth is the bottom of the source, positive down, m")
        traces = [] if trace is None else list(getattr(trace, "traces", trace if isinstance(trace, (list, tuple))
                                                       else [trace]))
        self.lines = given = [np.column_stack(t.to_local(frame)) for t in traces]
        if len(given) > 1 and members is None:
            raise ValueError("with several traces, say which fault follows which: members=")
        self.owner_points = self.owner_index = None
        if members is not None:
            self.owner_points = np.vstack([np.asarray(points, dtype=float).reshape(-1, 3) for points, _ in members])
            self.owner_index = np.concatenate([np.full(np.asarray(points).reshape(-1, 3).shape[0],
                                                       -1 if k is None else int(k)) for points, k in members])
            if self.owner_index.max() >= len(self.lines):
                raise ValueError("members name a trace that was not given")
        outline = [_resample(line, max(depth / 20.0, 200.0)) for line in self.lines]
        if footprint is not None:
            footprint = np.asarray(footprint, dtype=float).reshape(-1, 2)
            outline.append(_resample(footprint, max(depth / 20.0, 200.0)))
        if not outline:
            raise ValueError("say where the source is: trace= (it breaks the surface) or footprint= (buried)")
        outline = np.vstack(outline)
        if element_size is None:
            if self.lines:
                element_size = float(np.clip(depth / 15.0, 500.0, 1500.0))
            else:
                top = 0.3 * depth if top_depth is None else float(top_depth)
                element_size = float(np.clip(max(top, 0.15 * depth) / 2.0, 400.0, 2000.0))
        span = 0.5 * float(np.max(outline.max(axis=0) - outline.min(axis=0)))
        self.half = max(4.0 * depth, 2.0 * span + 2.0 * depth, 30e3) if reach is None else float(reach)
        self.centre = 0.5 * (outline.max(axis=0) + outline.min(axis=0))
        size, core = float(element_size), 0.25 * depth if core is None else float(core)
        while True:
            self.lines = _joined([_thinned(line, size) for line in given], size)
            points, triangles = _surface_mesh(outline, size, core, float(growth), self.half, self.lines)
            if len(triangles) <= max_elements:
                break
            size *= 1.12
        self.element_size, self.points, self.triangles = size, points, triangles

        near = cKDTree(outline).query(points)[0] < depth
        if datum is None:
            datum = float(np.median(self.topography(points[near, 0], points[near, 1], frame, size)))
        self.datum = float(datum)
        self.ground_above = float(np.median(self.topography(outline[:, 0], outline[:, 1], frame, size))) - self.datum
        legs = points[triangles] - points[triangles][:, [1, 2, 0]]
        local = np.zeros(len(points))
        np.maximum.at(local, triangles, np.sqrt((legs**2).sum(axis=2)).min(axis=1)[:, None])
        self.point_heights = self.height(points[:, 0], points[:, 1], local)
        self.trace_s, self.trace_h, self.transition = [], [], []
        start = 0
        for line in self.lines:                                        # the mesh's first points lie on the traces
            on = points[start:start + len(_resample(line, size))]
            self.trace_s.append(np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(on, axis=0), axis=1))]))
            self.trace_h.append(self.point_heights[start:start + len(on)])
            self.transition.append(max(3.0 * float(np.abs(self.trace_h[-1]).max()), 2.0 * size, 1000.0))
            start += len(on)
        self._reset()

    def _reset(self):
        """What is built when it is first needed."""
        self._surfaces = self._ground = self._centroids = self._last = self._owner_tree = None
        self._adjoints = {}
        self._warned = False
        self._lock = threading.RLock()

    def height(self, x, y, scale=0.0):
        """Ground height above the datum (m) at local `(x, y)`, from the DEM, flattened far from the source."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        h = self.topography(x, y, self.frame, scale) - self.datum
        away = np.maximum(np.abs(x - self.centre[0]), np.abs(y - self.centre[1])) / self.half
        return h * 0.5 * (1.0 + np.cos(np.pi * np.clip((away - 0.65) / 0.25, 0.0, 1.0)))

    def ground(self, x, y):
        """Ground height above the datum (m) as the surface elements have it: linear between the mesh's points."""
        with self._lock:
            if self._ground is None:
                tri = Delaunay((self.points - self.centre) / self.element_size)
                self._ground = LinearNDInterpolator(tri, self.point_heights, fill_value=0.0)
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        return self._ground((x - self.centre[0]) / self.element_size, (y - self.centre[1]) / self.element_size)

    def drape(self, vertices, owner=None):
        """Source points `(..., 3)` in model coordinates, moved to where they are under the real ground.

        With a `trace` the top follows the ground along it; a planar fault stays planar, with its dip, through
        the trace on the ground, and below `transition` it keeps its depth. Points that would still stand above
        the ground elsewhere (a valley over a shallow source) are pushed just under it, with a warning.
        """
        vertices = np.asarray(vertices, dtype=float)
        p = vertices.reshape(-1, 3)
        out = p.copy()
        depth = -p[:, 2]
        owner = self._owners(vertices) if owner is None else owner
        for k, line in enumerate(self.lines):
            at = np.flatnonzero(owner == k)
            _, foot, normal, along = _segment_distance(p[at, :2], line)
            h = np.interp(along, self.trace_s[k], self.trace_h[k])
            offset = ((p[at, :2] - foot) * normal).sum(axis=1)[:, None] * normal       # across strike only
            out[at, 2] += h * np.clip(1.0 - depth[at] / self.transition[k], 0.0, 1.0)
            out[at, :2] += (h / np.maximum(depth[at], self.transition[k]))[:, None] * offset
        buried = np.flatnonzero(depth > 1.0)                                          # the top of a rupture is on it
        ground = self.ground(out[buried, 0], out[buried, 1])
        margin = np.minimum(0.1 * self.element_size, depth[buried])
        worst = float(np.max(out[buried, 2] - ground, initial=-np.inf))
        if worst > 0.0 and not self._warned:
            self._warned = True
            warnings.warn(f"part of the source would stand {worst:.0f} m above the ground and was pushed under it; "
                          f"depths are measured from {self.datum:.0f} m elevation (datum=)", stacklevel=2)
        out[buried, 2] = np.minimum(out[buried, 2], ground - margin)
        return out.reshape(vertices.shape)

    def _owners(self, vertices):
        """The trace each point of the source triangles `(..., 3)` follows, -1 for none."""
        vertices = np.asarray(vertices, dtype=float)
        n = vertices.reshape(-1, 3).shape[0]
        if not self.lines:
            return np.full(n, -1)
        if self.owner_points is None:
            return np.zeros(n, dtype=int)
        with self._lock:
            if self._owner_tree is None:
                self._owner_tree = cKDTree(self.owner_points)
        if vertices.ndim == 3 and vertices.shape[1] == 3:               # whole triangles move together
            centres = vertices.mean(axis=1)
            return np.repeat(self.owner_index[self._owner_tree.query(centres)[1]], 3)
        return self.owner_index[self._owner_tree.query(vertices.reshape(-1, 3))[1]]

    def _lifts(self, vertices):
        """How far (m) to lower each source triangle for the half-space solution and for the flat surface.

        Both have their surface at the datum. A buried source can come up to the datum while the ground stands above
        it, and would then all but touch them, where they are singular. Only then is their surface put higher, at
        the ground above the source (or, with the ground lower than the datum, half an element above the source's
        top): the source is lowered for both by that much, which changes nothing but the discretisation error. With
        the ground at the datum the two boundary solutions cancel where they should, and nothing is moved."""
        out = np.zeros(len(vertices))
        margin = 0.5 * self.element_size
        if self.bem_only or abs(self.ground_above) <= 0.25 * margin:
            return out
        buried = self._owners(vertices)[::3] < 0                        # ruptures follow their trace instead
        if buried.any():
            top = float(np.asarray(vertices)[buried, :, 2].max())
            if top + margin > 0.0:
                out[buried] = self.ground_above if self.ground_above > 0.0 else top + margin
        return out

    def _pieces(self, vertices):
        """The source triangles `(n, 3, 3)` as the surface sees them.

        A rupture's top is cut into pieces no longer than the surface triangles and laid along the trace, so
        that it follows the ground. Returns the pieces in model coordinates, the same draped, and the index of
        each triangle's first piece.
        """
        n = len(vertices)
        cuts = np.ones(n, dtype=int)
        if self.lines:
            legs = vertices - vertices[:, [1, 2, 0]]
            longest = np.sqrt((legs[:, :, :2]**2).sum(axis=2)).max(axis=1)
            shallow = vertices[:, :, 2].max(axis=1) > -0.5 * self.element_size
            cuts[shallow] = np.clip(np.ceil(longest[shallow] / self.element_size), 1, 6).astype(int)
        first = np.concatenate([[0], np.cumsum(cuts**2)[:-1]])
        pieces = np.empty((int((cuts**2).sum()), 3, 3))
        for cut in np.unique(cuts):
            at = np.flatnonzero(cuts == cut)
            weights = _subdivision(int(cut))                                          # (cut**2, 3, 3)
            index = first[at][:, None] + np.arange(cut**2)
            pieces[index] = np.einsum("pvk,ekj->epvj", weights, vertices[at])
        owner = np.repeat(self._owners(vertices)[::3], cuts**2)              # a piece belongs to its triangle's fault
        for k, line in enumerate(self.lines):
            top = (pieces[:, :, 2] > -1.0) & (owner == k)[:, None]
            on = pieces[top]
            distance, foot, _, _ = _segment_distance(on[:, :2], line)
            on[:, :2] = np.where((distance < self.element_size)[:, None], foot, on[:, :2])
            pieces[top] = on
        return pieces, self.drape(pieces, np.repeat(owner, 3)), first

    # -- the surfaces --------------------------------------------------------------------------------------------------
    def _solve_surfaces(self):
        with self._lock:
            if self._surfaces is None:
                x, y = self.points[:, 0], self.points[:, 1]
                draped = np.column_stack([x, y, self.point_heights])
                flat = np.column_stack([x, y, np.zeros_like(x)])
                surfaces = {"ground": _Surface(draped, self.triangles, self.nu)}
                if not self.bem_only:
                    surfaces["flat"] = _Surface(flat, self.triangles, self.nu)
                self._centroids = Delaunay((surfaces["ground"].centroids[:, :2] - self.centre) / self.element_size)
                self._surfaces = surfaces
            return self._surfaces

    def _interpolation(self, x, y):
        """Sparse `(n_points, n_triangles)`: linear interpolation between the triangles' centres."""
        self._solve_surfaces()
        tri = self._centroids
        p = (np.column_stack([x, y]) - self.centre) / self.element_size
        simplex = tri.find_simplex(p)
        inside = np.flatnonzero(simplex >= 0)
        transform = tri.transform[simplex[inside]]
        first = np.einsum("nij,nj->ni", transform[:, :2], p[inside] - transform[:, 2])
        weights = np.column_stack([first, 1.0 - first.sum(axis=1)])
        rows = np.repeat(inside, 3)
        return sparse.csr_matrix((weights.ravel(), (rows, tri.simplices[simplex[inside]].ravel())),
                                 shape=(len(p), len(self.triangles)))

    def _adjoint(self, name, operator, key):
        """`_Surface.adjoint`, kept for the last few sets of observations."""
        with self._lock:
            found = self._adjoints.pop((name, key), None)
            if found is None:
                found = self._surfaces[name].adjoint(operator)
            self._adjoints[(name, key)] = found                       # newest last
            while len(self._adjoints) > 8:
                self._adjoints.pop(next(iter(self._adjoints)))
            return found

    def _correction(self, vertices, operator, key=None, weights=None):
        """What the ground changes, seen through `operator` `(rows, 3 m)` acting on the three components at
        the surface triangles' centres: `(rows, 3 n)` for unit slips of the triangles `vertices` (strike slip
        of all, dip slip of all, opening of all), or `(rows,)` for their sum with `weights`."""
        surfaces = self._solve_surfaces()
        vertices = np.asarray(vertices, dtype=float)
        n = len(vertices)
        pieces, draped, first = self._pieces(vertices)
        counts = np.diff(np.append(first, len(pieces)))
        flat = pieces - np.repeat(self._lifts(vertices), counts)[:, None, None] * np.array([0.0, 0.0, 1.0])
        sets = [("ground", draped, 1.0)] if self.bem_only else [("ground", draped, 1.0), ("flat", flat, -1.0)]
        out = np.zeros((operator.shape[0], 3 * n if weights is None else 1))
        limit = max(1, 600_000 // max(surfaces["ground"].m, 1))                  # pieces at once
        blocks, start = [], 0
        while start < n:
            stop = max(start + 1, int(np.searchsorted(first, first[start] + limit)))
            blocks.append((start, min(stop, n)))
            start = blocks[-1][1]
        for name, sources, sign in sets:
            surface = surfaces[name]
            adjoint = None
            if weights is None and key is not None and operator.shape[0] <= 3 * surface.m:
                adjoint = self._adjoint(name, operator, key)

            def seen(traction, displacement):
                if adjoint is None:
                    response = operator @ surface.respond(traction)
                else:
                    response = adjoint @ (traction * surface.scale[:, None]).astype(np.float32)
                return response if self.bem_only else response + operator @ displacement

            summed_t = summed_u = 0.0
            for start, stop in blocks:
                part = slice(first[start], first[stop - 1] + counts[stop - 1])
                traction, displacement = surface.of_source(sources[part])
                traction, displacement = (v.reshape(len(v), 3, -1) for v in (traction, displacement))
                if weights is None:
                    begin = first[start:stop] - first[start]                       # sum the pieces of each triangle
                    traction, displacement = (np.add.reduceat(v, begin, axis=2) for v in (traction, displacement))
                    columns = np.concatenate([mode * n + np.arange(start, stop) for mode in range(3)])
                    traction, displacement = (v.reshape(len(v), -1) for v in (traction, displacement))
                    out[:, columns] += sign * seen(traction, displacement)
                else:
                    share = np.stack([np.repeat(weights[mode * n + start:mode * n + stop], counts[start:stop])
                                      for mode in range(3)])
                    summed_t = summed_t + np.einsum("rms,ms->r", traction, share)
                    summed_u = summed_u + np.einsum("rms,ms->r", displacement, share)
            if weights is not None:
                out[:, 0] += sign * seen(summed_t[:, None], summed_u[:, None])[:, 0]
        return out if weights is None else out[:, 0]

    def _direct(self, vertices, x, y):
        """`bem_only`: the source's own full-space displacement at points on the ground, `(n, 3, 3, npts)`."""
        h = self.ground(x, y)
        points = np.column_stack([x, y, h - OFFSET * self.element_size])
        pieces, draped, first = self._pieces(np.asarray(vertices, dtype=float))
        with np.errstate(divide="ignore", invalid="ignore"):
            u = _disp_fs_many(points[:, 0], points[:, 1], points[:, 2], draped, np.full(len(draped), self.nu))
        return np.add.reduceat(u, first, axis=0)

    # -- the Green's functions -----------------------------------------------------------------------------------------
    def _points(self, x, y, z):
        if z is not None and np.any(np.asarray(z)):
            raise NotImplementedError("TopographyTDE gives displacements on the ground only")
        return tuple(np.asarray(v, dtype=float).ravel() for v in (x, y))

    def _lowered(self, mesh, vertices):
        """`mesh` as the half-space solution takes it (`_lifts`)."""
        lifts = self._lifts(vertices)
        if not lifts.any():
            return mesh
        return _Lowered(mesh, vertices - lifts[:, None, None] * np.array([0.0, 0.0, 1.0]))

    def displacement(self, mesh, x, y, z=None, tensile=False):
        """ENU displacement on the ground per unit slip, `(npts, 3, 2 n)`, or `3 n` with `tensile`."""
        x, y = self._points(x, y, z)
        vertices = np.asarray(mesh.vertices, dtype=float)
        n, modes = len(vertices), 3 if tensile else 2
        interpolation = self._interpolation(x, y)
        operator = sparse.block_diag([interpolation] * 3, format="csr")
        change = self._correction(vertices, operator, _digest(x, y))[:, :modes * n]
        out = np.transpose(change.reshape(3, x.size, modes * n), (1, 0, 2))
        if self.bem_only:
            out = out + np.transpose(self._direct(vertices, x, y)[:, :modes], (3, 2, 1, 0)).reshape(x.size, 3, -1)
        else:
            out = out + super().displacement(self._lowered(mesh, vertices), x, y, tensile=tensile)
        return out

    def los_matrix(self, mesh, x, y, look_e, look_n, look_u, z=None, tensile=False, average=None):
        """Line-of-sight design matrix for points on the ground, `(npts, 2 n)`, or `3 n` with `tensile`.

        With `average` (`CellPoints` of the points) the rows are the cells' averages.
        """
        x, y = self._points(x, y, z)
        look = np.stack([np.asarray(v, dtype=float).ravel() for v in (look_e, look_n, look_u)])
        if look.shape[1] != x.size:
            raise ValueError("Look-vector components must match the observation count")
        vertices = np.asarray(mesh.vertices, dtype=float)
        n, modes = len(vertices), 3 if tensile else 2
        interpolation = self._interpolation(x, y)
        operator = sparse.hstack([sparse.diags(c) @ interpolation for c in look], format="csr")
        keys = [x, y, look]
        if average is not None:
            cells = sparse.csr_matrix((average.weight, (average.rows, np.arange(x.size))),
                                      shape=(len(average.starts), x.size))
            operator = (cells @ operator).tocsr()
            keys += [average.rows, average.weight]
        change = self._correction(vertices, operator, _digest(*keys))[:, :modes * n]
        if self.bem_only:
            direct = self._direct(vertices, x, y)[:, :modes]                    # (element, mode, component, point)
            g = np.einsum("esct,ct->tse", direct, look, optimize=True).reshape(x.size, -1)
        else:
            g = super().los_matrix(self._lowered(mesh, vertices), x, y, *look, tensile=tensile)
        return change + (g if average is None else average.average(g))

    def forward(self, mesh, slip, x, y, look=None, z=None):
        """Displacement on the ground from a slip model: LOS with `look`, otherwise ENU `(npts, 3)`."""
        x, y = self._points(x, y, z)
        slip, tensile = _slip_vector(slip, mesh.n_elements)
        vertices = np.asarray(mesh.vertices, dtype=float)
        n = len(vertices)
        weights = np.zeros(3 * n)
        weights[:slip.size] = slip
        key = (vertices.tobytes(), weights.tobytes())
        surfaces = self._solve_surfaces()
        m = len(self.triangles)
        with self._lock:
            if self._last is None or self._last[0] != key:                   # the same model, block after block
                everything = sparse.identity(3 * surfaces["ground"].m, format="csr")
                self._last = (key, self._correction(vertices, everything, weights=weights))
            change = self._last[1]
        interpolation = self._interpolation(x, y)
        out = np.column_stack([interpolation @ change[c * m:(c + 1) * m] for c in range(3)])
        if self.bem_only:
            direct = self._direct(vertices, x, y)
            out += np.einsum("esct,se->tc", direct, weights.reshape(3, n), optimize=True)
        else:
            out += HalfSpaceTDE.displacement(self, self._lowered(mesh, vertices), x, y, tensile=tensile) @ slip
        if look is None:
            return out
        look = [np.broadcast_to(np.asarray(v, dtype=float).ravel(), x.shape) for v in look]
        return out[:, 0] * look[0] + out[:, 1] * look[1] + out[:, 2] * look[2]

    # -- keeping it ------------------------------------------------------------------------------------------------------
    _KEPT = ("nu", "bem_only", "datum", "ground_above", "element_size", "half", "transition")
    _ARRAYS = ("centre", "points", "point_heights", "triangles", "owner_points", "owner_index")
    _LISTS = ("lines", "trace_s", "trace_h")

    def description(self):
        """JSON-able: the surface and the trace, everything a saved model needs to predict with."""
        out = {name: getattr(self, name) for name in self._KEPT}
        for name in self._ARRAYS:
            value = getattr(self, name)
            out[name] = None if value is None else np.asarray(value).tolist()
        for name in self._LISTS:
            out[name] = [np.asarray(value).tolist() for value in getattr(self, name)]
        return out

    @classmethod
    def from_description(cls, description):
        """The engine `description` gave, without its DEM."""
        self = object.__new__(cls)
        for name in cls._KEPT:
            setattr(self, name, description[name])
        for name in cls._ARRAYS:
            value = description[name]
            kind = int if name in ("triangles", "owner_index") else float
            setattr(self, name, None if value is None else np.asarray(value, dtype=kind))
        for name in cls._LISTS:
            setattr(self, name, [np.asarray(value, dtype=float) for value in description[name]])
        self.topography = self.frame = None
        self._reset()
        return self

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items()
                if k not in ("_surfaces", "_ground", "_centroids", "_last", "_owner_tree", "_adjoints", "_lock")}

    def __setstate__(self, state):
        self.__dict__.update(state)
        warned = self.__dict__.get("_warned", False)
        self._reset()
        self._warned = warned

    def __repr__(self):
        return (f"<TopographyTDE {len(self.triangles)} surface triangles of {self.element_size:.0f} m near the source, "
                f"datum {self.datum:.0f} m>")
