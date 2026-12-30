"""Faults and dikes whose geometry you give, as points.

`PointSurface` holds the points of one fault or dike. `fit_surface` passes a smooth surface through them,
`SurfaceGeometry.mesh` cuts it into triangles of any size field, and `resolved_sizes` chooses that field from what
the data can resolve. `slipsolve.auto.invert(..., surfaces=...)` does all of it and solves the linear inversion;
no geometry is searched for.

::

    result = invert({"asc": asc, "desc": desc}, surfaces="faults.txt")

with `faults.txt` in the GMT multi-segment form, one segment a fault or dike::

    > main fault
    # lon  lat  depth_km
    -117.60  35.77  0.0
    -117.52  35.70  0.0
    -117.58  35.75  8.0
    ...
    > intrusion dike
    ...

The surface is a graph, one of two kinds. A steep one is the horizontal offset from a straight strike line as a
function of arc length and depth; a gentle one is the depth as a function of map position. Whichever fits the
points better is used, so it may be curved, listric or bent, but not fold back on itself: cut such a surface (a ring
dike) into pieces.
"""

import shlex
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.interpolate import RectBivariateSpline
from scipy.sparse.linalg import spsolve

from .geometry import _clear_near_vertical
from .mesh import FaultMesh
from .trace import FaultTrace

__all__ = ["PointSurface", "SurfaceGeometry", "fit_surface", "read_surfaces", "resolved_sizes"]

#: The words for what a surface does: slip, opening, or both.
KINDS = {"fault": "shear", "shear": "shear", "slip": "shear", "dike": "opening", "dyke": "opening",
         "sill": "opening", "opening": "opening", "tensile": "opening", "mixed": "mixed", "auto": None}
#: A surface whose shallowest points come this close to the ground (m), or within this share of its depth range,
#: is taken to reach it (`top=0` in a segment header says so outright).
SURFACE_REACH = 200.0
SURFACE_SHARE = 0.05
#: A fit worse than this (m, or this share of the surface's size) is warned about.
FIT_WARNING = 300.0
FIT_WARNING_SHARE = 0.03


def _kind(value):
    if value is None:
        return None
    key = str(value).strip().lower()
    if key not in KINDS:
        raise ValueError(f"unknown kind {value!r}: use fault, dike, sill or mixed")
    return KINDS[key]


class PointSurface:
    """Points on one fault or dike.

    Args:
        points: `(n, 3)`: longitude and latitude in degrees, depth in km, positive down (with a DEM: below the
            datum).
        kind: `"fault"` (slip), `"dike"` or `"sill"` (opening), `"mixed"` (both), or `None` to let the data say.
        name: A label, used in the output.
        top, bottom: Depth (km) of the surface's upper and lower edges; by default those of the points, the top
            carried up to the ground when the points come close to it.
        smoothness: How stiffly the surface follows the points; by default chosen by cross-validation.
    """

    def __init__(self, points, kind=None, name=None, top=None, bottom=None, smoothness=None):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError("points must be (n, 3): longitude, latitude, depth in km")
        points = points[np.isfinite(points[:, :3]).all(axis=1), :3]
        if len(points) < 3:
            raise ValueError("a surface needs at least three points")
        lon, lat, depth = points.T
        if np.abs(lat).max() > 90.0 or np.abs(lon).max() > 360.0:
            raise ValueError("the first two columns must be longitude and latitude in degrees")
        if depth.max() > 700.0:
            raise ValueError("depths are in km, positive down; these look like metres")
        if depth.min() < -10.0:
            raise ValueError("depths are positive down, in km")
        self.points = points
        self.kind = _kind(kind)
        self.name = name
        self.top = None if top is None else float(top)
        self.bottom = None if bottom is None else float(bottom)
        self.smoothness = None if smoothness is None else float(smoothness)

    def local(self, frame):
        """The points in `frame`, `(n, 3)`: x east, y north and z up, metres (`z <= 0`)."""
        x, y = frame.to_local(self.points[:, 0], self.points[:, 1])
        return np.column_stack([x, y, -1e3 * np.maximum(self.points[:, 2], 0.0)])

    def __repr__(self):
        depth = self.points[:, 2]
        return (f"<PointSurface {self.name or ''} {len(self.points)} points, {depth.min():.1f} to "
                f"{depth.max():.1f} km deep, {self.kind or 'kind from the data'}>")


def read_surfaces(source):
    """The `PointSurface`s of `source`, a file or anything `invert(surfaces=)` takes.

    A file holds `lon lat depth_km` in columns (spaces or commas), `#` comments, and, for more than one surface,
    GMT segment headers: `> name [fault|dike|sill|mixed] [top=km] [bottom=km] [smoothness=s]`.

    Also accepted: a `PointSurface`, an `(n, 3)` array, or a list of any of these (a list of lists of numbers is read
    as one array).
    """
    if isinstance(source, PointSurface):
        return [source]
    if isinstance(source, (str, Path)):
        return _read_file(Path(source).expanduser())
    if isinstance(source, np.ndarray):
        return [PointSurface(source)]
    items = list(source)
    if items and all(isinstance(item, (str, Path, PointSurface, np.ndarray)) for item in items):
        return [surface for item in items for surface in read_surfaces(item)]
    return [PointSurface(np.asarray(items, dtype=float))]


def _read_file(path):
    segments, rows, header = [], [], {}

    def close():
        if rows:
            segments.append(PointSurface(rows, **header))

    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            close()
            rows, header = [], _header(line[1:])
            continue
        fields = line.split("#")[0].replace(",", " ").split()
        try:
            values = [float(v) for v in fields[:3]]
        except ValueError:
            if not rows:
                continue                                                  # a line of column names
            raise ValueError(f"{path}, line {number}: expected lon lat depth_km, got {line!r}") from None
        if len(values) < 3:
            raise ValueError(f"{path}, line {number}: expected lon lat depth_km, got {line!r}")
        rows.append(values)
    close()
    if not segments:
        raise ValueError(f"{path} holds no points")
    for i, segment in enumerate(segments):
        if segment.name is None:
            segment.name = path.stem if len(segments) == 1 else f"{path.stem}-{i + 1}"
    return segments


def _header(text):
    """The keywords of a segment header: a name, a kind and `key=value`s."""
    out, words = {}, []
    for token in shlex.split(text.split("#")[0]):
        if "=" in token:
            key, value = token.split("=", 1)
            key = key.lower()
            if key == "kind":
                out["kind"] = value
            elif key == "name":
                out["name"] = value
            elif key in ("top", "bottom", "smoothness"):
                out[key] = float(value)
            else:
                raise ValueError(f"unknown setting {key!r} in a segment header")
        else:
            words.append(token)
    if words and words[-1].lower() in KINDS and "kind" not in out:          # "north dike" is the dike "north"
        out["kind"] = words.pop()
    if words and "name" not in out:
        out["name"] = " ".join(words)
    return out


# -- the surface through the points ------------------------------------------------------------------------------------
class _Graph:
    """`f = gridfit(a, q)` through points, in a frame `origin + a e_a + q e_q + f e_f`."""

    def __init__(self, points, origin, e_a, e_q, e_f, smoothness, lattice=None):
        self.origin, self.e_a, self.e_q, self.e_f = origin, e_a, e_q, e_f
        relative = points - origin
        self.a, self.q, self.f = relative @ e_a, relative @ e_q, relative @ e_f
        self.smoothness = smoothness
        self.lattice = lattice

    def fit(self, a_range, q_range, smoothness=None, which=None, pad=0.0):
        """Fit on a lattice covering `a_range` by `q_range` (and `pad` of the latter more on each side); returns a
        callable `f(a, q)`."""
        smoothness = self.smoothness if smoothness is None else smoothness
        which = slice(None) if which is None else which
        a, q, f = self.a[which], self.q[which], self.f[which]
        more = pad * (q_range[1] - q_range[0])
        low_a, high_a = min(a_range[0], self.a.min()), max(a_range[1], self.a.max())
        low_q, high_q = min(q_range[0] - more, self.q.min()), max(q_range[1] + more, self.q.max())
        step = max(high_a - low_a, high_q - low_q, 100.0) / 40.0
        a_nodes = np.linspace(low_a, high_a, int(np.clip(round((high_a - low_a) / step) + 1, 8, 48)))
        q_nodes = np.linspace(low_q, high_q if high_q - low_q >= 100.0 else low_q + 100.0,
                              int(np.clip(round((high_q - low_q) / step) + 1, 8, 48)))
        values = _plate(a, q, f, a_nodes, q_nodes, smoothness)
        spline = RectBivariateSpline(q_nodes, a_nodes, values, kx=3, ky=3, s=0)
        return lambda at_a, at_q: spline.ev(*np.broadcast_arrays(at_q, at_a))

    def position(self, a, q, f):
        a, q, f = np.broadcast_arrays(a, q, f)
        return self.origin + a[..., None] * self.e_a + q[..., None] * self.e_q + f[..., None] * self.e_f

    def misfit(self, fitted):
        """The points' distance from the fitted surface, rms, measured across it."""
        a, q = self.a, self.q
        step_a = 1e-3 * max(np.ptp(a), 1.0)
        step_q = 1e-3 * max(np.ptp(q), 1.0)
        slope_a = (fitted(a + step_a, q) - fitted(a - step_a, q)) / (2.0 * step_a)
        slope_q = (fitted(a, q + step_q) - fitted(a, q - step_q)) / (2.0 * step_q)
        distance = (self.f - fitted(a, q)) / np.sqrt(1.0 + slope_a ** 2 + slope_q ** 2)
        return float(np.sqrt(np.mean(distance ** 2)))


def _plate(a, q, f, a_nodes, q_nodes, smoothness):
    """Values on the lattice `q_nodes` x `a_nodes` of the smooth surface through `(a, q, f)`.

    Least squares on the points, bilinear in each cell, with the second differences (both directions and the twist)
    penalised: a discrete thin plate, which carries straight on where there are no points."""
    na, nq = a_nodes.size, q_nodes.size
    u = np.clip((a - a_nodes[0]) / (a_nodes[1] - a_nodes[0]), 0.0, na - 1 - 1e-9)
    v = np.clip((q - q_nodes[0]) / (q_nodes[1] - q_nodes[0]), 0.0, nq - 1 - 1e-9)
    i, j = u.astype(int), v.astype(int)
    u, v = u - i, v - j
    first = j * na + i
    columns = np.column_stack([first, first + 1, first + na, first + na + 1]).ravel()
    weights = np.column_stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v]).ravel()
    data = sparse.csr_matrix((weights, (np.repeat(np.arange(a.size), 4), columns)), shape=(a.size, na * nq))

    def differences(n, order):
        stencil = {1: [-1.0, 1.0], 2: [1.0, -2.0, 1.0]}[order]
        return sparse.diags(stencil, range(order + 1), shape=(n - order, n))

    rough = sparse.vstack([sparse.kron(sparse.identity(nq), differences(na, 2)),
                           sparse.kron(differences(nq, 2), sparse.identity(na)),
                           np.sqrt(2.0) * sparse.kron(differences(nq, 1), differences(na, 1))]).tocsr()
    weight = smoothness * a.size / 100.0
    matrix = data.T @ data + weight * (rough.T @ rough) + 1e-9 * max(weight, 1.0) * sparse.identity(na * nq)
    return spsolve(matrix.tocsc(), data.T @ f).reshape(nq, na)


def _strike_candidates(points, normal):
    """Horizontal strike directions worth trying: the mean plane's, the depth contours', the map elongation."""
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    candidates = []
    across = np.hypot(normal[0], normal[1])
    if across > 0.05:
        candidates.append(np.array([normal[1], -normal[0]]) / across)
    a = np.column_stack([xy, np.ones(len(xy))])
    gradient = np.linalg.lstsq(a, points[:, 2], rcond=None)[0][:2]
    if np.hypot(*gradient) > 0.05:
        candidates.append(np.array([gradient[1], -gradient[0]]) / np.hypot(*gradient))
    candidates.append(np.linalg.svd(xy, full_matrices=False)[2][0])
    out = []
    for c in candidates:
        c = c / np.linalg.norm(c)
        if all(abs(float(c @ o)) < 0.999 for o in out):
            out.append(c)
    return out


def _graphs(points, smoothness):
    """Every graph the points could be: `(kind, _Graph)`."""
    centre = points.mean(axis=0)
    _, spread, vt = np.linalg.svd(points - centre, full_matrices=False)
    if spread[1] / np.sqrt(len(points)) < 100.0:
        raise ValueError("the points lie along a line, which fixes no surface: add points at depth (or give the line "
                         "as trace= and let the dip be found)")
    if points[:, 2].min() > -100.0:
        raise ValueError("the points are all at the ground: add points at depth (or give the line as trace= and let "
                         "the dip be found)")
    normal = vt[2] if vt[2, 2] >= 0 else -vt[2]
    out = []
    origin = np.array([centre[0], centre[1], 0.0])
    up = np.array([0.0, 0.0, 1.0])
    for t in _strike_candidates(points, normal):                       # a steep surface: offset across strike
        e_a = np.array([t[0], t[1], 0.0])
        e_f = np.array([-t[1], t[0], 0.0])
        graph = _Graph(points, origin, e_a, up, e_f, smoothness)
        if np.ptp(graph.q) > 200.0:
            out.append(("section", graph))
    for t in _strike_candidates(points, normal):                       # a gentle one: depth over the map
        e_a = np.array([t[0], t[1], 0.0])
        e_q = np.array([-t[1], t[0], 0.0])
        graph = _Graph(points, origin, e_a, e_q, up, smoothness)
        if np.ptp(graph.q) > 200.0:
            out.append(("map", graph))
    if not out:
        raise ValueError("the points do not spread over a surface")
    return out, float(np.degrees(np.arccos(min(abs(normal[2]), 1.0))))


def _cross_validate(graph, a_range, q_range, rng):
    """The stiffest smoothness that predicts held-out points within 10% of the best."""
    n = graph.a.size
    if n < 20:
        return 0.1                                        # too few to hold any out
    candidates = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0])
    folds = rng.permutation(n) % 5
    error = np.zeros(candidates.size)
    for k in range(5):
        train, test = folds != k, folds == k
        for i, s in enumerate(candidates):
            fitted = graph.fit(a_range, q_range, smoothness=s, which=train)
            error[i] += float(np.sum((graph.f[test] - fitted(graph.a[test], graph.q[test])) ** 2))
    error = np.sqrt(error / n)
    good = error <= 1.1 * error.min() + 1.0
    return float(candidates[np.flatnonzero(good).max()])


def _outline(a, q, at):
    """The lowest and highest `q` of the points around each of the columns `at`, smoothed."""
    order = np.argsort(a)
    a, q = a[order], q[order]
    reach = max(2.0 * np.sqrt(np.ptp(a) * max(np.ptp(q), 1.0) / a.size), 0.04 * np.ptp(a))
    low, high = np.empty(at.size), np.empty(at.size)
    for i, centre in enumerate(np.clip(at, a[0], a[-1])):
        half = reach
        while True:
            near = q[np.searchsorted(a, centre - half):np.searchsorted(a, centre + half, side="right")]
            if near.size >= min(8, q.size):
                break
            half *= 1.5
        low[i], high[i] = near.min(), near.max()
    step = (at[-1] - at[0]) / (at.size - 1)
    width = max(int(round(reach / max(step, 1e-9))), 1)
    kernel = np.ones(2 * width + 1) / (2 * width + 1)
    return tuple(np.convolve(np.pad(v, width, mode="edge"), kernel, mode="valid") for v in (low, high))


def _edges(surface, points, margin):
    """`(top, bottom)`: the depths (m, positive down) of the surface's upper and lower edges."""
    shallowest, deepest = -float(points[:, 2].max()), -float(points[:, 2].min())
    reach = shallowest <= max(SURFACE_REACH, SURFACE_SHARE * (deepest - shallowest))
    top = 1e3 * surface.top if surface.top is not None else (0.0 if reach else shallowest)
    bottom = 1e3 * surface.bottom if surface.bottom is not None else deepest
    pad = 0.5 * margin * max(bottom - top, 0.0)
    if surface.bottom is None:
        bottom += pad
    if surface.top is None and top > 0:
        top = 0.0 if top - pad <= SURFACE_REACH else top - pad
    return max(top, 0.0), bottom


def fit_surface(surface, frame, margin=0.0, smoothness=None, seed=0):
    """The smooth surface through the points of a `PointSurface`, a `SurfaceGeometry`.

    `margin` extends it past the points, by that fraction of its length and width, half on each side."""
    points = surface.local(frame)
    above = int((surface.points[:, 2] < -0.1).sum())        # a few metres are noise; a mountain is not
    if above:
        warnings.warn(f"{above} points of {surface.name or 'the surface'} have negative depths (more than 100 m above "
                      "depth 0) and are taken as depth 0, the ground. With a DEM that is right for points on the "
                      "surface; for points underground but above the datum (sea level unless you set datum=), set "
                      "datum= higher and give all the depths below it.", stacklevel=2)
    smoothness = surface.smoothness if smoothness is None else smoothness
    graphs, dip = _graphs(points, 0.05 if smoothness is None else smoothness)
    top, bottom = _edges(surface, points, margin)

    def ranges(kind, graph):
        pad_a = 0.5 * margin * np.ptp(graph.a)
        a_range = (graph.a.min() - pad_a, graph.a.max() + pad_a)
        if kind == "section":                                      # `q` is z: from the top edge to the bottom one
            return a_range, (-bottom, -top)
        pad_q = 0.5 * margin * np.ptp(graph.q)
        return a_range, (graph.q.min() - pad_q, graph.q.max() + pad_q)

    preferred = "section" if dip >= 35.0 else "map"
    scored, seen = [], {}
    for order, (kind, graph) in enumerate(graphs):
        fitted = graph.fit(*ranges(kind, graph))
        misfit = graph.misfit(fitted)
        if kind == "map":                  # a steep surface is poorly described as a depth over the map
            steep = np.ptp(fitted(graph.a, graph.q)) / max(np.ptp(graph.q), 1.0)
            misfit *= 1.0 + max(steep - 1.0, 0.0)
        # A dipping gentle surface is laid out along its mean strike, the first candidate, so that its upper and lower
        # edges are the up- and down-dip ones; otherwise the tightest frame is taken.
        first = seen.setdefault(kind, order)
        rank = order - first if kind == "map" and dip >= 5.0 else 0
        extent = float(np.ptp(graph.a) * np.ptp(graph.q))
        scored.append((misfit, (kind != preferred, rank, extent, order), kind, graph))
    best = min(item[0] for item in scored)
    _, _, kind, graph = min((item for item in scored if item[0] <= 1.1 * best + 25.0), key=lambda item: item[1])
    a_range, q_range = ranges(kind, graph)
    if kind == "section" and not bottom > top + 200.0:
        raise ValueError(f"the surface {surface.name or ''} has no depth range")
    if smoothness is None:
        graph.smoothness = _cross_validate(graph, a_range, q_range, np.random.default_rng(seed))
    fitted = graph.fit(a_range, q_range, pad=0.0 if kind == "section" else 0.6)   # room to carry a gentle one up
    return SurfaceGeometry(surface, frame, kind, graph, fitted, a_range, q_range, top, bottom, margin)


class SurfaceGeometry:
    """A surface fitted to points, parameterised by distance along strike `s` and down dip `w`.

    Attributes:
        surface: The `PointSurface` it was fitted to.
        length, width: Its extent along strike and down dip, m.
        top, bottom: The depth of its upper and lower edges, m (positive down).
        reaches_surface: Whether it breaks the free surface (`top == 0`).
        misfit: The points' rms distance from it, m.
    """

    def __init__(self, surface, frame, kind, graph, fitted, a_range, q_range, top, bottom, margin=0.0, na=201,
                 nq=121):
        self.surface, self.frame, self.kind = surface, frame, kind
        self.graph, self.fitted = graph, fitted
        self.misfit = graph.misfit(fitted)
        a = np.linspace(a_range[0], a_range[1], na)
        if kind == "section":
            qq = np.tile(np.linspace(-top, -bottom, nq), (na, 1))         # q is z, from the top down
            reaches = top <= 0.0
        else:
            qq, reaches = self._map_columns(a, q_range, top, bottom, nq, margin)
        aa = np.broadcast_to(a[:, None], qq.shape)
        x = graph.position(aa, qq, self.fitted(aa, qq))
        x[..., 2] = np.minimum(x[..., 2], 0.0)
        self.reaches_surface = bool(reaches)
        if self.reaches_surface:
            x[:, 0, 2] = 0.0
        x = self._orient(x)
        self._x = x
        step = np.linalg.norm(np.diff(x, axis=1), axis=2)
        w = np.concatenate([np.zeros((na, 1)), np.cumsum(step, axis=1)], axis=1)
        self._frac = w / np.maximum(w[:, -1:], 1e-9)
        along = np.linalg.norm(np.diff(x, axis=0), axis=2).mean(axis=1)
        self._s = np.concatenate([[0.0], np.cumsum(along)])
        self.length = float(self._s[-1])
        self.width = float(np.median(w[:, -1]))
        self.top = float(-x[:, 0, 2].mean())
        self.bottom = float(-x[:, -1, 2].mean())
        if self.width < 200.0 or self.length < 200.0:
            raise ValueError(f"the surface {surface.name or ''} is too small to mesh")
        size = max(self.length, self.width)
        if self.misfit > max(FIT_WARNING, FIT_WARNING_SHARE * size):
            warnings.warn(f"the points of {surface.name or 'the surface'} are {self.misfit:.0f} m rms from the fitted "
                          "surface: noisy, or folded, or more than one fault? Check the mesh, or cut the points into "
                          "segments.", UserWarning, stacklevel=3)

    def _map_columns(self, a, q_range, top, bottom, nq, margin):
        """For a gentle surface, the `q` of each column from its upper edge to its lower one, and whether the upper
        edge is at the ground. The edges follow the outline of the points, except where `top` or `bottom` say
        otherwise."""
        graph, fitted, surface = self.graph, self.fitted, self.surface
        span = q_range[1] - q_range[0]
        low, high = _outline(graph.a, graph.q, a)
        pad = 0.5 * margin * (high - low)
        fine = np.linspace(q_range[0] - 0.5 * span, q_range[1] + 0.5 * span, 1001)
        aa, ff = np.broadcast_arrays(a[:, None], fine)
        z = graph.position(aa, ff, fitted(aa, ff))[..., 2]
        rising = float(np.mean(z[:, -1] - z[:, 0])) >= 0
        if not rising:
            fine, z = fine[::-1], z[:, ::-1]                       # in either case `z` now rises along a column
        sign = 1.0 if rising else -1.0
        along = sign * fine
        lower = np.minimum(sign * (low - pad), sign * (high + pad))
        upper = np.maximum(sign * (low - pad), sign * (high + pad))
        reaches = top <= 0.0 or surface.top is not None
        hits = 0
        for i in range(a.size):
            if reaches:                                            # carry, or cut, the column at depth `top`
                above = np.flatnonzero((z[i] >= -top) & (along > lower[i]))
                if above.size:
                    upper[i] = along[above[0]]
                    hits += 1
            if surface.bottom is not None:
                below = np.flatnonzero((z[i] <= -bottom) & (along < upper[i]))
                if below.size:
                    lower[i] = along[below[-1]]
        t = np.linspace(0.0, 1.0, nq)
        q = sign * (upper[:, None] + t * (lower - upper)[:, None])
        return q, top <= 0.0 and hits > 0.5 * a.size

    def _orient(self, x):
        """Run `a` so that the surface dips to the left of the direction of increasing `s`."""
        strike = (x[-1] - x[0]).mean(axis=0)[:2]
        down = (x[:, -1] - x[:, 0]).mean(axis=0)[:2]
        cross = strike[0] * down[1] - strike[1] * down[0]
        flat = np.hypot(*down) < 1e-3 * np.hypot(*strike)
        if flat:                                                          # vertical: pick a northward strike
            reverse = strike[1] < 0 or (strike[1] == 0 and strike[0] < 0)
        else:
            reverse = cross < 0
        return x[::-1] if reverse else x

    # -- points on it --------------------------------------------------------------------------------------------
    def points(self, s, w):
        """Positions `(n, 3)` at distances `s` along strike and `w` down dip."""
        s = np.clip(np.asarray(s, dtype=float).ravel(), 0.0, self.length)
        t = np.clip(np.asarray(w, dtype=float).ravel() / self.width, 0.0, 1.0)
        na, nq = self._x.shape[:2]
        i = np.interp(s, self._s, np.arange(na))
        i0 = np.minimum(np.floor(i).astype(int), na - 2)
        alpha = (i - i0)[:, None]
        frac = (1.0 - alpha) * self._frac[i0] + alpha * self._frac[i0 + 1]
        j = np.array([np.interp(tk, row, np.arange(nq)) for tk, row in zip(t, frac)])
        j0 = np.minimum(np.floor(j).astype(int), nq - 2)
        beta = (j - j0)[:, None]
        x = self._x
        return ((1 - alpha) * ((1 - beta) * x[i0, j0] + beta * x[i0, j0 + 1])
                + alpha * ((1 - beta) * x[i0 + 1, j0] + beta * x[i0 + 1, j0 + 1]))

    def curvature_size(self, s, w, tolerance=100.0):
        """The longest triangle leg (m) that stays within `tolerance` of the surface at `(s, w)`."""
        s, w = np.asarray(s, dtype=float).ravel(), np.asarray(w, dtype=float).ravel()
        h = max(min(self.length, self.width) / 20.0, 200.0)
        out = np.full(s.size, np.inf)
        mid = self.points(s, w)
        for ds, dw in ((h, 0.0), (0.0, h), (0.7 * h, 0.7 * h), (0.7 * h, -0.7 * h)):
            ahead = self.points(np.clip(s + ds, 0, self.length), np.clip(w + dw, 0, self.width))
            behind = self.points(np.clip(s - ds, 0, self.length), np.clip(w - dw, 0, self.width))
            chord = np.linalg.norm(ahead - behind, axis=1)
            sag = np.linalg.norm(mid - 0.5 * (ahead + behind), axis=1)
            inside = (np.abs(np.clip(s + ds, 0, self.length) - (s + ds)) < 1) & \
                     (np.abs(np.clip(s - ds, 0, self.length) - (s - ds)) < 1) & \
                     (np.abs(np.clip(w + dw, 0, self.width) - (w + dw)) < 1) & \
                     (np.abs(np.clip(w - dw, 0, self.width) - (w - dw)) < 1)
            bend = np.where(inside & (sag > 1.0), 8.0 * sag / np.maximum(chord, 1.0) ** 2, 0.0)
            out = np.minimum(out, np.sqrt(8.0 * tolerance / np.maximum(bend, 1e-12)))
        return out

    def trace(self, n=200):
        """The upper edge in map view, a `FaultTrace` along increasing `s`."""
        xyz = self.points(np.linspace(0.0, self.length, n), np.zeros(n))
        lon, lat = self.frame.to_lonlat(xyz[:, 0], xyz[:, 1])
        return FaultTrace(lon, lat, name=self.surface.name or "surface")

    # -- the mesh ----------------------------------------------------------------------------------------------------
    def mesh(self, size):
        """A `FaultMesh` on the surface, its triangles about `size(s, w)` m on a side.

        The triangles come from a balanced quadtree in `(s, w)`, so they stay well shaped however the size varies.
        Parameters are `(s, -w)`, the upper edge at 0, so that the mesh's `"top"`, `"bottom"`, `"left"` and
        `"right"` are the surface's edges."""
        s, w, triangles = quadtree_mesh(self.length, self.width, size)
        nodes = self.points(s, w)
        if self.reaches_surface:
            nodes[w == 0.0, 2] = 0.0
        nodes[:, 2] = np.minimum(nodes[:, 2], 0.0)
        nodes = _clear_near_vertical(nodes, triangles)
        params = np.column_stack([s, -w])
        attrs = {"kind": "supplied", "name": self.surface.name, "max_depth": float(-nodes[:, 2].min()),
                 "top_depth": float(self.top), "section_label": "Down-dip distance (km)",
                 "trace_length": float(self.length), "surface_misfit": float(self.misfit)}
        attrs = {k: v for k, v in attrs.items() if v is not None}
        return FaultMesh(nodes, triangles, params, frame=self.frame, attrs=attrs)


# -- tessellation ------------------------------------------------------------------------------------------------------
def quadtree_mesh(length, width, size, max_level=10):
    """Triangles filling `[0, length] x [0, width]`, about `size(s, w)` on a side: `(s, w, triangles)`.

    A quadtree splits cells until each is no larger than the size at its centre, neighbours are kept within one
    level of each other, and each leaf is cut into triangles: two, alternately across either diagonal, or a fan
    from the centre where a neighbour is finer. Triangles are counter-clockwise in `(s, w)`."""
    probe_s, probe_w = (v.ravel() for v in np.meshgrid(np.linspace(0, length, 21), np.linspace(0, width, 11)))
    h0 = float(min(max(length, width), np.max(np.broadcast_to(size(probe_s, probe_w), probe_s.shape))))
    nx = max(1, int(round(length / h0)))
    ny = max(1, int(round(width / h0)))
    dx, dy = length / nx, width / ny
    unit = 2 ** max_level
    leaves = {(i * unit, j * unit, unit) for i in range(nx) for j in range(ny)}

    def centre(cell):
        i, j, n = cell
        return (i + 0.5 * n) * dx / unit, (j + 0.5 * n) * dy / unit

    def children(cell):
        i, j, n = cell
        m = n // 2
        return [(i, j, m), (i + m, j, m), (i, j + m, m), (i + m, j + m, m)]

    pending = list(leaves)
    while pending:
        cells = [c for c in pending if c in leaves and c[2] > 1]
        pending = []
        if not cells:
            break
        cs, cw = np.array([centre(c) for c in cells]).T
        wanted = size(cs, cw)
        for cell, h in zip(cells, np.broadcast_to(wanted, cs.shape)):
            side = max(dx, dy) * cell[2] / unit
            if side > 1.3 * h:
                leaves.remove(cell)
                new = children(cell)
                leaves.update(new)
                pending.extend(new)

    def owner(i, j, level_hint):
        """The leaf holding the finest-unit square `(i, j)`, or None outside."""
        if not (0 <= i < nx * unit and 0 <= j < ny * unit):
            return None
        n = 1
        while n <= unit:
            key = (i - i % n, j - j % n, n)
            if key in leaves:
                return key
            n *= 2
        return None

    changed = True                                                   # balance: neighbours within one level
    while changed:
        changed = False
        for cell in sorted(leaves, key=lambda c: c[2]):
            if cell not in leaves:
                continue
            i, j, n = cell
            for probe in ((i - 1, j), (i + n, j), (i, j - 1), (i, j + n)):
                other = owner(*probe, n)
                if other is not None and other[2] > 2 * n:
                    leaves.remove(other)
                    leaves.update(children(other))
                    changed = True

    vertices = {}

    def vertex(i, j):
        if (i, j) not in vertices:
            vertices[(i, j)] = len(vertices)
        return vertices[(i, j)]

    corners = set()
    for i, j, n in leaves:
        corners.update([(i, j), (i + n, j), (i, j + n), (i + n, j + n)])
    triangles = []
    for i, j, n in sorted(leaves):
        ring = []
        for (ci, cj), (di, dj) in (((i, j), (1, 0)), ((i + n, j), (0, 1)), ((i + n, j + n), (-1, 0)),
                                   ((i, j + n), (0, -1))):
            ring.append((ci, cj))
            mid = (ci + di * n // 2, cj + dj * n // 2)
            if n > 1 and mid in corners:
                ring.append(mid)
        ids = [vertex(*p) for p in ring]
        if len(ids) == 4:
            a, b, c, d = ids
            if ((i // n) + (j // n)) % 2 == 0:
                triangles += [(a, b, c), (a, c, d)]
            else:
                triangles += [(a, b, d), (b, c, d)]
        else:
            middle = vertex(i + n // 2, j + n // 2)
            for k in range(len(ids)):
                triangles.append((middle, ids[k], ids[(k + 1) % len(ids)]))
    keys = np.array(list(vertices), dtype=float)
    s = keys[:, 0] * dx / unit
    w = keys[:, 1] * dy / unit
    s[keys[:, 0] == nx * unit] = length
    w[keys[:, 1] == ny * unit] = width
    return s, w, np.array(triangles, dtype=int)


# -- what the data resolve ---------------------------------------------------------------------------------------------
def resolved_sizes(inversion, smoothing):
    """The length (m) the data resolve around each node of `inversion`'s mesh, from the model resolution matrix.

    With smoothing weight `smoothing`, the resolution of a node's slip, `R_jj`, is about the share it has of the
    patch the data can tell apart, so that patch is `area_j / R_jj` and its side `sqrt(area_j / R_jj)`. The best
    resolved component counts."""
    from .inversion import regularization_blocks, shear_rows
    from .regularize import scale_smoothing

    smooth, _ = regularization_blocks(inversion, 1.0, 1.0, 0.0, ())
    smooth = scale_smoothing(smooth, smoothing, shear_rows(inversion, smooth))
    g = inversion.whiten(inversion.g)
    n = inversion.n_slip
    if inversion.n_ramp:
        q, _ = np.linalg.qr(inversion.whiten(inversion.ramp))
        g = g - q @ (q.T @ g)
    normal = g.T @ g
    penalty = (smooth[:, :n].T @ smooth[:, :n]).toarray()
    ridge = 1e-8 * max(float(np.trace(penalty)) / n, 1e-12)
    resolution = np.linalg.solve(normal + penalty + ridge * np.eye(n), normal)
    components = n // inversion.basis.n_basis
    diagonal = np.clip(np.diag(resolution), 0.0, 1.0).reshape(components, inversion.basis.n_basis)
    area = inversion.basis.lumped_areas() if inversion.basis.name == "node" else inversion.mesh.areas
    return np.sqrt(area / np.maximum(diagonal.max(axis=0), 1e-4))
