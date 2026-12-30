"""Best-fit curvilinear fault geometry: a non-linear inversion for how the fault goes down from its trace.

The surface trace fixes where the fault meets the ground (`slipsolve.discontinuity` finds or refines it from the
step in the displacement data). What is unknown is how it goes down from there. This module describes that by a
**dip field** ``dip(s, depth)`` -- how the dip varies along strike ``s`` and with depth -- and finds it together
with the slip:

- At a given geometry the slip is linear in the data. Slip and ramp are integrated out, leaving the geometry's
  marginal likelihood (`slipsolve.evidence.GeometryEvidence`, Fukahata & Wright 2008), so no smoothing weight has
  to be chosen before geometries can be compared.
- The dip field is a natural cubic spline on a few knots, with a smoothness prior on its gradient: a Gaussian of
  standard deviation `tau` (degrees) on how much the dip changes over one down-dip width. ``tau = 0`` is a fault
  of one dip. The prior penalises only variation, never the dip itself.
- **Curvature is added only if the data require it.** Candidates are fitted from a uniform dip upwards: curved
  only down dip (listric), only along strike (twisted, or segments of different dip), or both, each over a ladder
  of `tau`. Their evidences (Laplace's approximation) are compared. The uniform dip is kept unless the best curved
  fault beats it by 5 nats and by 3 per 100 data samples (a few percent less misfit); if it does, the smoothest
  curved fault within 5 nats of the best is chosen.
- **The trace is honored at the surface, and smoothness grows with depth**, as the data's resolution falls. The
  top of the fault is the trace itself, on elements as small as `top_edge_length`. Deeper levels follow the trace
  smoothed more (bends shorter than `trace_smoothing` times the depth are damped), on larger elements, and the
  prior on dip variation stiffens with depth (`depth_smoothing`).

The non-linear part is solved by trust-region steps on a linearised design: the derivative of the Green's
functions with respect to each node's position is taken by finite differences, kept current by Broyden updates,
and every step is checked against the exact design. Nodes move across the trace only, so the surface trace stays
where it is (unless `shift_sigma` lets it move, for a blind fault).

::

    from slipsolve import FaultTrace, GeometryInversion

    fit = GeometryInversion(trace, obs, max_depth=18e3, edge_length=5e3, ramp="linear").fit()
    print(fit.summary())
    fit.model                      # the slip on the fitted fault
    fit.dip(s=30e3, depth=8e3)     # degrees
"""

import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.linalg import block_diag
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve

from ._threads import imap_parallel, thread_count
from .basis import ElementBasis, NodeBasis
from .covariance import CovarianceModel, residual_noise
from .evidence import GeometryEvidence, smoothing_precision
from .frame import LocalFrame
from .greens import HalfSpaceTDE
from .inversion import (SlipInversion, assemble_design, obs_elevation, regularization_blocks, shear_rows,
                        source_distance)
from .layered_tde import LayeredTDE
from .layout import graded_layout
from .mesh import FaultMesh, _depth_levels
from .regularize import laplace_beltrami, ramp_columns
from .sampling import Observations
from .sampling import cell_points
from .trace import VERTICAL_TOL_DEG, FaultTrace, _arc_length

#: The ladder of smoothness priors tried for a curved fault: the dip change (degrees, one standard
#: deviation) expected over one down-dip width, at the surface.
DEFAULT_TAUS = (2.0, 5.0, 10.0, 20.0, 40.0)

#: Evidence (natural log) a curved fault must gain over a smoother one before the extra curvature is believed.
REQUIRED_GAIN = 5.0

#: And over a uniform dip, at least this much per data sample: a few percent less misfit. The evidence alone
#: trusts the model to a precision it does not have (the slip is piecewise linear, the crust uniform), and on a few
#: hundred samples such errors are worth ten nats or so of spurious curvature.
GAIN_PER_SAMPLE = 0.03

#: The same where the trace is known roughly only (`trace_sigma`). What is left of its error still looks like curvature:
#: flat simulated faults on traces drawn from the data gained up to 0.04 by it. Of four listric ones two gained 0.3 and
#: 0.8; the other two, bent less, gained no more than the flat ones and are reported flat.
GAIN_PER_SAMPLE_DRAWN = 0.08

#: The kinds of curvature tried. `listric`: the dip varies with depth only; `along-strike`: along strike
#: only; `both`: with both.
FAMILIES = ("listric", "along-strike", "both")

#: The range the dip may take, in degrees.
DIP_BOUNDS = (10.0, 170.0)

#: With a `reference` source (`GeometryInversion(reference=...)`), how much worse than distributed slip on a flat
#: fault it must fit before the data are taken to have structure that asks for curvature.
REFERENCE_MARGIN = 0.3

#: The smoothness of the curved fit whose residuals the noise model is estimated from.
PILOT_TAU = 10.0

#: With `trace_sigma`, how far apart (metres) along a trace its errors are independent: about as far as they are along
#: a line that `slipsolve.discontinuity` draws. And the most places at which they are looked for.
TRACE_SPACING, TRACE_KNOTS = 5e3, 20

#: How far (degrees) the best uniform dip must move under the noise found for it to count as another peak.
NEW_PEAK = 7.5

_GAUSS = np.polynomial.legendre.leggauss(6)
_DIP_CLIP = (2.0, 178.0)              # a spline may overshoot its knots; cot(dip) must stay finite


# -- the dip field -------------------------------------------------------------------------------------------------
def _cardinal(knots, x, nu=0):
    """The natural cubic spline's cardinal functions (or their `nu`-th derivative) at `x`: `(len(x), len(knots))`."""
    x = np.asarray(x, dtype=float).ravel()
    if knots.size == 1:
        return np.ones((x.size, 1)) if nu == 0 else np.zeros((x.size, 1))
    return CubicSpline(knots, np.eye(knots.size), axis=0, bc_type="natural")(x, nu)


def _gauss_intervals(edges):
    """Gauss points and weights on every interval of `edges`, `(intervals, points)` each."""
    x, w = _GAUSS
    half, middle = 0.5 * np.diff(edges)[:, None], 0.5 * (edges[:-1] + edges[1:])[:, None]
    return middle + half * x, half * w


def _gram(knots, extent, weight=None):
    """`(mass, stiffness)`: the integrals of `w N_i N_j` and `w N_i' N_j'` over `[0, extent]`."""
    edges = knots if knots.size > 1 else np.array([0.0, float(extent)])
    points, weights = (a.ravel() for a in _gauss_intervals(edges))
    if weight is not None:
        weights = weights * weight(points)
    n, dn = _cardinal(knots, points), _cardinal(knots, points, 1)
    return (n.T * weights) @ n, (dn.T * weights) @ dn


class DipField:
    """The dip over a fault, in degrees, as a smooth function of arc length `s` and depth, in metres.

    A tensor-product natural cubic spline: ``values[k, j]`` is the dip at depth ``depth_knots[k]`` and arc length
    ``s_knots[j]``; beyond the knots it holds its edge values. As everywhere in `slipsolve`, below 90 degrees the
    fault dips toward the trace's left-hand side, above 90 toward its right.
    """

    def __init__(self, s_knots, depth_knots, values):
        self.s_knots = np.atleast_1d(np.asarray(s_knots, dtype=float))
        self.depth_knots = np.atleast_1d(np.asarray(depth_knots, dtype=float))
        self.values = np.asarray(values, dtype=float).reshape(self.depth_knots.size, self.s_knots.size)

    def basis(self, s, depth):
        """`(points, knots)`: the weight of each knot value (`values.ravel()`) in the dip at each point."""
        s = np.clip(np.asarray(s, dtype=float).ravel(), self.s_knots[0], self.s_knots[-1])
        depth = np.clip(np.asarray(depth, dtype=float).ravel(), self.depth_knots[0], self.depth_knots[-1])
        return np.einsum("pk,pj->pkj", _cardinal(self.depth_knots, depth),
                         _cardinal(self.s_knots, s)).reshape(s.size, -1)

    def __call__(self, s, depth):
        s, depth = np.broadcast_arrays(np.asarray(s, dtype=float), np.asarray(depth, dtype=float))
        out = (self.basis(s, depth) @ self.values.ravel()).reshape(s.shape)
        return out if out.ndim else float(out)

    def __repr__(self):
        return (f"<DipField {self.s_knots.size} x {self.depth_knots.size} knots, "
                f"dip {self.values.min():.1f}..{self.values.max():.1f} deg>")


class _Offsets:
    """The offset ``h = B c + int_0^depth cot(dip(s, z)) dz`` of every node across the trace, and its derivative
    with respect to the dip knot values. `B c` is a sideways shift of the whole column below `s` (`sideways`, `(nodes,
    k)`). With a `pivot` `(depth, dip)`, the offset at that depth is that of a plane of that dip from the trace,
    whatever the dip field: ``h = pivot cot(pivot dip) + B c + int_pivot^depth cot(dip) dz``."""

    def __init__(self, s, depth, s_knots, depth_knots, sideways=None, pivot=None):
        s, depth = np.asarray(s, dtype=float), np.asarray(depth, dtype=float)
        at = 0.0 if pivot is None else float(pivot[0])
        deepest = max(float(depth.max()), at)
        inside = depth_knots[(depth_knots > 0) & (depth_knots < deepest)]
        edges = np.unique(np.concatenate([[0.0, at], np.unique(depth), inside]))
        points, weights = (a.ravel() for a in _gauss_intervals(edges))
        self.cd = _cardinal(depth_knots, np.clip(points, depth_knots[0], depth_knots[-1]))     # (points, nd)
        self.bs = _cardinal(s_knots, np.clip(s, s_knots[0], s_knots[-1]))                      # (nodes, ns)
        below = (points[:, None] < depth[None, :]).astype(float) - (points < at)[:, None]
        self.weights = below * weights[:, None]                                                 # (points, nodes)
        self.sideways = np.zeros((s.size, 0)) if sideways is None else np.asarray(sideways, dtype=float)
        self.constant = 0.0 if pivot is None else at / np.tan(np.radians(float(pivot[1])))

    def __call__(self, theta, c=None, jacobian=False):
        """`h` `(nodes,)` and, with `jacobian`, `dh/dtheta` `(nodes, knots)`."""
        nd, ns = self.cd.shape[1], self.bs.shape[1]
        dip = self.cd @ np.reshape(theta, (nd, ns)) @ self.bs.T                                # (points, nodes)
        radians = np.radians(np.clip(dip, *_DIP_CLIP))
        h = np.sum(self.weights / np.tan(radians), axis=0) + self.constant
        if c is not None:                                                # a constant shift, or coefficients
            c = np.asarray(c, dtype=float)
            h = h + (c if c.ndim == 0 else self.sideways @ c)
        if not jacobian:
            return h
        inside = (dip > _DIP_CLIP[0]) & (dip < _DIP_CLIP[1])
        slope = np.where(inside, -np.radians(1.0) / np.sin(radians) ** 2, 0.0) * self.weights
        jac = (slope.T @ self.cd)[:, :, None] * self.bs[:, None, :]
        return h, jac.reshape(h.size, nd * ns)


# -- the fault mesh at a geometry ----------------------------------------------------------------------------------
def _smoothed_trace(x, y, s, cutoff):
    """The trace `(s, x, y)` with its wiggles shorter than about `cutoff` metres damped; large bends are kept.

    Whittaker smoothing with a third-difference penalty, which leaves parabolas untouched, parameterised by the
    original arc length. With `cutoff` zero (the surface) the trace is returned as it is.
    """
    length = float(s[-1])
    step = max(cutoff / 60.0, length / 2000.0, 20.0)
    n = max(int(np.ceil(length / step)) + 1, 8)
    if cutoff <= 2.0 * step:
        return s, x, y
    grid = np.linspace(0.0, length, n)
    step = grid[1] - grid[0]
    weight = (cutoff / (2.0 * np.pi * step)) ** 6                # a wiggle of wavelength `cutoff` is halved
    third = sp.diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(n - 3, n), format="csc")
    matrix = sp.identity(n, format="csc") + weight * (third.T @ third)
    out = []
    for values in (np.interp(grid, s, x), np.interp(grid, s, y)):
        trend = np.polynomial.Polynomial.fit(grid, values, 2)(grid)
        residual = values - trend
        out.append(trend + (spsolve(matrix, residual) if np.abs(residual).max() > 1e-6 else residual))
    return grid, out[0], out[1]


def _left_normals(x, y):
    """Unit left-hand normals along a polyline."""
    dx, dy = np.gradient(x), np.gradient(y)
    norm = np.hypot(dx, dy)
    norm[norm == 0] = 1.0
    return -dy / norm, dx / norm


class _FaultShape:
    """Where the fault mesh's nodes sit before any dip is applied, and the direction each moves in.

    A graded layout in (arc length, depth), finer near the surface and coarser at depth. Each depth level's nodes
    are on the trace smoothed for that depth, so the top of the fault follows the trace exactly and deeper parts
    follow it more smoothly. A node's offset from there, `h`, is along the smoothed trace's left-hand normal.
    """

    def __init__(self, trace, frame, depths, top_edge_length, edge_length, trace_smoothing):
        self.trace, self.frame = trace, frame
        # To the centimetre, these and the length: a regular grid of nodes can be triangulated with either diagonal,
        # and round-off in them (from a source found by search, say) would otherwise choose, so that the mesh changed
        # from run to run.
        self.depths = np.round(np.asarray(depths, dtype=float), 2)
        self.top_edge_length, self.edge_length = round(float(top_edge_length), 2), round(float(edge_length), 2)
        self.trace_smoothing = float(trace_smoothing)
        x, y = trace.to_local(frame)
        s = _arc_length(x, y)
        self.length = round(float(s[-1]), 2)

        top = self.depths[0]
        reach = max(0.5 * (self.depths[-1] - top), 1.0)

        def spacing(z):               # from `top_edge_length` at the top to `edge_length` from mid-depth down
            return self.top_edge_length + (self.edge_length - self.top_edge_length) * min((z - top) / reach, 1.0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # rows are refined to keep them within 2:1
            layout = graded_layout(self.length, self.depths, along_spacing=spacing)
        self.params, self.triangles = layout.params, layout.triangles
        self.s, self.z = self.params[:, 0].copy(), -self.params[:, 1]

        sg_fine = np.linspace(0.0, self.length, 2001)

        def smoothed(cutoff):
            sg, xg, yg = _smoothed_trace(x, y, s, cutoff)
            return np.interp(sg_fine, sg, xg), np.interp(sg_fine, sg, yg)

        def normals(cutoff, at):
            nx, ny = _left_normals(*smoothed(cutoff))
            n = np.column_stack([np.interp(self.s[at], sg_fine, nx), np.interp(self.s[at], sg_fine, ny)])
            return n / np.linalg.norm(n, axis=1, keepdims=True)

        self.base = np.empty((self.s.size, 2))
        local = np.empty((self.s.size, 2))
        for depth in np.unique(self.z):
            at = self.z == depth
            cutoff = self.trace_smoothing * depth
            sg, xg, yg = _smoothed_trace(x, y, s, cutoff)
            self.base[at] = np.column_stack([np.interp(self.s[at], sg, xg), np.interp(self.s[at], sg, yg)])
            local[at] = normals(max(cutoff, 1000.0), at)
        # A node moves along a direction taken from the large-scale shape of the trace alone: these stay nearly
        # parallel across its wiggles, so a dipping surface does not fold over itself at depth.
        self.normals = normals(4.0 * self.depths[-1], slice(None))
        self.facing = local[self.triangles].sum(axis=1)     # which way each element's normal must point

    def mesh(self, h):
        """The `FaultMesh` with its nodes offset by `h` `(nodes,)`; raises `ValueError` if the surface folds."""
        nodes = np.column_stack([self.base + h[:, None] * self.normals, -self.z])
        nodes = _clear_near_vertical(nodes, self.triangles)
        attrs = {"kind": "curved", "max_depth": float(self.depths[-1]), "top_depth": float(self.depths[0]),
                 "edge_length": self.edge_length, "top_edge_length": self.top_edge_length,
                 "trace_length": self.length, "trace_name": self.trace.name,
                 "trace_smoothing": self.trace_smoothing}
        mesh = FaultMesh(nodes, self.triangles, self.params.copy(), frame=self.frame, attrs=attrs)
        if np.any(np.einsum("ij,ij->i", mesh.normals[:, :2], self.facing) <= 0):
            raise ValueError("the fault surface folds over itself at this dip")
        return mesh


# The closed-form triangular dislocation loses all accuracy when an element's edge is almost, but not exactly,
# vertical: it is off by factors of millions from about 5e-7 degrees to 1e-4, and still visibly at 1e-3 (see
# `slipsolve.trace.VERTICAL_TOL_DEG`). Exactly vertical is fine. A trace smoothed by slightly different amounts at
# successive depths produces such edges, so they are made exactly vertical, which moves a node by at most 2 m per
# 10 km of depth. The lower limit only skips edges that are vertical but for round-off.
_BAND = np.radians([1e-8, VERTICAL_TOL_DEG])
_SIDES = ((0, 1), (1, 2), (2, 0))


def _in_band(a, b):
    """Whether the edges from points `a` to points `b`, `(n, 3)`, are nearly but not exactly vertical."""
    d = b - a
    angle = np.arctan2(np.hypot(d[:, 0], d[:, 1]), np.abs(d[:, 2]))
    return (angle > _BAND[0]) & (angle < _BAND[1])


def _clear_near_vertical(nodes, triangles):
    """`nodes` with the deeper end of every nearly vertical edge moved exactly below the shallower one."""
    edges = np.unique(np.sort(np.vstack([triangles[:, side] for side in _SIDES]), axis=1), axis=0)
    swap = nodes[edges[:, 0], 2] < nodes[edges[:, 1], 2]
    edges[swap] = edges[swap, ::-1]                                  # (shallower, deeper)
    edges = edges[np.argsort(-nodes[edges[:, 0], 2], kind="stable")]     # work downward
    nodes = np.array(nodes, dtype=float)
    for _ in range(5):
        bad = edges[_in_band(nodes[edges[:, 0]], nodes[edges[:, 1]])]
        if not len(bad):
            break
        for top, bottom in bad:
            nodes[bottom, :2] = nodes[top, :2]
    return nodes


def _snap_elements(vertices):
    """Triangles `(n, 3, 3)` with no nearly vertical edge, each treated on its own for its Green's functions."""
    out = vertices
    for _ in range(3):
        for i, j in _SIDES:
            bad = np.flatnonzero(_in_band(out[:, i], out[:, j]))
            if bad.size:
                out = np.array(out, dtype=float)
                top = np.where(out[bad, i, 2] >= out[bad, j, 2], i, j)
                out[bad, i + j - top, :2] = out[bad, top, :2]
    return out


# -- Green's functions for bare triangles ----------------------------------------------------------------------------
class _Triangles:
    """Stand-in for a mesh: a set of triangles, for element Green's functions."""

    def __init__(self, vertices):
        self.vertices = vertices
        self.n_elements = len(vertices)

    def lowered(self, depth):
        moved = self.vertices.copy()
        moved[:, :, 2] -= depth
        return _Triangles(moved)


def _element_design(engine, vertices, points, elevation, components, quadrature=None):
    mesh = _Triangles(_snap_elements(vertices))
    basis = ElementBasis(mesh)
    basis.n_components = components
    return assemble_design(engine, mesh, basis, points, elevation=elevation, quadrature=quadrature)


_WORKER = {}


def _start_worker(engine, points, elevation, components, quadrature=None):
    _WORKER.update(engine=engine, points=points, elevation=elevation, components=components, quadrature=quadrature)


def _worker_design(vertices):
    return _element_design(_WORKER["engine"], vertices, _WORKER["points"], _WORKER["elevation"],
                           _WORKER["components"], _WORKER["quadrature"])


class _Assembler:
    """Element design matrices for sets of triangles: spread over `workers` processes if more than one is asked for,
    and otherwise (with `workers` None) over threads for `HalfSpaceTDE`, whose array arithmetic releases the GIL."""

    def __init__(self, engine, points, elevation, components, workers=None, quadrature=None):
        self.args = (engine, points, elevation, components, quadrature)
        self.components = components
        self.workers = 1 if workers is None else int(workers)
        self.threads = min(thread_count(), 8) if workers is None and isinstance(engine, HalfSpaceTDE) else 1
        self.pool = None
        self.count = 0

    def __call__(self, sets):
        self.count += len(sets)
        engine, points, elevation, c, quadrature = self.args
        width = max(self.workers, self.threads)
        if width <= 1:
            return [_element_design(engine, v, points, elevation, c, quadrature) for v in sets]
        if self.pool is None:
            if self.workers > 1:
                from concurrent.futures import ProcessPoolExecutor
                from multiprocessing import get_context

                self.pool = ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"),
                                                initializer=_start_worker, initargs=self.args)
            else:
                self.pool = ThreadPoolExecutor(self.threads)
        parts = max(1, int(np.ceil(width / len(sets))))
        chunks = [(i, at) for i, v in enumerate(sets) for at in np.array_split(np.arange(len(v)), parts) if at.size]
        design = (_worker_design if self.workers > 1
                  else lambda v: _element_design(engine, v, points, elevation, c, quadrature))
        results = self.pool.map(design, [sets[i][at] for i, at in chunks])
        out = [np.zeros((np.size(points[0]), c * len(v))) for v in sets]
        for (i, at), g in zip(chunks, results):
            for k in range(c):
                out[i][:, k * len(sets[i]) + at] = g[:, k * at.size:(k + 1) * at.size]
        return out

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None


# -- the evidence of a design ----------------------------------------------------------------------------------------
def _slip_prior(mesh, ratios, sides, components, shear):
    """`(q, free)` of the smoothing prior, without the shear parameters when there are none."""
    operator = laplace_beltrami(mesh, ratios[0], ratios[1], ts_ratio=ratios[2] if components == 3 else None)
    q, free = smoothing_precision(mesh, sides=sides, operator=operator)
    if not shear:
        keep = free >= 2 * mesh.n_nodes
        q, free = q[np.ix_(keep, keep)], free[keep]
    return q, free


class _Scorer:
    """The evidence of element design matrices under one slip prior and one noise model.

    With `others`, `(design, precision)` of faults that stay where they are, their slip is free too, and integrated
    out beside this fault's."""

    def __init__(self, obs, mesh, covariance, ramp, sides, ratios, components, shear, others=None):
        q, free = _slip_prior(mesh, ratios, sides, components, shear)
        projection = NodeBasis(mesh).projection()
        self.to_nodes = sp.block_diag([projection] * components, format="csc")[:, free].tocsr()
        self.columns, _ = ramp_columns(obs, ramp)
        self.own = free.size                                 # the first columns of a design are this fault's
        self.beside = np.zeros((obs.ds.sizes["obs"], 0)) if others is None else np.asarray(others[0], dtype=float)
        if others is not None:
            q = block_diag(q, others[1])
        self.ev = GeometryEvidence(obs, q, np.arange(q.shape[0]), self.columns, covariance=covariance)
        self.beside_white = self.white(self.beside)
        self.data = np.asarray(obs.ds["los"].values, dtype=float)
        self.dh, self.s0 = self.ev.prepare(self.data)
        self.covariance = covariance

    def white(self, g):
        """An element design whitened and cleared of the ramp's column space."""
        return self.ev.project(self.ev.whiten(g))

    def nodal(self, a):
        """The free nodal columns of an element design."""
        return np.asarray((self.to_nodes.T @ a.T).T)

    def decompose(self, a):
        """The evidence's decomposition of a whitened element design, the other faults' beside it."""
        design = self.nodal(a)
        return self.ev.decompose_whitened(np.hstack([design, self.beside_white]) if self.beside.shape[1] else design)

    def evaluate(self, a):
        """`(log_evidence, dec)` of a whitened element design."""
        dec = self.decompose(a)
        return float(self.ev.score(dec, self.dh, self.s0)["log_evidence"][0]), dec

    def misfit(self, a):
        """The squared whitened misfit of a whitened element design at its posterior-mean slip and best ramp."""
        dec = self.decompose(a)
        alpha2 = self.ev.score(dec, self.dh, self.s0)["alpha2"]
        r = self.dh[:, 0] - dec["gh"] @ self.ev.posterior_mean(dec, self.dh, alpha2)[:, 0]
        return float(r @ r)

    def misfit_of(self, predicted):
        """The squared whitened misfit of the displacements `predicted` at the samples, with the best ramp."""
        return float(self.ev.prepare(self.data - predicted)[1][0])

    def _slip(self, g):
        """The posterior-mean slip of element design `g`: this fault's, then the others'."""
        dec = self.decompose(self.white(g))
        return self.ev.posterior_mean(dec, self.dh, self.ev.score(dec, self.dh, self.s0)["alpha2"])[:, 0]

    def of_others(self, g):
        """What the other faults' slip adds at the samples, with this fault's element design `g`."""
        return self.beside @ self._slip(g)[self.own:]

    def residual(self, g):
        """Data minus the posterior-mean slip and best ramp of element design `g`, unwhitened."""
        slip = self._slip(g)
        r = self.data - self.nodal(g) @ slip[:self.own] - self.beside @ slip[self.own:]
        ramp = self.ev.ramp_coefficients(r)
        if ramp.size:
            r = r - self.columns @ ramp[:, 0]
        return r


class _Linear:
    """A design linearised in the node offsets about `h`: `g(h') = g + sum_k d[k] * (h' - h)[vertex k]`."""

    def __init__(self, mesh, g, h, d):
        self.mesh, self.g, self.h, self.d = mesh, g, h, d
        self.updates = 0
        self._white = None

    def copy(self):
        return _Linear(self.mesh, self.g, self.h, [d.copy() for d in self.d])

    def whitened(self, scorer):
        if self._white is None or self._white[0] is not scorer:
            self._white = (scorer, scorer.white(self.g), [scorer.white(d) for d in self.d])
        return self._white[1], self._white[2]

    def update(self, mesh, g, h, triangles, components, move):
        """Broyden's update from the exact design `g` at offsets `h`; with `move`, linearise about that point."""
        delta = (h - self.h)[triangles]                                  # (elements, 3)
        norm = np.einsum("ek,ek->e", delta, delta)
        usable = norm > 1.0
        if usable.any():
            per_column = np.tile(delta, (components, 1))
            residual = g - self.g - sum(d * per_column[None, :, k] for k, d in enumerate(self.d))
            scale = np.tile(np.where(usable, 1.0 / np.maximum(norm, 1.0), 0.0), components)
            for k, d in enumerate(self.d):
                d += residual * (per_column[:, k] * scale)[None, :]
            self.updates += 1
        if move:
            self.mesh, self.g, self.h = mesh, g, h
        self._white = None


class _Candidate:
    """One parameterisation and smoothness prior: dip knot values `theta = z @ phi[:m]`, then the sideways offset
    coefficients `c = zc @ phi[m:]`, with a Gaussian prior of `precision` about `mean`."""

    def __init__(self, family, tau_s, tau_d, z, precision, zc, mean, scale, bound):
        self.family, self.tau_s, self.tau_d = family, float(tau_s), float(tau_d)
        self.z, self.precision, self.zc, self.mean = z, precision, zc, mean
        self.m = z.shape[1]                                   # dip coordinates; the rest is the offset
        self.scale, self.bound = scale, bound                 # of each offset coordinate: a trust unit and a limit

    def split(self, phi):
        return self.z @ phi[:self.m], self.zc @ phi[self.m:]

    def start(self, theta, c):
        phi = np.linalg.lstsq(self.z, theta, rcond=None)[0]
        return np.append(phi, np.linalg.lstsq(self.zc, c, rcond=None)[0]) if self.zc.shape[1] else phi

    def penalty(self, phi):
        d = phi - self.mean
        return 0.5 * d @ self.precision @ d


class GeometryInversion:
    """Find the fault geometry, as a dip field below a mapped trace, that the data support.

    Args:
        trace: The fault's surface trace (`slipsolve.trace.FaultTrace`), best refined from the data with
            `slipsolve.discontinuity.refine_trace`. For a blind fault, the trace of its up-dip projection, with
            `top_depth` and, if its position is uncertain, `shift_sigma`.
        obs: The `slipsolve.sampling.Observations`, best sampled with the same trace.
        frame: The local frame; by default the observations' own.
        max_depth, top_depth: The fault's depth range, in metres. The geometry search does not change it.
        edge_length: Along-strike element length at depth, in metres, of the mesh used to find the geometry. Each
            step of the search assembles the Green's functions for every element and sample, so a mesh somewhat
            coarser than the one used for slip (`fit(slip_edge_length=...)`) saves much time.
        top_edge_length: Along-strike element length at the top, in metres; the elements grow to `edge_length` by
            mid-depth. By default `edge_length / 2.5`.
        down_dip_levels, bias_w, depths: The depth levels, as `FaultMesh.curved` takes them; `bias_w` above 1 makes
            them finer near the top.
        engine: `HalfSpaceTDE` (default) or `LayeredTDE`.
        ramp: Nuisance terms per track, as `SlipInversion` takes them.
        shear, tensile, ts_ratio: Which dislocations are solved for. `tensile=True` adds opening, as
            `SlipInversion` does; `shear=False` with it solves for opening alone, for a dike or sill.
        ss_ratio, ds_ratio: Relative smoothing of strike and dip slip in the slip prior.
        sides: Edges where slip is held at zero.
        covariance: The data noise. `"auto"` (default) estimates a correlated-noise model per track from the
            fit's residuals (`slipsolve.covariance.fit_reml`); correlated InSAR noise treated as independent
            makes curvature look far better supported than it is. A `CovarianceModel` or `{track: model}` uses
            yours; `None` takes independent noise with the samples' weights.
        first_noise: With `covariance="auto"`, the noise to take until the fit's residuals give it: a `CovarianceModel`
            or `{track: model}`, as `RectangleFit.noise` of a simpler source. By default independent noise with the
            samples' weights, which can pull the first fit, and so the noise taken from it, far off.
        knots: `(along strike, in depth)` knots of the dip field. By default one along strike per two down-dip
            widths of trace (2 to 8) and 4 in depth. The smoothness prior, not the knot count, limits curvature.
        trace_smoothing: How much smoother than the trace the fault is at depth: at depth `z`, bends of the trace
            shorter than about `trace_smoothing * z` are damped. 0 carries every bend of the trace to the bottom.
        depth_smoothing: How much the prior on dip variation stiffens with depth: the variation expected at the
            bottom is `1 / (1 + depth_smoothing)` of that at the surface. 0 treats all depths alike.
        dip_bounds: The least and greatest dip allowed, in degrees.
        shift_sigma: If given, the fault may move sideways from the trace by a constant offset, with a Gaussian
            prior of this standard deviation in metres.
        tilt_sigma: If given (with `shift_sigma`), the fault's strike may also differ from the trace's, with a
            Gaussian prior of this standard deviation in degrees.
        bend: With `shift_sigma` and `tilt_sigma`, let the curved candidates that vary along strike also bend the
            fault in map view, the strike changing by about `tau` degrees over one down-dip width. For a trace that was
            inferred rather than observed.
        trace_sigma: If given (without `shift_sigma`), the trace is itself known to so many metres only, a standard
            deviation that is independent every 5 km along it, and the fault moves sideways with it. The flat fault
            may use that as the curved ones do, so a bend is not taken for what is the trace's error. For a trace
            drawn from the data. With boundary elements (`slipsolve.topography.TopographyTDE`), which are built to the
            trace, the fault stays on it, and only the evidence asked of a bend is raised.
        dip_prior: `(mean, standard deviation)` in degrees of a Gaussian prior on the fault's average dip, as from
            `slipsolve.rectangle.RectangleInversion`. By default the average dip is unconstrained.
        pivot: `(depth, dip)`: whatever the dip field, the fault at this depth stays where a plane of this dip from
            the trace would be (plus any shift), so the dip turns the fault about that depth and not about the trace.
            For a blind fault, the depth of its centre.
        reference: Displacements at the samples of a simpler, flat source, as `RectangleFit.predict(obs)` gives for
            the best rectangle. Curvature is then added only if the data have structure that source misses: its
            misfit must exceed that of distributed slip on a flat fault by 30%. An evidence gain without that comes
            from the limits of the slip mesh and the noise model.
        others: `(design, precision)` of other faults that stay where they are: the nodal design matrix of the slip
            free on them, and its smoothing prior (`slipsolve.joint.beside`). That slip is integrated out beside this
            fault's, so this geometry is judged on what the faults explain together. `obs` is then all the data, and
            what the others add is taken from it only for the final slip.
        workers: Processes for the Green's functions. A script that uses more than one must guard its entry
            point with ``if __name__ == "__main__":``.
    """

    def __init__(self, trace, obs, frame=None, *, max_depth=20e3, top_depth=0.0, edge_length=5e3,
                 top_edge_length=None, down_dip_levels=5, bias_w=1.3, depths=None, engine=None, ramp="none",
                 shear=True, tensile=False, ts_ratio=1.0, ss_ratio=1.0, ds_ratio=1.0,
                 sides=("bottom", "left", "right"), covariance="auto", knots=None, trace_smoothing=2.0,
                 depth_smoothing=1.0, dip_bounds=DIP_BOUNDS, shift_sigma=None, workers=None, tilt_sigma=None,
                 bend=False, trace_sigma=None, dip_prior=None, pivot=None, reference=None, others=None,
                 first_noise=None):
        engine = HalfSpaceTDE() if engine is None else engine
        if not isinstance(engine, (HalfSpaceTDE, LayeredTDE)):
            raise ValueError("the geometry search moves bare triangles about, which HalfSpaceTDE and LayeredTDE "
                             f"compute; got {type(engine).__name__}")
        if not (shear or tensile):
            raise ValueError("shear=False leaves nothing to solve for without tensile=True")
        stored = obs.ds.attrs.get("frame")
        if frame is None:
            frame = LocalFrame.from_dict(stored) if stored is not None else trace.local_frame()
        elif stored is not None:
            frame.require_match(stored, "Observations")
        self.trace, self.obs, self.frame, self.engine = trace, obs, frame, engine
        self.bias_w = float(bias_w)
        if depths is None:
            depths = _depth_levels(float(top_depth), float(max_depth), down_dip_levels, self.bias_w)
        self.depths = np.asarray(depths, dtype=float)
        if self.depths.size < 2 or np.any(np.diff(self.depths) <= 0) or self.depths[0] < 0:
            raise ValueError("depths must be increasing, from a non-negative top")
        top_edge_length = edge_length / 2.5 if top_edge_length is None else top_edge_length
        if not 0 < top_edge_length <= edge_length:
            raise ValueError("top_edge_length must be positive and no longer than edge_length")
        if trace_smoothing < 0 or depth_smoothing < 0:
            raise ValueError("trace_smoothing and depth_smoothing cannot be negative")
        self.shape = _FaultShape(trace, frame, self.depths, top_edge_length, edge_length, trace_smoothing)
        self.ramp, self.shear, self.tensile, self.sides = ramp, bool(shear), bool(tensile), tuple(sides)
        self.ratios = (float(ss_ratio), float(ds_ratio), float(ts_ratio))
        self.components = 3 if self.tensile else 2
        if not (covariance is None or isinstance(covariance, (CovarianceModel, dict))
                or (isinstance(covariance, str) and covariance in ("auto", "weights"))):
            raise ValueError(f"covariance must be 'auto', None, a CovarianceModel or a mapping; got {covariance!r}")
        self.covariance, self.first_noise = covariance, first_noise
        self.dip_bounds = (float(dip_bounds[0]), float(dip_bounds[1]))
        if not 0 < self.dip_bounds[0] < self.dip_bounds[1] < 180:
            raise ValueError(f"dip_bounds must lie within (0, 180), got {dip_bounds}")
        self.shift_sigma = None if shift_sigma is None else float(shift_sigma)
        self.tilt_sigma = None if tilt_sigma is None else float(tilt_sigma)
        self.bend = bool(bend)
        if (self.tilt_sigma is not None or self.bend) and self.shift_sigma is None:
            raise ValueError("tilt_sigma and bend need shift_sigma")
        if self.bend and self.tilt_sigma is None:
            raise ValueError("bend needs tilt_sigma")
        self.trace_sigma = None if trace_sigma is None else float(trace_sigma)
        if self.trace_sigma is not None and self.shift_sigma is not None:
            raise ValueError("give trace_sigma or shift_sigma, not both")
        self.leaves_trace = self.trace_sigma is not None and not getattr(engine, "own_surface", False)
        for name in ("shift_sigma", "tilt_sigma", "trace_sigma"):
            if getattr(self, name) is not None and not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        self.dip_prior = None if dip_prior is None else (float(dip_prior[0]), float(dip_prior[1]))
        if self.dip_prior is not None and not (0 < self.dip_prior[0] < 180 and self.dip_prior[1] > 0):
            raise ValueError("dip_prior is (mean, standard deviation) in degrees, the mean within (0, 180)")
        self.pivot = None if pivot is None else (float(pivot[0]), float(pivot[1]))
        if self.pivot is not None and not (self.pivot[0] >= 0 and 0 < self.pivot[1] < 180):
            raise ValueError("pivot is (depth, dip): a depth of zero or more and a dip within (0, 180)")
        self.workers = workers
        self.reference = None if reference is None else np.asarray(reference, dtype=float)
        if self.reference is not None and self.reference.shape != (obs.ds.sizes["obs"],):
            raise ValueError(f"reference must give one displacement per sample ({obs.ds.sizes['obs']})")
        self.others = others
        if others is not None:
            design, precision = (np.asarray(part, dtype=float) for part in others)
            if design.ndim != 2 or design.shape[0] != obs.ds.sizes["obs"] or precision.shape != (design.shape[1],) * 2:
                raise ValueError(f"others is (design, precision): {obs.ds.sizes['obs']} rows by the parameters of the "
                                 f"other faults, and their square precision; got {design.shape} and {precision.shape}")
            self.others = design, precision

        length, width = self.shape.length, float(self.depths[-1])
        if knots is None:
            knots = (int(np.clip(round(length / (2.0 * width)) + 1, 2, 8)), int(min(4, max(2, self.depths.size))))
        self.s_knots = (np.linspace(0.0, length, int(knots[0])) if knots[0] > 1 else np.array([0.5 * length]))
        self.depth_knots = (np.linspace(0.0, width, int(knots[1])) if knots[1] > 1 else np.array([0.5 * width]))
        # mean squared dip change over one down-dip width, along strike and down dip, as quadratic forms: plain,
        # to report, and weighted toward depth, for the prior
        mass_s, stiff_s = _gram(self.s_knots, length)
        mass_d, stiff_d = _gram(self.depth_knots, width)
        self.roughness = (np.kron(mass_d, stiff_s) + np.kron(stiff_d, mass_s)) * width / length
        stiffen = float(depth_smoothing)
        mass_w, stiff_w = _gram(self.depth_knots, width, weight=lambda z: (1.0 + stiffen * z / width) ** 2)
        self.prior_s = np.kron(mass_w, stiff_s) * width / length
        self.prior_d = np.kron(stiff_w, mass_s) * width / length
        # the weight of each knot in the average dip
        self.average = np.kron(mass_d.sum(axis=1), mass_s.sum(axis=1)) / (length * width)
        self._offset_terms(length, width)
        self.offsets = _Offsets(self.shape.s, self.shape.z, self.s_knots, self.depth_knots,
                                self.sideways(self.shape.s, self.shape.z), self.pivot)

    def _offset_terms(self, length, width):
        """The sideways offset: its basis along strike, the prior on its mean and its slope, and on its bending."""
        self.bend_knots = None
        if self.leaves_trace:
            n = int(np.clip(round(length / TRACE_SPACING) + 1, 2, TRACE_KNOTS))
            self.bend_knots = np.linspace(0.0, length, n)
            self.offset_prior, self.bending = np.eye(n) / self.trace_sigma ** 2, np.zeros((n, n))
            return
        if self.shift_sigma is None:
            self.offset_prior, self.bending = np.zeros((0, 0)), np.zeros((0, 0))
            return
        if self.tilt_sigma is None:
            self.offset_prior, self.bending = np.array([[self.shift_sigma ** -2]]), np.zeros((1, 1))
            return
        slope = np.radians(self.tilt_sigma)
        if not self.bend:                                     # c = (shift, slope about the middle)
            self.offset_prior = np.diag([self.shift_sigma ** -2, slope ** -2])
            self.bending = np.zeros((2, 2))
            return
        self.bend_knots = np.linspace(0.0, length, int(np.clip(round(length / width) + 2, 4, 8)))
        points, weights = (a.ravel() for a in _gauss_intervals(self.bend_knots))
        n = _cardinal(self.bend_knots, points)
        mean = weights @ n / length
        x = points - 0.5 * length
        trend = (weights * x) @ n / (weights @ (x * x))
        self.offset_prior = np.outer(mean, mean) / self.shift_sigma ** 2 + np.outer(trend, trend) / slope ** 2
        bend = _cardinal(self.bend_knots, points, 2)
        self.bending = (bend.T * weights) @ bend * width ** 2 / length   # strike change over a width, radians^2

    def sideways(self, s, depth=0.0):
        """The basis `(len(s), k)` of the sideways offset at arc lengths `s` along the trace. An error of the trace
        (`trace_sigma`) is smoothed with `depth` as the trace itself is."""
        s = np.asarray(s, dtype=float)
        if self.leaves_trace:
            depth = np.broadcast_to(np.asarray(depth, dtype=float), s.shape)
            fine = np.linspace(0.0, self.bend_knots[-1], 1001)
            basis = _cardinal(self.bend_knots, fine)
            out = np.empty((s.size, basis.shape[1]))
            for z in np.unique(depth):
                at = depth == z
                for j, values in enumerate(basis.T):
                    grid, smooth, _ = _smoothed_trace(values, 0.0 * fine, fine, self.shape.trace_smoothing * z)
                    out[at, j] = np.interp(s[at], grid, smooth)
            return out
        if self.bend_knots is not None:
            return _cardinal(self.bend_knots, np.clip(s, self.bend_knots[0], self.bend_knots[-1]))
        if self.shift_sigma is None:
            return np.zeros((s.size, 0))
        if self.tilt_sigma is None:
            return np.ones((s.size, 1))
        return np.column_stack([np.ones(s.size), s - 0.5 * self.shape.length])

    # -- candidates -------------------------------------------------------------------------------------------------
    def _candidate(self, family, tau):
        ns, nd = self.s_knots.size, self.depth_knots.size
        if family == "planar":
            z, tau_s, tau_d = np.ones((ns * nd, 1)), 0.0, 0.0
        elif family == "listric":
            z, tau_s, tau_d = np.kron(np.eye(nd), np.ones((ns, 1))), 0.0, tau
        elif family == "along-strike":
            z, tau_s, tau_d = np.kron(np.ones((nd, 1)), np.eye(ns)), tau, 0.0
        elif family == "both":
            z, tau_s, tau_d = np.eye(ns * nd), tau, tau
        else:
            raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
        precision = np.zeros((z.shape[1],) * 2)
        if tau_s > 0:
            precision += z.T @ self.prior_s @ z / tau_s ** 2
        if tau_d > 0:
            precision += z.T @ self.prior_d @ z / tau_d ** 2
        if self.dip_prior is not None:
            w = z.T @ self.average
            precision += np.outer(w, w) / self.dip_prior[1] ** 2
        # the offset: the straight part (shift and slope) for every family, bending for those that vary along strike
        zc, scale, bound, stiffness = self._offset_family(family, tau)
        precision = block_diag(precision, zc.T @ self.offset_prior @ zc + stiffness)
        mean = np.zeros(precision.shape[0])
        if self.dip_prior is not None:
            mean[:z.shape[1]] = np.linalg.lstsq(z, np.full(ns * nd, self.dip_prior[0]), rcond=None)[0]
        return _Candidate(family, tau_s, tau_d, z, precision, zc, mean, scale, bound)

    def _offset_family(self, family, tau):
        """`(zc, scale, bound, bending precision)` of one candidate's offset coordinates."""
        shift_unit = np.radians(1.0) * self.depths[-1]             # a trust radius of one degree of dip at depth
        if self.leaves_trace:
            n = self.bend_knots.size
            return np.eye(n), np.full(n, shift_unit), np.full(n, 3.0 * self.trace_sigma), np.zeros((n, n))
        if self.shift_sigma is None:
            empty = np.zeros(0)
            return np.zeros((0, 0)), empty, empty, np.zeros((0, 0))
        if self.tilt_sigma is None:
            return np.ones((1, 1)), np.array([shift_unit]), np.array([5.0 * self.shift_sigma]), np.zeros((1, 1))
        slope = np.radians(self.tilt_sigma)
        straight_scale = np.array([shift_unit, np.radians(1.0)])
        straight_bound = np.array([5.0 * self.shift_sigma, 5.0 * slope])
        if not self.bend:
            return np.eye(2), straight_scale, straight_bound, np.zeros((2, 2))
        k = self.bend_knots.size
        if family in ("along-strike", "both"):
            bound = 5.0 * self.shift_sigma + 5.0 * slope * 0.5 * self.shape.length
            return (np.eye(k), np.full(k, shift_unit), np.full(k, bound),
                    self.bending / np.radians(tau) ** 2)
        zc = np.column_stack([np.ones(k), self.bend_knots - 0.5 * self.shape.length])
        return zc, straight_scale, straight_bound, np.zeros((2, 2))

    # -- the linearised problem -------------------------------------------------------------------------------------
    def _heights(self, candidate, phi, jacobian=False):
        theta, c = candidate.split(phi)
        return self.offsets(theta, c, jacobian=jacobian)

    def _exact(self, candidate, phi):
        """`(mesh, g, h)` at `phi`: the mesh, its element design and its node offsets."""
        h = self._heights(candidate, phi)
        mesh = self.shape.mesh(h)
        return mesh, self._assemble([mesh.vertices])[0], h

    def _linearise(self, mesh, g, h):
        """Finite differences of the element design with respect to each vertex's offset."""
        step = max(5.0, 1e-3 * self.shape.edge_length)
        vertices = np.asarray(mesh.vertices, dtype=float)
        moved = []
        for k in range(3):
            v = vertices.copy()
            v[:, k, :2] += step * self.shape.normals[mesh.triangles[:, k]]
            moved.append(v)
        return _Linear(mesh, g, h, [(gk - g) / step for gk in self._assemble(moved)])

    def _value(self, candidate, phi, lin, scorer, gradient=True):
        """`(F, L, dL/dphi)` on the linearised design: `F = L - phi' P phi / 2` is the log posterior."""
        if gradient:
            h, jac = self._heights(candidate, phi, jacobian=True)
        else:
            h = self._heights(candidate, phi)
        a0, ad = lin.whitened(scorer)
        triangles, c = lin.mesh.triangles, self.components
        delta = (h - lin.h)[triangles]
        a = a0.copy()
        for k in range(3):
            column = np.tile(delta[:, k], c)
            if np.any(column):
                a += ad[k] * column[None, :]
        value, dec = scorer.evaluate(a)
        posterior = value - candidate.penalty(phi)
        if not gradient:
            return posterior, value, None
        m = scorer.ev.gradient(dec, scorer.dh, scorer.s0)[:, :scorer.own]
        per_element = np.asarray((scorer.to_nodes @ m.T).T)                    # d L / d element design
        nodes = np.zeros(h.size)
        for k in range(3):
            column = np.einsum("ij,ij->j", per_element, ad[k]).reshape(c, -1).sum(axis=0)
            np.add.at(nodes, triangles[:, k], column)
        grad = candidate.z.T @ (jac.T @ nodes)
        if phi.size > candidate.m:
            grad = np.append(grad, candidate.zc.T @ (self.offsets.sideways.T @ nodes))
        return posterior, value, grad

    def _bounds(self, candidate, phi):
        scale = np.ones(phi.size)
        lower, upper = np.full(phi.size, self.dip_bounds[0]), np.full(phi.size, self.dip_bounds[1])
        if phi.size > candidate.m:                       # the offset
            scale[candidate.m:] = candidate.scale
            lower[candidate.m:], upper[candidate.m:] = -candidate.bound, candidate.bound
        return lower, upper, scale

    def _step(self, candidate, phi, lin, scorer, radius):
        """The best point of the linearised problem within `radius` (degrees) of `phi`."""
        lower, upper, scale = self._bounds(candidate, phi)
        low = np.maximum((lower - phi) / scale, -radius)
        high = np.minimum((upper - phi) / scale, radius)

        def negative(u):
            posterior, _, grad = self._value(candidate, phi + scale * u, lin, scorer)
            return -posterior, -(grad - candidate.precision @ (phi + scale * u - candidate.mean)) * scale

        out = minimize(negative, np.zeros(phi.size), jac=True, method="L-BFGS-B",
                       bounds=list(zip(np.minimum(low, 0.0), np.maximum(high, 0.0))),
                       options={"maxiter": 60, "ftol": 1e-7, "gtol": 1e-5})      # the gain looked for is 0.02
        return phi + scale * out.x, -float(out.fun), float(np.abs(out.x).max())

    def _maximise(self, candidate, phi, lin, scorer, radius=8.0, max_iter=25):
        """Trust-region ascent from `phi`; returns `(phi, lin)` with `lin` linearised about `phi`."""
        h = self._heights(candidate, phi)
        if np.abs(h - lin.h).max() > 1.0:
            mesh, g, h = self._exact(candidate, phi)
            lin.update(mesh, g, h, mesh.triangles, self.components, move=True)
        value = self._value(candidate, phi, lin, scorer, gradient=False)[0]
        c = self.components
        for _ in range(int(max_iter)):
            trial, predicted, moved = self._step(candidate, phi, lin, scorer, radius)
            if predicted - value < 0.02 or moved < 0.2:
                if lin.updates == 0:
                    break
                lin = self._linearise(lin.mesh, lin.g, lin.h)      # confirm on fresh derivatives
                continue
            try:
                mesh, g, h = self._exact(candidate, trial)
                exact = scorer.evaluate(scorer.white(g))[0] - candidate.penalty(trial)
            except (ValueError, np.linalg.LinAlgError):           # a folded surface, or a sample on the fault
                radius /= 3.0
                if radius < 0.2:
                    break
                continue
            ratio = (exact - value) / (predicted - value)
            accept = exact > value
            lin.update(mesh, g, h, mesh.triangles, c, move=accept)
            if accept:
                phi, value = trial, exact
                if ratio > 0.75:
                    radius = min(2.0 * radius, 20.0)
            if ratio < 0.25:
                radius = max(0.0, 0.3 * moved)
                if lin.updates > 1:
                    lin = self._linearise(lin.mesh, lin.g, lin.h)
            elif lin.updates >= 8:
                lin = self._linearise(lin.mesh, lin.g, lin.h)
            if radius < 0.2:
                break
        if lin.updates:                       # the Laplace evidence wants true derivatives, not Broyden's
            lin = self._linearise(lin.mesh, lin.g, lin.h)
        return phi, lin

    def _laplace(self, candidate, phi, lin, scorer):
        """`(log_evidence, slip_log_evidence, covariance_of_phi)` by Laplace's approximation."""
        posterior, value, gradient = self._value(candidate, phi, lin, scorer)
        lower, upper, scale = self._bounds(candidate, phi)
        hessian = np.empty((phi.size, phi.size))
        for i in range(phi.size):
            step = np.zeros(phi.size)
            step[i] = 0.5 * scale[i] * (1.0 if phi[i] + 0.5 * scale[i] <= upper[i] else -1.0)
            hessian[:, i] = -(self._value(candidate, phi + step, lin, scorer)[2] - gradient) / step[i]
        w, v = np.linalg.eigh(0.5 * (hessian + hessian.T))
        hessian = (v * np.clip(w, 0.0, None)) @ v.T                       # the data cannot unlearn
        total = hessian + candidate.precision
        floor = 2.0 * np.pi / (self.dip_bounds[1] - self.dip_bounds[0]) ** 2
        w, v = np.linalg.eigh(total / np.outer(1.0 / scale, 1.0 / scale))
        w = np.maximum(w, floor)
        logdet = float(np.sum(np.log(w)) - 2.0 * np.sum(np.log(scale)))
        cov = (v / w) @ v.T * np.outer(scale, scale)
        prior = np.linalg.eigvalsh(candidate.precision)
        null = 1 if self.dip_prior is None else 0                  # the mean dip, on a flat prior
        log_prior = float(np.sum(np.log(np.clip(prior[null:], 1e-300, None)))) if prior.size > null else 0.0
        evidence = posterior + 0.5 * log_prior - 0.5 * logdet
        if null:
            evidence += 0.5 * np.log(2.0 * np.pi) - 0.5 * np.log(candidate.m)
        return float(evidence), float(value), cov

    def _record(self, candidate, phi, lin, scorer):
        evidence, fit, cov = self._laplace(candidate, phi, lin, scorer)
        theta, c = candidate.split(phi)
        rough = max(float(theta @ self.roughness @ theta), 0.0)
        stiffness = max(float(theta @ (self.prior_s + self.prior_d) @ theta), 0.0)
        bending = max(float(np.degrees(1.0) ** 2 * (c @ self.bending @ c)), 0.0) if c.size else 0.0
        return {"family": candidate.family, "tau_s": candidate.tau_s, "tau_d": candidate.tau_d,
                "log_evidence": evidence, "slip_log_evidence": fit, "curvature": float(np.sqrt(rough)),
                "stiffness": float(np.sqrt(stiffness + bending)), "dip_min": float(theta.min()),
                "dip_max": float(theta.max()), "bend": float(np.sqrt(bending)), "c": c, "theta": theta, "cov": cov,
                "z": candidate.z}

    # -- the search -------------------------------------------------------------------------------------------------
    def _possible(self, family):
        """Whether the knots allow `family`'s variation."""
        along, down = self.s_knots.size > 1, self.depth_knots.size > 1
        return {"listric": down, "along-strike": along, "both": along and down}[family]

    def _planar(self, dips, scorer, verbose, designs, keep=(None, 0.0)):
        """The best uniform dip on a grid of `dips`, then refined: `(candidate, phi, lin, scan)`, `scan` the log
        evidence at each. `designs` keeps the design at each dip, for the next grid under another noise model, and
        `keep` is `(dip, gain)`: a dip to start from unless another has that much more log evidence."""
        candidate = self._candidate("planar", 0.0)
        scan, starts = {}, {}
        for dip in dips:
            phi = candidate.start(np.full(self.s_knots.size * self.depth_knots.size, float(dip)),
                                  np.zeros(self.offset_prior.shape[0]))
            try:
                if dip not in designs:
                    designs[dip] = self._exact(candidate, phi)
                mesh, g, h = designs[dip]
                value = scorer.evaluate(scorer.white(g))[0]
            except (ValueError, np.linalg.LinAlgError) as error:
                _say(verbose, f"  dip {dip:6.1f}: not possible ({error})")
                continue
            _say(verbose, f"  dip {dip:6.1f}: log evidence {value:.1f}")
            scan[float(dip)], starts[float(dip)] = float(value), phi
        if not scan:
            raise ValueError("no uniform dip in the grid gives a usable fault; check the trace and the depth range")
        dip = max(scan, key=scan.get)
        if keep[0] in scan and scan[dip] - scan[keep[0]] <= keep[1]:
            dip = float(keep[0])
        lin = self._linearise(*designs[dip])
        phi, lin = self._maximise(candidate, starts[dip], lin, scorer)
        return candidate, phi, lin, scan

    def _noise_beside(self, planar, scorer, families, max_iter):
        """`(noise, warm)`: the noise model from the residuals about the uniform-dip solution `planar`, and the curved
        fit they came from.

        A uniform dip's residuals hold whatever geometry it misses, which would inflate the noise and hide curvature:
        so they are taken from a moderately smooth curved fit instead."""
        candidate, phi, lin, _ = planar
        family = next((f for f in ("both", "listric", "along-strike") if f in families and self._possible(f)), None)
        warm, residual_design = {}, lin.g
        if family is not None:
            pilot = self._candidate(family, PILOT_TAU)
            point, pilot_lin = self._maximise(pilot, pilot.start(*candidate.split(phi)), lin.copy(), scorer,
                                              max_iter=max_iter)
            warm[(family, PILOT_TAU)] = point
            residual_design = pilot_lin.g
        return self._noise(scorer.residual(residual_design)), warm

    def _search(self, scorer, planar, families, taus, required_gain, max_iter, verbose, warm):
        """Every candidate of every family, from the uniform-dip solution up the ladder of `taus`."""
        candidate, phi, lin = planar
        records = [self._record(candidate, phi, lin, scorer)]
        records[0]["misfit"] = scorer.misfit(lin.whitened(scorer)[0])
        _say(verbose, _line(records[-1], records[0]))
        theta, offset = candidate.split(phi)
        best = records[0]["log_evidence"]

        def ladder(family):
            """The candidates of one family up the taus, until the evidence is falling for good."""
            current = lin.copy()
            start, history, found = None, [], []
            for tau in taus:
                c = self._candidate(family, tau)
                if (family, float(tau)) in warm:
                    point = warm[(family, float(tau))]
                else:
                    point = c.start(theta, offset) if start is None else start
                point, current = self._maximise(c, point, current, scorer, max_iter=max_iter)
                found.append(self._record(c, point, current, scorer))
                start = point
                history.append(found[-1]["log_evidence"])
                if _falling(history, max(best, *history), required_gain):
                    break
            return found

        # The families are independent, so their ladders are climbed side by side. Whether one stops early depends on
        # the best found by those before it, so that is settled here, in order: the records are the same either way.
        families = [family for family in families if self._possible(family)]
        # Other engines keep state of their own between calls, and are asked for one family at a time.
        workers = len(families) if isinstance(self.engine, HalfSpaceTDE) else 1
        for found in imap_parallel(ladder, families, workers=workers):
            history = []
            for record in found:
                records.append(record)
                _say(verbose, _line(record, records[0]))
                history.append(record["log_evidence"])
                best = max(best, history[-1])
                if _falling(history, best, required_gain):
                    break
        return records

    def _prepare(self):
        """Set up the Green's function assembly; returns the vertical mesh on the trace."""
        points = tuple(np.asarray(self.obs.ds[name].values, dtype=float)
                       for name in ("x", "y", "look_e", "look_n", "look_u"))
        elevation = obs_elevation(self.obs)
        # Which cells are averaged is fixed from the expected fault, so the fit changes smoothly with its shape.
        quadrature = None
        if "quad_w" in self.obs.ds:
            dip = self.pivot[1] if self.pivot else self.dip_prior[0] if self.dip_prior else 90.0
            expected = self.shape.mesh(self.offsets(np.full(self.s_knots.size * self.depth_knots.size, dip)))
            quadrature = cell_points(self.obs.ds, source_distance(expected, points[0], points[1], elevation))
        self._assemble = _Assembler(self.engine, points, elevation, self.components, self.workers, quadrature)
        return self.shape.mesh(np.zeros(self.shape.s.size))

    def fit(self, initial_dip=None, taus=DEFAULT_TAUS, required_gain=None, families=FAMILIES,
            slip_edge_length=None, slip_depths=None, solve_kwargs=None, max_iter=25, keep_dip=None, verbose=False):
        """Search the geometry, choose the smoothest one the data allow, and solve for its slip.

        Args:
            initial_dip: A first guess of the dip, degrees. Without one, a grid from 15 to 165 degrees is tried,
                both senses of dip.
            taus: The smoothness priors to try for curved faults, degrees.
            required_gain: Natural-log evidence a curved fault must gain over the uniform dip to be preferred (3 is
                odds of 20 to 1, 5 of 150 to 1). By default 5, or 3 per 100 data samples if that is more (8 per 100 with
                `trace_sigma`). Raise it to ask more of curvature, lower it to believe the noise model and the slip mesh
                further.
            families: Which curvature to try; see `FAMILIES`. `()` gives the best uniform dip alone.
            slip_edge_length, slip_depths: A finer mesh for the final slip model on the fitted surface.
            solve_kwargs: Keywords for the final `SlipInversion.solve` (`strike`, `dip`, `polarity`, `opening`,
                `smoothing`, ...). By default the smoothing is cross-validated with a noise model, and otherwise the
                one the evidence favours.
            max_iter: Trust-region steps per candidate.
            keep_dip: A dip to start from unless another of the grid gains over it what a curved fault would have to:
                for a fault whose dip the data may not settle.
            verbose: Print progress.

        Returns:
            A `GeometryFit`.
        """
        flat = self._prepare()
        try:
            if initial_dip is None and self.dip_prior is not None:
                initial_dip = self.dip_prior[0]
            dips = ([float(initial_dip)] if initial_dip is not None else
                    [d for d in np.arange(15.0, 166.0, 15.0) if self.dip_bounds[0] <= d <= self.dip_bounds[1]])
            if keep_dip is not None and initial_dip is None:
                dips = sorted({*dips, float(keep_dip)})
            needed, margin = max(REQUIRED_GAIN, GAIN_PER_SAMPLE * self.obs.n), REQUIRED_GAIN
            to_bend = needed if self.trace_sigma is None else max(needed, GAIN_PER_SAMPLE_DRAWN * self.obs.n)
            if required_gain is not None:
                needed = margin = to_bend = float(required_gain)
            keep = (keep_dip, needed)
            estimate = isinstance(self.covariance, str) and self.covariance == "auto"
            covariance = "weights" if (self.covariance is None or estimate) else self.covariance
            if estimate and self.first_noise is not None:
                covariance = self.first_noise

            independent = estimate and self.first_noise is None
            _say(verbose, "uniform dip, independent noise:" if independent else "uniform dip:")
            scorer, designs = self._scorer(flat, covariance), {}
            planar = self._planar(dips, scorer, verbose, designs, keep)
            warm = {}
            if estimate:
                covariance, warm = self._noise_beside(planar, scorer, families, max_iter)
                _say(verbose, f"noise from the residuals: {_noise_text(covariance)}")
                if len(dips) > 1:
                    # The evidence can have several peaks over dip, and which is highest turns on the noise: so the
                    # grid is looked at again under the noise found, and that taken anew if another peak now leads.
                    scorer = self._scorer(planar[2].mesh, covariance)
                    again = self._planar(dips, scorer, verbose, designs, keep)
                    if abs(again[1][0] - planar[1][0]) > NEW_PEAK:
                        planar = again
                        covariance, warm = self._noise_beside(planar, scorer, families, max_iter)
                        _say(verbose, "another dip leads under that noise; the noise from there: "
                                      f"{_noise_text(covariance)}")
                    else:
                        planar = again
            candidate, phi, lin, scan = planar
            scorer = self._scorer(lin.mesh, covariance)           # the slip prior on the best uniform-dip fault
            phi, lin = self._maximise(candidate, phi, lin, scorer)
            records = self._search(scorer, (candidate, phi, lin), families, taus, needed, max_iter, verbose,
                                   warm=warm)

            highest = max(r["log_evidence"] for r in records)
            if highest - records[0]["log_evidence"] <= to_bend:
                chosen = records[0]
            else:
                eligible = [r for r in records[1:] if r["log_evidence"] >= highest - margin]
                chosen = min(eligible, key=lambda r: (round(r["stiffness"], 3), -r["log_evidence"]))
            spared = None            # the reference's misfit over the flat fault's, if that ruled curvature out
            if chosen is not records[0] and self.reference is not None:
                ratio = scorer.misfit_of(self.reference) / records[0]["misfit"]
                if ratio <= 1.0 + REFERENCE_MARGIN:
                    chosen, spared = records[0], ratio
                    _say(verbose, f"no curvature: the reference source fits nearly as well (misfit ratio {ratio:.2f})")
            beside = None
            if self.others is not None:
                mesh = self.shape.mesh(self.offsets(chosen["theta"], chosen["c"]))
                beside = scorer.of_others(self._assemble([mesh.vertices])[0])
        finally:
            self._assemble.close()
        fit = GeometryFit(self, chosen, records, covariance, float(to_bend))
        if fit.at_limit is not None:
            warnings.warn(f"the dip reaches the end of its range, {fit.at_limit:.0f} deg: the data do not fix the "
                          "geometry, or the noise model is wrong. Give the geometry, dip_bounds= or covariance=",
                          RuntimeWarning, stacklevel=2)
        fit.reference_ratio, fit.beside, fit.dip_scan, fit.alike_within = spared, beside, scan, float(needed)
        fit._solve(slip_edge_length, slip_depths, dict(solve_kwargs or {}))
        return fit

    def _scorer(self, mesh, covariance):
        return _Scorer(self.obs, mesh, covariance, self.ramp, self.sides, self.ratios, self.components, self.shear,
                       self.others)

    def _noise(self, residual):
        """A noise model per track from `residual`: correlated where the samples can show it, else white."""
        return residual_noise(self.obs, residual, self.ramp)


def _falling(history, best, required_gain):
    """Whether a family's evidence has fallen twice running, to well below the `best` found."""
    return len(history) >= 3 and history[-1] < history[-2] < history[-3] and history[-1] < best - 2 * required_gain


def _say(verbose, text):
    if verbose:
        print(text, flush=True)


def _line(record, planar):
    label = {"planar": "uniform dip", "listric": f"listric tau={record['tau_d']:g}",
             "along-strike": f"along-strike tau={record['tau_s']:g}", "both": f"both tau={record['tau_d']:g}"}
    return (f"  {label[record['family']]:22s} log evidence {record['log_evidence']:10.1f} "
            f"({record['log_evidence'] - planar['log_evidence']:+7.1f})  curvature {record['curvature']:5.1f} deg  "
            f"dip {record['dip_min']:.1f}..{record['dip_max']:.1f}")


def _noise_text(covariance):
    def text(m):
        if m.sill > 0:
            return f"{np.sqrt(m.total_variance) * 1e3:.1f} mm, {m.range_m / 1e3:.1f} km"
        if m.stated:
            return "each its own error" + (f" and {np.sqrt(m.nugget) * 1e3:.1f} mm" if m.nugget > 0 else "")
        return f"{np.sqrt(m.nugget) * 1e3:.1f} mm per pixel, uncorrelated"

    return ", ".join(f"{name}: {text(m)}" for name, m in covariance.items())


class GeometryFit:
    """The geometry `GeometryInversion.fit` chose, and the slip on it.

    Attributes:
        curved: Whether the data required the dip to vary.
        family: `"planar"` (one dip), `"listric"`, `"along-strike"` or `"both"`.
        dip_field: The `DipField`.
        shift: The fault's sideways offset from the trace, metres, its mean along strike (0 without `shift_sigma` or
            `trace_sigma`).
        trace_moved: With `trace_sigma`, how far the fault left the trace it was given, metres rms; else 0.
        gain: Natural-log evidence of the chosen fault over the best uniform dip.
        planar_dip, planar_dip_std: The best uniform dip and its standard deviation, degrees.
        candidates: One dict per fitted candidate: `family`, `tau_s`, `tau_d`, `log_evidence`, `curvature`
            (rms dip change over a down-dip width, degrees), `dip_min`, `dip_max`.
        covariance: The noise model used.
        mesh, inversion, model: The fitted fault, its `SlipInversion` and `SlipModel`.
        at_limit: The end of the range of dips searched that the fault's dip reaches, degrees, else `None`: the
            geometry is then not to be believed.
        dip_scan: The log evidence at each uniform dip of the grid tried first, `{dip: value}`; `dips_alike` reads it.
        reference_ratio: With a `reference` source that ruled curvature out, its misfit over the flat fault's; else
            `None`.
        beside: With `others`, what their slip adds at the samples on the chosen geometry: the slip here is solved for
            from the data less this. Else `None`.
    """

    def __init__(self, problem, chosen, records, covariance, required_gain):
        self.problem = problem
        self.required_gain = required_gain
        planar = records[0]
        self.family = chosen["family"]
        self.curved = chosen["family"] != "planar"
        self.gain = chosen["log_evidence"] - planar["log_evidence"]
        self.best_curved_gain = max((r["log_evidence"] for r in records[1:]), default=planar["log_evidence"]) \
            - planar["log_evidence"]
        self.curvature = chosen["curvature"]
        self.bend = chosen["bend"]
        self.offset = chosen["c"]
        self.dip_field = DipField(problem.s_knots, problem.depth_knots, chosen["theta"])
        m = chosen["z"].shape[1]
        self._cov = chosen["z"] @ chosen["cov"][:m, :m] @ chosen["z"].T
        self.planar_dip = float(planar["theta"][0])
        self.planar_dip_std = float(np.sqrt(planar["cov"][0, 0]))
        self.covariance = covariance
        self.candidates = [{k: r[k] for k in ("family", "tau_s", "tau_d", "log_evidence", "curvature", "dip_min",
                                              "dip_max", "bend")} for r in records]
        s = np.linspace(0.0, problem.shape.length, 101)
        offset = problem.sideways(s) @ self.offset if self.offset.size else np.zeros(s.size)
        self.shift = float(np.mean(offset))
        self.trace_moved = float(np.sqrt(np.mean(offset ** 2))) if problem.leaves_trace else 0.0
        self.strike_change = 0.0                       # degrees, of the inferred trace's straight part
        if problem.tilt_sigma is not None:
            self.strike_change = float(-np.degrees(np.arctan(np.polyfit(s, offset, 1)[0])))
        self.mesh = self.inversion = self.model = self.reference_ratio = self.beside = None
        self.dip_scan, self.alike_within = {}, required_gain
        reached = zip(problem.dip_bounds, (chosen["dip_min"], chosen["dip_max"]))
        ends = [end for end, dip in reached if abs(dip - end) < 0.5]
        self.at_limit = float(ends[0]) if ends else None

    def _grid(self, s, depth):
        if s is None and depth is None:
            depth, s = np.meshgrid(self.problem.depths, np.linspace(0.0, self.problem.shape.length, 41),
                                   indexing="ij")
        return np.broadcast_arrays(np.asarray(s, dtype=float), np.asarray(depth, dtype=float))

    def dip(self, s=None, depth=None):
        """Dip in degrees at arc length `s` and `depth` (m); without them, on the mesh's depths and 41 places
        along strike, `(depth, s)`."""
        return self.dip_field(*self._grid(s, depth))

    def dip_std(self, s=None, depth=None):
        """The dip's posterior standard deviation (Laplace, given the chosen smoothness and noise), degrees.

        It does not include the chance that the fault is of another family, and it rests on the noise model, the
        mesh and the slip prior; errors in those can move the dip by more than this.
        """
        s, depth = self._grid(s, depth)
        basis = self.dip_field.basis(s, depth)
        out = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", basis, self._cov, basis), 0.0)).reshape(s.shape)
        return out if out.ndim else float(out)

    def mesh_at(self, edge_length=None, top_edge_length=None, depths=None, down_dip_levels=None, bias_w=None):
        """A `FaultMesh` of the fitted fault at any resolution (by default the search's own)."""
        problem, shape = self.problem, self.problem.shape
        if depths is None:
            depths = (problem.depths if down_dip_levels is None else
                      _depth_levels(problem.depths[0], problem.depths[-1], down_dip_levels,
                                    problem.bias_w if bias_w is None else bias_w))
        if top_edge_length is None:
            top_edge_length = shape.top_edge_length if edge_length is None else \
                edge_length * shape.top_edge_length / shape.edge_length
        target = _FaultShape(problem.trace, problem.frame, depths, top_edge_length,
                             shape.edge_length if edge_length is None else edge_length, shape.trace_smoothing)
        offsets = _Offsets(target.s, target.z, problem.s_knots, problem.depth_knots,
                           problem.sideways(target.s, target.z),
                           problem.pivot)
        return target.mesh(offsets(self.dip_field.values.ravel(), self.offset))

    def surface_trace(self, spacing=1000.0):
        """Where the fitted fault, carried up to the surface, would crop out: the trace itself if the fault reaches
        it, otherwise the up-dip projection of a buried fault."""
        problem = self.problem
        x, y = problem.trace.to_local(problem.frame)
        length = problem.shape.length
        s = np.linspace(0.0, length, max(int(np.ceil(length / spacing)), 2) + 1)
        along = _arc_length(x, y)
        nx, ny = _left_normals(x, y)
        offsets = _Offsets(s, np.zeros(s.size), problem.s_knots, problem.depth_knots, problem.sideways(s),
                           problem.pivot)
        h = offsets(self.dip_field.values.ravel(), self.offset)
        xs = np.interp(s, along, x) + h * np.interp(s, along, nx)
        ys = np.interp(s, along, y) + h * np.interp(s, along, ny)
        lon, lat = problem.frame.to_lonlat(xs, ys)
        return FaultTrace(lon, lat, name=problem.trace.name)

    def _solve(self, slip_edge_length, slip_depths, solve_kwargs):
        problem = self.problem
        mesh = self.mesh_at(edge_length=slip_edge_length, depths=slip_depths)
        obs, covariance = problem.obs, self.covariance
        if self.beside is not None:
            obs = Observations(obs.ds.assign(los=("obs", np.asarray(obs.ds["los"].values, dtype=float) - self.beside)))
        if isinstance(covariance, str):
            covariance = None
        elif covariance is not None:
            obs = Observations(obs.ds.assign_attrs(normalize="none"))      # the noise model sets the weights
        with warnings.catch_warnings():
            if isinstance(problem.covariance, str):    # an estimated model's correlation may be shorter than a cell,
                warnings.filterwarnings("ignore", message=".*correlation length.*")     # where it acts as white noise
            inversion = SlipInversion(mesh, obs, engine=problem.engine, ramp=problem.ramp, basis="node",
                                      covariance=covariance, tensile=problem.tensile, ts_ratio=problem.ratios[2])
        ss, ds = problem.ratios[0], problem.ratios[1]
        smooth, _ = regularization_blocks(inversion, ss, ds, 0.0, problem.sides)
        # With a noise model the solver cross-validates the smoothing itself: the evidence, which takes the model
        # as exact, under-smooths there.
        if "smoothing" not in solve_kwargs and covariance is None:
            q, free = _slip_prior(mesh, problem.ratios, problem.sides, problem.components, problem.shear)
            columns, _ = ramp_columns(obs, problem.ramp)
            evidence = GeometryEvidence(obs, q, free, columns, covariance="weights")
            dh, s0 = evidence.prepare(inversion.d)
            alpha2 = float(evidence.score(evidence.decompose(inversion.g), dh, s0)["alpha2"][0])
            solve_kwargs["smoothing"] = float(np.sqrt(alpha2) * shear_rows(inversion, smooth))
        if "boundary_ratio" not in solve_kwargs:
            weighted = inversion.whiten(inversion.g)
            solve_kwargs["boundary_ratio"] = 30.0 * float(np.sqrt(np.einsum("ij,ij->j", weighted, weighted).max()))
        if not problem.shear:
            solve_kwargs.setdefault("strike", (0.0, 0.0))
            solve_kwargs.setdefault("dip", (0.0, 0.0))
        solve_kwargs.setdefault("ss_ratio", ss)
        solve_kwargs.setdefault("ds_ratio", ds)
        solve_kwargs.setdefault("sides", problem.sides)
        self.mesh, self.inversion = mesh, inversion
        self.model = inversion.solve(**solve_kwargs)

    @property
    def dips_alike(self):
        """The uniform dips of the grid that the data fit about as well as the best of them: those within
        5 of its log evidence, or 3 per 100 samples if that is more. `[]` where one dip was tried."""
        if len(self.dip_scan) < 2:
            return []
        highest = max(self.dip_scan.values())
        return [dip for dip, value in self.dip_scan.items() if value >= highest - self.alike_within]

    def dips_alike_text(self):
        """`dips_alike` in words, `""` where the data settle the dip or ask for a bend."""
        alike, tried = self.dips_alike, list(self.dip_scan)
        if self.curved or len(alike) < 2:
            return ""
        runs = [[alike[0]]]
        for dip in alike[1:]:
            if tried.index(dip) == tried.index(runs[-1][-1]) + 1:
                runs[-1].append(dip)
            else:
                runs.append([dip])
        runs[0][0], runs[-1][-1] = min(runs[0][0], self.planar_dip), max(runs[-1][-1], self.planar_dip)
        return " and ".join(f"{run[0]:.0f}" if len(run) == 1 else f"{run[0]:.0f} to {run[-1]:.0f}" for run in runs)

    def summary(self):
        """A short account of what was chosen and why."""
        def toward(dip):
            if abs(dip - 90) < 0.5:
                return "vertical"
            return "dipping to the trace's left" if dip < 90 else "dipping to the trace's right"

        spread = f"{self.planar_dip_std:.1f}" if self.planar_dip_std >= 0.05 else "under 0.1"
        if not self.curved:
            dip = self.planar_dip
            lines = [f"Uniform dip {dip:.1f} deg, +/- {spread} from the noise alone ({toward(dip)})."]
            if self.reference_ratio is None:
                lines.append(f"A varying dip is not required: the best curved fault gains "
                             f"{max(self.best_curved_gain, 0.0):.1f} in log evidence, and {self.required_gain:.1f} "
                             f"was needed.")
            else:
                lines.append(f"A varying dip is not required: one flat rectangle with uniform slip fits nearly as well "
                             f"as distributed slip on a flat fault (misfit {self.reference_ratio:.2f} times), so the "
                             f"best curved fault's gain of {self.best_curved_gain:.1f} in log evidence is not believed.")
        else:
            what = {"listric": "with depth", "along-strike": "along strike", "both": "with depth and along strike"}
            field = self.dip()
            lines = [f"Curved fault: the dip varies {what[self.family]}, {field.min():.1f} to {field.max():.1f} deg "
                     f"(rms change over a down-dip width {self.curvature:.1f} deg).",
                     f"It gains {self.gain:.1f} in log evidence over the best uniform dip "
                     f"({self.planar_dip:.1f} deg, +/- {spread} from the noise alone)."]
        if self.at_limit is not None:
            lines.append(f"The dip reaches the end of the range searched ({self.at_limit:.0f} deg): do not trust this "
                         "geometry.")
        if self.dips_alike_text():
            lines.append(f"The data do not settle the dip: uniform dips of {self.dips_alike_text()} deg fit them about "
                         "as well.")
        if self.problem.shift_sigma is not None:
            text = f"Sideways offset from the trace: {self.shift:.0f} m"
            if self.problem.tilt_sigma is not None:
                text += f", strike {self.strike_change:+.1f} deg"
            if self.bend > 0.05:
                text += f", bending {self.bend:.1f} deg over a down-dip width"
            lines.append(text + ".")
        if self.problem.leaves_trace:
            lines.append(f"The trace was taken as known to about {self.problem.trace_sigma:.0f} m; the fault lies "
                         f"{self.trace_moved:.0f} m from it (rms).")
        if self.model is not None:
            parts = [f"variance reduction {self.model.variance_reduction:.1f}%"]
            if self.problem.shear:
                parts.append(f"Mw {self.model.moment_magnitude:.2f}, peak slip {self.model.max_slip:.2f} m")
            if self.problem.tensile:
                parts.append(f"peak opening {self.model.max_opening:.2f} m, "
                             f"opening volume {self.model.opening_volume:.3g} m^3")
            lines.append("On it: " + "; ".join(parts) + ".")
        return "\n".join(lines)

    def __repr__(self):
        shape = f"{self.family}, dip {self.dip_field.values.min():.1f}..{self.dip_field.values.max():.1f} deg"
        return f"<GeometryFit {shape}, {self.gain:+.1f} over uniform dip>"
