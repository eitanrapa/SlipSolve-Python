"""The inversion itself: a bounded, regularized linear least-squares solve.

The system is the reference implementation's, stacked:

    [ G * w        ]        [ d * w ]
    [ lam * L / nL ] * m =  [   0   ]
    [ W_boundary   ]        [   0   ]

with `lb <= m <= ub`. `G` is the Green's matrix, `w` the per-observation
weights, `L` the smoothing operator normalised by its own row count (the
reference implementation's convention), and `W_boundary` the zero-slip edge
rows. The normalisation does not make `lam` mean the same on another mesh: the
penalty a given slip field pays falls as the elements shrink, so solves on
different meshes compare at a matched effective rank, not at one weight.

`solve` minimises it in its normal equations, exactly, by primal-dual active set
(`box_qp`). `G'G` and `G'd` do not depend on the regularization, so they are
formed once and a sweep over smoothing weights pays one small factorization per
weight. Normal equations square the condition number, so an answer that cannot
be trusted is refused (see `METHODS`), and the stacked system is solved instead:
as a dense matrix, also exactly (`"lsq_linear_dense"`), on
problems up to `EXACT_FALLBACK_MAX_PARAMS` parameters, and above that by
`scipy.optimize.lsq_linear` with `lsq_solver="lsmr"` on a
`scipy.sparse.linalg.LinearOperator` (`"lsq_linear"`). That operator applies
each block in its natural form -- `G` dense, `L` and `W` sparse -- so a dense
copy of the whole stack never exists.

Solver honesty matters more than usual in this problem. Runtime depends far more
on conditioning than on size, and an iteration-capped solve returns a
plausible-looking model with a meaningless variance reduction -- so
`SlipModel` carries the solver's status and refuses to pretend.
"""

import copy
import tempfile
import warnings
import zipfile
from fnmatch import fnmatch
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve, lapack, qr, solve_triangular
from scipy.optimize import lsq_linear
from scipy.sparse.linalg import LinearOperator
from scipy.spatial import cKDTree

from .basis import make_basis
from .greens import HalfSpaceTDE
from .regularize import (
    laplace_beltrami,
    neighbor_smoothing,
    check_ramp_tracks,
    ramp_columns,
    ramp_kind_for,
    ramp_spec,
    scale_smoothing,
    slip_bounds,
    zero_slip_boundary,  # noqa: F401  (public API, and used by callers)
)
from .sampling import cell_points


def _blocked(projection, components=2):
    """A basis projection applied to each slip component's block."""
    return sp.block_diag([projection] * int(components), format="csr")


def _components(basis):
    """How many slip components `basis` carries: strike and dip slip (2), or those and opening (3)."""
    return int(getattr(basis, "n_components", 2))


def shear_rows(inversion, smooth):
    """The rows of `smooth` that smooth strike and dip slip: what a smoothing weight is divided by.

    With opening the operator has a third block of rows. Dividing by the shear rows alone
    keeps a weight meaning for strike and dip slip what it means without opening.
    """
    return smooth.shape[0] * 2 // _components(inversion.basis)


def _surface_segments(mesh):
    """The fault's outcrop as map-view segments `(start, end)`, each `(n, 2)`.

    Every element edge whose two nodes are both on the top edge, plus a zero-length
    segment at each top node, so a node with no such edge still counts.
    """
    top = mesh.boundary_nodes("top")
    tri = np.asarray(mesh.triangles)
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.unique(np.sort(edges[top[edges[:, 0]] & top[edges[:, 1]]], axis=1), axis=0)
    nodes = np.flatnonzero(top)
    start = np.concatenate([edges[:, 0], nodes])
    end = np.concatenate([edges[:, 1], nodes])
    return mesh.nodes[start, :2], mesh.nodes[end, :2]


def _far_enough(x, y, start, end, distance, block=4096):
    """True where a point is further than `distance` from every segment `start[i] -> end[i]`.

    Distance to the segments, not to their end points: a point on the trace halfway
    between two surface nodes is as close to the fault as a point can be. Blocked over
    the points, since only each row's minimum is wanted.
    """
    d = end - start
    length2 = np.maximum((d ** 2).sum(axis=1), 1e-30)
    keep = np.empty(x.size, dtype=bool)
    for first in range(0, x.size, block):
        sl = slice(first, first + block)
        px = x[sl, None] - start[None, :, 0]
        py = y[sl, None] - start[None, :, 1]
        t = np.clip((px * d[None, :, 0] + py * d[None, :, 1]) / length2[None, :], 0.0, 1.0)
        d2 = (px - t * d[None, :, 0]) ** 2 + (py - t * d[None, :, 1]) ** 2
        keep[sl] = d2.min(axis=1) > distance ** 2
    return keep


class _MissingEngine:
    """Placeholder for an engine a loaded model cannot rebuild.

    A layered engine is defined by its tables, which are megabytes and are
    deliberately not saved with a model -- as the Green's matrix is not. Silently
    substituting the homogeneous half-space would let `forward` return plausible
    numbers computed with the wrong physics, so it raises instead.
    """

    def __init__(self, name):
        self.name = name
        self.nu = 0.25

    def _refuse(self, *_, **__):
        raise RuntimeError(
            f"This model was solved with the {self.name!r} engine, whose Green's "
            "functions come from tables that are not stored in a saved model. "
            "Rebuild the engine (for a layered crust, LayeredTDE on the same "
            "RemainderTables) and construct a fresh SlipInversion to forward-model "
            "with it."
        )

    forward = displacement = los_matrix = _refuse


def _per_parameter(basis, mesh, factor):
    """A per-element factor carried onto the parameters: as is, or tent-averaged by area."""
    if basis.name == "element":
        return factor
    areas = mesh.areas
    return (basis.projection().T @ (areas * factor)) / basis.lumped_areas()


def _held_mask(basis, sides, pinned=None):
    """Mask of the basis functions the zero-slip rows hold: those on `sides`, and any `pinned` ones."""
    mask = np.asarray(basis.boundary(sides), dtype=bool)
    if pinned is not None:
        pinned = np.asarray(pinned, dtype=bool)
        if pinned.shape != mask.shape:
            raise ValueError(f"pinned has {pinned.shape} entries against {mask.shape} basis functions")
        mask = mask | pinned
    return mask


def _boundary_rows(basis, sides, ratio, pinned=None):
    """Selection rows pulling the flagged boundary parameters, and any `pinned` ones, toward zero."""
    idx = np.nonzero(_held_mask(basis, sides, pinned))[0]
    n, modes = basis.n_basis, _components(basis)
    if idx.size == 0:
        return sp.csr_matrix((0, modes * n))
    cols = np.concatenate([idx + k * n for k in range(modes)])
    return sp.csr_matrix(
        (np.full(cols.size, float(ratio)), (np.arange(cols.size), cols)),
        shape=(cols.size, modes * n),
    )


#: The smoothing weight where the data rows are not in units of their noise.
DEFAULT_SMOOTHING = 0.3

#: Data rows weighted by more than this (the median) are taken to be weighted by one over their noise.
NOISE_WEIGHT = 10.0

#: Cross-validation scores this fraction of the best above it are not told apart from it; the smoothest is taken.
CV_TOLERANCE = 0.1

#: `cross_validated_smoothing` tries no weaker smoothing once the score has been this many times the best twice running.
CV_STOP = 1.5


def noise_weighted(inversion):
    """Whether the data rows are in units of their noise: a covariance model, or weights of one over metres."""
    return getattr(inversion, "covariance", None) is not None or float(np.median(inversion.w)) >= NOISE_WEIGHT


def resolve_boundary_ratio(inversion, boundary_ratio):
    """`boundary_ratio`, or for `None` its default: 1, except for rows in units of their noise. There a ratio of 1
    holds nothing, and the default is 30 times the largest whitened response to a unit of slip. A mode with its own
    `boundary_scale` keeps 1."""
    if boundary_ratio is not None:
        return float(boundary_ratio)
    if inversion.boundary_scale != 1.0 or not noise_weighted(inversion):
        return 1.0
    g = inversion.whiten(inversion.g)
    return 30.0 * float(np.sqrt(np.einsum("ij,ij->j", g, g).max()))


def cross_validated_smoothing(inversion, **solve_kwargs):
    """The strongest smoothing that predicts held-out blocks of data within `CV_TOLERANCE` of the best
    (`slipsolve.resolution.blocked_cv_curve`), searched around the weight at which data and smoothing balance.
    `solve_kwargs` are `solve`'s. The default of `solve` for data in units of their noise, where no fixed number
    serves.

    The minimum itself is not taken: a block held out next to the source is predicted poorly by any model, so the
    curve is flat about its minimum and leans to the rough side of it, where slip and moment come out too large."""
    from .resolution import blocked_cv_curve

    smooth, _ = regularization_blocks(inversion, solve_kwargs.get("ss_ratio", 1.0), solve_kwargs.get("ds_ratio", 3.0),
                                      0.0, solve_kwargs.get("sides", ("bottom", "left", "right")),
                                      solve_kwargs.get("smooth_weighting", "uniform"))
    balance = float(np.linalg.norm(inversion.whiten(inversion.g))
                    / sp.linalg.norm(scale_smoothing(smooth, 1.0, shear_rows(inversion, smooth))))

    def score(decades):
        values = balance * np.logspace(*decades)
        with warnings.catch_warnings():
            # advice on choosing the folds, which a caller of `solve` does not do
            warnings.filterwarnings("ignore", message="block width", category=RuntimeWarning)
            curve = blocked_cv_curve(inversion, values, rank=False, stop_above=CV_STOP, **solve_kwargs)
        name = "cv_rms_profiled" if "cv_rms_profiled" in curve else "cv_rms"
        error = np.where(curve["converged"].values, curve[name].values, np.inf)
        return values, error

    def chosen(values, error):
        # within the tolerance of the best score, and of what the best model gains over (almost) no slip at all, so
        # that a flat curve, where no model predicts anything, does not end in no slip
        order = np.argsort(values)
        values, error = values[order], error[order]
        best, none = error.min(), error[-1]
        limit = best + CV_TOLERANCE * min(best, max(none - best, 0.0))
        last = int(np.flatnonzero(error <= limit).max())
        if last + 1 == values.size or not np.isfinite(error[last + 1]):
            return float(values[last])
        # where the curve crosses the limit, between the weights tried: the choice does not jump with their spacing
        t = (limit - error[last]) / (error[last + 1] - error[last])
        return float(values[last] * (values[last + 1] / values[last]) ** t)

    try:
        values, error = score((-2.0, 3.0, 11))
        pick = chosen(values, error)
        # Weaker weights matter only if the choice itself is near the weak end. Their solves are ill conditioned and
        # very slow, so a best score there is not enough to look further.
        low = int(np.argmin(error)) == 0 and pick <= values[2]
        high = pick == values.max()
        if low or high:                                      # the choice is beyond this range: look further out
            more, extra = score((-5.0, -2.5, 6) if low else (3.5, 6.0, 6))
            values, error = np.concatenate([values, more]), np.concatenate([error, extra])
    except (ValueError, np.linalg.LinAlgError) as problem:
        warnings.warn(f"the smoothing could not be cross-validated ({problem}); using {10 * balance:.3g}. Check it "
                      "with l_curve or give smoothing=", RuntimeWarning, stacklevel=3)
        return 10.0 * balance
    return chosen(values, error)


def regularization_blocks(inversion, ss_ratio=1.0, ds_ratio=3.0, boundary_ratio=None,
                          sides=("bottom", "left", "right"), smooth_weighting="uniform", ts_ratio=None):
    """`(smooth, boundary)`: every regularisation row of a solve, padded for the nuisance columns.

    The one place these rows are assembled, so `SlipInversion.solve` and
    `slipsolve.resolution` cannot drift apart. `smooth` is unscaled
    (`slipsolve.regularize.scale_smoothing` applies the weight). `boundary` holds
    the rows no weight touches: the zero-slip edges and `SlipInversion.prior_rows`.

    With opening, `ts_ratio` scales its smoothing block; `None` takes the inversion's own.
    """
    if _components(inversion.basis) == 3:
        ts_ratio = getattr(inversion, "ts_ratio", 1.0) if ts_ratio is None else ts_ratio
    else:
        ts_ratio = None
    boundary_ratio = resolve_boundary_ratio(inversion, boundary_ratio)
    if inversion.basis.name == "element":
        smooth = neighbor_smoothing(inversion.mesh.neighbors, ss_ratio, ds_ratio,
                                    weighting=smooth_weighting, mesh=inversion.mesh, ts_ratio=ts_ratio, parts=getattr(inversion, "opens", None))
    else:
        # A continuous field lives on the nodes, so neighbouring *elements* is
        # the wrong thing to difference; the surface Laplacian is the right one.
        smooth = laplace_beltrami(inversion.mesh, ss_ratio, ds_ratio, ts_ratio=ts_ratio, parts=getattr(inversion, "opens", None))
    boundary = _boundary_rows(inversion.basis, sides, boundary_ratio * inversion.boundary_scale,
                              getattr(inversion, "pinned", None))
    n_ramp = inversion.n_ramp
    if n_ramp:
        smooth = sp.hstack([smooth, sp.csr_matrix((smooth.shape[0], n_ramp))], format="csr")
        boundary = sp.hstack([boundary, sp.csr_matrix((boundary.shape[0], n_ramp))], format="csr")
    prior = inversion.prior_rows()
    if prior is not None and prior.shape[0]:
        boundary = sp.vstack([boundary, prior], format="csr")
    return smooth, boundary


def _prior_entry(pattern, value):
    """A `nuisance_prior` value checked: a sigma for a zero mean, or `(mean, sigma)`."""
    if np.ndim(value) == 0:
        mean, sigma = 0.0, float(value)
    else:
        if len(value) != 2:
            raise ValueError(f"nuisance_prior[{pattern!r}] = {value!r}: give a sigma or (mean, sigma)")
        mean, sigma = float(value[0]), float(value[1])
    if not sigma > 0:
        raise ValueError(f"nuisance_prior[{pattern!r}] = {value!r}: a sigma must be positive")
    if not np.isfinite(mean) or not np.isfinite(sigma):
        raise ValueError(f"nuisance_prior[{pattern!r}] = {value!r}: the mean and sigma must be finite")
    return sigma if mean == 0.0 else (mean, sigma)


def _mean_sigma(value):
    """`(mean, sigma)` of a checked `nuisance_prior` value."""
    return (0.0, float(value)) if np.ndim(value) == 0 else (float(value[0]), float(value[1]))


def prior_target(inversion, boundary):
    """The right-hand side of the rows no weight touches (`regularization_blocks`' `boundary`).

    `boundary @ prior_mean`: the prior rows' `mean / sigma`, and zero on every other row.
    """
    mean = inversion.prior_mean() if hasattr(inversion, "prior_mean") else None
    if mean is None or not np.any(mean):
        return np.zeros(boundary.shape[0])
    return np.asarray(boundary @ mean, dtype=float).ravel()


#: The zero-slip rows' weight relative to the median data row in the postseismic and
#: interseismic modes, inside the 20-500 that coseismic solves typically use.
EDGE_PIN = 100.0


def pinned_edges(weights):
    """A `boundary_scale` that pins the edges whatever the units: `boundary_ratio=1` is `EDGE_PIN` median rows.

    With rows weighted by one over their noise, an edge value then costs as much as
    `EDGE_PIN` times itself in misfit, in metres or in m/yr. On a fault locked at 30 mm/yr
    with the plain ratio of 1 the bottom edge simply follows the smoothing.
    """
    return EDGE_PIN * float(np.median(weights))


#: The spacing (m) of the elevation levels the Green's functions with topography are evaluated on.
TOPOGRAPHY_STEP = 50.0


def obs_elevation(obs):
    """Each row's height above the model's free surface (m), or None when the observations carry none."""
    return None if "elevation" not in obs.ds else np.asarray(obs.ds["elevation"].values, dtype=float)


def source_distance(mesh, x, y, elevation=None):
    """The distance (m) from each point of the free surface to the nearest node, edge middle or element centre of
    `mesh`."""
    vertices = np.asarray(mesh.vertices, dtype=float)
    source = np.concatenate([vertices.reshape(-1, 3), (0.5 * (vertices + np.roll(vertices, 1, axis=1))).reshape(-1, 3),
                             vertices.mean(axis=1)])
    x = np.asarray(x, dtype=float).ravel()
    z = np.zeros(x.size) if elevation is None else np.asarray(elevation, dtype=float).ravel()
    return cKDTree(source).query(np.column_stack([x, np.asarray(y, dtype=float).ravel(), z]))[0]


def _beside_trace(mesh, x, y, gap=1.0):
    """`(x, y)` with any point within `gap` m of the fault's surface trace, where a dislocation is singular, moved
    `2 gap` to one side of it. Points inside a cell, unlike observations, can fall there by chance."""
    vertices = np.asarray(mesh.vertices, dtype=float)
    top = np.abs(vertices[:, :, 2]) < 1e-3
    edges = [np.stack([vertices[on, i, :2], vertices[on, j, :2]], axis=1)
             for i, j in ((0, 1), (1, 2), (2, 0)) for on in [top[:, i] & top[:, j]]]
    edges = np.concatenate(edges)
    if not edges.size:
        return x, y
    start, along = edges[:, 0], edges[:, 1] - edges[:, 0]
    length2 = np.maximum(np.sum(along ** 2, axis=1), 1e-12)
    relative = np.column_stack([x, y])[:, None, :] - start[None]
    t = np.clip(np.sum(relative * along, axis=2) / length2, 0.0, 1.0)
    distance = np.linalg.norm(relative - t[:, :, None] * along, axis=2)
    nearest = np.argmin(distance, axis=1)
    on = distance[np.arange(nearest.size), nearest] < gap
    if not on.any():
        return x, y
    normal = np.column_stack([-along[:, 1], along[:, 0]]) / np.sqrt(length2)[:, None]
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    x[on] += 2.0 * gap * normal[nearest[on], 0]
    y[on] += 2.0 * gap * normal[nearest[on], 1]
    return x, y


def assemble_design(engine, mesh, basis, points, elevation=None, step=TOPOGRAPHY_STEP, quadrature=None):
    """The Green's matrix of `mesh` in `basis` at `points` (`x, y, look_e, look_n, look_u`).

    An engine that can integrate a basis function directly is given the basis, so a
    nodal column is the integral of the tent itself. One that cannot -- the closed-form
    triangular dislocation, which is defined on a patch of *constant* slip -- assembles
    per element and has the basis projected on afterwards. Both preserve the moment
    exactly; only the first gets the near-field shape of a linearly varying slip patch right.

    **Topography.** `elevation` (m, one per point, above the model's free surface) moves each point's free surface to
    its own height, the source deeper below it by as much (Williams & Wadge 1998). Points are evaluated on levels
    `step` apart, the fault lowered by each level (`FaultMesh.lowered`), and each point interpolated linearly between
    the two levels around its elevation, which is exact on a level and second order between. A layered engine keeps
    its layers under the surface, so they move with it. An engine with its own way (`native_topography`, as the voxel
    engine) is handed the elevations; one whose structure would stay put (`supports_topography` false) is refused.

    **Cell averages.** With `quadrature` (`slipsolve.sampling.cell_points`), each row is the average of the Green's
    functions over that sample's points, with the sample's look vector and elevation, rather than their value at
    `x, y`.

    An engine with a free surface of its own (`own_surface`, as `TopographyTDE`) takes the heights from it and
    `elevation` is not used.
    """
    if getattr(engine, "own_surface", False):
        elevation = None
    if quadrature is not None:
        rows = quadrature.rows
        looks = [np.asarray(p, dtype=float).ravel()[rows] for p in points[2:]]
        height = None if elevation is None else np.asarray(elevation, dtype=float).ravel()[rows]
        x, y = _beside_trace(mesh, quadrature.x, quadrature.y)
        if getattr(engine, "own_surface", False):            # averaged by the engine, before it solves for its surface
            return _assemble(engine, mesh, basis, (x, y, *looks), average=quadrature)
        return quadrature.average(assemble_design(engine, mesh, basis, (x, y, *looks), elevation=height, step=step))
    if elevation is None or not np.any(np.asarray(elevation, dtype=float)):
        return _assemble(engine, mesh, basis, points)
    if not getattr(engine, "supports_topography", True):
        raise NotImplementedError(f"{type(engine).__name__} holds structure that would not move with the fault, so the "
                                  "elevation shift does not apply to it yet")
    if getattr(engine, "native_topography", False):
        return engine.los_matrix(mesh, *points, basis=basis, elevation=elevation, step=step,
                                 **_mode_kwargs(basis))
    points = [np.asarray(p, dtype=float).ravel() for p in points]
    return _by_levels(elevation, step, points[0].size,
                      lambda depth, rows: _assemble(engine, mesh.lowered(depth), basis, [p[rows] for p in points]))


def _by_levels(elevation, step, n, evaluate):
    """The elevation shift's matrix: `evaluate(depth, rows)` gives the rows `rows` with the sources lowered by
    `depth`; each row is evaluated on the levels `step` apart around its elevation and interpolated between them."""
    elevation = np.asarray(elevation, dtype=float).ravel()
    if elevation.size != n or not np.all(np.isfinite(elevation)):
        raise ValueError("elevation needs one finite value per point")
    step = float(step)
    position = elevation / step
    low = np.floor(position)
    above = position - low                                       # the share of the upper level, in [0, 1)
    out = None
    for level in np.unique(np.concatenate([low, (low + 1.0)[above > 0]])):
        weight = np.where(low == level, 1.0 - above, 0.0) + np.where((low + 1.0 == level) & (above > 0), above, 0.0)
        rows = np.flatnonzero(weight > 0)
        g = evaluate(level * step, rows)
        if out is None:
            out = np.zeros((elevation.size, g.shape[1]))
        out[rows] += weight[rows, None] * g
    return out


def _mode_kwargs(basis):
    """The extra keyword an engine needs for `basis`'s components: `tensile=True` with opening."""
    return {"tensile": True} if _components(basis) == 3 else {}


def _assemble(engine, mesh, basis, points, **kwargs):
    if getattr(engine, "supports_basis", False):
        return engine.los_matrix(mesh, *points, basis=basis, **_mode_kwargs(basis), **kwargs)
    element_g = engine.los_matrix(mesh, *points, **_mode_kwargs(basis), **kwargs)
    if basis.name == "element":
        return element_g
    return element_g @ _blocked(basis.projection(), _components(basis))


def _projected_newton(N, g, lo, hi, fixed, x, max_iter):
    """`(at_lo, at_hi, x, steps, settled)`: the active set of the box QP, by Newton steps projected onto the box
    (Bertsekas 1982).

    Slower per set than primal-dual active set and duller near an easy answer, but the
    objective falls at every step, so it cannot cycle, and a step can move many variables onto
    their bounds at once. From `x`, clipped into the box. The caller solves on the final set.
    Under weak smoothing its steps can shrink before the set is right: `settled` is then false.
    """
    def objective(v):
        return 0.5 * v @ (N @ v) - g @ v

    x = np.clip(x, lo, hi)
    x[fixed] = lo[fixed]
    width = np.minimum(hi - lo, 1.0)
    width[~np.isfinite(width)] = 1.0
    near = _SNAP_TO_BOUND * width
    value = objective(x)
    exact_sets = None
    for step in range(1, int(max_iter) + 1):
        mu = N @ x - g
        # A variable a hair off its bound, and pushed onto it, goes there. Otherwise it would take
        # a step of its own and cut every other variable's short.
        snap_lo, snap_hi = (x <= lo + near) & (mu > 0.0) & ~fixed, (x >= hi - near) & (mu < 0.0) & ~fixed
        if snap_lo.any() or snap_hi.any():
            x = np.where(snap_lo, lo, np.where(snap_hi, hi, x))
            mu = N @ x - g
            value = objective(x)
        at_lo = fixed | ((x <= lo) & (mu > 0.0))
        at_hi = (x >= hi) & (mu < 0.0) & ~fixed
        key = (at_lo.tobytes(), at_hi.tobytes())
        if key == exact_sets:
            return at_lo, at_hi, x, step, True
        free = ~(at_lo | at_hi)
        direction = np.zeros(g.size)
        if free.any():
            direction[free] = cho_solve(cho_factor(N[np.ix_(free, free)], lower=True), -mu[free])
        alpha = 1.0
        while True:
            trial = np.clip(x + alpha * direction, lo, hi)
            new = objective(trial)
            if new <= value + _ARMIJO * float(mu @ (trial - x)) or alpha < _SMALLEST_STEP:
                break
            alpha *= 0.5
        unclipped = float(np.abs(trial - (x + direction)).max(initial=0.0)) <= _SNAP_TO_BOUND
        exact_sets = key if alpha == 1.0 and unclipped else None
        x, value = trial, new
    return at_lo, at_hi, x, int(max_iter), False


def _one_at_a_time(N, g, lo, hi, fixed, x, max_iter):
    """`(at_lo, at_hi, steps)`: the active set of the box QP by bounded-variable least squares (Stark and Parker 1995).

    From `x` toward the solution on the free variables, as far as the first bound in the way, which takes its
    variable. Once all are inside, the held variable that gains most by leaving its bound leaves it. The objective
    falls from set to set, so none comes back and the last is the minimiser's, however weak the smoothing. A step
    moves one variable, so this comes after the ways that move many.
    """
    x = np.clip(x, lo, hi)
    at_lo, at_hi = fixed | (x <= lo), (x >= hi) & ~fixed
    unit = 1.0 / np.sqrt(np.diag(N))                                    # variables in unlike units: one scale for all
    least = _LEAST_GAIN * float(np.abs(g * unit).max(initial=0.0))
    barred = np.zeros(g.size, dtype=bool)                               # freed, and back on its bound at once: rounding
    freed = -1
    for step in range(1, int(max_iter) + 1):
        held = at_lo | at_hi
        free = np.flatnonzero(~held)
        if free.size:
            block = cho_factor(N[np.ix_(free, free)], lower=True)
            toward = cho_solve(block, g[free] - N[np.ix_(free, held)] @ x[held]) - x[free]
            low, high = x[free] + toward < lo[free], x[free] + toward > hi[free]
            if low.any() or high.any():
                room = np.full(free.size, np.inf)
                room[low] = (lo[free][low] - x[free][low]) / toward[low]
                room[high] = (hi[free][high] - x[free][high]) / toward[high]
                first = int(np.argmin(room))
                share, k = max(float(room[first]), 0.0), free[first]
                x[free] = np.clip(x[free] + share * toward, lo[free], hi[free])
                x[k] = lo[k] if low[first] else hi[k]
                (at_lo if low[first] else at_hi)[k] = True
                if share > 0.0:
                    barred[:] = False
                elif k == freed:
                    barred[k] = True
                continue
            x[free] += toward
        gain = np.where(at_lo, g - N @ x, np.where(at_hi, N @ x - g, 0.0)) * unit
        gain[fixed | barred] = 0.0
        freed = int(np.argmax(gain))
        if gain[freed] <= least:
            return at_lo, at_hi, step
        at_lo[freed] = at_hi[freed] = False
    raise RuntimeError(f"the active set did not settle in {int(max_iter)} steps of one variable")


def box_qp(N, g, lo, hi, x0=None, max_iter=100):
    """Minimise `x'Nx/2 - g'x` under `lo <= x <= hi`, exactly, by primal-dual active set.

    The problem `SlipInversion.solve` hands `lsq_linear`, written in its
    normal equations. Each step holds the variables the current guess puts on a
    bound there and solves for the rest by Cholesky. It then moves onto its bound
    every free variable that crossed one, and off its bound every held variable
    whose gradient points inside. When a step changes nothing, every KKT condition
    holds, so the answer is the minimiser and not an approximation to it.

    `x0`, a nearby solution as in a sweep, picks the first guess (a variable
    within 0.1 mm of a bound starts on it), and the set then settles in a few
    steps. Without it every variable starts free.

    A variable whose limits coincide (within `FIXED_WIDTH`) is held there
    throughout, whatever its gradient: it was never free.

    Primal-dual active set can cycle when `N` is not an M-matrix, and on a kernel with
    most variables on a bound it does. If the set comes back to a guess already tried, or has not
    settled in `max_iter` steps, the set is found by `_projected_newton` instead, and if that does
    not settle soon, by `_one_at_a_time` from where it stopped; `escaped` says so. The answer
    depends only on the final set, so this changes nothing for a solve that settles on its own.

    Returns a namespace: `x`; `nit`, the steps taken; `at_lo`/`at_hi`, the
    final active set; `kkt`, the largest gradient left on a free variable
    relative to `max|g|`; `rcond`, LAPACK's 1-norm estimate of the
    reciprocal condition number of the free block, each variable scaled to a unit diagonal, which alone
    sets Cholesky's error (1 when nothing is free); and `escaped`.

    Raises `RuntimeError` if none settles, and `numpy.linalg.LinAlgError` if
    a free block is not positive definite.
    """
    g = np.asarray(g, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    has_lo, has_hi = np.isfinite(lo), np.isfinite(hi)
    fixed = has_lo & has_hi & (hi - lo <= FIXED_WIDTH)
    if x0 is None:
        at_lo = fixed.copy()
        at_hi = np.zeros(g.size, dtype=bool)
    else:
        at_lo = (has_lo & (x0 <= lo + 1e-4) & ~fixed) | fixed
        at_hi = has_hi & (x0 >= hi - 1e-4) & ~fixed

    def solved(at_lo, at_hi):
        """The solution on an active set, and what is needed to read it."""
        held = at_lo | at_hi
        free = ~held
        x = np.where(at_lo, lo, np.where(at_hi, hi, 0.0))
        block = factor = None
        if free.any():
            rhs = g[free] - N[np.ix_(free, held)] @ x[held]
            block = N[np.ix_(free, free)]
            factor = cho_factor(block, lower=True)
            x[free] = cho_solve(factor, rhs)
        return x, free, block, factor, N @ x - g

    tried = set()
    escaped = False
    limit = int(max_iter)
    for step in range(1, limit + 1):
        x, free, block, factor, mu = solved(at_lo, at_hi)
        new_lo = (has_lo & ((free & (x < lo)) | (at_lo & (mu > 0)))) | fixed
        new_hi = has_hi & ((free & (x > hi)) | (at_hi & (mu < 0))) & ~fixed
        if np.array_equal(new_lo, at_lo) and np.array_equal(new_hi, at_hi):
            break
        tried.add(np.packbits(at_lo).tobytes() + np.packbits(at_hi).tobytes())
        if np.packbits(new_lo).tobytes() + np.packbits(new_hi).tobytes() in tried:
            escaped = True
            break
        at_lo, at_hi = new_lo, new_hi
    else:
        escaped = True
    if escaped:
        start = np.clip(x, lo, hi)
        if x0 is not None:
            warm = np.clip(np.asarray(x0, dtype=float), lo, hi)
            if 0.5 * warm @ (N @ warm) - g @ warm < 0.5 * start @ (N @ start) - g @ start:
                start = warm
        at_lo, at_hi, last, more, settled = _projected_newton(N, g, lo, hi, fixed, start, min(limit, _NEWTON_STEPS))
        step += more
        if not settled:
            at_lo, at_hi, more = _one_at_a_time(N, g, lo, hi, fixed, last, max(limit, 20 * g.size))
            step += more
        x, free, block, factor, mu = solved(at_lo, at_hi)

    rcond = 1.0
    if factor is not None:
        size = np.sqrt(np.diag(block))                                  # metres of slip beside a ramp's columns
        rcond, info = lapack.dpocon(factor[0] / size[:, None],
                                    float((np.abs(block) / np.outer(size, size)).sum(axis=0).max()), uplo="L")
        rcond = float(rcond) if info == 0 else 0.0
    scale = max(float(np.abs(g).max(initial=0.0)), np.finfo(float).tiny)
    kkt = float(np.abs(mu[free]).max(initial=0.0)) / scale
    return SimpleNamespace(x=x, nit=step, at_lo=at_lo, at_hi=at_hi, kkt=kkt, rcond=rcond, escaped=escaped)


#: `_projected_newton`: a variable this close to a bound (as a share of its range, at most 1) and
#: pushed onto it goes there; the sufficient decrease; and the shortest step along the projection arc.
_SNAP_TO_BOUND = 1e-12
_ARMIJO = 1e-4
_SMALLEST_STEP = 1e-10
#: The steps `_projected_newton` is given: past these its steps have shrunk, and `_one_at_a_time` is faster.
_NEWTON_STEPS = 50
#: `_one_at_a_time`: a variable stays on its bound unless leaving gains more than this share of the largest gradient.
_LEAST_GAIN = 1e-12

#: Limits this close together fix a variable: `box_qp` holds it, and the scipy
#: solvers, which refuse equal limits and crawl on nearly equal ones, never see it
#: (`_free_system`). In the solve's own units: m, or m/yr.
FIXED_WIDTH = 1e-9


def _free_system(weighted, smooth, boundary, rhs, lo, hi):
    """The stacked system without its fixed variables: `(weighted, smooth, boundary, rhs, lo, hi, expand)`.

    A fixed variable's value moves to the right-hand side; `expand` puts it back in the
    solver's result. With none fixed everything passes through untouched.
    """
    free = hi - lo > FIXED_WIDTH
    if free.all():
        return weighted, smooth, boundary, rhs, lo, hi, lambda result: result
    value = lo[~free]
    moved = np.concatenate([weighted[:, ~free] @ value, smooth[:, ~free] @ value, boundary[:, ~free] @ value])

    def expand(result):
        x = lo.copy()
        x[free] = result.x
        result.x = x
        return result

    return weighted[:, free], smooth[:, free], boundary[:, free], rhs - moved, lo[free], hi[free], expand


#: Crustal shear modulus used for moment when no velocity model is supplied.
DEFAULT_SHEAR_MODULUS = 30e9

#: Sub-triangles per element edge in the integrated moment, `order**2` per element.
#:
#: The rigidity is averaged exactly over each piece; what the order resolves is the
#: slip magnitude, and its covariance with the rigidity inside a piece that
#: straddles a step. At 8 the relative error in moment is of order 1e-5 on
#: kilometre-scale elements and under 1e-3 on coarse ones with a rigidity step
#: inside a row. Do not sample the rigidity at points instead: that is first
#: order and erratic, set by where the points fall against each interface.
MOMENT_ORDER = 8

#: Default cap on trust-region iterations.
#:
#: Generous on purpose. Iteration count tracks *conditioning*, not problem size,
#: and not monotonically in the smoothing weight either: one weight in the middle
#: of a sweep can need several times the iterations of the weights either side.
#: A tight cap therefore silently truncates isolated points of an L-curve sweep
#: rather than the obvious rough end. Since a well-conditioned solve stops long
#: before the cap, raising it costs nothing where it is not needed.
DEFAULT_MAX_ITER = 400

#: Inner-solver tolerance handed to `lsq_linear`'s `lsmr` sub-problem.
#:
#: `"auto"` lets scipy tighten the inner tolerance as the outer trust-region
#: iteration converges, instead of solving every sub-problem to `atol=btol=0`
#: -- which is what scipy's `None` default does, and which makes `lsmr` run
#: to its own iteration cap on every outer step. Most of a solve is spent in
#: those matrix-vector products, so on a single solve this is several times
#: faster for the same answer.
#:
#: The win is not uniform in the smoothing weight: the adaptive tolerance loses
#: at both ends of a sweep and wins by about 2x in the middle, a modest net gain
#: over a whole sweep under `method="lsq_linear"`, which is why it is that
#: solver's default. Judge it over a sweep, never at one weight. Outer iteration count is
#: the wrong meter: `"auto"` solves each sub-problem loosely, so it routinely
#: takes *more* outer steps while doing less total work.
#:
#: Do not reach for `lsmr_maxiter` instead. A hard cap is not monotone: a
#: moderate cap can drive the outer loop into `DEFAULT_MAX_ITER` and return a
#: materially worse model while a smaller one is fine. The adaptive tolerance
#: has no such cliff.
DEFAULT_LSMR_TOL = "auto"

#: The solvers `SlipInversion.solve` offers. All minimise the same
#: objective under the same bounds.
#:
#: * `"active_set"`: the normal equations `(A'A + S'S + B'B) m = A'b`,
#:   solved exactly by `box_qp`. The default. `A'A` and `A'b` do not depend on
#:   the regularization, so they are formed once per inversion and kept; a sweep
#:   over smoothing weights then pays one small factorization per weight
#:   instead of a trust-region solve over every observation row.
#:   `slipsolve.sweep.DipSweep` uses the same solve.
#: * `"lsq_linear"`: scipy's trust-region solve of the stacked system, through
#:   `lsmr` on the operator. The fallback on large problems; it can stop short of
#:   the minimiser, by more as the smoothing weakens.
#: * `"lsq_linear_dense"`: the stacked system as a dense matrix, by scipy's
#:   bounded-variable least squares (`method="bvls"`) on its triangular factor,
#:   every column at unit length.
#:   An active set too, so it ends at the minimiser, and without the normal
#:   equations, so it stands far weaker smoothing. Its steps move one variable
#:   at a time and cost parameters**3 each, so it is for small problems.
#:
#: Normal equations square the condition number, so an active-set answer is
#: refused, with a warning, if its free block is worse conditioned than
#: `ACTIVE_SET_MAX_COND`, if its KKT residual exceeds
#: `ACTIVE_SET_MAX_KKT`, if a free block is not positive definite, or if
#: `box_qp` does not settle in any of its three ways. The fallback is `"lsq_linear_dense"` on
#: problems up to `EXACT_FALLBACK_MAX_PARAMS` parameters and
#: `"lsq_linear"` above.
METHODS = ("active_set", "lsq_linear_dense", "lsq_linear")

#: Largest 1-norm condition number an active-set solve's free block may have, each
#: parameter scaled to a unit diagonal: slip and ramps are in units of their own.
#: The answer's relative error is bounded by about this times machine epsilon.
ACTIVE_SET_MAX_COND = 1e12

#: The default limits on opening, in metres, for an inversion with `tensile=True`.
DEFAULT_OPENING = (-10.0, 10.0)

#: Largest gradient an active-set answer may leave on a free parameter,
#: relative to the largest gradient at zero slip.
ACTIVE_SET_MAX_KKT = 1e-8

#: Most parameters for which a refused active-set answer falls back to
#: `"lsq_linear_dense"` rather than `"lsq_linear"`. On a problem too badly
#: conditioned for its normal equations `lsq_linear` can stop well above
#: the minimum, at a place that differs between machines, where the dense solve
#: reaches it. A step of the dense solve grows as parameters**3, so
#: larger problems keep `lsq_linear`, which at moderate smoothing stops only
#: negligibly short.
EXACT_FALLBACK_MAX_PARAMS = 1000

#: `"lsq_linear_dense"`'s tolerance on the relative change in cost. Looser
#: values stop measurably above the minimum.
EXACT_FALLBACK_TOL = 1e-13


class SlipInversion:
    """A mesh, a set of observations, and the Green's matrix relating them.

    The Green's matrix is built once, on construction, and reused across every
    smoothing weight -- which is what makes an L-curve sweep cheap.

    Attributes
    ----------
    mesh : FaultMesh
        The fault.
    obs : Observations
        The samples.
    engine
        The Green's function engine.
    basis
        The slip parameterization, an `ElementBasis` or a `NodeBasis`.
    g : ndarray
        The Green's matrix, `(n_obs, n_slip)`: each sample's line-of-sight per unit slip of each
        parameter.
    tensile : bool
        Whether opening is solved for beside strike and dip slip. The parameters are then
        ordered strike-slip, dip-slip, opening, each over every basis function.
    d : ndarray
        Each sample's observed line-of-sight, in metres, positive toward the sensor.
    w : ndarray
        Each sample's weight.
    n_slip : int
        Number of slip parameters.
    n_ramp : int
        Number of ramp columns.
    """

    #: What `boundary_ratio` is multiplied by. A zero-slip row is `ratio * slip` beside
    #: data rows `weight * (misfit)`, so what it means depends on the weights and the units
    #: of the slip. A coseismic solve sets the ratio by hand, typically to 20-500 times the
    #: median row weight (about 1 on `sqrt_count` weights, a few thousand on one over sigma);
    #: the postseismic and interseismic modes set this instead: see `pinned_edges`.
    boundary_scale = 1.0

    #: A mask over the basis functions held at zero slip by zero-slip rows, as an edge is,
    #: whatever the `sides` of a solve: a sheet's lower edge where it ends on another sheet,
    #: which lies at no single depth. `None` pins nothing beyond the sides.
    pinned = None

    #: A mask over the basis functions whose second slip component is opening, not dip-slip, where
    #: a subclass has any (`slipsolve.interseismic`). Smoothing never runs from one kind to the other.
    opens = None

    def __init__(self, mesh, obs, engine=None, ramp="none", basis="element",
                 velocity_model=None, covariance=None, sees=None, extra_columns=None,
                 nuisance_prior=None, g=None, frame_looks=False, tensile=False, ts_ratio=1.0, averaging_mesh=None):
        """`engine` and `basis` choose the physics and the parameterization.

        `tensile=True` adds an opening (tensile) dislocation to every element or node, for
        dikes and sills, or to test whether a fault opened or closed as it slipped. Opening
        is positive when the two faces move apart. It takes an engine that computes it
        (`slipsolve.greens.HalfSpaceTDE` or `slipsolve.layered_tde.LayeredTDE`). The shear
        parameters keep their meaning: the design matrix gains one block of columns after
        them, and `solve` takes `opening=` limits for it. `ts_ratio` is the smoothing of
        opening, relative to `ss_ratio` and `ds_ratio`. It is set here, not in `solve`, so
        that the resolution and uncertainty tools see the same value.

        `ramp` adds unbounded per-track nuisance columns -- `"none"`,
        `"offset"`, `"linear"`, `"quadratic"` or `"cubic"`, or a
        `{track: kind}` dict with `"*"` for the rest, e.g. a cubic for the
        interferograms and an offset for pixel-offset tracks (see
        `slipsolve.regularize.ramp_columns`). Solving the ramp here
        is preferable to pre-removing it from the interferogram: a pre-removal
        fits the polynomial to the data alone and has to extrapolate under a
        masked signal region, while these columns are constrained jointly with
        the slip. Run `slipsolve.diagnostics.ramp_content` first to see what
        each degree would absorb.

        `velocity_model` is **not** used to compute Green's functions -- for a
        layered medium that information is already inside the engine's tables,
        and for a homogeneous half-space the displacements do not depend
        on rigidity at all (it cancels; only Poisson's ratio survives). What it is
        for is **moment**: `sum(mu * area * slip)` needs a rigidity, and without
        one every reported `Mw` silently assumes
        `DEFAULT_SHEAR_MODULUS` = 30 GPa. Pass the same
        `slipsolve.crust.VelocityModel` you built the tables from
        and every statistic -- `moment`, `moment_magnitude`, `to_text`,
        `repr` -- uses the rigidity of the layered crust instead.

        It matters more than it sounds: a crust whose shallowest layer is 9 GPa
        has a third of the default's rigidity there, which is exactly where a
        strike-slip fault's shallow slip sits.

        `covariance` replaces the per-observation weights with a full spatially
        correlated noise model: one
        `slipsolve.covariance.CovarianceModel` for every track, or
        a `{track: model}` mapping. The system is then solved whitened,
        `L^-1 G m = L^-1 d` with `Cd = L L'`, which is what
        `whiten` applies. `None` keeps the diagonal weights.

        `sees` restricts which faults of a mesh built by
        `slipsolve.mesh.FaultMesh.join` a track measures: `{track: [fault, ...]}`,
        faults by their position in the join. A track not named sees every fault.
        Made for an earthquake sequence whose radar pairs span every event while
        GNSS resolves each one: the GNSS for event 1 sees only the faults event 1
        broke, so its rows get zero Green's functions on the others, and the radar
        rows see the sum. That is exact when no fault slipped in more than one
        event; slip a fault took between two events (afterslip in the hours
        between) is assigned to whichever track sees it.

        `extra_columns` is `(matrix, labels)`: more nuisance columns, `(n_obs, m)`,
        beside the ramps and treated like them (unbounded, solved jointly, kept out of the
        fault's prediction). Block rotations are built this way
        (`slipsolve.interseismic.rotation_columns`), and so is anything with a
        known pattern and an unknown amplitude. A saved model carries the matrix.

        `nuisance_prior` is `{label pattern: sigma}` or `{label pattern: (mean, sigma)}`: a
        Gaussian prior on the nuisance coefficients whose `ramp_labels` match the pattern
        (`fnmatch.fnmatch`; the first pattern that matches a label sets it), as rows
        `(coefficient - mean) / sigma` beside the data. A bare sigma means a zero mean. So it
        means what it says only when the data rows are weighted by one over their noise
        (`Observations.concat(normalize="none")`). A ramp column is a monomial in the
        track's centred span-scaled coordinates, so `"asc:dx": 0.003` lets that
        gradient move about 3 mm (or mm/yr) across the track: how InSAR is tied to GNSS
        without giving the plane a free hand. A mean ties a coefficient to a value known from
        elsewhere: a block's rotation from a regional model, or a pattern's amplitude held at 1
        (`{"pattern:far_field": (1.0, 1e-4)}`). Every solve, blocked cross-validation, GCV and
        the re-solves of `slipsolve.uncertainty` use the mean.

        `g` is the Green's matrix when the caller has already built it,
        `(n_obs, basis.n_param)`; the engine is then used only to forward-model.

        `frame_looks` rotates each look vector into the local frame's axes
        (`slipsolve.sampling.frame_looks`). The Green's functions give displacement along the
        frame's x and y, and the frame's grid north turns away from true north with distance
        from its central meridian, by about the longitude offset times the sine of the
        latitude: 1 degree 150 km from it at 37 N, so 1.7% of the horizontal field lands in
        the wrong component. Off by default; worth it once the data reach a degree or more of
        longitude from the meridian at mid latitudes. A model solved this way forwards the same
        way: `SlipModel.forward` rotates the look vectors it is given, and its east and north,
        and `SlipModel.surface_displacement`'s, are geographic. With `g` given it records how
        `g` was built.

        `averaging_mesh` decides how finely each sample's cell is averaged, by its distance from
        the sample (`slipsolve.sampling.cell_points`); by default that is `mesh`. A dip sweep
        passes its reference mesh, so that every geometry sees the cells alike.
        """
        self.mesh = mesh
        self.obs = obs
        self.engine = engine or HalfSpaceTDE()
        self.tensile = bool(tensile)
        if self.tensile and not getattr(self.engine, "supports_tensile", False):
            raise ValueError(f"the {getattr(self.engine, 'name', type(self.engine).__name__)!r} engine does not "
                             "compute opening; use HalfSpaceTDE, LayeredTDE or TopographyTDE for tensile=True")
        if not float(ts_ratio) > 0:
            raise ValueError(f"ts_ratio must be positive, got {ts_ratio!r}")
        self.ts_ratio = float(ts_ratio)
        basis = make_basis(mesh, basis)
        if _components(basis) != (3 if self.tensile else 2):
            basis = copy.copy(basis)                       # the caller's basis is theirs
            basis.n_components = 3 if self.tensile else 2
        self.basis = basis
        self.velocity_model = velocity_model

        if mesh.frame is not None and obs.ds.attrs.get("frame") is not None:
            mesh.frame.require_match(obs.ds.attrs["frame"], "Observations")

        ds = obs.ds
        self.d = np.asarray(ds["los"].values, dtype=float)
        self.w = np.asarray(ds["weight"].values, dtype=float)
        self.exact_basis = bool(getattr(self.engine, "supports_basis", False))
        self.use_frame_looks = bool(frame_looks)
        if g is None:
            if self.use_frame_looks and ds.attrs.get("frame") is None:
                raise ValueError("frame_looks needs the observations' LocalFrame, which these do not carry")
            looks = (obs.frame_looks() if self.use_frame_looks
                     else (ds["look_e"].values, ds["look_n"].values, ds["look_u"].values))
            points = (ds["x"].values, ds["y"].values, *looks)
            near = mesh if averaging_mesh is None else averaging_mesh
            quadrature = (cell_points(ds, source_distance(near, points[0], points[1], obs_elevation(obs)))
                          if "quad_w" in ds else None)
            if quadrature is not None and averaging_mesh is not None:    # a part of `near` must move the same points
                quadrature.x, quadrature.y = _beside_trace(near, quadrature.x, quadrature.y)
            self.g = assemble_design(self.engine, mesh, self.basis, points, elevation=obs_elevation(obs),
                                     quadrature=quadrature)
        else:
            self.g = np.asarray(g, dtype=float)
            if self.g.shape != (obs.n, self.basis.n_param):
                raise ValueError(f"g has shape {self.g.shape}; this problem needs "
                                 f"{(obs.n, self.basis.n_param)}")

        self.sees = None
        if sees:
            if g is not None and np.shares_memory(self.g, g):
                self.g = self.g.copy()                       # the caller's matrix is theirs: zero a copy
            self._restrict_views(sees)

        self.extra_columns = None
        if extra_columns is not None:
            matrix, labels = extra_columns
            matrix = np.asarray(matrix, dtype=float)
            labels = [str(label) for label in labels]
            if matrix.ndim != 2 or matrix.shape != (obs.n, len(labels)):
                raise ValueError(f"extra_columns has shape {matrix.shape} with {len(labels)} "
                                 f"labels; expected ({obs.n}, {len(labels)})")
            self.extra_columns = (matrix, labels)

        self.ramp_kind = ramp_spec(ramp)
        check_ramp_tracks(self.ramp_kind, obs.tracks)
        self.ramp, self.ramp_labels = self._nuisance_columns(self.ramp_kind)
        self.n_slip = self.basis.n_param
        self.n_ramp = self.ramp.shape[1]

        self.nuisance_prior = None
        if nuisance_prior:
            self.nuisance_prior = {str(k): _prior_entry(k, v) for k, v in nuisance_prior.items()}
            for pattern in self.nuisance_prior:
                if not any(fnmatch(label, pattern) for label in self.ramp_labels):
                    raise ValueError(f"nuisance_prior pattern {pattern!r} matches no nuisance "
                                     f"column; they are {self.ramp_labels}")

        self.covariance = covariance
        self._chol = self._track_rows = None
        if covariance is not None:
            self._build_whitening(covariance)

    def fault_labels(self):
        """The joined fault each basis function belongs to, `(n_basis,)`.

        Read from the counts `slipsolve.mesh.FaultMesh.join` records, so it
        follows the join's order. A mesh that was not joined is one fault, label 0.
        """
        key = "joined_nodes" if self.basis.name == "node" else "joined_elements"
        counts = self.mesh.attrs.get(key)
        if counts is None:
            return np.zeros(self.basis.n_basis, dtype=int)
        labels = np.repeat(np.arange(len(counts)), np.asarray(counts, dtype=int))
        if labels.size != self.basis.n_basis:
            raise ValueError(
                f"mesh.attrs[{key!r}] sums to {labels.size} but the {self.basis.name} basis "
                f"has {self.basis.n_basis} functions; was the mesh rebuilt after the join?")
        return labels

    def _restrict_views(self, sees):
        """Zero the Green's functions of the faults each named track does not see."""
        labels = self.fault_labels()
        n_faults = int(labels.max()) + 1
        track = np.asarray(self.obs.ds["track"].values, dtype=object).astype(str)
        unknown = sorted(set(map(str, sees)) - set(track))
        if unknown:
            raise ValueError(f"sees names track(s) {unknown} not in the observations")
        recorded = {}
        for name, faults in sees.items():
            faults = sorted({int(f) for f in faults})
            if not faults or min(faults) < 0 or max(faults) >= n_faults:
                raise ValueError(f"sees[{name!r}] = {faults}: faults are 0..{n_faults - 1}")
            hidden = ~np.isin(labels, faults)
            cols = np.concatenate([np.flatnonzero(hidden) + k * self.basis.n_basis
                                   for k in range(_components(self.basis))])
            rows = np.flatnonzero(track == str(name))
            self.g[np.ix_(rows, cols)] = 0.0
            recorded[str(name)] = faults
        self.sees = recorded

    def _build_whitening(self, covariance):
        """Cholesky factors of `Cd`, one block per track."""
        from .covariance import cell_ratio_warning, covariance_blocks, whitening_factors

        normalize = self.obs.ds.attrs.get("normalize")
        if normalize not in (None, "none"):
            raise ValueError(
                f"Observations were concatenated with normalize={normalize!r}, "
                "which scales each track by its own sample count -- the same job "
                "a covariance model does, and does properly. Passing both states "
                "the relative track weighting twice. Re-run "
                'Observations.concat(..., normalize="none") and let the '
                "covariance set the weights."
            )

        blocks = covariance_blocks(self.obs)
        self._chol = whitening_factors(self.obs, covariance)
        self._track_rows = {key: rows for key, (_, rows) in blocks.items()}
        for name in dict.fromkeys(track for track, _ in blocks.values()):
            model = (covariance if not isinstance(covariance, dict)
                     else covariance[name])
            message = cell_ratio_warning(self.obs, model, track=name)
            if message is not None:
                warnings.warn(f"track {name!r}: {message}", RuntimeWarning,
                              stacklevel=3)

    def whiten(self, values):
        """Left-multiply by `Cd^-1/2` -- or by the diagonal weights if no `Cd`.

        Every place the design matrix or the data meets the solver goes through
        here, so that the resolution matrix, the data importance and the ramp
        diagnostics all describe the system that was actually solved. Missing one
        of them is caught by `trace(R) == trace(N)`, which holds only when both
        halves whiten the same `A`.

        Takes a vector or a matrix; whitening is applied down the observation
        axis in both cases.
        """
        values = np.asarray(values, dtype=float)
        if self._chol is None:
            return values * (self.w[:, None] if values.ndim == 2 else self.w)

        out = np.empty_like(values)
        for name, factor in self._chol.items():
            rows = self._track_rows[name]
            out[rows] = solve_triangular(factor, values[rows], lower=True)
        return out

    @property
    def n_param(self):
        """Number of unknowns: the slip parameters plus the ramp columns."""
        return self.n_slip + self.n_ramp

    def _nuisance_columns(self, kind):
        """`(matrix, labels)`: the ramps of `kind` followed by `extra_columns`."""
        matrix, labels = ramp_columns(self.obs, kind)
        if self.extra_columns is None:
            return matrix, labels
        extra, extra_labels = self.extra_columns
        return np.hstack([matrix, extra]), list(labels) + list(extra_labels)

    def prior_rows(self):
        """Regularisation rows beside the zero-slip edges, `(k, n_param)`, or `None`.

        No smoothing weight touches them. Here, the nuisance priors; subclasses add
        their own (`TimeDependentInversion`).
        """
        if not self.nuisance_prior:
            return None
        columns, weights = [], []
        for i, (_, sigma) in self._matched_priors():
            columns.append(self.n_slip + i)
            weights.append(1.0 / sigma)
        return sp.csr_matrix((weights, (np.arange(len(columns)), columns)),
                             shape=(len(columns), self.n_param))

    def _matched_priors(self):
        """`[(nuisance index, (mean, sigma)), ...]`: each nuisance column's prior, by its first matching pattern."""
        out = []
        for i, label in enumerate(self.ramp_labels):
            for pattern, value in (self.nuisance_prior or {}).items():
                if fnmatch(label, pattern):
                    out.append((i, _mean_sigma(value)))
                    break
        return out

    def prior_mean(self):
        """`(n_param,)`: each parameter's prior mean, zero but where `nuisance_prior` gives one.

        The target of the regularisation rows is these rows times this vector (`prior_target`),
        so the zero-slip edges and the `temporal` ties, which touch no nuisance column, keep a
        zero target whatever the means.
        """
        mean = np.zeros(self.n_param)
        for i, (value, _) in self._matched_priors():
            mean[self.n_slip + i] = value
        return mean

    def with_ramp(self, kind):
        """The same inversion with a different nuisance ramp, **sharing** `G`.

        Only the ramp block depends on `kind`, and it costs milliseconds while
        the Green's matrix costs tens of seconds -- so comparing two ramp degrees
        is affordable, which is what makes
        `slipsolve.diagnostics.ramp_sweep` a routine check rather
        than an hour of re-assembly. The copy shares `g` by reference; nothing
        writes to it.
        """
        other = copy.copy(self)
        other.ramp_kind = ramp_spec(kind)
        check_ramp_tracks(other.ramp_kind, self.obs.tracks)
        other.ramp, other.ramp_labels = other._nuisance_columns(other.ramp_kind)
        other.n_ramp = other.ramp.shape[1]
        return other

    # -- solving -----------------------------------------------------------
    def solve(self, smoothing=None, ss_ratio=1.0, ds_ratio=3.0,
              boundary_ratio=None, sides=("bottom", "left", "right"),
              polarity=None, strike=(-10.0, 10.0), dip=(-10.0, 10.0),
              max_iter=DEFAULT_MAX_ITER, tol=1e-10,
              lsmr_tol=DEFAULT_LSMR_TOL, smooth_weighting="uniform", verbose=0,
              method="active_set", opening=None):
        """Solve for slip at one smoothing weight; returns a `SlipModel`.

        `smoothing=None` is `DEFAULT_SMOOTHING`, or for data in units of their noise (a covariance model, or weights
        of one over the noise) the weight blocked cross-validation picks (`cross_validated_smoothing`): no fixed
        number serves there. `boundary_ratio=None` is 1, or, again for data in units of their noise, a ratio large
        enough to hold the edges (`resolve_boundary_ratio`).

        On an inversion built with `tensile=True`, `opening` is the limits on opening, in
        metres, `(-10, 10)` by default: `(0, 10)`, or a `polarity` of `(0, 0, 1)`, forbids
        closing, as for a dike. Its smoothing is the inversion's `ts_ratio`.

        `method` is `"active_set"` (the default) or one of its fallbacks,
        `"lsq_linear_dense"` and `"lsq_linear"`; see `METHODS`. All solve the
        same bounded problem. `max_iter` caps the active-set steps and the
        trust-region iterations of `"lsq_linear"`; the dense solve takes at least
        `50 x parameters`. `tol` and `lsmr_tol` are `"lsq_linear"`'s alone. The
        model's `options["method"]` records the solver that produced it: when an
        active-set answer was refused, `"lsq_linear_dense"` up to
        `EXACT_FALLBACK_MAX_PARAMS` parameters and `"lsq_linear"` above.

        `lsmr_tol` is the inner least-squares tolerance; see
        `DEFAULT_LSMR_TOL` for why the default is `"auto"` and not
        scipy's `None`.

        `smooth_weighting` applies only to the *element* basis: `"length"`
        turns the neighbour smoother from a difference into a gradient, which is
        what a mesh with widely varying element size needs. The node basis's
        Laplace-Beltrami operator is already area- and shape-weighted and
        ignores it.
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if self.tensile:
            opening = DEFAULT_OPENING if opening is None else opening
        elif opening is not None:
            raise ValueError("opening= needs an inversion built with tensile=True")
        boundary_ratio = resolve_boundary_ratio(self, boundary_ratio)
        if smoothing is None:
            smoothing = DEFAULT_SMOOTHING
            if self.boundary_scale == 1.0 and noise_weighted(self):
                smoothing = cross_validated_smoothing(
                    self, ss_ratio=ss_ratio, ds_ratio=ds_ratio, boundary_ratio=boundary_ratio, sides=sides,
                    polarity=polarity, strike=strike, dip=dip, smooth_weighting=smooth_weighting,
                    **({"opening": opening} if self.tensile else {}))
        smooth, boundary = regularization_blocks(self, ss_ratio, ds_ratio, boundary_ratio,
                                                 sides, smooth_weighting)
        lo, hi = slip_bounds(self.basis.n_basis, strike, dip, polarity, opening=opening)

        if self.n_ramp:
            # Nuisance columns are unbounded and unregularized (unless a prior was
            # asked for): their whole job is to soak up whatever the slip model
            # should not be explaining.
            lo = np.concatenate([lo, np.full(self.n_ramp, -np.inf)])
            hi = np.concatenate([hi, np.full(self.n_ramp, np.inf)])

        scaled_smooth = scale_smoothing(smooth, smoothing, shear_rows(self, smooth))

        result = None
        if method == "active_set":
            result, problem = self._solve_active_set(scaled_smooth, boundary, lo, hi,
                                                     max_iter, verbose)
            if result is None:
                method = ("lsq_linear_dense" if self.n_param <= EXACT_FALLBACK_MAX_PARAMS
                          else "lsq_linear")
                warnings.warn(f"the active-set solve was refused ({problem}); solved "
                              f"with {method} instead", RuntimeWarning, stacklevel=2)
        if method == "lsq_linear_dense":
            result = self._solve_lsq_dense(scaled_smooth, boundary, lo, hi, max_iter, verbose)
        elif result is None:
            method = "lsq_linear"
            result = self._solve_lsq(scaled_smooth, boundary, lo, hi, max_iter,
                                     tol, lsmr_tol, verbose)

        tensile_options = ({"tensile": True, "ts_ratio": float(self.ts_ratio),
                            "opening": [np.asarray(v, dtype=float).tolist() for v in opening]}
                           if self.tensile else {})
        return self._model(
            result.x, result,
            smoothing=(float(smoothing) if np.ndim(smoothing) == 0
                       else np.asarray(smoothing, dtype=float)),
            smooth_matrix=smooth,
            options={
                **tensile_options,
                "ss_ratio": float(ss_ratio), "ds_ratio": float(ds_ratio),
                "boundary_ratio": float(boundary_ratio), "sides": list(sides),
                "polarity": None if polarity is None else list(polarity),
                # Limits may be one per parameter; JSON-able either way.
                "strike": [np.asarray(v, dtype=float).tolist() for v in strike],
                "dip": [np.asarray(v, dtype=float).tolist() for v in dip],
                "max_iter": int(max_iter),
                "lsmr_tol": lsmr_tol, "method": method,
                "smooth_weighting": str(smooth_weighting),
                # Carried so a reloaded model can rebuild the ramp columns and
                # separate the nuisance surface from the fault's own prediction.
                "ramp": getattr(self, "ramp_kind", "none"),
                # Carried so a saved model keeps its own rigidity; without it a
                # reloaded layered model would report a 30 GPa moment.
                "velocity_model": (None if self.velocity_model is None
                                   else self.velocity_model.to_dict()),
                # Carried so a saved model keeps its rigidity contrast: the moment
                # uses it, and a reloaded half-space model forwards through it.
                "bimaterial": (self.engine.describe() if hasattr(self.engine, "describe")
                               else None),
                # A topography engine's surface, so a reloaded model predicts on the same ground.
                "topography": (self.engine.description() if getattr(self.engine, "own_surface", False)
                               else None),
                # Which faults each track was allowed to see; None = all of them.
                "sees": getattr(self, "sees", None),
                "nuisance_prior": self.nuisance_prior,
                # Carried so the model forwards in the axes it was solved in.
                "frame_looks": bool(getattr(self, "use_frame_looks", False)),
            },
        )

    def _model(self, x, result, smoothing, smooth_matrix, options):
        """The model a solve returns; subclasses return their own kind."""
        return SlipModel(self, x, result, smoothing, smooth_matrix, options)

    def _solve_lsq(self, smooth, boundary, lo, hi, max_iter, tol, lsmr_tol, verbose):
        """`method="lsq_linear"`: the stacked system through scipy's trust region."""
        design = np.hstack([self.g, self.ramp]) if self.n_ramp else self.g
        weighted = self.whiten(design)
        rhs = np.concatenate([
            self.whiten(self.d),
            np.zeros(smooth.shape[0]),
            prior_target(self, boundary),
        ])

        weighted, smooth, boundary, rhs, lo, hi, expand = _free_system(weighted, smooth, boundary, rhs, lo, hi)
        operator = _StackedOperator(weighted, smooth, boundary)
        return expand(lsq_linear(
            operator, rhs, bounds=(lo, hi),
            lsq_solver="lsmr", max_iter=max_iter, tol=tol,
            lsmr_tol=lsmr_tol, verbose=verbose,
        ))

    def _solve_lsq_dense(self, smooth, boundary, lo, hi, max_iter, verbose):
        """`method="lsq_linear_dense"`: the stacked system as a dense matrix, solved exactly.

        `lsq_linear`'s bounded-variable least squares on `R` of the stacked system's
        `QR`, whose condition number is the square root of the normal equations' and
        whose size does not depend on the number of rows. The columns are scaled to
        unit length first: which variable leaves its bound next is decided by the largest
        gradient, and between columns of unlike units that can stall above the minimum.
        (A trust region with exact inner solves runs out of steps far above it.)
        """
        design = np.hstack([self.g, self.ramp]) if self.n_ramp else self.g
        rhs = np.concatenate([
            self.whiten(self.d),
            np.zeros(smooth.shape[0]),
            prior_target(self, boundary),
        ])
        weighted, smooth, boundary, rhs, lo, hi, expand = _free_system(self.whiten(design), smooth, boundary,
                                                                       rhs, lo, hi)
        stacked = np.vstack([weighted, smooth.toarray(), boundary.toarray()])
        length = np.linalg.norm(stacked, axis=0)
        length[length == 0.0] = 1.0
        q, r = qr(stacked / length, mode="economic")
        inside = q.T @ rhs
        result = lsq_linear(r, inside, bounds=(lo * length, hi * length), method="bvls", tol=EXACT_FALLBACK_TOL,
                            max_iter=max(int(max_iter), 50 * r.shape[1]), verbose=verbose)
        result.x = np.where(result.active_mask < 0, lo, np.where(result.active_mask > 0, hi, result.x / length))
        result.cost += 0.5 * max(float(rhs @ rhs - inside @ inside), 0.0)            # what no slip can reach
        return expand(result)

    def _data_block(self):
        """`(WA)'(WA)` and `(WA)'(Wd)`, the half of the normal equations the data set.

        Neither depends on the regularization, so they are kept between solves
        and a sweep forms them once. The cache holds while `G`, the ramp and
        the whitening are the same objects (nothing writes to `G` in place; see
        `with_ramp`) and the data and weights the same *values*: `d` can
        be the observation dataset's own buffer, so an in-place edit must not
        find a stale block. The last answer rides along as the next warm start.
        """
        chol = getattr(self, "_chol", None)
        cached = getattr(self, "_normal_cache", None)
        if (cached is not None and cached.g is self.g and cached.ramp is self.ramp
                and cached.chol is chol and np.array_equal(cached.d, self.d)
                and np.array_equal(cached.w, self.w)):
            return cached
        design = np.hstack([self.g, self.ramp]) if self.n_ramp else self.g
        weighted = self.whiten(design)
        block = SimpleNamespace(
            g=self.g, ramp=self.ramp, chol=chol, d=self.d.copy(), w=self.w.copy(),
            normal=weighted.T @ weighted, rhs=weighted.T @ self.whiten(self.d),
            last=None,
        )
        self._normal_cache = block
        return block

    def _solve_active_set(self, smooth, boundary, lo, hi, max_iter, verbose):
        """`method="active_set"`: `(result, None)`, or `(None, why)` if refused.

        Refused under the conditions `METHODS` lists; the caller warns and
        falls back (`EXACT_FALLBACK_MAX_PARAMS`).
        """
        block = self._data_block()
        total = block.normal + (smooth.T @ smooth + boundary.T @ boundary).toarray()
        target = prior_target(self, boundary)
        rhs = block.rhs + boundary.T @ target if np.any(target) else block.rhs
        problem = None
        try:
            qp = box_qp(total, rhs, lo, hi, x0=block.last, max_iter=max_iter)
        except (RuntimeError, np.linalg.LinAlgError) as err:
            problem = str(err)
        else:
            cond = 1.0 / qp.rcond if qp.rcond > 0 else np.inf
            if cond > ACTIVE_SET_MAX_COND:
                problem = f"its free block's condition number is ~{cond:.1e}"
            elif qp.kkt > ACTIVE_SET_MAX_KKT:
                problem = f"its KKT residual is {qp.kkt:.1e}"
        if problem is not None:
            return None, problem

        x = qp.x
        block.last = x
        n = self.n_slip
        prediction = self.g @ x[:n] + (self.ramp @ x[n:] if self.n_ramp else 0.0)
        misfit = self.whiten(self.d - prediction)
        rough, edge = smooth @ x, boundary @ x - target
        free = ~(qp.at_lo | qp.at_hi)
        if verbose:
            print(f"active set: {qp.nit} steps, {int(free.sum())} of {x.size} "
                  f"parameters free, condition ~{1.0 / qp.rcond:.1e}, KKT {qp.kkt:.1e}")
        return SimpleNamespace(
            x=x, status=1, nit=qp.nit, success=True, method="active_set",
            cost=0.5 * float(misfit @ misfit + rough @ rough + edge @ edge),
            optimality=float(np.abs((total @ x - rhs)[free]).max(initial=0.0)),
            kkt=qp.kkt, condition=1.0 / qp.rcond,
            active_mask=np.where(qp.at_lo, -1, np.where(qp.at_hi, 1, 0)),
            message=f"active set settled in {qp.nit} steps; KKT residual {qp.kkt:.1e}",
        ), None

    def l_curve(self, smoothing_values, **kwargs):
        """Solve at each smoothing weight and tabulate misfit against roughness.

        The corner of the resulting curve is the conventional choice of weight --
        past it the model stops improving the fit and only gets rougher. Returned
        as an `xarray.Dataset` so it can be persisted and plotted; the
        models themselves come back in `models`.

        Swept from **large to small** smoothing deliberately: a smoother problem
        is better conditioned and converges in fewer iterations, and the sweep's
        total cost is dominated by its roughest end.

        The default solver, `method="active_set"` (see `METHODS`), forms the
        data half of the normal equations once for the whole sweep, and each
        weight starts from the previous weight's active set.

        The sweep is serial on purpose; a worker pool gains almost nothing, for
        two reasons:

        * **Load imbalance dominates.** The weights do not cost the same, and the
          most expensive is usually one that runs to `DEFAULT_MAX_ITER` -- whose
          result is meaningless (`converged` is False) and should be dropped,
          not parallelised.
        * **Threads cannot overlap the solver.** The dense products already use
          multi-threaded BLAS, and under `method="lsq_linear"` scipy's `lsmr` is
          pure Python, so its iteration loop holds the GIL between products.

        What makes a sweep faster is the active set's warm start (under
        `"lsq_linear"`, `DEFAULT_LSMR_TOL`) and dropping the weights that never
        converge. Green's assembly is serial too; see `slipsolve.greens`.
        """
        import xarray as xr

        values = np.sort(np.asarray(smoothing_values, dtype=float))[::-1]
        models = [self.solve(smoothing=v, **kwargs) for v in values]

        rows = []
        for model in models:
            rows.append((model.rms_misfit, model.roughness, model.variance_reduction,
                         model.max_slip, model.moment_magnitude,
                         int(model.result.nit), int(model.result.status),
                         bool(model.converged), model.max_opening))

        rows = np.array(rows, dtype=float)
        ds = xr.Dataset(
            {
                "rms_misfit": ("smoothing", rows[:, 0]),
                "roughness": ("smoothing", rows[:, 1]),
                "variance_reduction": ("smoothing", rows[:, 2]),
                "max_slip": ("smoothing", rows[:, 3]),
                "moment_magnitude": ("smoothing", rows[:, 4]),
                "iterations": ("smoothing", rows[:, 5].astype(int)),
                "status": ("smoothing", rows[:, 6].astype(int)),
                "converged": ("smoothing", rows[:, 7].astype(bool)),
            },
            coords={"smoothing": values},
        )
        if self.tensile:
            ds["max_opening"] = ("smoothing", rows[:, 8])
        ds.attrs["n_observations"] = self.obs.n
        ds.attrs["n_parameters"] = self.n_param
        return ds, models

    def __repr__(self):
        return (f"<SlipInversion obs={self.obs.n} elements={self.mesh.n_elements} "
                f"params={self.n_param}>")


class _StackedOperator(LinearOperator):
    """`[dense; sparse; sparse]` applied without materialising the stack.

    Keeping the smoothing and boundary blocks sparse is not a micro-optimisation:
    at realistic sizes the smoothing block has more rows than the data does, and
    densifying it would both dominate memory and make every matrix-vector product
    several times more expensive than the physics it is regularising.
    """

    def __init__(self, dense, *sparse_blocks):
        self.dense = dense
        self.blocks = [b for b in sparse_blocks if b.shape[0] > 0]
        rows = dense.shape[0] + sum(b.shape[0] for b in self.blocks)
        super().__init__(dtype=np.float64, shape=(rows, dense.shape[1]))

    def _matvec(self, x):
        x = np.asarray(x, dtype=float).ravel()
        return np.concatenate([self.dense @ x] + [b @ x for b in self.blocks])

    def _rmatvec(self, y):
        y = np.asarray(y, dtype=float).ravel()
        n = self.dense.shape[0]
        out = self.dense.T @ y[:n]
        for block in self.blocks:
            out = out + block.T @ y[n:n + block.shape[0]]
            n += block.shape[0]
        return out


class SlipModel:
    """A solved slip distribution, with its fit statistics and provenance.

    Attributes
    ----------
    strike_slip : ndarray
        Strike-slip of each basis function (element or node), in metres; positive is
        left-lateral.
    dip_slip : ndarray
        Dip-slip of each basis function, in metres; see the conventions page for its sign.
    opening : ndarray
        Opening of each basis function, in metres, positive when the faces move apart;
        zero unless the inversion was built with `tensile=True`.
    ramp : ndarray
        The fitted nuisance coefficients, in the order of `ramp_labels`.
    ramp_labels : list of str
        `"{track}:{term}"` for each ramp column, such as `"asc:offset"`.
    data : ndarray
        Each sample's observed line-of-sight, in metres.
    prediction : ndarray
        The model's line-of-sight at each sample, slip and ramp together.
    residual : ndarray
        Observed minus modelled.
    x : ndarray
        The whole solution: strike-slip, dip-slip, opening if any, then the ramp.
    smoothing : float or ndarray
        The smoothing weight it was solved with.
    options : dict
        The solve's other settings: smoothing ratios, bounds, polarity, method, ramp, rigidity.
    mesh : FaultMesh
        The fault.
    obs : Observations
        The samples.
    basis
        The slip parameterization.
    result
        The solver's own result.
    """

    STAGE = "slip_model"

    def __init__(self, inversion, x, result, smoothing, smooth_matrix, options):
        self.mesh = inversion.mesh
        self.obs = inversion.obs
        self.x = np.asarray(x, dtype=float)
        self.result = result
        self.smoothing = smoothing
        self.options = options
        self._smooth = smooth_matrix
        self._inversion = inversion

        self.basis = getattr(inversion, "basis", None) or make_basis(self.mesh)
        n = self.basis.n_basis
        self.strike_slip = self.x[:n]
        self.dip_slip = self.x[n:2 * n]
        self.ramp = self.x[_components(self.basis) * n:]
        self.ramp_labels = inversion.ramp_labels

        design = (np.hstack([inversion.g, inversion.ramp])
                  if inversion.n_ramp else inversion.g)
        self.prediction = design @ self.x
        self.data = inversion.d
        #: Observed minus modelled, the geodetic convention -- so a positive
        #: residual is displacement the model failed to account for, and the
        #: residual map reads in the same sense as the data map beside it.
        self.residual = self.data - self.prediction
        self._ramp_design = inversion.ramp
        extra = getattr(inversion, "extra_columns", None)
        self._extra_design = None if extra is None else extra[0]

    # -- fit ---------------------------------------------------------------
    @property
    def inversion(self):
        """The `SlipInversion` this model came out of.

        Worth having in public because the Green's matrix is the expensive part
        and it is already built: re-solving at another smoothing weight, or
        sweeping `SlipInversion.l_curve`, costs nothing extra through this
        handle and a full re-assembly without it. That matters most after
        `slipsolve.predict.iterate_sampling`, which returns a model
        built on observations the caller never assembled a matrix for.

        A model from `load` has no matrix -- `G` is deliberately not
        saved -- so the object comes back with `g is None` and can be read but
        not re-solved.
        """
        return self._inversion

    @property
    def converged(self):
        """True if the solver stopped on a tolerance rather than the iteration cap.

        Every statistic below is meaningless otherwise, which is why it is a
        property of the model and not something buried in a log line.
        """
        # The solver's own verdict: an accepted active-set solve is exact (status 1), lsq_linear's status 0 is its
        # iteration cap. The count itself is no test: the dense fallback's cap is above max_iter, and an exact solve
        # can settle on its last allowed step.
        return bool(self.result.status > 0)

    @property
    def variance_reduction(self):
        """Percentage of the data's variance explained by the model."""
        total = float(self.data @ self.data)
        if total == 0:
            return 0.0
        return 100.0 * (total - float(self.residual @ self.residual)) / total

    @property
    def rms_misfit(self):
        """Root-mean-square of `residual`, unweighted, in metres."""
        return float(np.sqrt(np.mean(self.residual ** 2)))

    @property
    def chi_square(self):
        """`r' Cd^-1 r` -- the misfit in the metric that was actually minimised.

        `variance_reduction` and `rms_misfit` are computed on the
        **unweighted** residual, so with a covariance model they report a
        different quantity from the one the solver optimised. Both are still
        worth having -- rms in millimetres is what a reader understands -- but
        this is the one that says whether the fit is consistent with the stated
        noise.

        **`None` unless a covariance model was supplied**, and that is the
        point rather than a limitation. Without one the whitening is a
        multiplication by `1/sqrt(n)`, so the sum of squares comes out around
        `1e-4` times the residual norm -- a number in arbitrary units that looks
        like a chi-square, reads as a spectacularly good fit, and means nothing.
        A statistic that is only interpretable against a stated noise model should
        be absent when no noise model was stated.

        Also `None` for a model whose inversion is gone (a loaded one), since
        whitening needs the covariance factors and those are not saved.
        """
        inversion = self._inversion
        if inversion is None or not hasattr(inversion, "whiten"):
            return None
        if getattr(inversion, "covariance", None) is None:
            return None
        whitened = inversion.whiten(self.residual)
        return float(whitened @ whitened)

    @property
    def reduced_chi_square(self):
        """`chi_square` per observation. **1.0 means the fit matches the noise.**

        Above 1 the model cannot explain the data to within its stated errors --
        either the noise model is optimistic or the fault geometry is wrong. Below
        1 the data is being over-fitted, or the noise was over-estimated.

        Divided by the observation count rather than by a degree-of-freedom count,
        deliberately. The nominal `n_obs - n_param` is meaningless here: this
        problem routinely has more parameters than observations and the number
        would go negative. The honest denominator is `n_obs - trace(R)`, and
        since a heavily damped inversion resolves only tens of parameters against
        thousands of observations, `n_obs` is usually within a few percent of it.
        Take `trace(R)` from `slipsolve.resolution.resolution_report` when that
        matters.
        """
        chi2 = self.chi_square
        if chi2 is None:
            return None
        return chi2 / max(self.data.size, 1)

    @property
    def roughness(self):
        """RMS of the smoothing operator applied to the model."""
        v = self._smooth @ self.x
        return float(np.sqrt(np.mean(v ** 2))) if v.size else 0.0

    @property
    def tensile(self):
        """Whether opening was solved for."""
        return _components(self.basis) == 3

    @property
    def opening(self):
        """Opening of each basis function, in metres, positive apart; zeros without `tensile`."""
        n = self.basis.n_basis
        return self.x[2 * n:3 * n] if self.tensile else np.zeros(n)

    @property
    def slip_magnitude(self):
        """`hypot(strike_slip, dip_slip)` for each basis function, in metres: shear slip, not opening."""
        return np.hypot(self.strike_slip, self.dip_slip)

    @property
    def max_slip(self):
        """The largest `slip_magnitude`, in metres."""
        return float(self.slip_magnitude.max())

    @property
    def max_opening(self):
        """The opening of largest size, in metres, with its sign; 0 without `tensile`."""
        values = self.opening
        return float(values[np.argmax(np.abs(values))])

    @property
    def opening_volume(self):
        """`integral(opening) dA`, the volume the faces moved apart by, in cubic metres.

        Signed: closing counts against opening. Zero without `tensile`. `moment` and
        `moment_magnitude` are of the shear slip alone and do not include it.
        """
        return float(np.sum(self.basis.lumped_areas() * self.opening))

    def moment(self, shear_modulus=None, rule="integrated", order=MOMENT_ORDER):
        """Scalar seismic moment, `integral(mu * |slip|) dA`, in newton-metres.

        The moment of the shear slip; opening is reported as `opening_volume`.

        `shear_modulus` may be a scalar, one value per parameter, or a
        `slipsolve.crust.VelocityModel`; `None` takes the inversion's own
        velocity model, else 30 GPa. That is the point of a layered inversion
        reaching this far: a uniform 30 GPa overstates the rigidity of the shallow
        crust, so it overstates the moment of shallow slip.

        `rule` says how the integral is taken:

        * `"integrated"` (default) -- over the slip field the model holds. A
          velocity model's rigidity is averaged **exactly** over each piece
          (`slipsolve.crust.VelocityModel.triangle_mean`, steps included);
          the slip magnitude, which a tent field makes nonlinear inside an element,
          is taken at the centroids of `order**2` sub-triangles per element. For
          element-constant slip that is exact and `order` is ignored. One value per
          parameter is interpolated with the basis.
        * `"lumped"` -- `sum(mu_i * A_i * |s_i|)`, rigidity at each parameter's
          own depth over its lumped area (a third of a node's 1-ring). Kept
          because the export node tables partition it exactly (`to_vertex_text`).

        The lumped rule is biased on a layered crust, by an amount that is not a
        constant: a node's third of its 1-ring reaches an element height above and
        below it, all at the rigidity of the node's own depth, so it misplaces any
        rigidity step it straddles. The bias can have either sign, depending on
        where the nodes sit against the interfaces, and grows as a rougher field
        makes the node values less representative of the ground around them.

        A fault between blocks of different rigidity (a
        `slipsolve.bimaterial.Bimaterial` engine) takes the harmonic mean
        of the two blocks' rigidities, `rigidity_factor` times the reference
        block's; `shear_modulus`, if given, is the reference block's.
        """
        factor = getattr(self, "rigidity_factor", None)
        if rule == "lumped":
            areas = self.basis.lumped_areas()
            if shear_modulus is None:
                shear_modulus = self._default_shear_modulus()
            elif hasattr(shear_modulus, "at"):
                shear_modulus = shear_modulus.at(self._parameter_depths(), "mu")
            mu = np.broadcast_to(np.asarray(shear_modulus, dtype=float), areas.shape)
            if factor is not None:
                mu = mu * _per_parameter(self.basis, self.mesh, factor)
            return float(np.sum(mu * areas * self.slip_magnitude))
        if rule != "integrated":
            raise ValueError(f"rule must be 'integrated' or 'lumped', got {rule!r}")

        rigidity = self._rigidity() if shear_modulus is None else shear_modulus
        layered = hasattr(rigidity, "triangle_mean")
        mu = None if layered else np.asarray(rigidity, dtype=float)
        if mu is not None and mu.ndim and mu.shape != (self.basis.n_basis,):
            raise ValueError(f"shear_modulus has {mu.size} values for "
                             f"{self.basis.n_basis} parameters")
        triangles, areas = self.mesh.triangles, self.mesh.areas
        corner_z = self.mesh.nodes[:, 2][triangles]

        if self.basis.name == "element":
            if layered:
                mu = rigidity.triangle_mean(corner_z)
            if factor is not None:
                mu = mu * factor
            return float(np.sum(mu * areas * np.hypot(*self.element_slip.T)))

        from ._quadrature import _sub_triangles

        pieces = _sub_triangles(order)
        centroid = pieces.mean(axis=1)
        magnitude = np.hypot(self.strike_slip[triangles] @ centroid.T,
                             self.dip_slip[triangles] @ centroid.T)
        if layered:
            mu = rigidity.triangle_mean(np.einsum("ej,kvj->ekv", corner_z, pieces))
        elif mu.ndim:
            # Linear across each element, so a piece's mean is its centroid value.
            mu = mu[triangles] @ centroid.T
        if factor is not None:
            mu = mu * np.asarray(factor, dtype=float)[:, None]
        return float(np.sum(mu * magnitude * (areas[:, None] / pieces.shape[0])))

    @property
    def rigidity_factor(self):
        """Per element, the moment's rigidity over the rigidity model's; `None` for one block.

        Set by a `slipsolve.bimaterial.Bimaterial` engine: the harmonic
        mean of the two blocks' rigidities over the reference block's. A loaded
        model reads it from its options, so it survives `save`.
        """
        engine = getattr(getattr(self, "_inversion", None), "engine", None)
        if hasattr(engine, "rigidity_factor"):
            return engine.rigidity_factor(self.mesh)
        described = (getattr(self, "options", None) or {}).get("bimaterial")
        if described and "contrast" in described:
            from .bimaterial import RigidityContrast

            return RigidityContrast.from_dict(described["contrast"]).element_factor(self.mesh)
        return None

    def _rigidity(self):
        """The inversion's own velocity model, else `DEFAULT_SHEAR_MODULUS`."""
        model = getattr(self._inversion, "velocity_model", None) or \
            self.options.get("velocity_model")
        if model is None:
            return DEFAULT_SHEAR_MODULUS
        if hasattr(model, "at"):
            return model
        from .crust import VelocityModel

        return VelocityModel.from_dict(model)

    def _default_shear_modulus(self):
        """The rigidity at each parameter's own depth, or the flat default."""
        rigidity = self._rigidity()
        if hasattr(rigidity, "at"):
            return rigidity.at(self._parameter_depths(), "mu")
        return rigidity

    @property
    def shear_modulus(self):
        """The rigidity at each parameter's own depth.

        What `moment(rule="lumped")` weights each parameter with, and what the
        export tables print. The default integrated moment averages the rigidity
        over each element's depth range instead, which differs wherever an element
        straddles a layer interface. With a rigidity contrast it is the harmonic
        mean the moment uses.
        """
        mu = np.broadcast_to(np.asarray(self._default_shear_modulus(), dtype=float),
                             self.basis.lumped_areas().shape)
        factor = self.rigidity_factor
        return mu if factor is None else mu * _per_parameter(self.basis, self.mesh, factor)

    def _parameter_depths(self):
        """Depth of each parameter: an element centroid, or a node."""
        if self.basis.name == "element":
            return self.mesh.centroids[:, 2]
        return self.mesh.nodes[:, 2]

    @property
    def moment_magnitude(self):
        """`Mw = (2/3) (log10 M0 - 9.1)` of `moment()` at its default rigidity; NaN for zero moment."""
        m0 = self.moment()
        return float((2.0 / 3.0) * (np.log10(m0) - 9.1)) if m0 > 0 else float("nan")

    def track_residual(self, name):
        """One track's residual, observed minus modelled."""
        return self.residual[self.obs.track_mask(name)]

    @property
    def ramp_design(self):
        """The nuisance ramp's design columns, `(n_obs, n_ramp)`.

        Rebuilt from the observations when the model came from `load` --
        `ramp_columns` is a pure function of `obs` and the ramp kind, the
        same reasoning that lets `roughness` recover its smoothing operator
        without storing a sparse matrix. Extra columns are not a
        function of anything here, so a saved model carries them.
        """
        if self._ramp_design is None:
            kind = self.options.get("ramp")
            if kind is None:
                # Saved without the kind in its options; the column count per
                # track identifies it exactly.
                kind = ramp_kind_for(self.ramp.size, len(self.obs.tracks))
            design = ramp_columns(self.obs, kind)[0]
            extra = getattr(self, "_extra_design", None)
            self._ramp_design = design if extra is None else np.hstack([design, extra])
        return self._ramp_design

    @property
    def ramp_prediction(self):
        """The nuisance surface alone, per observation -- zeros without a ramp.

        What the unbounded per-track columns absorbed: an unwrapped
        interferogram's arbitrary constant plus whatever orbital or ionospheric
        trend sits on top. It is *not* part of the fault's prediction, and
        looking at the two together is how a ramp that has drifted into eating
        the earthquake gets caught -- variance reduction cannot see it (see
        `slipsolve.regularize.ramp_columns`).
        """
        if self.ramp.size == 0:
            return np.zeros_like(self.data)
        return self.ramp_design @ self.ramp

    @property
    def fault_prediction(self):
        """The model with its ramp removed: displacement the *slip* explains.

        This is the panel to compare against `data - ramp_prediction`; the
        full `prediction` flatters the fit by however much the nuisance
        columns are carrying.
        """
        return self.prediction - self.ramp_prediction

    # -- forward -----------------------------------------------------------
    @property
    def element_slip(self):
        """`(n_elements, 2)` slip per element, whatever the basis.

        The engines are defined on elements, so this is the form anything that
        evaluates the model needs. For element-constant slip it is the parameters
        themselves; for a tent field it is each element's mean of its three nodes.
        """
        return np.column_stack([self.basis.element_values(self.strike_slip),
                                self.basis.element_values(self.dip_slip)])

    @property
    def element_opening(self):
        """Opening per element, `(n_elements,)`, whatever the basis; zeros without `tensile`."""
        return self.basis.element_values(self.opening)

    def _element_modes(self):
        """`element_slip`, with a third column of opening when there is one: what an engine forwards."""
        if not self.tensile:
            return self.element_slip
        return np.column_stack([self.element_slip, self.element_opening])

    @property
    def frame_rotated(self):
        """Whether the model was solved with look vectors rotated into its frame's axes (`frame_looks`)."""
        return bool((getattr(self, "options", None) or {}).get("frame_looks", False))

    def forward(self, x, y, look=None):
        """Predict displacement at arbitrary points from this slip model.

        With `look` (`(look_e, look_n, look_u)`, geographic), the line of sight; without, east/north/up `(n, 3)`.
        A model solved with `frame_looks` rotates `look` into its frame and returns geographic east and north.
        """
        engine = self._inversion.engine
        rotated = self.frame_rotated and self.mesh.frame is not None
        if rotated and look is not None:
            from .sampling import frame_looks

            look = frame_looks(self.mesh.frame, np.ravel(x), np.ravel(y), *(np.ravel(v) for v in look))
        if getattr(self._inversion, "exact_basis", False):
            # The engine assembled in the basis, so hand it the coefficients.
            out = engine.forward(self.mesh, self.x[:_components(self.basis) * self.basis.n_basis],
                                 x, y, look=look, basis=self.basis)
        else:
            out = engine.forward(self.mesh, self._element_modes(), x, y, look=look)
        if rotated and look is None:
            from .sampling import geographic_enu

            out = np.column_stack(geographic_enu(self.mesh.frame, np.ravel(x), np.ravel(y), *np.asarray(out).T))
        return out

    def surface_displacement(self, spacing=1000.0, pad=50e3, bounds=None,
                             exclude_within=None, block=4096):
        """The full three-component surface displacement field this model predicts.

        Returns an `xarray.Dataset` on the mesh's own local frame with
        `ux`, `uy` and `uz` -- east, north and up in metres, positive in
        those directions. This is the model's *prediction of the ground*, not of
        any satellite: line of sight collapses three components into one, and what
        an inversion recovers is the full vector, so it is worth being able to
        look at it. Ascending and descending line-of-sight fields can be checked
        against it, and the horizontal field is what a GPS network would measure.
        East and north are the frame's x and y, or geographic for a model solved with
        `frame_looks` (the Dataset's `horizontal_axes` attribute says which).

        `bounds` is `(x_min, x_max, y_min, y_max)` in local-frame metres;
        without it the mesh's footprint plus `pad` is used.

        Evaluated in blocks of `block` points, because the engines build a
        `(points, 3, 2 * n_elements)` array and a 1 km grid over a real
        footprint would ask for gigabytes of it. The block never materialises
        more than a few tens of megabytes.

        It forwards `element_slip` (and `element_opening`), each element's mean, even where
        `forward` would use the nodal tents.

        Grid points on the fault trace are a genuine singularity, so points within
        `exclude_within` of the surface trace come back NaN rather than
        non-finite or, worse, enormous. It defaults to the mesh's own element
        size, which is the scale below which a discretised fault does not mean
        anything anyway.
        """
        import xarray as xr

        if self.mesh.frame is None:
            raise ValueError(
                "surface_displacement needs the mesh's LocalFrame to georeference "
                "the grid; this mesh has none."
            )
        nodes = self.mesh.nodes
        if bounds is None:
            bounds = (nodes[:, 0].min() - pad, nodes[:, 0].max() + pad,
                      nodes[:, 1].min() - pad, nodes[:, 1].max() + pad)
        x_min, x_max, y_min, y_max = (float(v) for v in bounds)
        x = np.arange(x_min, x_max + spacing, spacing)
        # Descending, so the raster is north-up like every other grid here.
        y = np.arange(y_max, y_min - spacing, -spacing)
        xx, yy = np.meshgrid(x, y)

        if exclude_within is None:
            # The 90th percentile, not the mean: on a graded mesh the element
            # area spans two orders of magnitude and a mean is then smaller than
            # most of the elements it is meant to stand for.
            exclude_within = float(
                np.sqrt(2.0 * np.percentile(self.mesh.areas, 90)))
        # The fault outcrops along its top edge; that is where a dislocation
        # solution is singular at the free surface.
        keep = _far_enough(xx.ravel(), yy.ravel(), *_surface_segments(self.mesh), exclude_within)

        flat = np.full((xx.size, 3), np.nan)
        index = np.nonzero(keep)[0]
        for start in range(0, index.size, int(block)):
            at = index[start:start + int(block)]
            flat[at] = self._inversion.engine.forward(
                self.mesh, self._element_modes(), xx.ravel()[at], yy.ravel()[at])
        if self.frame_rotated:
            # Solved with rotated look vectors: east and north are geographic, not the frame's x and y.
            from .sampling import geographic_enu

            flat[index] = np.column_stack(geographic_enu(self.mesh.frame, xx.ravel()[index], yy.ravel()[index],
                                                         *flat[index].T))

        ds = xr.Dataset(
            {name: (("y", "x"), flat[:, i].reshape(xx.shape).astype(np.float32))
             for i, name in enumerate(("ux", "uy", "uz"))},
            coords={"y": y, "x": x},
        )
        for name, direction in (("ux", "east"), ("uy", "north"), ("uz", "up")):
            ds[name].attrs.update(units="m", long_name=f"surface displacement, {direction}")
        ds.attrs.update(engine=self._inversion.engine.name, basis=self.basis.name,
                        smoothing=self.smoothing, spacing=float(spacing),
                        exclude_within=float(exclude_within),
                        horizontal_axes="geographic" if self.frame_rotated else "frame")
        # `local_crs`, not `crs`: this grid's x/y are local metres, and the frame's
        # bare projection is offset from them by the origin's projected position
        # (its false easting, and its distance from the equator) -- an error
        # `to_grd` would then bake into a lon/lat file.
        return ds.rio.write_crs(self.mesh.frame.local_crs)

    def to_grd(self, outdir, fields=("ux", "uy", "uz"), **kwargs):
        """Write the surface displacement field as GMT `.grd` files.

        One single-variable grid per component, reprojected to lon/lat by
        `slipsolve._geo.write_grd`, so the files drop straight into an existing
        GMT workflow. Extra keyword arguments go to `surface_displacement`.
        """
        from pathlib import Path

        from ._geo import write_grd

        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        grid = self.surface_displacement(**kwargs)

        unknown = set(fields) - set(grid.data_vars)
        if unknown:
            raise KeyError(
                f"Unknown field(s) {sorted(unknown)}; available: {sorted(grid.data_vars)}")
        # `local_crs`, as `surface_displacement` tagged the grid. Re-tagging with
        # the frame's bare projection would write a plausible-looking file far
        # from the fault.
        return [write_grd(grid[name].rio.write_crs(self.mesh.frame.local_crs),
                          outdir / f"{name}.grd") for name in fields]

    # -- output ------------------------------------------------------------
    def to_dataset(self):
        """The model as an `xarray.Dataset` on `element` and `obs`.

        Slip is reported **per element** in either basis, so the file format does
        not change with the parameterization; the parameters themselves are kept
        alongside under `coefficient`.
        """
        import xarray as xr

        lon, lat = (self.mesh.frame.to_lonlat(*self.mesh.centroids[:, :2].T)
                    if self.mesh.frame is not None else (None, None))
        element = self.element_slip
        data = {
            "strike_slip": ("element", element[:, 0]),
            "dip_slip": ("element", element[:, 1]),
            "slip": ("element", np.hypot(*element.T)),
            "coefficient_strike_slip": ("basis", self.strike_slip),
            "coefficient_dip_slip": ("basis", self.dip_slip),
            "area": ("element", self.mesh.areas),
            "depth": ("element", self.mesh.centroids[:, 2]),
            "along_strike": ("element", self.mesh.element_params[:, 0]),
            "strike": ("element", self.mesh.strike),
            "dip": ("element", self.mesh.dip),
            "data": ("obs", self.data),
            "prediction": ("obs", self.prediction),
            "ramp_prediction": ("obs", self.ramp_prediction),
            "residual": ("obs", self.residual),
        }
        if lon is not None:
            data["lon"] = ("element", np.asarray(lon))
            data["lat"] = ("element", np.asarray(lat))

        if self.tensile:
            data["opening"] = ("element", self.element_opening)
            data["coefficient_opening"] = ("basis", self.opening)

        ds = xr.Dataset(data)
        ds.attrs.update(
            smoothing=self.smoothing,
            variance_reduction=self.variance_reduction,
            rms_misfit=self.rms_misfit,
            roughness=self.roughness,
            max_slip=self.max_slip,
            moment=self.moment(),
            moment_magnitude=self.moment_magnitude,
            converged=int(self.converged),
            solver_status=int(self.result.status),
            solver_iterations=int(self.result.nit),
            mesh_digest=self.mesh.digest(),
            engine=self._inversion.engine.name,
            basis=self.basis.name,
            options=self.options,
        )
        if self.tensile:
            ds.attrs.update(max_opening=self.max_opening, opening_volume=self.opening_volume)
        if self.ramp_labels:
            ds.attrs["ramp"] = dict(zip(self.ramp_labels, self.ramp.tolist()))
        return ds

    # -- shared by the text writers ----------------------------------------
    def _refuse_if_unconverged(self):
        """A capped solve's slip is not an answer, so it does not get written."""
        if not self.converged:
            raise ValueError(
                "Refusing to write an unconverged model "
                f"(solver status {self.result.status}, {self.result.nit} iterations). "
                "Raise max_iter or increase the smoothing weight."
            )

    def _lonlat(self, points):
        """Geographic coordinates of local-frame `(n, 2+)` points."""
        if self.mesh.frame is None:
            raise ValueError(
                "Writing a geographic table needs the mesh's LocalFrame; this mesh "
                "has none. Rebuild it with frame= so its nodes can be projected."
            )
        return self.mesh.frame.to_lonlat(*points[:, :2].T)

    def _mu_at(self, shear_modulus, depths):
        """Rigidity at each depth: what was passed, else the run's own, else 30 GPa.

        Sampling at the caller's own depths is why this is shared rather than
        computed once -- an element table wants it at centroids and a node table at
        nodes, and a layered model gives different answers at the two.
        """
        if shear_modulus is None:
            model = getattr(self._inversion, "velocity_model", None) or \
                self.options.get("velocity_model")
            if model is None:
                shear_modulus = DEFAULT_SHEAR_MODULUS
            else:
                from .crust import VelocityModel

                shear_modulus = (model if hasattr(model, "at")
                                 else VelocityModel.from_dict(model))
        if hasattr(shear_modulus, "at"):
            shear_modulus = shear_modulus.at(depths, "mu")
        return np.broadcast_to(np.asarray(shear_modulus, dtype=float), np.shape(depths))

    def nodal_slip(self):
        """`(n_nodes, 2)` slip at the mesh's nodes, whatever the basis.

        For a nodal model these *are* the parameters -- `strike_slip` and
        `dip_slip` are already indexed like `mesh.nodes`, so nothing is
        transformed. For an element model the element values are scattered back
        onto the nodes area-weighted.

        That scatter conserves the slip integral **componentwise and exactly**:
        `P`'s rows sum to one and `lumped_areas == P.T @ areas`, so
        `sum(lumped_areas * nodal) == sum(areas * element)` for strike and dip
        slip separately. It does **not** conserve the sum of slip *magnitudes*,
        because a magnitude is not linear -- an element's value is the mean of
        three nodes, and the mean of three vectors is shorter than the mean of
        their lengths whenever they disagree. The two magnitude sums can differ
        by about a percent, so do not use one as a check on the other.
        """
        if self.basis.name == "node":
            return np.column_stack([self.strike_slip, self.dip_slip])

        element = self.element_slip
        return np.column_stack([self._scatter(element[:, i]) for i in (0, 1)])

    def nodal_opening(self):
        """`(n_nodes,)` opening at the mesh's nodes, as `nodal_slip` gives slip."""
        if self.basis.name == "node":
            return np.array(self.opening, dtype=float)
        return self._scatter(self.element_opening)

    def _scatter(self, element):
        """A per-element field onto the nodes, area-weighted (`nodal_slip`)."""
        from .basis import NodeBasis

        nodal = NodeBasis(self.mesh)
        return (nodal.projection().T @ (self.mesh.areas * element)) / nodal.lumped_areas()

    def to_text(self, path, shear_modulus=None):
        """Write the reference implementation's ten-column element table.

        `element_id lon lat depth_m strike_deg dip_deg strike_slip_m dip_slip_m
        area_m2 shear_modulus_pa` -- the format of SlipSolve's
        `simple_triangular_model.txt`, so downstream GMT scripts work unchanged. A
        model with opening adds an eleventh column, `opening_m`, after them, and one
        of several faults (`FaultMesh.join`) a last column, `fault`: 1, 2, ... in order.

        Column 10 is the rigidity the inversion's own velocity model gives at each
        element's centroid depth, or 30 GPa if it had none -- the rigidity actually
        used rather than a constant that may not be. It is the value
        `moment(rule="lumped")` weights an element with; the default integrated
        `moment` averages the rigidity over the element's depth range, which
        differs wherever an element straddles a layer interface. With a rigidity
        contrast it is the two blocks' harmonic mean, as the moment uses.
        """
        self._refuse_if_unconverged()
        lon, lat = self._lonlat(self.mesh.centroids)
        mu = self._mu_at(shear_modulus, self.mesh.centroids[:, 2])
        factor = self.rigidity_factor
        if factor is not None:
            mu = mu * factor
        element = self.element_slip
        table = np.column_stack([
            np.arange(1, self.mesh.n_elements + 1), lon, lat,
            self.mesh.centroids[:, 2], self.mesh.strike, self.mesh.dip,
            element[:, 0], element[:, 1], self.mesh.areas, mu,
        ])
        header = ("element_id\tlongitude_deg\tlatitude_deg\tdepth_m\tstrike_deg\t"
                  "dip_deg\tstrike_slip_m\tdip_slip_m\tarea_m2\tshear_modulus_pa")
        if self.tensile:
            table = np.column_stack([table, self.element_opening])
            header += "\topening_m"
        sheets = self.mesh.sheets()
        if len(sheets) > 1:
            table = np.column_stack([table, np.repeat(np.arange(1, len(sheets) + 1), [f.n_elements for f in sheets])])
            header += "\tfault"
        np.savetxt(path, table, delimiter="\t", header=header, comments="")
        return path

    def to_vertex_text(self, outdir, shear_modulus=None):
        """Write the mesh's vertices and its connectivity as two tables.

        `to_text` describes elements by their *centroids*, which is enough to map
        slip but not to rebuild the fault: it says nothing about where a triangle's
        corners are or which triangles share one. This pair does, and it reports
        slip **at the nodes** -- which for `basis="node"` is what was actually
        solved for, rather than the per-element mean `to_text` prints.

        `vert_nodes.txt`, one row per node:

            node_id longitude_deg latitude_deg depth_m along_strike_m
            strike_slip_m dip_slip_m area_m2 shear_modulus_pa

        `vert_elements.txt`, one row per element:

            element_id node_1 node_2 node_3

        Conventions follow `to_text` throughout: tab-delimited, one header
        line, depth in metres negative-down, slip in metres with positive
        strike-slip left-lateral, and **1-based** ids. `element_id` is the same
        numbering `to_text` uses, so row *i* of `vert_elements.txt` is row *i* of
        the `to_text` table -- the two join without a key.

        `area_m2` is the node's **lumped** area -- a third of its 1-ring -- not an
        element area, so the rows are a partition of the fault and
        `sum(shear_modulus * area * hypot(strike_slip, dip_slip))` over this file
        reproduces `moment(rule="lumped")` exactly for a nodal model. Not the
        default `moment`, which integrates over the tent field and can differ
        from it by a percent or more on a layered crust (see its docstring). Nor
        does it agree with the same sum over the `to_text` table to better than
        about a percent; see `nodal_slip` for why that is expected rather than an
        inconsistency.

        Returns both paths.
        """
        from pathlib import Path

        from .basis import NodeBasis

        self._refuse_if_unconverged()
        nodes = self.mesh.nodes
        lon, lat = self._lonlat(nodes)
        slip = self.nodal_slip()

        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)

        nodal = NodeBasis(self.mesh)
        mu = self._mu_at(shear_modulus, nodes[:, 2])
        factor = self.rigidity_factor
        if factor is not None:
            mu = mu * _per_parameter(nodal, self.mesh, factor)
        node_table = np.column_stack([
            np.arange(1, self.mesh.n_nodes + 1), lon, lat, nodes[:, 2],
            self.mesh.params[:, 0], slip[:, 0], slip[:, 1],
            nodal.lumped_areas(), mu,
        ])
        node_header = ("node_id\tlongitude_deg\tlatitude_deg\tdepth_m\t"
                       "along_strike_m\tstrike_slip_m\tdip_slip_m\tarea_m2\t"
                       "shear_modulus_pa")
        if self.tensile:
            node_table = np.column_stack([node_table, self.nodal_opening()])
            node_header += "\topening_m"
        node_path = outdir / "vert_nodes.txt"
        # `node_id` as an integer, the rest at numpy's default precision: these two
        # files are joined on their id columns, so an id that reads back as
        # 1.000000000000000000e+00 in one and 1 in the other is a trap for anything
        # matching them as text.
        np.savetxt(node_path, node_table, delimiter="\t", comments="",
                   fmt=["%d"] + ["%.18e"] * (node_table.shape[1] - 1),
                   header=node_header)

        # Integer format: a connectivity index written as 1.000000000000000000e+00
        # is read back as a float by every consumer and silently indexes nothing.
        element_path = outdir / "vert_elements.txt"
        np.savetxt(element_path,
                   np.column_stack([np.arange(1, self.mesh.n_elements + 1),
                                    self.mesh.triangles + 1]),
                   delimiter="\t", fmt="%d", comments="",
                   header="element_id\tnode_1\tnode_2\tnode_3")
        return [node_path, element_path]

    def persist(self, workspace, name=None, overwrite=False, **params):
        """Write the model to a `Workspace` stage and return the stored dataset, reopened."""
        name = name or self.STAGE
        full = {
            "stage": name,
            "mesh": self.mesh.digest(),
            "smoothing": self.smoothing,
            "options": self.options,
            "engine": self._inversion.engine.name,
            **params,
        }
        return workspace.store(name, self.to_dataset(), full, overwrite=overwrite)

    # -- save / load -------------------------------------------------------
    def save(self, path):
        """Write the whole model to one self-contained file, a zipped Zarr store.

        Everything needed to work with the result later travels with it -- the
        slip vector, the fit, the mesh, and the observations -- in three groups
        (`model`, `mesh`, `observations`). `load` gives back a
        `SlipModel` that reports every statistic, re-exports with
        `to_text`, plots, and can `forward`-model new points.

        This is the counterpart to a long run: solve under `nohup`, save, and
        come back to it in a notebook. Unlike `persist` it needs no workspace
        and produces a single file that can just be copied off the machine that
        ran it.

        Zarr rather than netCDF: netCDF groups need a backend beyond scipy's
        group-less one, while `zarr` is already a dependency -- and its
        attributes are JSON, so the provenance dicts (`options`, `frame`,
        `quadtree`) round-trip natively instead of needing an encoding layer.

        The **Green's matrix is deliberately not saved** -- it is the largest
        object in the problem (hundreds of megabytes) and nothing downstream of a
        solved model needs it. A loaded model therefore cannot be re-solved at a
        new smoothing weight; rebuild the `SlipInversion` for that.
        """
        from ._geo import zarr_write_kwargs

        path = str(path)
        model = self.to_dataset()
        # to_dataset() splits the parameter vector into its physical parts; keep
        # the raw vector too so a load is exact rather than reassembled.
        model["x"] = ("param", self.x)
        model.attrs["ramp_labels"] = list(self.ramp_labels)
        model.attrs["engine_nu"] = float(getattr(self._inversion.engine, "nu", 0.25))
        if getattr(self, "_extra_design", None) is not None:
            model["extra_columns"] = (("obs", "extra"), self._extra_design)

        obs = self.obs.ds.copy()
        # Zarr has no object dtype; track names ride as fixed-width text.
        obs["track"] = obs["track"].astype(str)

        # Written to a scratch directory and zipped afterwards: a zip cannot rewrite a member, so writing
        # straight into a ZipStore leaves duplicate metadata entries (zarr 3 warns about each one).
        options = dict(consolidated=False, **zarr_write_kwargs())
        with tempfile.TemporaryDirectory() as scratch:
            model.to_zarr(scratch, group="model", mode="w", **options)
            self.mesh.to_dataset().to_zarr(scratch, group="mesh", mode="a", **options)
            obs.to_zarr(scratch, group="observations", mode="a", **options)
            # Stored, not deflated: the chunks are already compressed. This is what `ZipStore` reads.
            with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
                for file in sorted(Path(scratch).rglob("*")):
                    if file.is_file():
                        archive.write(file, file.relative_to(scratch).as_posix())
        return path

    @classmethod
    def load(cls, path):
        """Read back a model written by `save`."""
        import xarray as xr
        from zarr.storage import ZipStore

        from .mesh import FaultMesh
        from .sampling import Observations

        path = str(path)
        store = ZipStore(path, mode="r")
        try:
            model = xr.open_zarr(store, group="model", consolidated=False).load()
            mesh = FaultMesh.from_dataset(
                xr.open_zarr(store, group="mesh", consolidated=False).load())
            obs = Observations(
                xr.open_zarr(store, group="observations", consolidated=False).load())
        finally:
            store.close()

        options = dict(model.attrs["options"])
        self = object.__new__(cls)
        self.mesh = mesh
        self.obs = obs
        self.x = np.asarray(model["x"].values, dtype=float)
        self.result = SimpleNamespace(
            status=int(model.attrs["solver_status"]),
            nit=int(model.attrs["solver_iterations"]),
            x=self.x,
        )
        # A scalar for most runs, one weight per smoothing row when the solve was given an array
        # (see `scale_smoothing`); `float` cannot read the second, so a per-row model would not reopen.
        smoothing = model.attrs["smoothing"]
        self.smoothing = (float(smoothing) if np.ndim(smoothing) == 0
                          else np.asarray(smoothing, dtype=float))
        self.options = options
        self.ramp_labels = [str(s) for s in model.attrs.get("ramp_labels", [])]

        self.basis = make_basis(mesh, str(model.attrs.get("basis", "element")))
        if options.get("tensile"):
            self.basis.n_components = 3
        n = self.basis.n_basis
        self.strike_slip = self.x[:n]
        self.dip_slip = self.x[n:2 * n]
        self.ramp = self.x[_components(self.basis) * n:]
        self.data = np.asarray(model["data"].values, dtype=float)
        self.prediction = np.asarray(model["prediction"].values, dtype=float)
        # Recomputed rather than read back: it is a pure function of the two
        # fields above, and recomputing gives every file the observed-minus-
        # modelled sign, whatever convention it was written with.
        self.residual = self.data - self.prediction

        # The smoothing operator is a pure function of the mesh and the options,
        # so `roughness` is recoverable exactly without storing a sparse matrix.
        ts_ratio = options.get("ts_ratio") if options.get("tensile") else None
        smooth = (neighbor_smoothing(mesh.neighbors, options["ss_ratio"],
                                     options["ds_ratio"],
                                     weighting=options.get("smooth_weighting", "uniform"),
                                     mesh=mesh, ts_ratio=ts_ratio, parts=options.get("opens"))
                  if self.basis.name == "element"
                  else laplace_beltrami(mesh, options["ss_ratio"], options["ds_ratio"], ts_ratio=ts_ratio, parts=options.get("opens")))
        n_ramp = self.ramp.size
        if n_ramp:
            smooth = sp.hstack([smooth, sp.csr_matrix((smooth.shape[0], n_ramp))],
                               format="csr")
        self._smooth = smooth
        # A stand-in for the inversion: `forward` needs only the engine, and the
        # Green's matrix is deliberately absent (see `save`).
        #
        # A layered engine is *not* reconstructed: its tables are megabytes
        # and are not saved, so `forward` on a loaded layered model would silently
        # use the homogeneous half-space instead of saying so. Refuse, and name
        # what to do about it.
        engine_name = str(model.attrs.get("engine", HalfSpaceTDE.name))
        nu = float(model.attrs.get("engine_nu", 0.25))
        described = options.get("bimaterial")
        if described and described.get("engine") == HalfSpaceTDE.name and "curvature" not in described:
            from .bimaterial import Bimaterial

            # A contrast round the closed-form engine is pure arithmetic: rebuild it.
            engine = Bimaterial.from_description(described, HalfSpaceTDE(nu))
        elif options.get("topography"):
            from .topography import TopographyTDE

            engine = TopographyTDE.from_description(options["topography"])
        elif engine_name == HalfSpaceTDE.name:
            engine = HalfSpaceTDE(nu)
        else:
            engine = _MissingEngine(engine_name)
        self._inversion = SimpleNamespace(
            engine=engine, basis=self.basis,
            g=None, ramp=None, n_ramp=n_ramp, ramp_labels=self.ramp_labels,
            # As SlipInversion decides it, so `forward` takes the same path as
            # the model it was saved from.
            exact_basis=bool(getattr(engine, "supports_basis", False)),
        )
        # Rebuilt on demand from obs + the ramp kind, like the smoothing
        # operator above -- G is deliberately not saved, but the ramp columns
        # cost nothing to regenerate and the nuisance surface is worth seeing.
        self._ramp_design = None
        self._extra_design = (np.asarray(model["extra_columns"].values, dtype=float)
                              if "extra_columns" in model else None)
        return self

    def __repr__(self):
        flag = "" if self.converged else " UNCONVERGED"
        opening = f"max_opening={self.max_opening:.2f}m " if self.tensile else ""
        return (f"<SlipModel VR={self.variance_reduction:.1f}% "
                f"max_slip={self.max_slip:.2f}m {opening}Mw={self.moment_magnitude:.2f} "
                f"roughness={self.roughness:.3g}{flag}>")
