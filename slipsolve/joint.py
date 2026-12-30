"""Several faults and dikes at once, and surfaces given as points. `slipsolve.auto.invert` comes here for them.

A surface given as points is where you put it: it is only meshed, finely where the data resolve detail and coarsely
where they do not, and the slip or opening on it solved for linearly. A fault given by its trace, and one that is
looked for in the data, gets its dip and curvature from `slipsolve.geometry.GeometryInversion`, as a single one does.
The slip on the other faults stays free meanwhile: taking a fixed prediction of theirs from the data would leave their
errors to be explained by this fault's shape. At the end all are solved together.

::

    result = invert(grids, surfaces="faults.txt")               # geometry given: linear inversion
    result = invert(grids, [trace_a, trace_b])                  # two faults on their traces
    result = invert(grids, n_sources=2)                         # two sources, found in the data
"""

import copy
import warnings
from itertools import product

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RegularGridInterpolator
from scipy.linalg import block_diag, eigh
from scipy.spatial import cKDTree

from .auto import (WORSE, _distributed, _lengthened, _rms, _said_of_seams, _sample, _scene, _sense, _under_ground,
                   is_discontinuity)
from ._tde import _element_basis_many
from .covariance import residual_noise
from .discontinuity import _motion, find_trace, find_traces, joins_faults, refine_trace, same_fault
from .evidence import GeometryEvidence, smoothing_precision
from .geometry import FAMILIES, GAIN_PER_SAMPLE, REQUIRED_GAIN
from .greens import HalfSpaceTDE
from .inversion import (DEFAULT_SHEAR_MODULUS, SlipInversion, _far_enough, _surface_segments, regularization_blocks,
                        shear_rows)
from .mesh import FaultMesh
from .rectangle import RectangleInversion, default_ramp, fit_together
from .regularize import laplace_beltrami, ramp_columns
from .sampling import Observations, _to_frame, stack_epsg
from .supplied import fit_surface, resolved_sizes
from .topography import Topography, TopographyTDE
from .trace import TraceSet

__all__ = ["Fault", "JointResult"]

#: Most elements of all the supplied surfaces together.
MAX_ELEMENTS = 1500
#: Elements of all the surfaces in the reference mesh, from which noise, smoothing and resolution are taken.
REFERENCE_ELEMENTS = 450
#: How much better (in log evidence) slip and opening together must be than one of them alone to be kept, or
#: `GAIN_PER_SAMPLE` for each sample if that is more, and the least share of the motion the smaller of the two must then
#: make: a surface a little off its place shows up as a little of the other kind.
MIXED_GAIN = 5.0
MIXED_SHARE = 0.2
#: How much better (in log evidence) a supplied surface's edge left free must be than held at zero to be left free.
EDGE_GAIN = 3.0
#: How many times as deep as one rectangle suggests a traced fault may be taken, and how much log evidence a depth may
#: fall short of the best and still be as good.
DEEPEST = 2.5
SAME_EVIDENCE = 3.0
#: A step found in what the other faults leave is another fault if it is this share of the largest motion left.
STEP_SHARE = 0.3
#: ... and, for you to be told of it when you asked for one fault only, this share of the largest motion in the data.
HINT_SHARE = 0.1
#: A line drawn through the whole scene is taken for the trace if it has so many times the motion of a followed one.
WHOLE_MOTION = 1.1
#: The uniform dips each of several traced faults is tried at before any is fitted, degrees.
FIRST_DIPS = tuple(range(30, 151, 15))
#: The edges a fault found or traced is held at zero on (its top only where it is buried).
EDGES = ("top", "bottom", "left", "right")
#: Triangle legs as a share of the resolved length, and how fast they may grow with distance.
SIZE_PER_RESOLVED = 0.75
GRADING = 0.5


class _Source:
    """One fault or dike of a joint inversion."""

    def __init__(self, how, name, kind=None, *, surface=None, trace=None, trace_fit=None):
        self.how = how                  # "surface", "given", "step" or "rectangle"
        self.name = name
        self.kind = kind                # asked for: None lets the data say
        self.used = None                # solved for: "shear", "opening" or "mixed"
        self.surface = surface          # a `PointSurface`
        self.trace = trace              # carried past each end
        self.seen = trace               # as far as the data show it
        self.trace_fit = trace_fit
        self.given = None               # the trace as given, where it was moved and the two are still to be compared
        self.drawn = how == "step"      # whether the trace comes from the data, and so may be a little off
        self.beyond = 0.0
        self.rectangle = self.geometry = self.mesh = None
        self.dip = None                 # a first dip found with the other faults' slip free
        self.sense = (0, 0, 0)
        self.background = self.fitted_to = None
        self.stayed = False             # whether a new shape was tried and not taken
        # a surface you give is the fault itself: whether slip reaches its edges is for the data to say
        self.edges = () if how == "surface" else EDGES

    @property
    def top(self):
        """The depth of the mesh's upper edge, m."""
        return float(-self.mesh.nodes[:, 2].max())

    @property
    def breaks_surface(self):
        return self.top < 1.0

    def describe(self):
        how = {"surface": "surface supplied", "given": "trace given", "step": "trace found in the data",
               "rectangle": "buried, found in the data"}[self.how]
        what = {"shear": "slip", "opening": "opening", "mixed": "slip and opening"}.get(self.used, "?")
        return f"{self.name} ({how}): {what}"


def _requested(source, k):
    """The kind asked for source `k` by `source=`: a word for all, or one per source."""
    if isinstance(source, str):
        value = source
    else:
        values = list(source)
        value = values[k] if k < len(values) else "auto"
    words = {"auto": None, "shear": "shear", "fault": "shear", "opening": "opening", "dike": "opening",
             "sill": "opening", "mixed": "mixed"}
    if value is None:
        return None
    if str(value).lower() not in words:
        raise ValueError(f"source {value!r}: use shear, opening, mixed or auto")
    return words[str(value).lower()]


# -- the pixels, for finding the next fault --------------------------------------------------------------------------
class _Raster:
    """A raster's data with something taken from them: enough of a stack for `find_trace`."""

    def __init__(self, ds):
        self.ds = ds


def _unexplained(stacks, frame, models, lines, buffer, verbose=False):
    """`stacks` with what the `SlipModel`s `models` predict removed, and nothing within `buffer` of the `lines` already
    known."""
    points = [np.column_stack(t.resample(200.0, frame).to_local(frame)) for t in lines]
    tree = cKDTree(np.concatenate(points)) if points else None
    out = {}
    for name, stack in stacks.items():
        ds = stack.ds
        epsg = stack_epsg(ds)
        x, y = np.asarray(ds["x"].values, dtype=float), np.asarray(ds["y"].values, dtype=float)
        xx, yy = np.meshgrid(x, y)
        px, py = _to_frame(xx.ravel(), yy.ravel(), frame, epsg)
        los = np.array(ds["los"].values, dtype=float)
        looks = [np.asarray(ds[f"los_{c}"].values, dtype=float).ravel() for c in ("east", "north", "up")]
        valid = np.isfinite(los).any(axis=0).ravel() & np.isfinite(looks[0])
        if not valid.any():
            out[name] = stack
            continue
        # the models on a grid of at most about 300 x 300, then carried to the pixels
        lo = np.array([px[valid].min(), py[valid].min()])
        hi = np.array([px[valid].max(), py[valid].max()])
        step = max(float((hi - lo).max()) / 300.0, 250.0)
        gx = np.arange(lo[0] - step, hi[0] + 2 * step, step)
        gy = np.arange(lo[1] - step, hi[1] + 2 * step, step)
        mx, my = (v.ravel() for v in np.meshgrid(gx, gy))
        total = np.zeros((mx.size, 3))
        for model in models:
            clear = _far_enough(mx, my, *_surface_segments(model.mesh), 1.0)
            total[~clear] = np.nan                           # on a fault's top edge the model has no value
            clear = np.flatnonzero(clear)
            for start in range(0, clear.size, 20_000):
                part = clear[start:start + 20_000]
                total[part] += model.forward(mx[part], my[part])
        predicted = np.zeros(valid.size)
        for component, look in enumerate(looks):
            field = RegularGridInterpolator((gy, gx), total[:, component].reshape(gy.size, gx.size),
                                            bounds_error=False, fill_value=0.0)
            predicted[valid] += field(np.column_stack([py[valid], px[valid]])) * look[valid]
        hidden = np.zeros(valid.size, dtype=bool)
        if tree is not None:
            at = np.flatnonzero(valid)
            hidden[at] = tree.query(np.column_stack([px[at], py[at]]), distance_upper_bound=buffer)[0] < buffer
        left = los - predicted.reshape(xx.shape)[None, :, :]
        left[:, hidden.reshape(xx.shape)] = np.nan
        out[name] = _Raster(ds.assign(los=(ds["los"].dims, left.astype(np.float32))))
    return out


# -- meshes ------------------------------------------------------------------------------------------------------------
def _reference_mesh(geometry, size):
    """A surface's mesh for noise, smoothing and resolution: `size` at the top, twice that at the bottom."""
    width = geometry.width
    return geometry.mesh(lambda s, w: np.minimum(size * (1.0 + np.asarray(w) / width),
                                                 geometry.curvature_size(s, w, 200.0).reshape(np.shape(s))))


def _plane(rectangle, frame, margin):
    """A flat fault mesh where `rectangle` is, with its margin."""
    best = rectangle.best
    height = best["bottom"] - best["top"]
    top = best["top"] - 0.5 * margin * height
    top = 0.0 if top < 500.0 else top
    bottom = best["bottom"] + 0.5 * margin * height
    dip = float(np.clip(best["dip"], 5.0, 175.0))
    length, bottom, rows = best["length"] * (1 + margin), max(bottom, top + 1e3 * np.sin(np.radians(dip))), None
    edge = float(np.clip(max(length, bottom - top) / 8.0, 750.0, 5e3))
    width = (bottom - top) / np.sin(np.radians(dip))
    if bottom - top < 2.0 * edge:           # with one row of triangles every corner is on an edge, held at zero
        edge = min(edge, max(width / 4.0, length / 40.0))
        rows = max(int(round(width / edge)), 4) + 1
    return FaultMesh.curved(rectangle.trace(extend=0.5 * margin), frame, uniform_dip=dip, top_depth=top,
                            max_depth=bottom, edge_length=edge, down_dip_levels=rows)


def _size_field(geometry, s, w, lengths, smallest, largest, factor=1.0):
    """`h(s, w)`: the triangle size on a surface from the resolved `lengths` at the points `(s, w)`."""
    ns = int(np.clip(geometry.length / smallest, 20, 80)) + 1
    nw = int(np.clip(geometry.width / smallest, 15, 60)) + 1
    gs, gw = np.linspace(0.0, geometry.length, ns), np.linspace(0.0, geometry.width, nw)
    ss, ww = np.meshgrid(gs, gw, indexing="ij")
    points = np.column_stack([s, w])
    linear = LinearNDInterpolator(points, lengths)
    values = linear(ss, ww)
    values = np.where(np.isfinite(values), values, NearestNDInterpolator(points, lengths)(ss, ww))
    h = np.clip(SIZE_PER_RESOLVED * values, smallest, largest)
    h = np.minimum(h, geometry.curvature_size(ss.ravel(), ww.ravel()).reshape(ss.shape))
    h = np.clip(h * factor, smallest * min(factor, 1.0), largest * max(factor, 1.0))
    # sizes may not jump: each point is within `GRADING` per metre of every other
    flat_s, flat_w, flat_h = ss.ravel(), ww.ravel(), h.ravel()
    order = np.argsort(flat_h)
    limited = flat_h.copy()
    for start in range(0, flat_h.size, 500):
        part = order[start:start + 500]
        reach = np.hypot(flat_s - flat_s[part, None], flat_w - flat_w[part, None])
        limited = np.minimum(limited, np.min(limited[part, None] + GRADING * reach, axis=0))
    field = RegularGridInterpolator((gs, gw), limited.reshape(h.shape), bounds_error=False, fill_value=None)
    return lambda at_s, at_w: field(np.column_stack([np.ravel(np.clip(at_s, 0, geometry.length)),
                                                     np.ravel(np.clip(at_w, 0, geometry.width))])
                                    ).reshape(np.shape(at_s))


# -- the linear solve --------------------------------------------------------------------------------------------------
def _engine(sources, frame, ground, datum, topography_kwargs, engine=None):
    """The Green's functions for all the sources' meshes: the half-space (or your `engine`), or the ground with a
    DEM."""
    if ground is None:
        return HalfSpaceTDE() if engine is None else engine
    traces, members, footprint = [], [], []
    for s in sources:
        index = None
        if s.breaks_surface and s.trace is not None:
            index = len(traces)
            traces.append(s.trace)
        else:
            footprint.append(s.mesh.nodes[:, :2])
        members.append((s.mesh.nodes[s.mesh.triangles].mean(axis=1), index))
    depth = max(float(-s.mesh.nodes[:, 2].min()) for s in sources)
    tops = [s.top for s in sources if not (s.breaks_surface and s.trace is not None)]
    return TopographyTDE(ground, frame, TraceSet(traces) if traces else None,
                         footprint=np.concatenate(footprint) if footprint else None, depth=max(depth, 2e3),
                         top_depth=min(tops) if tops else 0.0, datum=datum, members=members if traces else None,
                         **dict(topography_kwargs or {}))


def _inversion(sources, obs, engine, ramps, noise=None, g=None):
    """The `SlipInversion` of all the sources' meshes together, each source's edges held. `g` is its design matrix,
    where another inversion of the same meshes and data has it already."""
    for s in sources:
        s.mesh.attrs["name"] = s.name
    mesh = FaultMesh.join([s.mesh for s in sources]) if len(sources) > 1 else sources[0].mesh
    tensile = any(s.used != "shear" for s in sources)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*correlation length.*")
        inversion = SlipInversion(mesh, obs, engine=engine, ramp=ramps, basis="node", covariance=noise,
                                  tensile=tensile, g=g)
    _hold_edges(inversion, sources)
    return inversion


def _hold_edges(inversion, sources):
    """Hold each source's edges at zero, its upper one only where it is buried."""
    mesh, labels = inversion.mesh, inversion.fault_labels()
    pinned = np.zeros(labels.size, dtype=bool)
    for k, s in enumerate(sources):
        for side in s.edges:
            if side != "top" or not s.breaks_surface:
                pinned |= (labels == k) & mesh.boundary_nodes(side)
    inversion.pinned = pinned if pinned.any() else None


def _bounds(inversion, sources, senses=None, size=50.0):
    """Limits of strike slip, dip slip and opening on each node: none of what a source is not solved for, and each
    major component in the sense given."""
    labels = inversion.fault_labels()
    limits = {name: [np.zeros(labels.size), np.zeros(labels.size)] for name in ("strike", "dip", "opening")}
    for k, s in enumerate(sources):
        at = labels == k
        allowed = {"strike": s.used != "opening", "dip": s.used != "opening", "opening": s.used != "shear"}
        for c, name in enumerate(("strike", "dip", "opening")):
            if not allowed[name]:
                continue
            sign = 0 if senses is None else senses[k][c]
            limits[name][0][at] = 0.0 if sign > 0 else -size
            limits[name][1][at] = 0.0 if sign < 0 else size
    out = {name: tuple(value) for name, value in limits.items()}
    if not inversion.tensile:
        del out["opening"]
    return out


def _solve(inversion, sources, senses=None, **kwargs):
    """A solve with each source's limits, unless `kwargs` set their own."""
    limits = _bounds(inversion, sources, senses)
    for name in ("strike", "dip", "opening"):
        if name in kwargs:
            limits.pop(name, None)
    if "polarity" in kwargs:                                      # yours, not the senses found
        limits = {k: v for k, v in _bounds(inversion, sources).items() if k not in kwargs}
    limits.update(kwargs)
    limits.setdefault("sides", ())                    # each source's own edges are held by `_hold_edges`
    return inversion.solve(**limits)


def _background(sources, obs, engine, ramps):
    """A quick solve of the sources in hand, to take their part out of the data and to see the noise.

    The smoothing the evidence picks (ABIC) can be far too weak on real data, the more so with the noise taken as
    independent. The slip then takes up what is not this fault's: errors along one fault turn up on another, or in
    place of a source still to be found. So it only gives a first noise model, and the smoothing is cross-validated,
    as in the last solve."""
    senses = [s.sense for s in sources]
    inversion = _inversion(sources, obs, engine, ramps)
    model = _solve(inversion, sources, senses, smoothing=_evidence_smoothing(inversion, sources))
    for _ in range(2):
        noise = residual_noise(obs, np.asarray(model.residual), ramps)
        inversion = _inversion(sources, obs, engine, ramps, noise, g=inversion.g)
        model = _solve(inversion, sources, senses, smoothing=None)
    return model


def _first_dips(sources, which, obs, engine, ramps, frame, verbose):
    """Turn the traced faults `which` to the uniform dips at which all the `sources` together explain the data best;
    returns the noise there.

    A rectangle fitted to what the other faults leave takes up their errors, and its dip can be far out. Here every
    fault's slip is free. The noise comes from what is left at the best dips, and the two are repeated until they
    agree: under independent noise the evidence can lead to quite another dip. Beside a stronger fault the data may
    not settle a dip at all; one that does not gain what a curved fault would have to (`slipsolve.geometry`) stays
    vertical."""
    columns, _ = ramp_columns(obs, ramps)
    tried = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # a dip at which the fault has to be smoothed
        for k in which:
            s = sources[k]
            depth = float(-s.mesh.nodes[:, 2].min())
            edge = float(np.clip(max(s.trace.length(frame), 2.0 * depth) / 14.0, 1e3, 5e3))
            for dip in FIRST_DIPS:
                trial = copy.copy(s)
                try:
                    trial.mesh = FaultMesh.curved(s.trace, frame, uniform_dip=float(dip), max_depth=depth,
                                                  edge_length=edge)
                    tried[k, dip] = trial, beside([trial], obs, engine, ramps)
                except ValueError:
                    continue
    choices = {k: [dip for j, dip in tried if j == k] for k in which}
    choices = {k: dips for k, dips in choices.items() if dips}            # (a fault that folds at every one stays)
    still = {k: beside([s], obs, engine, ramps) for k, s in enumerate(sources) if k not in choices}

    def score(at, noise):
        designs, priors = zip(*(still[k] if k in still else tried[k, at[k]][1] for k in range(len(sources))))
        q = block_diag(*priors)
        ev = GeometryEvidence(obs, q, np.arange(q.shape[0]), columns, covariance=noise)
        dh, s0 = ev.prepare(obs.ds["los"].values)
        return float(ev.score(ev.decompose(np.hstack(designs)), dh, s0)["log_evidence"][0])

    def best_of(choices, at, score):
        """`(dips, log evidence)`: the best of all combinations if they are few, else each in turn until none change."""
        if np.prod([len(c) for c in choices.values()]) <= 100:
            every = [dict(zip(choices, dips)) for dips in product(*choices.values())]
            return max(((trial, score(trial)) for trial in every), key=lambda r: r[1])
        best = score(at)
        for _ in range(4):
            before = dict(at)
            for k in choices:
                for dip in choices[k]:
                    value = score({**at, k: dip}) if dip != at[k] else best
                    if value > best:
                        best, at = value, {**at, k: dip}
            if at == before:
                break
        return at, best

    def turned(at, noise):
        """The best dips, but vertical wherever that costs less than `needed` in all."""
        known = {}

        def scored(trial):
            key = tuple(trial[k] for k in choices)
            if key not in known:
                known[key] = score(trial, noise)
            return known[key]

        at, best = best_of(choices, at, scored)
        left = dict(choices)
        while True:
            trials = [(best_of({**left, k: [upright[k]]}, {**at, k: upright[k]}, scored), k)
                      for k in choices if len(left[k]) > 1]
            trials = [(value, k, trial) for (trial, value), k in trials if value >= best - needed]
            if not trials:
                return at
            _, k, at = max(trials, key=lambda r: r[0])
            left[k] = [upright[k]]

    needed = max(REQUIRED_GAIN, GAIN_PER_SAMPLE * obs.n)
    upright = {k: min(dips, key=lambda dip: abs(dip - 90.0)) for k, dips in choices.items()}
    at = dict(upright)
    noise = None
    for _ in range(3):
        members = [s if k in still else tried[k, at[k]][0] for k, s in enumerate(sources)]
        noise = residual_noise(obs, np.asarray(_background(members, obs, engine, ramps).residual), ramps)
        before, at = at, turned(at, noise)
        if at == before:
            break
    for k in at:
        sources[k].dip, sources[k].mesh = float(at[k]), tried[k, at[k]][0].mesh
    if verbose:
        print("first dips, with the slip on all the faults free: " +
              ", ".join(f"{sources[k].name} {at[k]:.0f}" for k in at), flush=True)
    return noise


def _shares(model, n_sources):
    """What each source adds to the model's prediction at the samples."""
    inversion = model.inversion
    labels, n = inversion.fault_labels(), inversion.basis.n_basis
    components = inversion.n_slip // n
    out = []
    for k in range(n_sources):
        columns = np.concatenate([np.flatnonzero(labels == k) + c * n for c in range(components)])
        out.append(inversion.g[:, columns] @ model.x[columns])
    return out


def _senses(model, sources):
    """`(strike, dip, opening)` signs of each source's major components in `model`, 0 where neither is clear."""
    basis = model.inversion.basis
    labels, area = model.inversion.fault_labels(), basis.lumped_areas()
    values = [model.strike_slip, model.dip_slip, model.opening]
    out = []
    for k in range(len(sources)):
        at = labels == k
        mean = np.array([float(np.sum(area[at] * v[at]) / np.sum(area[at])) for v in values])
        shear = np.hypot(mean[0], mean[1])
        sense = [int(np.sign(v)) if abs(v) >= 0.5 * shear and shear > 0 else 0 for v in mean[:2]]
        out.append((*sense, int(np.sign(mean[2]))))
    return out


def _evidence_smoothing(inversion, sources, noise="weights"):
    """The smoothing weight the evidence picks (ABIC) under `noise`; with independent noise, a first, quick value."""
    smooth, _ = regularization_blocks(inversion, 1.0, 3.0, 0.0, ())
    q, free = _prior(inversion, sources)
    columns, _ = ramp_columns(inversion.obs, inversion.ramp_kind)
    evidence = GeometryEvidence(inversion.obs, q, free, columns, covariance=noise)
    dh, s0 = evidence.prepare(inversion.d)
    alpha2 = float(evidence.score(evidence.decompose(inversion.g), dh, s0)["alpha2"][0])
    return float(np.sqrt(alpha2) * shear_rows(inversion, smooth))


def _prior(inversion, sources):
    """`(q, free)` of the smoothing prior over the parameters the sources are solved for.

    A sheet free on all its edges would leave uniform slip unpenalised, an improper prior; so every block also
    carries the penalty of the gentlest mode of the same sheet held at its bottom and ends."""
    n = inversion.basis.n_basis
    components = inversion.n_slip // n
    mesh = inversion.mesh
    operator = laplace_beltrami(mesh, 1.0, 3.0, ts_ratio=1.0 if components == 3 else None)
    q, free = smoothing_precision(mesh, sides=(), operator=operator)
    labels = inversion.fault_labels()
    node, component = free % n, free // n
    held = mesh.boundary_nodes("bottom") | mesh.boundary_nodes("left") | mesh.boundary_nodes("right")
    ridge = np.zeros(free.size)
    for k in range(len(sources)):
        for c in range(components):
            block = (labels[node] == k) & (component == c)
            inner = np.flatnonzero(block & ~held[node])
            if inner.size:
                lowest = eigh(q[np.ix_(inner, inner)], eigvals_only=True, subset_by_index=[0, 0])[0]
                ridge[block] = max(float(lowest), 0.0)
    q = q + np.diag(np.maximum(ridge, 1e-9 * np.trace(q) / max(free.size, 1)))
    keep = np.ones(free.size, dtype=bool)
    pinned = getattr(inversion, "pinned", None)
    for i in range(free.size):
        used = sources[labels[node[i]]].used
        if (component[i] < 2 and used == "opening") or (component[i] == 2 and used == "shear") or \
                (pinned is not None and pinned[node[i]]):
            keep[i] = False
    return q[np.ix_(keep, keep)], free[keep]


def _evidence(inversion, sources, noise, columns):
    """The log evidence of the data under the sources' kinds and held edges."""
    q, free = _prior(inversion, sources)
    ev = GeometryEvidence(inversion.obs, q, free, columns, covariance=noise)
    dh, s0 = ev.prepare(inversion.d)
    return float(ev.score(ev.decompose(inversion.g), dh, s0)["log_evidence"][0])


def _minor_share(inversion, sources, k, noise, columns):
    """The share of source `k`'s motion at the samples that the smaller of its slip and opening makes."""
    q, free = _prior(inversion, sources)
    ev = GeometryEvidence(inversion.obs, q, free, columns, covariance=noise)
    dh, s0 = ev.prepare(inversion.d)
    dec = ev.decompose(inversion.g)
    x = np.zeros(inversion.g.shape[1])
    x[free] = ev.posterior_mean(dec, dh, ev.score(dec, dh, s0)["alpha2"])[:, 0]
    n = inversion.basis.n_basis
    at = np.flatnonzero(inversion.fault_labels() == k)
    shear = np.concatenate([at, at + n])
    motion = [np.sqrt(np.mean((inversion.g[:, part] @ x[part]) ** 2)) for part in (shear, at + 2 * n)]
    return float(min(motion) / max(sum(motion), 1e-30))


def _choose_kinds(sources, which, obs, engine, ramps, noise, verbose):
    """For each source in `which` with no kind asked for: slip, opening or both, by the evidence."""
    for s in which:
        s.used = "mixed"
    inversion = _inversion(sources, obs, engine, ramps)
    columns, _ = ramp_columns(obs, ramps)
    for s in which:
        scores = {}
        for kind in ("shear", "opening", "mixed"):
            s.used = kind
            scores[kind] = _evidence(inversion, sources, noise, columns)
        single = max(("shear", "opening"), key=scores.get)
        s.used, note = single, ""
        if scores["mixed"] > scores[single] + max(MIXED_GAIN, GAIN_PER_SAMPLE * obs.n):
            s.used = "mixed"
            share = _minor_share(inversion, sources, sources.index(s), noise, columns)
            if share < MIXED_SHARE:
                s.used = single
                note = (f" (both fit better, but one makes only {100 * share:.0f}% of the motion, as a surface a "
                        "little off its place would: set the kind to mixed to have both)")
        if verbose:
            print(f"  {s.name}: log evidence slip {scores['shear']:.1f}, opening {scores['opening']:.1f}, both "
                  f"{scores['mixed']:.1f} -> {s.used}{note}", flush=True)


def beside(others, obs, engine, ramps):
    """`(design, precision)` of the slip free on the sources `others`, as `GeometryInversion(others=...)` takes it."""
    inversion = _inversion(others, obs, engine, ramps)
    q, free = _prior(inversion, others)
    return inversion.g[:, free], q


def _along_trace(trace, obs, ramps, frame, engine, kind, *, dip, top, bottom, edge_length, others=()):
    """A fault of uniform `dip` that follows `trace`, and its inversion with the edges held, `others` beside it."""
    s = _Source("given", "fault", trace=trace)
    s.mesh = FaultMesh.curved(trace, frame, uniform_dip=float(np.clip(dip, 5.0, 175.0)), top_depth=top,
                              max_depth=bottom, edge_length=float(np.clip(edge_length, 750.0, 5e3)))
    s.used = kind
    return s, _inversion([s, *others], obs, engine, ramps)


def _uphill(score, dip):
    """Where `score(dip)` is highest, looked for from `dip` in steps of 5 degrees: `(dip, score)`."""
    tried = {float(dip): score(float(dip))}
    best = float(dip)
    for _ in range(5):
        for angle in (best - 5.0, best + 5.0):
            if angle not in tried and 5.0 <= angle <= 175.0:
                tried[angle] = score(angle)
        if max(tried, key=tried.get) == best:
            break
        best = max(tried, key=tried.get)
    return best, tried[best]


def trace_by_fit(traces, obs, ramps, frame, *, dip, top, bottom, kind, engine=None, verbose=False, others=(),
                 noise=None):
    """Which of `traces`, versions of one fault's trace, the data fit best with a plane-dipping fault along it: the
    index, and each one's log evidence.

    The step in the data places a trace only to a fraction of a pixel, while slip on the fault feels smaller errors
    than that, in all the samples near it. So the fit has the last word on whether a trace you gave is moved. Each
    trace is taken with the dip that suits it, looked for from `dip` (a rectangle's, which may be some degrees out):
    at a wrong dip, a trace displaced to make up for it would win. The slip on `others` is free meanwhile. `noise`,
    if known, is the noise model; else it comes from what the best of them leaves."""
    engine = engine or HalfSpaceTDE()
    deepest = min(bottom * DEEPEST, 40e3)              # a fault cut off short would blur the comparison
    edge = max(float(np.clip(bottom / 4.0, 2e3, 3e3)), float(np.sqrt(traces[0].length(frame) * deepest / 300.0)))
    columns, _ = ramp_columns(obs, ramps)

    def build(trace, angle):
        s, inversion = _along_trace(trace, obs, ramps, frame, engine, kind, dip=angle, top=top, bottom=deepest,
                                    edge_length=edge, others=others)
        s.edges = tuple(side for side in EDGES if side != "bottom")
        _hold_edges(inversion, [s, *others])
        return [s, *others], inversion

    first = [build(trace, dip) for trace in traces]
    if noise is None:                                         # from whichever fits best
        residuals = [np.asarray(_solve(inversion, members, smoothing=_evidence_smoothing(inversion, members)).residual)
                     for members, inversion in first]
        noise = residual_noise(obs, min(residuals, key=lambda r: _rms(r, obs, ramps)), ramps)

    def score(built):
        members, inversion = built
        return _evidence(inversion, members, noise, columns)

    scores = [_uphill(lambda angle: score(solved if angle == dip else build(trace, angle)), dip)[1]
              for trace, solved in zip(traces, first)]
    if verbose:
        print("which trace: log evidence with a fault along each " +
              ", ".join(f"{value - max(scores):+.0f}" for value in scores), flush=True)
    return int(np.argmax(scores)), scores


def depth_on_trace(trace, obs, ramps, frame, *, dip, top, bottom, kind, engine=None, verbose=False, others=(),
                   noise=None, seek=False):
    """How deep the data ask a traced fault to reach, `bottom`, what one rectangle suggests with its margin, or deeper,
    and the dip that was judged at: `(bottom, dip)`.

    A rectangle of uniform slip can stop far short of slip that dies out downward, and a mesh built to its bottom then
    cannot hold it. So one mesh along the trace is taken `DEEPEST` times as deep, and the evidence is found with the
    slip held at zero from each of its depth levels down in turn: one mesh for them all, so that the size of the
    elements does not come into it. The answer is the shallowest level within `SAME_EVIDENCE` of the best, if it is
    below `bottom` and the best gains over `bottom` what a curved fault would have to (`slipsolve.geometry`): a fault
    of one dip that is not quite the true one also gains a little by reaching deeper. At a dip that is far out the
    evidence asks for the wrong depth, and a rectangle's can be where the trace bends: with `seek` the dip that suits
    the trace is looked for first, from `dip`. The slip on `others` is free meanwhile, and `noise` the noise model, if
    known."""
    engine = engine or HalfSpaceTDE()
    deepest = min(bottom * DEEPEST, 40e3)
    edge = max(float(np.clip(bottom / 4.0, 1e3, 3.5e3)), float(np.sqrt(trace.length(frame) * deepest / 500.0)))
    columns, _ = ramp_columns(obs, ramps)
    built = {}

    def build(angle):
        if angle not in built:
            s, inversion = _along_trace(trace, obs, ramps, frame, engine, kind, dip=angle, top=top, bottom=deepest,
                                        edge_length=edge, others=others)
            s.edges = tuple(side for side in EDGES if side != "bottom")
            _hold_edges(inversion, [s, *others])
            built[angle] = [s, *others], inversion
        return built[angle]

    def left(angle):
        if noise is not None:
            return noise
        members, inversion = build(angle)
        first = _solve(inversion, members, smoothing=_evidence_smoothing(inversion, members))
        return residual_noise(obs, np.asarray(first.residual), ramps)

    dip = float(dip)
    if seek:
        meanwhile = left(dip)
        dip = _uphill(lambda angle: _evidence(*build(angle)[::-1], meanwhile, columns), dip)[0]
    noise = left(dip)
    members, inversion = build(dip)
    ends = np.zeros(inversion.mesh.nodes.shape[0], dtype=bool) if inversion.pinned is None else inversion.pinned
    down = np.where(inversion.fault_labels() == 0, -inversion.mesh.nodes[:, 2], -np.inf)       # this fault's nodes
    levels = np.unique(np.round(down[np.isfinite(down)], -1))
    scores = {}
    for level in levels[2:]:                                     # two rows of nodes to slip on, at the least
        inversion.pinned = ends | (down >= level - 20.0)
        scores[float(level)] = _evidence(inversion, members, noise, columns)
    chosen = min(level for level, score in scores.items() if score >= max(scores.values()) - SAME_EVIDENCE)
    gain = max(scores.values()) - np.interp(bottom, list(scores), list(scores.values()))
    needed = max(REQUIRED_GAIN, GAIN_PER_SAMPLE * obs.n)
    deeper = chosen > bottom and gain > needed
    if verbose:
        print(f"how deep: log evidence with a fault along the trace, dip {dip:.0f} deg, ending at " +
              ", ".join(f"{level / 1e3:.1f} km {score - max(scores.values()):+.0f}" for level, score in scores.items()) +
              (f" -> the data ask for {chosen / 1e3:.1f} km" if deeper else
               f" -> {bottom / 1e3:.1f} km will do (going deeper gains {max(gain, 0.0):.0f}, and {needed:.0f} is needed)"),
              flush=True)
    return (chosen if deeper else bottom), dip


def kind_on_trace(trace, obs, ramps, frame, *, dip, top, bottom, edge_length, engine=None, verbose=False, others=(),
                  noise=None):
    """Slip, opening or both on a fault of uniform `dip` that follows `trace`, by the evidence, as
    `_choose_kinds` does it for sources solved together. `noise` is the noise model, if known."""
    engine = engine or HalfSpaceTDE()
    s, inversion = _along_trace(trace, obs, ramps, frame, engine, "mixed", dip=dip, top=top, bottom=bottom,
                                edge_length=min(edge_length, bottom / 6.0), others=others)
    members = [s, *others]
    if noise is None:
        first = _solve(inversion, members, smoothing=_evidence_smoothing(inversion, members))
        noise = residual_noise(obs, np.asarray(first.residual), ramps)
    if verbose:
        print("one rectangle wants slip and opening; the same, on a fault along the trace:", flush=True)
    _choose_kinds(members, [s], obs, engine, ramps, noise, verbose)
    return s.used


def _choose_edges(sources, which, obs, engine, ramps, noise, verbose):
    """For each surface in `which`: hold at zero the edges where the data do not ask for slip."""
    inversion = _inversion(sources, obs, engine, ramps)
    columns, _ = ramp_columns(obs, ramps)
    for s in which:
        sides = ("bottom", "left", "right") + (() if s.breaks_surface else ("top",))
        for side in sides:
            _hold_edges(inversion, sources)
            free = _evidence(inversion, sources, noise, columns)
            s.edges += (side,)
            _hold_edges(inversion, sources)
            if _evidence(inversion, sources, noise, columns) < free - EDGE_GAIN:
                s.edges = s.edges[:-1]
        if verbose:
            open_sides = [side for side in sides if side not in s.edges]
            words = [w for w in ("top", "bottom") if w in open_sides]
            ends = [side for side in ("left", "right") if side in open_sides]
            words += ["ends" if len(ends) == 2 else "one end"] if ends else []
            print(f"  {s.name}: slip goes to zero at its edges" if not words else
                  f"  {s.name}: slip reaches the {' and '.join(words)} of the surface: not held there", flush=True)


# -- the result ------------------------------------------------------------------------------------------------------
class Fault:
    """One fault or dike of a `JointResult`.

    Attributes:
        name, how: `how` is `"surface"` (geometry given), `"given"` (trace given), `"step"` (trace found in the data)
            or `"rectangle"` (buried source found in the data).
        source: `"shear"`, `"opening"` or `"mixed"`.
        mesh: Its mesh, one sheet of the joint one.
        trace: Its surface trace, or `None`.
        geometry: The `SurfaceGeometry` of a supplied surface, else the `GeometryFit`.
        rectangle: The `RectangleFit` a found or traced fault started from, or `None`.
        strike_slip, dip_slip, opening: Per element, m: left-lateral, left side up, and faces apart.
        max_slip, max_opening: The peaks at the mesh's nodes, as `result.model` and the figures have them.
    """

    def __init__(self, source, mesh, strike_slip, dip_slip, opening, shear_modulus, peaks):
        self.name, self.how, self.source = source.name, source.how, source.used
        self.geometry, self.rectangle, self.trace = source.geometry, source.rectangle, source.seen
        fit = source.trace_fit
        self.moved = source.how == "given" and fit is not None and fit.detected.any() and not fit.kept
        self.mesh = mesh
        self.strike_slip, self.dip_slip, self.opening = strike_slip, dip_slip, opening
        normals = _element_basis_many(mesh.vertices)[0]
        areas = mesh.areas
        self.area = float(areas.sum())
        slip = np.hypot(strike_slip, dip_slip)
        self.max_slip, self.max_opening = peaks
        self.opening_volume = float(np.sum(areas * opening))
        self.moment = float(shear_modulus * np.sum(areas * slip))
        self.moment_magnitude = float((np.log10(self.moment) - 9.1) / 1.5) if self.moment > 0 else float("-inf")
        mean = np.average(normals, axis=0, weights=areas)
        mean /= np.linalg.norm(mean)
        self.dip = float(np.degrees(np.arccos(min(abs(mean[2]), 1.0))))
        self.top = float(-mesh.nodes[:, 2].max()) + 0.0                     # (no "-0.0 km")
        self.bottom = float(-mesh.nodes[:, 2].min())
        weight = areas * slip
        total = max(float(weight.sum()), 1e-30)
        self._lateral = float(np.sum(weight * strike_slip) / total)
        hanging = np.where(normals[:, 2] < 0, -1.0, 1.0) if self.dip < 85.0 else np.ones(len(areas))
        self._vertical = float(np.sum(weight * dip_slip * hanging) / total)

    def summary(self):
        """One fault in two lines."""
        how = {"surface": "surface supplied", "given": "on the trace given", "step": "on a trace found in the data",
               "rectangle": "buried, found in the data"}[self.how]
        how += ", moved onto the step in the data" if self.moved else ""
        where = f"{self.top / 1e3:.1f} to {self.bottom / 1e3:.1f} km deep, dip {self.dip:.0f} deg"
        lines = [f"{self.name} ({how}; {where}; {self.mesh.n_elements} elements)"]
        parts = []
        if self.source != "opening":
            sense = []
            if abs(self._lateral) > 0.3 * abs(self._vertical):
                sense.append("left-lateral" if self._lateral > 0 else "right-lateral")
            if abs(self._vertical) > 0.3 * abs(self._lateral):
                if self.dip < 85.0:
                    sense.append("reverse" if self._vertical > 0 else "normal")
                else:
                    sense.append("left side up" if self._vertical > 0 else "right side up")
            parts.append(f"peak slip {self.max_slip:.2f} m, {' and '.join(sense) or 'no net sense'}, "
                         f"Mw {self.moment_magnitude:.2f}")
        if self.source != "shear":
            parts.append(f"peak opening {self.max_opening:.2f} m, volume {self.opening_volume / 1e6:.3g} million m^3")
        if self.how == "surface":
            misfit = self.geometry.misfit
            parts.append(f"points within {misfit:.0f} m rms of the surface")
        elif self.geometry is not None and self.geometry.dips_alike_text():
            parts.append(f"the data do not settle its dip ({self.geometry.dips_alike_text()} deg fit about as well)")
        lines.append("   " + "; ".join(parts))
        return "\n".join(lines)

    def __repr__(self):
        return f"<Fault {self.name}: {self.source}, {self.mesh.n_elements} elements>"


class JointResult:
    """What `invert` found for several faults, or for surfaces you gave.

    Attributes:
        faults: A `Fault` for each.
        model: The joint `SlipModel`; its mesh holds every fault (`model.mesh.sheets()`).
        mesh: That mesh.
        source: `"shear"`, `"opening"` or `"mixed"`, over all of them.
        observations: The samples that were inverted.
        topography: The `TopographyTDE` with a DEM, or `None`. Depths are then below its `datum`.
        rms, rectangles_rms: What the fit and the rectangles it started from leave at the samples, m; the second is
            `None` with a surface you gave.
        alike: Other combinations of slip and opening on the buried sources that fit about as well, as rectangles.
        seams: The `TraceFit` of each step that was taken for an error of one product and not for a fault
            (`TraceFit.seam`).
    """

    route = "joint"

    def __init__(self, faults, model, observations, topography=None, heights=None, smallest=None, largest=None,
                 smoothing_by="the evidence (ABIC)"):
        self.faults, self.model, self.observations = faults, model, observations
        self.topography, self.heights, self.smoothing_by = topography, heights, smoothing_by
        kinds = {f.source for f in faults}
        self.source = kinds.pop() if len(kinds) == 1 else "mixed"
        self.sizes = (smallest, largest)
        self.rms = self.rectangles_rms = None
        self.alike, self.seams = [], []

    @property
    def mesh(self):
        return self.model.mesh

    @property
    def trace(self):
        """The traces of the faults that have one, a list."""
        return [f.trace for f in self.faults if f.trace is not None]

    def _worse(self):
        """What to say where the rectangles the fit started from fit better than it does, else `""`."""
        if self.rectangles_rms is None or self.rms <= WORSE * self.rectangles_rms:
            return ""
        return (f"The distributed fit leaves {1e3 * self.rms:.1f} mm rms where the rectangles it started from leave "
                f"{1e3 * self.rectangles_rms:.1f}: a fault is not where the source is, slips where it should open or "
                "the reverse (`source=`), or there are more sources (`n_sources=`).")

    def summary(self):
        """A short account of the faults found and how well they fit."""
        given = [f for f in self.faults if f.how == "surface"]
        lines = [f"{len(self.faults)} {'source' if len(self.faults) == 1 else 'sources'}"
                 + (" solved together:" if len(self.faults) > 1 else ":")]
        lines += [f.summary() for f in self.faults]
        lines.append(f"Variance reduction {self.model.variance_reduction:.1f}%; "
                     f"smoothing {float(np.ravel(self.model.smoothing)[0]):.3g}, "
                     + ("as given." if self.smoothing_by == "yours" else f"chosen by {self.smoothing_by}."))
        if given and self.sizes[0] is not None:
            lines.append(f"The supplied surfaces are meshed with triangles of {self.sizes[0] / 1e3:.2g} to "
                         f"{self.sizes[1] / 1e3:.2g} km, set by what the data resolve.")
        if self.topography is not None:
            lines.append(f"The free surface is the DEM ({len(self.topography.triangles)} boundary elements, "
                         f"{self.topography.element_size:.0f} m near the sources; data from {self.heights[0]:.0f} to "
                         f"{self.heights[1]:.0f} m elevation). Depths are below {self.topography.datum:.0f} m "
                         "elevation.")
        if self.alike:
            words = {"shear": "slip", "opening": "opening"}
            lines.append("The data do not settle which of the buried sources slip and which open: as rectangles, "
                         + " or ".join(" and ".join(words[kind] for kind in kinds) for kinds in self.alike)
                         + " on them fit about as well. Set `source=` if you know what they are.")
        if self._worse():
            lines.append("WARNING. " + self._worse())
        if self.seams:
            lines.append("WARNING. " + _said_of_seams(self.seams))
        return "\n".join(lines)

    def __repr__(self):
        return f"<JointResult {len(self.faults)} sources: {self.model!r}>"


# -- the pipeline ----------------------------------------------------------------------------------------------------
def _without_seams(lines, frame, seams):
    """Those of `lines` whose step looks like a fault's. The others (`TraceFit.seam`) are added to the list `seams`."""
    for line in lines:
        if line.seam is not None and not any(same_fault(line.trace, other.trace, frame) for other in seams):
            seams.append(line)
    return [line for line in lines if line.seam is None]


def drawn_traces(stacks, frame, most=1, known=(), seams=None):
    """The traces of up to `most` faults that `stacks` show by the steps in them, the one with the most motion across it
    first: a list of `TraceFit`, none of them along a trace of `known`.

    They are `find_traces`' lines. With nothing known, the first is `find_trace`'s single line through the whole scene
    if that has clearly more motion across it, as along a rupture with gaps, and does not go from one fault to
    another. Lines that look like an error of one product are left out, and added to the list `seams`."""
    seams = [] if seams is None else seams
    lines = [f for f in find_traces(stacks, frame) if is_discontinuity(f) and _stands_out(f, stacks)]
    lines = _without_seams(lines, frame, seams)
    if not known:
        try:
            whole = find_trace(stacks, frame)
        except ValueError:                                                                 # no sharp gradient at all
            whole = None
        if whole is not None and is_discontinuity(whole) and not joins_faults(whole, lines, frame):
            if not lines or _motion(whole) > WHOLE_MOTION * _motion(lines[0]):
                lines = _without_seams([whole], frame, seams) + lines
    found, taken = [], list(known)
    for line in lines:
        if not any(same_fault(line.trace, trace, frame) for trace in taken):
            found.append(line)
            taken.append(line.trace)
    return found[:most]


def _redrawn(s, k, model, stacks, frame):
    """The line of the source `s`, fault `k` of `model`, drawn again in `stacks` less what the other faults add: a
    `TraceFit`, or `None` if that shows no more of it."""
    inversion = model.inversion
    n = inversion.basis.n_basis
    others = np.tile(inversion.fault_labels() != k, inversion.n_slip // n)
    x = np.array(model.x)
    x[:inversion.n_slip][~others] = 0.0
    rest = type(model)(inversion, x, model.result, model.smoothing, model._smooth, model.options)
    for found in find_traces(_unexplained(stacks, frame, [rest], [], 0.0), frame):
        if is_discontinuity(found) and same_fault(found.trace, s.seen, frame):
            return found if _motion(found) > WHOLE_MOTION * _motion(s.trace_fit) else None
    return None


def _stands_out(found, stacks, share=STEP_SHARE):
    """Whether the step along the `TraceFit` `found` is a fair `share` of the motion in `stacks`, on one of them at
    least: the least seams of a product, or of its unwrapping, are steps too."""
    for name, jump in found.step.items():
        jump = np.abs(jump[found.detected & np.isfinite(jump)])
        values = np.asarray(stacks[name].ds["los"].values, dtype=float)
        largest = np.nanquantile(np.abs(values - np.nanmedian(values)), 0.99)
        if jump.size and np.median(jump) >= share * largest:
            return True
    return False


def another_fault(stacks, frame, model, trace, buffer, seams):
    """The step of another fault in `stacks` away from the `trace` of `model`, or in what the model leaves of them: a
    `TraceFit` or `None`. Lines that look like an error of one product are added to the list `seams`."""
    drawn = [] if trace is None else drawn_traces(stacks, frame, 1, [trace], seams)
    if drawn:
        return drawn[0]
    left = _unexplained(stacks, frame, [model], [] if trace is None else [trace], buffer)
    found = [f for f in find_traces(left, frame)
             if is_discontinuity(f) and _stands_out(f, left) and _stands_out(f, stacks, HINT_SHARE)]
    return next(iter(_without_seams(found, frame, seams)), None)


def _less(obs, background):
    """`obs` with `background` taken from the data."""
    return Observations(obs.ds.assign(los=("obs", np.asarray(obs.ds["los"].values, dtype=float) - background)))


def _major(values):
    """The signs of the major components of `(strike, dip, opening)`, 0 for a minor one."""
    shear = float(np.hypot(values[0], values[1]))
    sense = [int(np.sign(v)) if shear > 0 and abs(v) >= 0.5 * shear else 0 for v in values[:2]]
    return (*sense, int(np.sign(values[2])))


def _reference_size(sources):
    """The triangle size of the reference meshes of `sources`."""
    area = sum(s.geometry.length * s.geometry.width for s in sources)
    return max(float(np.sqrt(2.0 * area / REFERENCE_ELEMENTS)) / 1.4, 300.0)


def _tessellate(sources, inversion, smoothing, edge_length):
    """Mesh the supplied surfaces by what the data resolve; returns the smallest and largest triangle leg, m."""
    lengths = resolved_sizes(inversion, smoothing)
    labels = inversion.fault_labels()
    fields = {}
    for k, s in enumerate(sources):
        if s.how != "surface":
            continue
        geometry = s.geometry
        if edge_length is not None:
            fields[k] = lambda a, b, g=geometry: np.minimum(float(edge_length), g.curvature_size(a, b)
                                                            .reshape(np.shape(a)))
            continue
        at = labels == k
        smallest = max(min(geometry.length, geometry.width) / 40.0, 300.0)
        largest = max(min(geometry.length, geometry.width) / 3.0, 2.0 * smallest)
        fields[k] = _size_field(geometry, s.mesh.params[:, 0], -s.mesh.params[:, 1], lengths[at], smallest, largest)
    factor = 1.0
    while True:
        meshes = {k: sources[k].geometry.mesh(lambda a, b, f=field: f(a, b) * factor) for k, field in fields.items()}
        total = sum(m.n_elements for m in meshes.values())
        if total <= MAX_ELEMENTS or factor > 10.0:
            break
        factor *= max(1.05, float(np.sqrt(total / MAX_ELEMENTS)))
    legs = []
    for k, mesh in meshes.items():
        sources[k].mesh = mesh
        legs.append(np.sqrt(2.0 * mesh.areas))
    legs = np.concatenate(legs)
    return float(np.quantile(legs, 0.02)), float(np.quantile(legs, 0.98))


def invert_sources(stacks, *, traces, surfaces, n_sources, source, frame, points, ramp, max_depth, margin,
                   edge_length, settings, refine, particles, workers, seed, solve_kwargs, geometry_kwargs, fit_kwargs,
                   verbose, dem, datum, topography_kwargs):
    """The joint inversion of `slipsolve.auto.invert`, a `JointResult`; see there for the arguments."""
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    seams = []                                          # steps taken for errors of a product
    pixel = max(_scene(stack, frame)[0] for stack in stacks.values())
    # a trace is good to a few hundred metres, and samples nearer than that bend the fault to make up for it
    exclude = max(2.0 * pixel, 1000.0)
    margin_found = 0.4 if margin is None else float(margin)
    margin_given = 0.0 if margin is None else float(margin)
    solve_kwargs = dict(solve_kwargs or {})
    own_sides = solve_kwargs.pop("sides", None)
    own_engine = (geometry_kwargs or {}).get("engine")
    ground = None
    if dem is not None:
        ground = dem if isinstance(dem, Topography) else Topography(dem)
        if datum is None and surfaces:
            datum = 0.0                            # the points' depths are below sea level unless you say otherwise

    sources = []

    def name_of(given, k):
        name = given if given and given not in ("trace", "surface") else f"source-{k + 1}"
        taken = {s.name for s in sources}
        base, i = name, 2
        while name in taken:
            name, i = f"{base}-{i}", i + 1
        return name

    def extended(s, trace):
        s.seen = trace
        s.beyond = max(2e3, 0.5 * margin_found * trace.length(frame))
        s.trace = _lengthened(trace, frame, s.beyond)

    for surface in surfaces:
        k = len(sources)
        s = _Source("surface", name_of(surface.name, k), surface.kind or _requested(source, k), surface=surface)
        g = s.geometry = fit_surface(surface, frame, margin=margin_given, seed=seed)
        if g.reaches_surface:
            s.trace = s.seen = g.trace()
        say(f"{s.name}: a surface through {len(surface.points)} points, {g.length / 1e3:.1f} km by "
            f"{g.width / 1e3:.1f} km, {abs(g.top) / 1e3:.1f} to {g.bottom / 1e3:.1f} km deep; points within "
            f"{g.misfit:.0f} m rms")
        sources.append(s)
    for trace in traces:
        k = len(sources)
        s = _Source("given", name_of(trace.name, k), _requested(source, k))
        if refine:
            s.trace_fit = refine_trace(stacks, trace, frame, min_gain=0.0)
        extended(s, s.trace_fit.trace if refine else trace)
        if refine and s.trace_fit.detected.any():       # to be chosen between, by the fit
            s.given = _lengthened(trace, frame, s.beyond)
        sources.append(s)
    target = max(len(sources), 1)
    if n_sources is not None:
        if n_sources < len(sources):
            raise ValueError(f"n_sources={n_sources}, but {len(sources)} faults are given")
        target = int(n_sources)

    def draw(found, where):
        """Another source, on the line `found` in the data."""
        s = _Source("step", name_of(None, len(sources)), _requested(source, len(sources)), trace_fit=found)
        extended(s, found.trace)
        say(f"{s.name}: a trace drawn along a discontinuity in {where}")
        sources.append(s)

    # All the faults that break the surface are looked for in the data themselves, and solved for together from the
    # start: with one of them missing, the others take up its motion as best they can, and what they leave misleads
    if len(sources) < target:
        known = [s.seen for s in sources if s.seen is not None]
        for found in drawn_traces(stacks, frame, target - len(sources), known, seams):
            draw(found, "the data")
        if seams:
            warnings.warn(_said_of_seams(seams), RuntimeWarning, stacklevel=3)
    told = len(seams)
    if own_sides is not None:
        for s in sources:
            s.edges = tuple(own_sides)

    state = {"datum": datum, "heights": None, "noise": None, "alike": []}

    def sample():
        lines = [s.trace for s in sources if s.trace is not None]
        obs = _sample(stacks, frame, TraceSet(lines) if lines else None, settings, exclude, points, verbose)
        if ground is not None:
            ruptures = [s.seen for s in sources if s.seen is not None]
            obs, state["datum"], state["heights"] = _under_ground(
                obs, ground, frame, TraceSet(ruptures) if ruptures else None, state["datum"])
        return obs, default_ramp(obs, ramp) if isinstance(ramp, str) else ramp

    def current(members, obs, ramps):
        """A quick linear solve of `members` as they are."""
        engine = _engine(members, frame, ground, state["datum"], topography_kwargs, own_engine)
        return _background(members, obs, engine, ramps)

    def start(s, obs, background, ramps, sampled=True):
        """The best rectangle for `s` on the data less `background`, and a flat mesh there."""
        fit = RectangleInversion(_less(obs, background), source=s.kind or "auto", ramp=ramps, workers=workers,
                                 seed=seed, particles=particles if s.how == "rectangle" and sampled else 0,
                                 trace=s.seen,
                                 hold=s.seen is not None and target > 1,
                                 max_depth=None if max_depth is None else 0.9 * max_depth).fit(verbose=verbose)
        s.rectangle, s.used, s.background = fit, s.kind or fit.source, background
        say(fit.summary())
        if s.how == "rectangle":
            s.mesh = _plane(fit, frame, margin_found)
            s.sense = _major((fit.best["strike_slip"], fit.best["dip_slip"], fit.best["opening"]))
        else:
            values = _sense(fit, s.trace, frame)
            x, y = s.trace.to_local(frame)
            along = (x[-1] - x[0]) * np.sin(np.radians(fit.best["strike"])) + \
                (y[-1] - y[0]) * np.cos(np.radians(fit.best["strike"]))
            dip = float(fit.best["dip"] if along >= 0 else 180.0 - fit.best["dip"])
            bottom = float(np.clip((1.0 + margin_found) * fit.best["bottom"], 5e3, 40e3))
            bottom = bottom if max_depth is None else float(max_depth)
            s.mesh = FaultMesh.curved(s.trace, frame, uniform_dip=float(np.clip(dip, 5.0, 175.0)), max_depth=bottom,
                                      edge_length=float(np.clip(max(s.trace.length(frame), 2 * bottom) / 12, 750, 5e3)))
            s.sense = _major(values)

    def search_again(buried):
        """The `buried` rectangles, found one after the other, once more all at once (`fit_together`). Kept if it leaves
        less with the slip free to vary: two uniform rectangles can share one fault whose slip dies out at its edges."""
        def set_to(rectangles, background):
            for s, fit in zip(buried, rectangles):
                s.rectangle, s.used, s.mesh = fit, s.kind or fit.source, _plane(fit, frame, margin_found)
                s.sense = _major((fit.best["strike_slip"], fit.best["dip_slip"], fit.best["opening"]))
                s.background = background + sum(other.predict(own) for other in rectangles if other is not fit)
            return _rms(np.asarray(current(sources, obs, ramps).residual), obs, ramps)

        rest = [s for s in sources if s.how != "rectangle"]
        background = current(rest, obs, ramps).fault_prediction if rest else np.zeros(obs.n)
        own = _less(obs, background)
        before, found_in = [s.rectangle for s in buried], [s.background for s in buried]
        fits = fit_together(own, before, [s.kind or "auto" for s in buried], ramp=ramps, workers=workers, seed=seed,
                            particles=particles, max_depth=None if max_depth is None else 0.9 * max_depth,
                            verbose=verbose)
        for fit in fits:
            say(fit.summary())
        was, now = set_to(before, background), set_to(fits, background)
        say(f"with the slip free to vary these leave {1e3 * now:.1f} mm, those found one after the other "
            f"{1e3 * was:.1f} mm")
        if was < now:
            for s, others in zip(buried, found_in):              # as it was found, now with its uncertainties
                start(s, obs, others if others.size == obs.n else s.background, ramps)
            return
        scores = fits[0].together
        needed = max(REQUIRED_GAIN, GAIN_PER_SAMPLE * obs.n)
        state["alike"] = [kinds for kinds, score in scores.items() if score > max(scores.values()) - needed]

    # -- where each fault is, roughly ------------------------------------------------------------------------------------
    given = [s for s in sources if s.how == "surface"]
    if given:
        size = _reference_size(given)
        for s in given:
            s.used = s.kind or "mixed"
            s.mesh = _reference_mesh(s.geometry, size)
    obs = ramps = None
    if sources:
        obs, ramps = sample()
    # A rectangle searched for on its own can move from one fault's trace to another that moves the ground more. So
    # several traced faults are first solved together, vertical, and each is searched for in what the others leave
    traced = [s for s in sources if s.how in ("given", "step")]
    together = list(given) + traced
    shares = None
    if len(traced) > 1:
        for s in traced:
            s.used, s.sense = s.kind or "mixed", (0, 0, 0)
            bottom = float(np.clip(0.5 * s.seen.length(frame), 5e3, 15e3) if max_depth is None else max_depth)
            s.mesh = FaultMesh.curved(s.trace, frame, uniform_dip=90.0, max_depth=bottom,
                                      edge_length=float(np.clip(bottom / 4.0, 1.5e3, 4e3)))
        shares = _shares(current(together, obs, ramps), len(together))
    placed = list(given)
    for s in [s for s in sources if s.how != "surface"]:
        if shares is not None and s in traced:
            background = sum(share for other, share in zip(together, shares) if other is not s)
        else:
            background = current(placed, obs, ramps).fault_prediction if placed else np.zeros(obs.n)
        start(s, obs, background, ramps)
        placed.append(s)

    def first_dips():
        """The dips of the faults with a trace, found together on flat ground."""
        which = [k for k, s in enumerate(sources) if s.how in ("given", "step")]
        if which and not (geometry_kwargs or {}).get("dip_bounds"):
            flat = obs
            if ground is not None:
                flat = Observations(obs.ds.assign(elevation=("obs", np.maximum(obs.ds["elevation"].values, 0.0))))
            state["noise"] = _first_dips(sources, which, flat, own_engine or HalfSpaceTDE(), ramps, frame, verbose)

    def settle():
        """The first dips, and then each line found in the data drawn again without the other faults' motion, which can
        hide part of it. Where that shows more of a fault, once more with the longer line."""
        nonlocal obs, ramps
        first_dips()
        longer = {}
        if len(sources) > 1:
            model = current(sources, obs, ramps)
            longer = {k: _redrawn(s, k, model, stacks, frame) for k, s in enumerate(sources) if s.how == "step"}
            longer = {k: found for k, found in longer.items() if found is not None}
        if not longer:
            return
        for k, found in longer.items():
            say(f"{sources[k].name}: {found.trace.length(frame) / 1e3:.1f} km of it seen without the others' motion, "
                f"{sources[k].seen.length(frame) / 1e3:.1f} km before")
            sources[k].trace_fit = found
            extended(sources[k], found.trace)
        obs, ramps = sample()
        shares = _shares(current(sources, obs, ramps), len(sources))
        for k in longer:
            start(sources[k], obs, sum(share for j, share in enumerate(shares) if j != k), ramps)
        first_dips()

    if len(sources) > 1 or target > 1:
        settle()
    buffer = max(3.0 * pixel, 1500.0)
    while len(sources) < target:
        found = None
        if sources:
            model = current(sources, obs, ramps)
            left = _unexplained(stacks, frame, [model], [s.trace for s in sources if s.trace is not None], buffer)
            drawn = [f for f in find_traces(left, frame) if is_discontinuity(f) and _stands_out(f, left)]
            found = next(iter(_without_seams(drawn, frame, seams)), None)
        if found is not None:
            draw(found, "what the others leave")
        else:
            sources.append(_Source("rectangle", name_of(None, len(sources)), _requested(source, len(sources))))
            say(f"{sources[-1].name}: no discontinuity: inverting for a buried rectangle")
        s = sources[-1]
        if own_sides is not None:
            s.edges = tuple(own_sides)
        obs, ramps = sample()
        others = sources[:-1]
        background = current(others, obs, ramps).fault_prediction if others else np.zeros(obs.n)
        # its uncertainties only once no other buried source can still move it
        start(s, obs, background, ramps, sampled=len(sources) == target and all(o.how != "rectangle" for o in others))
        settle()
    buried = [s for s in sources if s.how == "rectangle"]
    if len(buried) > 1:
        search_again(buried)
    elif buried and particles and not buried[0].rectangle.sampled:
        others = [s for s in sources if s is not buried[0]]
        start(buried[0], obs, current(others, obs, ramps).fault_prediction if others else np.zeros(obs.n), ramps)

    # -- the geometry of those not given ---------------------------------------------------------------------------------
    unknown = [s for s in sources if s.how != "surface"]

    def fit(s, background, bends=True):
        others = [other for other in sources if other is not s]
        own = _less(obs, background)
        resampled = s.background.size != background.size                       # a trace found since moved the samples
        if resampled or (_rms(background - s.background, obs, ramps)
                         > 0.2 * _rms(np.asarray(own.ds["los"].values), obs, ramps)):    # its start has changed
            start(s, obs, background, ramps)
        say(f"{s.name}: fitting the fault" + (", with the slip on the others free" if others else ""))
        extra, kwargs = {}, dict(solve_kwargs)
        if others:
            kwargs.setdefault("polarity", (0, 0, 0))              # the rectangle's sense may be the others' errors
            theirs = _engine(others, frame, ground, state["datum"], topography_kwargs, own_engine)
            extra = dict(others=others, background=background, first_dip=s.dip, first_noise=state["noise"],
                         beside=beside(others, obs, theirs, ramps))
        trace, geometry, _, _ = _distributed(
            s.how, s.trace, obs, s.rectangle, ramps, frame, margin=margin_found, max_depth=max_depth,
            edge_length=edge_length, geometry_kwargs=geometry_kwargs, solve_kwargs=kwargs,
            fit_kwargs=fit_kwargs if bends else {**(fit_kwargs or {}), "families": ()}, ground=ground,
            datum=state["datum"], topography_kwargs=topography_kwargs, workers=workers, verbose=verbose,
            ask_again=s.kind is None, given=s.given, drawn=s.drawn, **extra)
        if trace is s.given:                            # the trace as given fits better than the moved one
            s.trace_fit.keep()
            s.trace, s.seen = trace, s.trace_fit.trace
        elif s.given is not None:
            s.drawn = True
        s.given = None                                  # the choice is made once
        s.geometry, s.mesh = geometry, geometry.mesh
        s.fitted_to = background if geometry.beside is None else geometry.beside
        s.dip = None if s.how == "rectangle" else geometry.planar_dip
        state["noise"] = geometry.covariance if others and isinstance(geometry.covariance, dict) else state["noise"]
        s.sense = _senses(geometry.model, [s])[0]

    def fit_beside(s, model, unless_same=False, **how):
        """`fit` the source `s` beside the others, whose motion `model` gives, the solve of all of them as they are.

        How the sources share the motion can change with one's new shape, and the next is then fitted, or even searched
        for, in what is not its own. So the new shape is not taken if all together then leave clearly more. Returns the
        solve of all of them as they now are."""
        shares = _shares(model, len(sources))
        background = sum(share for other, share in zip(sources, shares) if other is not s)
        left, own = (_rms(v, obs, ramps) for v in (np.asarray(model.residual), shares[sources.index(s)]))
        if (unless_same or s.stayed) and _rms(background - s.fitted_to, obs, ramps) <= max(left, 0.1 * own):
            return model
        was = {name: copy.copy(value) if name == "trace_fit" else value for name, value in vars(s).items()}
        noise = state["noise"]
        fit(s, background, **how)
        after = current(sources, obs, ramps)
        now = _rms(np.asarray(after.residual), obs, ramps)
        if now <= WORSE * left or now ** 2 - left ** 2 <= (0.1 * own) ** 2:
            return after
        say(f"{s.name}: left as it was: with the new shape all together leave {1e3 * now:.1f} mm, without it "
            f"{1e3 * left:.1f} mm")
        vars(s).clear()
        vars(s).update(was, fitted_to=background, stayed=True)
        state["noise"] = noise
        return model

    strongest = sorted(unknown, key=lambda s: -float(np.sum(s.rectangle.predict(obs) ** 2)))
    if len(sources) == 1:
        for s in unknown:
            fit(s, np.zeros(obs.n))
    elif unknown:
        # Every fault's uniform dip first: one bends to make up for a wrong dip of another. Then the bends, or if none
        # are asked for, once more where the others have changed much
        model = current(sources, obs, ramps)
        for s in strongest:
            model = fit_beside(s, model, bends=False)
        bends = bool((fit_kwargs or {}).get("families", FAMILIES))
        for s in strongest:
            model = fit_beside(s, model, unless_same=not bends)

    # -- all together ----------------------------------------------------------------------------------------------------
    engine = _engine(sources, frame, ground, state["datum"], topography_kwargs, own_engine)
    if engine.__class__ is TopographyTDE:
        say(engine)
    noise = residual_noise(obs, np.asarray(_background(sources, obs, engine, ramps).residual), ramps)
    # One rectangle's kind, where the fault is curved, can carry some of the other: with the shapes known, ask again
    open_kind = [s for s in sources if s.kind is None]
    if open_kind:
        say("slip or opening on each:")
        _choose_kinds(sources, open_kind, obs, engine, ramps, noise, verbose)
    if given and own_sides is None:
        _choose_edges(sources, given, obs, engine, ramps, noise, verbose)

    # Cross-validation, as for one fault: the evidence's weight (ABIC) can be far too weak on real data
    chosen_by = "cross-validation" if solve_kwargs.get("smoothing") is None else "yours"

    def solve(engine):
        inversion = _inversion(sources, obs, engine, ramps, noise)
        kwargs = dict(solve_kwargs)
        kwargs.setdefault("smoothing", None)
        return inversion, _solve(inversion, sources, [s.sense for s in sources], **kwargs)

    smallest = largest = None
    if given:
        for s in given:
            s.sense = (0, 0, 0)
        say("reference solve on the supplied surfaces, for their rake and what the data resolve")
        inversion, reference = solve(engine)
        smoothing = float(np.ravel(reference.smoothing)[0])
        for s, sense in zip(sources, _senses(reference, sources)):
            if s.how == "surface":
                s.sense = sense
        smallest, largest = _tessellate(sources, inversion, smoothing, edge_length)
        say(f"meshed {', '.join(f'{s.name} ({s.mesh.n_elements} triangles)' for s in given)}: "
            f"{smallest / 1e3:.2g} to {largest / 1e3:.2g} km")
        engine = _engine(sources, frame, ground, state["datum"], topography_kwargs, own_engine)
    say("solving all together")
    inversion, model = solve(engine)

    shear_modulus = DEFAULT_SHEAR_MODULUS
    elements = np.cumsum([0] + [s.mesh.n_elements for s in sources])
    nodes = np.cumsum([0] + [s.mesh.n_nodes for s in sources])
    slip, opening = model.element_slip, model.element_opening
    at_nodes = model.slip_magnitude, model.opening
    faults = []
    for k, s in enumerate(sources):
        a, b = elements[k], elements[k + 1]
        magnitude, apart = (values[nodes[k]:nodes[k + 1]] for values in at_nodes)
        peaks = float(magnitude.max()), float(apart[np.argmax(np.abs(apart))])
        faults.append(Fault(s, s.mesh, slip[a:b, 0], slip[a:b, 1], opening[a:b], shear_modulus, peaks))
    topography = engine if isinstance(engine, TopographyTDE) else None
    result = JointResult(faults, model, obs, topography, state["heights"], smallest, largest, chosen_by)
    result.rms = _rms(np.asarray(model.residual), obs, ramps)
    result.alike = [kinds for kinds in state["alike"] if sorted(kinds) != sorted(s.used for s in buried)]
    result.seams = seams
    if not given:
        columns, _ = ramp_columns(obs, ramps)                      # the size of each rectangle's motion is free
        g = np.column_stack([columns] + [s.rectangle.predict(obs) for s in sources])
        weight, observed = np.sqrt(np.asarray(obs.ds["weight"].values, dtype=float)), np.asarray(obs.ds["los"].values)
        sizes = np.linalg.lstsq(g * weight[:, None], observed * weight, rcond=None)[0]
        result.rectangles_rms = _rms(observed - g @ sizes, obs, ramps)
        if result._worse():
            warnings.warn(result._worse(), RuntimeWarning, stacklevel=3)
    if len(seams) > told:                                       # more of them in what the faults leave
        warnings.warn(_said_of_seams(seams[told:]), RuntimeWarning, stacklevel=3)
    return result
