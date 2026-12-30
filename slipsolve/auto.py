"""A fault model from the data, whether or not the trace is known.

`invert` finds where the fault or dike is, then solves for its shape and for the slip or opening on it:

1. A trace that is given is moved onto the step in the data (`slipsolve.discontinuity`), if a fault along the moved
   trace fits the data better than one along the trace as given.
2. Without one, the data are searched for a displacement discontinuity, and the trace drawn along it.
3. If there is none, the source is buried. A Bayesian inversion finds the best single rectangle
   (`slipsolve.rectangle`), and the distributed fit starts from it: the rectangle carried up to the surface stands in
   for the trace, and its position, strike, dip and depth, with their uncertainties, are the priors.

The last step is `slipsolve.geometry.GeometryInversion`: distributed slip and/or opening on a fault that is curved
only if the data require it.

Several faults or dikes can be solved for together, and a fault's geometry can be given outright, as points on it
(`slipsolve.supplied`): then it is only meshed and the slip on it solved for. See `slipsolve.joint`.

With a DEM (`dem=`) the free surface is the ground itself (`slipsolve.topography.TopographyTDE`). The rectangle
search, which only starts things off, moves each point's surface to its own height instead.

::

    from slipsolve.auto import invert

    if __name__ == "__main__":
        result = invert({"asc": asc, "desc": desc}, verbose=True)
        print(result.summary())
        result.model.save("model.slip.zip")        # a SlipModel; also result.mesh, result.trace

        invert(grids, surfaces="faults.txt")        # geometry given: meshed and solved linearly
        invert(grids, [trace_a, trace_b])           # two faults on their traces
        invert(grids, n_sources=2)                  # two sources, found in the data
"""

import warnings

import numpy as np
from scipy.spatial import cKDTree

from .covariance import CovarianceModel
from .discontinuity import _stacks, refine_trace
from .frame import LocalFrame
from .geometry import GeometryInversion
from .inversion import SlipInversion
from .rectangle import FIRST_NOISE, RectangleInversion, default_ramp, toward
from .regularize import ramp_columns
from .sampling import Observations, _frame_for, _pixel_metres, _to_frame, stack_epsg
from .supplied import read_surfaces
from .topography import Topography, TopographyTDE
from .trace import FaultTrace, TraceSet, _arc_length

#: A step counts as a fault's trace if it is seen at this many stations in a row, along this share of the line, and
#: with one sense on at least one track at this share of its stations.
STEP_STATIONS = 4
STEP_FRACTION = 0.3
STEP_SENSE = 0.8

#: You are warned if the distributed fit leaves this many times what one rectangle does.
WORSE = 1.25

#: A rectangle whose top is no deeper than this (metres) is not called buried.
SHALLOW = 500.0

#: How well (metres, one standard deviation) the place of a line drawn in the data is taken to be known.
TRACE_SIGMA = 250.0

#: The mesh of the distributed fit: `(depth levels, edge length factor)`, coarsest first, and the most elements.
MESHES = ((7, 1.0), (9, 0.75), (11, 0.55))
MAX_ELEMENTS = 900


def is_discontinuity(found):
    """Whether the `TraceFit` `found` shows a fault's step, not a few chance picks."""
    detected = np.asarray(found.detected, dtype=bool)
    if detected.sum() < STEP_STATIONS or detected.mean() < STEP_FRACTION:
        return False
    runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], detected.astype(int), [0]]))).reshape(-1, 2), axis=1)
    if runs.max() < STEP_STATIONS:
        return False
    for jump in found.step.values():
        jump = jump[detected & np.isfinite(jump)]
        if jump.size >= STEP_STATIONS and max(np.mean(jump > 0), np.mean(jump < 0)) >= STEP_SENSE:
            return True
    return False


def _said_of_seams(seams):
    """What to say of the lines in `seams`, taken for errors of a product and not for faults, or `""`."""
    if not seams:
        return ""
    line, name = seams[0], seams[0].seam
    jump = 100.0 * abs(float(np.nanmedian(line.step[name][line.detected])))
    lon, lat = (float(np.median(v)) for v in (line.trace.lon, line.trace.lat))
    more = "" if len(seams) == 1 else f", the first of {len(seams)} such lines"
    return (f"{name} has a step of {jump:.1f} cm along a line near longitude {lon:.3f}, latitude {lat:.3f}{more}. It "
            "is the same all along, and no other product shows it: that is how an error of the unwrapping looks, so "
            "it was not taken for a fault. Correct the product, or leave that part of it out. If it is a fault, give "
            "its trace.")


def _scene(stack, frame):
    """`(pixel, extent, noise, signal)` of a raster: metres, metres, and the data's units."""
    ds = stack.ds
    los = np.asarray(ds["los"].isel(pair=0).values, dtype=float)
    valid = np.isfinite(los)
    if not valid.any():
        raise ValueError("a product has no valid data")
    x, y = np.asarray(ds["x"].values, dtype=float), np.asarray(ds["y"].values, dtype=float)
    epsg = stack_epsg(ds)
    pixel = max(_pixel_metres(x, y, frame, epsg))
    rows, cols = np.flatnonzero(valid.any(axis=1)), np.flatnonzero(valid.any(axis=0))
    cx, cy = _to_frame(x[[cols[0], cols[-1]]], y[[rows[0], rows[-1]]], frame, epsg)
    extent = float(max(np.ptp(cx), np.ptp(cy)))
    steps = np.concatenate([np.abs(np.diff(los, axis=0))[valid[1:] & valid[:-1]],
                            np.abs(np.diff(los, axis=1))[valid[:, 1:] & valid[:, :-1]]])
    noise = 1.4826 * float(np.median(steps)) / np.sqrt(2.0) if steps.size else 0.0
    signal = float(np.quantile(np.abs(los[valid] - np.median(los[valid])), 0.995))
    return pixel, extent, noise, signal


def _sample(stacks, frame, trace, settings, exclude, points, verbose):
    """Quadtree samples of every raster, joined with `points`. Unset sizes are chosen from the data, and coarsened or
    refined until there are a few hundred to a few thousand samples."""
    scenes = {name: _scene(stack, frame) for name, stack in stacks.items()}
    scale = 1.0
    for attempt in range(6):
        parts = []
        for name, stack in stacks.items():
            pixel, extent, noise, signal = scenes[name]
            rms_min = settings["rms_min"] or scale * max(2.0 * noise, signal / 40.0, 2e-3)
            width_min = settings["width_min"] or max(3.0 * pixel, extent / 80.0)
            width_max = settings["width_max"] or max(extent / 8.0, 2.0 * width_min)
            parts.append(Observations.from_los(
                stack, name=name, frame=frame, trace=trace, rms_min=rms_min, width_min=width_min,
                width_max=width_max, exclude_within=exclude if trace is not None else 0.0))
        n = sum(p.n for p in parts)
        if settings["rms_min"] or 300 <= n <= 4000:
            break
        scale *= 1.5 if n > 4000 else 0.6
    if points is not None:                      # the maps' samples have weight 1: as much as a station known to 5 mm
        parts.append(Observations(points.ds.assign(weight=points.ds["weight"] * FIRST_NOISE)))
    obs = Observations.concat(parts, normalize="none")
    if verbose:
        print(f"{obs.n} samples: " + ", ".join(f"{p.tracks[0]} {p.n}" for p in parts), flush=True)
    return obs


def _lengthened(trace, frame, extra):
    """`trace` with `extra` metres added at each end, along the direction of its last few kilometres."""
    x, y = trace.to_local(frame)
    s = _arc_length(x, y)
    reach = min(5e3, s[-1])
    head = np.array([x[0] - np.interp(reach, s, x), y[0] - np.interp(reach, s, y)])
    tail = np.array([x[-1] - np.interp(s[-1] - reach, s, x), y[-1] - np.interp(s[-1] - reach, s, y)])
    first = np.array([x[0], y[0]]) + extra * head / max(np.hypot(*head), 1e-9)
    last = np.array([x[-1], y[-1]]) + extra * tail / max(np.hypot(*tail), 1e-9)
    xy = np.vstack([first, np.column_stack([x, y]), last])
    lon, lat = frame.to_lonlat(xy[:, 0], xy[:, 1])
    return FaultTrace(lon, lat, name=trace.name)


def _sense(rectangle, trace, frame):
    """`(strike_slip, dip_slip, opening)` of `rectangle`, in the sense of `trace`'s direction."""
    x, y = trace.to_local(frame)
    b = rectangle.best
    along = (x[-1] - x[0]) * np.sin(np.radians(b["strike"])) + (y[-1] - y[0]) * np.cos(np.radians(b["strike"]))
    return b["strike_slip"], b["dip_slip"] * (1.0 if along >= 0 else -1.0), b["opening"]


def _limits(source, strike_slip, dip_slip, opening):
    """`SlipInversion.solve` limits: each major component keeps the sense the rectangle found."""
    size = max(10.0, 5.0 * float(np.hypot(np.hypot(strike_slip, dip_slip), opening)))
    out = {}
    polarity = [0, 0, 0]
    if source != "opening":
        out["strike"], out["dip"] = (-size, size), (-size, size)
        shear = np.hypot(strike_slip, dip_slip)
        for i, value in enumerate((strike_slip, dip_slip)):
            if abs(value) >= 0.5 * shear:
                polarity[i] = int(np.sign(value))
    else:
        out["strike"], out["dip"] = (0.0, 0.0), (0.0, 0.0)
    if source != "shear":
        out["opening"] = (-size, size)
        polarity[2] = int(np.sign(opening))
    out["polarity"] = tuple(polarity)
    return out


def _rms(residual, obs, ramp):
    """The weighted rms of `residual` with the best ramp taken out."""
    weight = np.asarray(obs.ds["weight"].values, dtype=float)
    columns, _ = ramp_columns(obs, ramp)
    if columns.shape[1]:
        root = np.sqrt(weight)
        residual = residual - columns @ np.linalg.lstsq(columns * root[:, None], residual * root, rcond=None)[0]
    return float(np.sqrt(np.sum(weight * residual ** 2) / np.sum(weight)))


def _under_ground(obs, ground, frame, trace, datum):
    """`(obs, datum, (lowest, highest))`: the samples with the elevations the rectangle search takes.

    The search knows flat ground only: it moves each sample's free surface by an elevation. For a buried source that
    is the ground's height above the datum, by default the median ground where the signal is (to 10 m). For a
    rupture along `trace` it is the height above the ground at the nearest point of the trace, so that the fault's
    top stays at the surface and the step stays sharp; the default datum is then the median ground along the trace.
    The boundary elements that follow take the ground from the DEM itself.
    """
    x, y = (np.asarray(obs.ds[name].values, dtype=float) for name in ("x", "y"))
    heights = ground(x, y, frame)
    if trace is not None:
        traces = getattr(trace, "traces", [trace])
        tx, ty = np.concatenate([t.resample(250.0, frame).to_local(frame) for t in traces], axis=1)
        along = ground(tx, ty, frame, 500.0)
        level = along[cKDTree(np.column_stack([tx, ty])).query(np.column_stack([x, y]))[1]]
        if datum is None:
            datum = round(float(np.median(along)), -1)
    else:
        if datum is None:
            los = np.asarray(obs.ds["los"].values, dtype=float)
            moved = np.abs(los - np.median(los))
            at = moved >= 0.2 * np.quantile(moved, 0.995)
            datum = round(float(np.median(heights[at] if at.any() else heights)), -1)
        level = datum
    obs = Observations(obs.ds.assign(elevation=("obs", heights - level)))
    return obs, float(datum), (float(heights.min()), float(heights.max()))


def _mesh_for(trace, obs, options, dip, solve_kwargs, target, verbose):
    """`options` with the depth levels and edge length with which distributed slip on a flat fault of `dip` fits the
    data about as well as one rectangle does (`target`, its weighted rms). A mesh too coarse for that would ask for
    curvature to make up for it."""
    chosen, previous = None, np.inf
    limits = {k: v for k, v in solve_kwargs.items() if k in ("strike", "dip", "opening", "polarity")}
    for levels, factor in MESHES:
        trial = dict(options, down_dip_levels=levels, edge_length=max(options["edge_length"] * factor, 500.0))
        problem = GeometryInversion(trace, obs, **{k: v for k, v in trial.items() if k not in ("reference", "others")})
        mesh = _flat_mesh(problem, dip)
        if chosen is not None and mesh.n_elements > MAX_ELEMENTS:
            break
        inversion = SlipInversion(mesh, obs, engine=problem.engine, ramp=problem.ramp, basis="node",
                                  tensile=problem.tensile)
        model = inversion.solve(smoothing=0.1, sides=problem.sides, **limits)
        rms = _rms(np.asarray(model.residual), obs, problem.ramp)
        if verbose:
            print(f"  mesh with {levels} depth levels ({mesh.n_elements} elements): flat fault rms {rms * 1e3:.1f} mm, "
                  f"one rectangle {target * 1e3:.1f} mm", flush=True)
        if rms > 0.9 * previous:
            break
        chosen, previous = trial, rms
        if rms <= 1.1 * target:
            break
    return chosen


def _flat_mesh(problem, dip):
    """The mesh of a `GeometryInversion`'s fault at the uniform `dip`, or at the nearest one toward vertical at which a
    trace with bends does not make it fold."""
    for share in np.linspace(0.0, 1.0, 10):
        try:
            return problem.shape.mesh(problem.offsets(np.full(problem.s_knots.size * problem.depth_knots.size,
                                                              dip + share * (90.0 - dip))))
        except ValueError:
            if share == 1.0:
                raise


def _as_covariance(noise):
    """`RectangleFit.noise` as the evidence takes it: its stations' standard deviations as variances."""
    return {name: m if isinstance(m, CovarianceModel) else np.asarray(m, dtype=float) ** 2 for name, m in noise.items()}


def _distributed(route, trace, obs, rectangle, ramps, frame, *, margin, max_depth, edge_length, geometry_kwargs,
                 solve_kwargs, fit_kwargs, ground, datum, topography_kwargs, workers, verbose, ask_again=False,
                 given=None, drawn=False, others=(), beside=None, background=None, first_dip=None, first_noise=None):
    """The distributed fit that starts from `rectangle`: `(trace, geometry, engine, kind)`.

    For a buried source (`route="rectangle"`) the trace returned is the rectangle's up-dip projection. With `given`
    (the trace as it was before `trace` was moved onto the step in the data) the fault is built on whichever of the
    two the data fit better, and that one is returned. `solve_kwargs` gains the limits that keep each major
    component's sense. A trace that comes from the data, `drawn` there or moved onto a step, may be a little off
    (`TRACE_SIGMA`). With `ask_again` (you left the kind open), a traced fault whose rectangle wants both slip and
    opening is asked once more on a mesh that follows the trace: a fault that is not a plane can need some opening
    only in a rectangle.

    With `others`, sources of `slipsolve.joint` that stay where they are, `obs` is all the data, and wherever
    geometries are compared the others' slip is free beside this fault's (`beside`: its design and prior).
    `background` is what they were last found to add, for the steps that need this fault's part alone. `first_dip`
    and `first_noise` replace the rectangle's dip and noise as what to start from."""
    best, kind = rectangle.best, rectangle.source
    height = (best["bottom"] - best["top"])
    predicted = rectangle.predict(obs)
    own = obs                                                     # this fault's part of the data
    if background is not None:
        own = Observations(obs.ds.assign(los=("obs", np.asarray(obs.ds["los"].values, dtype=float) - background)))
    options = dict(tensile=kind != "shear", shear=kind != "opening", ramp=ramps, covariance="auto",
                   reference=predicted if background is None else predicted + background, others=beside,
                   first_noise=_as_covariance(rectangle.noise) if first_noise is None else first_noise)
    alone = ("reference", "others")                               # what only the search itself takes
    if route == "rectangle":
        # the best rectangle and its margin, and no less than the depths its posterior still allows
        top = min(best["top"] - 0.5 * margin * height, float(rectangle.quantile("top", 0.05)))
        top = 0.0 if top < 500.0 else top
        bottom = max(best["bottom"] + 0.5 * margin * height, float(rectangle.quantile("bottom", 0.95)))
        bottom = bottom if max_depth is None else float(max_depth)
        trace = rectangle.trace(extend=0.5 * margin, name="up-dip projection")
        dip = float(best["dip"])
        options.update(
            top_depth=top, max_depth=max(bottom, top + 1.5e3),
            shift_sigma=max(500.0, 0.1 * best["width"]), tilt_sigma=max(5.0, rectangle.std("strike")), bend=True,
            dip_prior=(dip, max(10.0, rectangle.std("dip"))), pivot=(float(best["depth"]), dip),
            edge_length=float(np.clip(max((1 + margin) * best["length"], 2.0 * (bottom - top)) / 10.0, 750.0, 6e3)),
            sides=("top", "bottom", "left", "right") if top > 0 else ("bottom", "left", "right"))
    else:
        bottom = float(max_depth) if max_depth else float(np.clip((1.0 + margin) * best["bottom"], 5e3, 40e3))
        options.update(max_depth=bottom,
                       edge_length=float(np.clip(max(trace.length(frame), 2.0 * bottom) / 12.0, 750.0, 6e3)))
    if edge_length is not None:
        options["edge_length"] = float(edge_length)
    options.update(geometry_kwargs or {})

    x, y = trace.to_local(frame)                              # the rectangle's dip, in the sense of this trace
    along = (x[-1] - x[0]) * np.sin(np.radians(best["strike"])) + (y[-1] - y[0]) * np.cos(np.radians(best["strike"]))
    dip = float(best["dip"] if along >= 0 else 180.0 - best["dip"]) if first_dip is None else float(first_dip)

    # Which trace and how deep are judged on flat ground, before any boundary elements are built to the answers. A
    # flat free surface cannot be lowered past the fault's top, so with a DEM a sample below the level of the top is
    # taken as level with it, as the rectangle search takes it
    flat = obs
    if ground is not None:
        height = np.maximum(obs.ds["elevation"].values, -options.get("top_depth", 0.0))
        flat = Observations(obs.ds.assign(elevation=("obs", height)))

    if route != "rectangle" and given is not None:
        from .joint import trace_by_fit

        if trace_by_fit([given, trace], flat, ramps, frame, dip=dip, top=options.get("top_depth", 0.0),
                        bottom=options["max_depth"], kind=kind, engine=options.get("engine"), verbose=verbose,
                        others=others, noise=first_noise)[0] == 0:
            trace = given

    # A line drawn in the data is good to a few hundred metres, and a flat fault bends to make up for that unless it may
    # move with it, or must gain more by bending
    drawn = drawn or route == "step" or (given is not None and trace is not given)
    if drawn and not {"trace_sigma", "shift_sigma"} & set(geometry_kwargs or {}):
        options["trace_sigma"] = TRACE_SIGMA

    if route != "rectangle" and max_depth is None and not {"max_depth", "depths"} & set(geometry_kwargs or {}):
        from .joint import depth_on_trace

        depth, dip = depth_on_trace(trace, flat, ramps, frame, dip=dip, top=options.get("top_depth", 0.0),
                                    bottom=options["max_depth"], kind=kind, engine=options.get("engine"),
                                    verbose=verbose, others=others, noise=first_noise, seek=first_dip is None)
        if depth > options["max_depth"]:
            options["max_depth"] = depth
            if edge_length is None and "edge_length" not in (geometry_kwargs or {}):
                options["edge_length"] = float(np.clip(max(trace.length(frame), 2.0 * depth) / 12.0, 750.0, 6e3))

    engine = None
    if ground is not None:
        ruptures = route != "rectangle" and options.get("top_depth", 0.0) == 0.0
        outline = None
        if not ruptures:
            outline = GeometryInversion(trace, obs, **{k: v for k, v in options.items() if k not in alone})
            flat = np.full(outline.s_knots.size * outline.depth_knots.size, dip)
            outline = outline.shape.mesh(outline.offsets(flat)).nodes[:, :2]
            if route == "rectangle":
                # keep the top of the fault under the lowest ground over it
                lowest = float(np.min(ground(outline[:, 0], outline[:, 1], frame, 1000.0))) - datum
                if options["top_depth"] < 100.0 - lowest:
                    options.update(top_depth=100.0 - lowest, sides=("top", "bottom", "left", "right"))
                    options["max_depth"] = max(options["max_depth"], options["top_depth"] + 1.5e3)
        engine = TopographyTDE(ground, frame, trace if ruptures else None, footprint=outline,
                               depth=options["max_depth"], top_depth=options.get("top_depth", 0.0), datum=datum,
                               **dict(topography_kwargs or {}))
        options["engine"] = engine
        if verbose:
            print(engine, flush=True)

    if ask_again and kind == "mixed" and route != "rectangle":
        from .joint import kind_on_trace

        kind = kind_on_trace(trace, obs, ramps, frame, dip=dip, top=options.get("top_depth", 0.0),
                             bottom=options["max_depth"], edge_length=options["edge_length"],
                             engine=options.get("engine"), verbose=verbose, others=others, noise=first_noise)
        options.update(tensile=kind != "shear", shear=kind != "opening")

    sense = _sense(rectangle, trace, frame)
    for name, value in _limits(kind, *sense).items():
        solve_kwargs.setdefault(name, value)
    if edge_length is None and not {"down_dip_levels", "depths", "edge_length"} & set(geometry_kwargs or {}):
        options = _mesh_for(trace, own, options, dip, solve_kwargs, _rms(np.asarray(own.ds["los"].values) - predicted,
                                                                         obs, ramps), verbose)
    if workers is not None and engine is None:           # a topography engine is shared by threads, not copied
        options.setdefault("workers", workers)
    if verbose:
        print(f"distributed fit: down to {options['max_depth'] / 1e3:.1f} km, mesh edge "
              f"{options['edge_length'] / 1e3:.1f} km", flush=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*correlation length.*")
        kwargs = dict(fit_kwargs or {})
        if others and first_dip is not None and "initial_dip" not in kwargs:
            kwargs.setdefault("keep_dip", dip)
        geometry = GeometryInversion(trace, obs, **options).fit(solve_kwargs=solve_kwargs, verbose=verbose, **kwargs)
    return trace, geometry, engine, kind


class AutoResult:
    """What `invert` found.

    Attributes:
        route: `"given"` (your trace), `"step"` (a trace drawn along the discontinuity) or `"rectangle"` (a buried
            source, started from the best rectangle).
        source: `"shear"`, `"opening"` or `"mixed"`.
        trace: The trace the fault was built on: yours or the one found, continued past each end; for a buried
            source, the up-dip projection of the rectangle.
        trace_fit: The `TraceFit` of the step, or `None`.
        rectangle: The `RectangleFit`. On a trace it is the quick search only, used for the source type and depth.
        geometry: The `GeometryFit`: `geometry.summary()`, `geometry.dip(...)`, `geometry.surface_trace()`.
        model, mesh: Its `SlipModel` and fault mesh.
        observations: The samples that were inverted.
        topography: The `TopographyTDE` with a DEM, or `None`. Depths are then below its `datum`.
        rms, rectangle_rms: What the distributed fit and the rectangle leave at the samples, m.
        another: The `TraceFit` of a step in the rasters along another line, or in what the fault leaves of them, where
            it asks for another fault, or `None`. Looked for if you gave no `n_sources`.
        seams: The `TraceFit` of each step that was taken for an error of one product and not for a fault
            (`TraceFit.seam`).
    """

    def __init__(self, route, source, trace, trace_fit, rectangle, geometry, observations, beyond=0.0,
                 topography=None, heights=None):
        self.route, self.source, self.trace, self.trace_fit = route, source, trace, trace_fit
        self.beyond = beyond
        self.rectangle, self.geometry, self.observations = rectangle, geometry, observations
        self.topography, self.heights = topography, heights
        self.another = self.rms = self.rectangle_rms = None
        self.seams = []

    @property
    def model(self):
        return self.geometry.model

    @property
    def mesh(self):
        return self.geometry.mesh

    def _worse(self):
        """What to say where one rectangle fits better than the distributed fit, else `""`."""
        if self.rms is None or self.rms <= WORSE * self.rectangle_rms:
            return ""
        return (f"The distributed fit leaves {1e3 * self.rms:.1f} mm rms where one rectangle leaves "
                f"{1e3 * self.rectangle_rms:.1f}: the fault is not where the source is, or there is more than one "
                "source (`n_sources=2`).")

    def summary(self):
        """A short account of the route taken and the fault found."""
        what = {"shear": "slip", "opening": "opening", "mixed": "slip and opening"}[self.source]
        if self.route == "rectangle":
            seen = "displacement discontinuity" + (" that looks like a fault's" if self.seams else "")
            lines = [f"No trace was given and the data show no {seen}: the source is buried."
                     if self.rectangle.best["top"] > SHALLOW else
                     f"No trace was given and no {seen} could be followed through the data, but the source reaches the "
                     "surface or nearly so: give its trace if you know it.",
                     self.rectangle.summary(),
                     "Distributed fit, starting from that rectangle:"]
        elif self.route == "step":
            jumps = ", ".join(f"{name} {np.nanmedian(jump) * 100:+.1f} cm" for name, jump in self.trace_fit.step.items()
                              if np.isfinite(jump).any())
            lines = ["No trace was given; one was drawn along the discontinuity in the data.",
                     f"A step is seen along {100 * self.trace_fit.fraction_detected:.0f}% of it (median jump: {jumps})."]
        elif self.trace_fit is not None and self.trace_fit.detected.any():
            moved = "" if self.trace_fit.kept else ", moved onto the step in the data where there is one"
            lines = [f"Trace as given{moved}.", self.trace_fit.summary()]
        else:
            lines = ["Trace as given."]
        if self.route != "rectangle":
            best, explained = self.rectangle.best, self.rectangle.variance_reduction
            lines.append(f"A quick single-rectangle fit puts the source between {best['top'] / 1e3:.1f} and "
                         f"{best['bottom'] / 1e3:.1f} km depth, dipping {best['dip']:.0f} deg toward "
                         f"{toward(best['strike'])}, and explains {explained:.0f}% of the signal's variance.")
            if explained < 80.0:
                lines.append("That is poor for one rectangle: check that the source type is right, or set `source=`.")
            depth = float(-self.mesh.nodes[:, 2].min()) / 1e3
            lines.append(f"The fault is continued {self.beyond / 1e3:.1f} km past each end of the trace, so that slip "
                         f"is not forced to zero where the trace stops, and reaches {depth:.1f} km depth.")
        lines.append(self.geometry.summary())
        if self.topography is not None:
            lines.append(f"The free surface is the DEM ({len(self.topography.triangles)} boundary elements, "
                         f"{self.topography.element_size:.0f} m near the source; data from {self.heights[0]:.0f} to "
                         f"{self.heights[1]:.0f} m elevation). Depths are below {self.topography.datum:.0f} m "
                         "elevation.")
        lines.append(f"Solved for {what}.")
        if self._worse():
            lines.append("WARNING. " + self._worse())
        if self.another is not None:
            jump = {name: np.nanmedian(j[self.another.detected]) for name, j in self.another.step.items()
                    if np.isfinite(j[self.another.detected]).any()}
            name = max(jump, key=lambda k: abs(jump[k]))
            lon, lat = (float(np.median(v)) for v in (self.another.trace.lon, self.another.trace.lat))
            lines.append(f"There is a step along another line too, {100 * abs(jump[name]):.0f} cm in {name}, near "
                         f"longitude {lon:.3f}, latitude {lat:.3f}: there may be another fault. `n_sources=2` looks "
                         "for it, or give its trace.")
        if self.seams:
            lines.append("WARNING. " + _said_of_seams(self.seams))
        return "\n".join(lines)

    def __repr__(self):
        return f"<AutoResult {self.route} {self.source}: {self.model!r}>"


def invert(grids, trace=None, *, surfaces=None, n_sources=None, frame=None, points=None, source="auto", ramp="linear",
           max_depth=None, margin=None, edge_length=None, rms_min=None, width_min=None, width_max=None, refine=True,
           particles=1000, workers=None, seed=0, solve_kwargs=None, geometry_kwargs=None, fit_kwargs=None,
           verbose=False, dem=None, datum=None, topography_kwargs=None):
    """Fit faults or dikes to the data: of given geometry, on given traces, or found in the data.

    Experimental: check the trace and the dip it finds before you use the slip.

    Args:
        grids: A raster product (`slipsolve.readers`: InSAR line of sight, pixel offsets), a list of them, or
            `{name: product}`, at full resolution.
        trace: The surface trace, a `FaultTrace`, if you know it; a list of them for several faults.
        surfaces: Faults and dikes of given geometry, as points on them: a file, a `slipsolve.supplied.PointSurface`,
            an `(n, 3)` array of longitude, latitude and depth in km, or a list of these (`read_surfaces`). Their
            geometry is not searched for: each is meshed, finely where the data resolve detail, and solved linearly.
        n_sources: The number of faults and dikes, counting those given by `trace` and `surfaces`. The others are
            found in the data: first those that break the surface, by the steps along them, then one after another in
            what the ones before leave unexplained. By default 1, or just those given. Asked for nothing, a step that
            asks for another fault is reported (`AutoResult.another`), but not fitted.
        frame: The local frame; by default that of `points`, of `trace`, of the surfaces, or of the first product.
        points: Station data as `Observations.from_points` gives them, to fit together with the rasters.
        source: `"shear"`, `"opening"` (a dike or sill), `"mixed"`, or `"auto"` to let the data say; for several, a
            list, the surfaces first, then the traces, then the sources found. A kind set in a surface file wins.
        ramp: Nuisance ramp of each raster.
        max_depth: Bottom of the fault, m; by default from the best rectangle. (A supplied surface has its own.)
        margin: How much longer and wider than the best rectangle the fault is made, as a fraction of its length and
            width, half on each side; slip is held at zero at the ends and buried edges, so this is its room to taper.
            With a trace, the fault goes on past each end by half this fraction of the trace's length (at least 2 km),
            down to `1 + margin` times the rectangle's depth. By default 0.4. A supplied surface is extended past its
            points only if `margin` is given.
        edge_length: Mesh edge at depth, m; by default from the source's size. On a supplied surface it replaces the
            sizes set by the data's resolution.
        rms_min, width_min, width_max: Quadtree downsampling (`Observations.from_los`); by default from the data's
            noise, pixel and extent.
        refine: Move a given `trace` onto the step in the data, if a fault along the moved trace fits better.
        particles: Particles of the rectangle's Bayesian inversion.
        workers: Cores: threads for the rectangle, processes for the geometry search. A script that uses more than one
            process must guard its entry point with `if __name__ == "__main__":`.
        seed: For the random numbers of the rectangle.
        solve_kwargs: Keywords for the final `SlipInversion.solve`. By default each major slip component (and the
            opening) keeps the sense the rectangle found.
        geometry_kwargs: Keywords for `GeometryInversion`, which override the ones chosen here.
        fit_kwargs: Keywords for `GeometryInversion.fit`, such as `families=()` for a flat fault or `required_gain`.
        verbose: Print progress.
        dem: The ground: a grid file (GMT `.grd`, netCDF, GeoTIFF), a `DataArray`, or a function of local `x, y`,
            elevation in metres. It becomes the traction-free surface (`slipsolve.topography`), and a fault along a
            trace follows it.
        datum: With `dem`, the elevation (m) depths are measured from, `max_depth` among them; by default the median
            ground height along the trace or, for a buried source, where the signal is -- or sea level (0) with
            `surfaces`, whose points' depths it then sets. A buried source cannot rise above it: under a volcano, set it
            to the summit's height.
        topography_kwargs: Keywords for `TopographyTDE`, such as `element_size`, `max_elements` or `nu`.

    Returns:
        An `AutoResult`; for several faults or supplied surfaces, a `slipsolve.joint.JointResult`.
    """
    stacks = _stacks(grids)
    if not stacks:
        raise ValueError("no data")
    if margin is not None and not margin >= 0:
        raise ValueError("margin must not be negative")
    if dem is None and (datum is not None or topography_kwargs):
        raise ValueError("datum and topography_kwargs go with dem=")
    if dem is not None and "engine" in (geometry_kwargs or {}):
        raise ValueError("dem= makes its own engine: it cannot be combined with another")
    if isinstance(trace, TraceSet):
        trace = list(trace.traces)
    several = surfaces is not None or isinstance(trace, (list, tuple)) or (n_sources is not None and n_sources != 1)
    if surfaces is not None:
        surfaces = read_surfaces(surfaces)
    if n_sources is not None and (int(n_sources) != n_sources or n_sources < 1):
        raise ValueError("n_sources is the number of faults and dikes, at least 1")
    traces = [] if trace is None else list(trace) if isinstance(trace, (list, tuple)) else [trace]
    if frame is None:
        # grids in local metres can be sampled in their own frame only
        local = [stack.ds for stack in stacks.values() if stack_epsg(stack.ds) is None and stack.ds.attrs.get("frame")]
        if points is not None:
            frame = points.frame
        elif local:
            frame = LocalFrame.from_dict(local[0].attrs["frame"])
        elif traces:
            frame = traces[0].local_frame()
        elif surfaces:
            lonlat = np.concatenate([surface.points[:, :2] for surface in surfaces])
            frame = LocalFrame(float(lonlat[:, 0].mean()), float(lonlat[:, 1].mean()))
        else:
            frame = _frame_for(next(iter(stacks.values())).ds)
    settings = dict(rms_min=rms_min, width_min=width_min, width_max=width_max)
    if several:
        from .joint import invert_sources

        return invert_sources(stacks, traces=traces, surfaces=surfaces or [], n_sources=n_sources, source=source,
                              frame=frame, points=points, ramp=ramp, max_depth=max_depth, margin=margin,
                              edge_length=edge_length, settings=settings, refine=refine, particles=particles,
                              workers=workers, seed=seed, solve_kwargs=solve_kwargs, geometry_kwargs=geometry_kwargs,
                              fit_kwargs=fit_kwargs, verbose=verbose, dem=dem, datum=datum,
                              topography_kwargs=topography_kwargs)
    margin = 0.4 if margin is None else margin
    if not isinstance(source, str):
        source = list(source)[0]
    pixel = max(_scene(stack, frame)[0] for stack in stacks.values())
    solve_kwargs, geometry_kwargs = dict(solve_kwargs or {}), dict(geometry_kwargs or {})

    # -- the trace -----------------------------------------------------------------------------------------------------
    route, trace_fit, given, seams = "given", None, None, []
    if trace is not None:
        if refine:
            # whether the trace is moved is decided by which of the two fits, below
            trace_fit = refine_trace(stacks, trace, frame, min_gain=0.0)
            if trace_fit.detected.any():
                given = trace
            trace = trace_fit.trace
    else:
        from .joint import drawn_traces

        found = drawn_traces(stacks, frame, seams=seams)
        if seams:
            warnings.warn(_said_of_seams(seams), RuntimeWarning, stacklevel=2)
        if found:
            route, trace_fit, trace = "step", found[0], found[0].trace
        else:
            route = "rectangle"
    if verbose:
        print({"given": "using the trace given", "step": "trace drawn along a discontinuity in the data",
               "rectangle": "no discontinuity: inverting for a buried rectangle"}[route], flush=True)

    # -- the data, and the best rectangle ------------------------------------------------------------------------------
    # a trace is good to a few hundred metres, and samples nearer than that bend the fault to make up for it
    exclude = max(2.0 * pixel, 1000.0)
    seen = None if route == "rectangle" else trace          # where the source is known to reach the surface
    beyond = 0.0
    if route != "rectangle":
        # the fault goes on past the trace's ends, so that slip is not forced to zero where the trace stops
        beyond = max(2e3, 0.5 * margin * trace.length(frame))
        trace = _lengthened(trace, frame, beyond)
        if given is not None:
            given = _lengthened(given, frame, beyond)
    obs = _sample(stacks, frame, trace, settings, exclude, points, verbose)
    ground = heights = None
    if dem is not None:
        ground = dem if isinstance(dem, Topography) else Topography(dem)
        obs, datum, heights = _under_ground(obs, ground, frame, seen, datum)
        if verbose:
            print(f"ground at the data: {heights[0]:.0f} to {heights[1]:.0f} m; depths are below {datum:.0f} m",
                  flush=True)
    ramps = default_ramp(obs, ramp) if isinstance(ramp, str) else ramp
    rectangle = RectangleInversion(obs, source=source, ramp=ramps, workers=workers, seed=seed,
                                   particles=particles if route == "rectangle" else 0, trace=seen,
                                   max_depth=None if max_depth is None else 0.9 * max_depth).fit(verbose=verbose)
    kind = rectangle.source
    if verbose:
        print(rectangle.summary(), flush=True)

    trace, geometry, engine, kind = _distributed(
        route, trace, obs, rectangle, ramps, frame, margin=margin, max_depth=max_depth, edge_length=edge_length,
        geometry_kwargs=geometry_kwargs, solve_kwargs=solve_kwargs, fit_kwargs=fit_kwargs, ground=ground, datum=datum,
        topography_kwargs=topography_kwargs, workers=workers, verbose=verbose, ask_again=source == "auto",
        given=given)
    if given is not None and trace is given:
        trace_fit.keep()
    another = None
    if n_sources is None:
        from .joint import another_fault

        told = len(seams)
        another = another_fault(stacks, frame, geometry.model, None if route == "rectangle" else trace,
                                max(3.0 * pixel, 1500.0), seams)
        if len(seams) > told:
            warnings.warn(_said_of_seams(seams[told:]), RuntimeWarning, stacklevel=2)
    result = AutoResult(route, kind, trace, trace_fit, rectangle, geometry, obs, beyond, engine, heights)
    result.another, result.seams = another, seams
    result.rectangle_rms = _rms(np.asarray(obs.ds["los"].values) - rectangle.predict(obs), obs, ramps)
    result.rms = _rms(np.asarray(geometry.model.residual), obs, ramps)
    if result.rms > WORSE * result.rectangle_rms:
        warnings.warn(f"{result._worse()} Check the trace, or give the geometry", RuntimeWarning, stacklevel=2)
    return result
