"""Model-based downsampling: let the model decide where the data are worth having.

A quadtree run on observed interferograms splits wherever the phase is rough, and
atmosphere is rough. Within-cell scatter is a *pixel* statistic, so it does not
shrink as the cell shrinks: once `rms_min` is below the noise the recursion
cannot stop on information and runs down to `width_min`, giving many samples of
mostly atmosphere, densest where the interferogram is worst.

Wang & Fialko (2015, §2) break the loop by quadtreeing a **synthetic**
interferogram computed from a preliminary slip model, then filling the resulting
cells from the observed data:

> An initial slip model was estimated from inversion of coarsely sampled LOS
> displacement maps. Synthetic interferograms were computed using the slip
> model, and down-sampled using the quad-tree curvature-based algorithm. The
> bounding coordinates of each resolution cell (bin) were then used to compute
> the average LOS displacements from the observed interferograms. A new slip
> model was then derived from the updated dataset. Usually, a few iterations
> are sufficient to achieve a solution that stops changing with subsequent
> iterations. To avoid spurious shallow slip, a relatively dense sampling
> around the fault trace was retained through all iterations.

Both halves of that last sentence are load-bearing. It is a **loop**, not one
pass; and the near-fault density has to be *held*, because an initial model with
little shallow slip predicts a smooth near field, the quadtree then coarsens
precisely where shallow slip needs constraining, and the next round is free to
invent it. That is the `refine_within` of
`slipsolve.sampling.Observations.from_los`.

The prediction is evaluated on a coarse grid and interpolated up, never on the
raster directly: forward-modelling every pixel of a scene costs minutes to hours,
and the predicted field's shortest wavelength is set by the element size, so
nothing is lost.
"""

import numpy as np

from .layout import MAX_COUNT_RATIO
from .sampling import Observations, _to_frame, stack_epsg

#: Coarse grid on which the elastic forward model is evaluated, in metres.
DEFAULT_SPACING = 2000.0

#: Near-fault band held at `width_min` through every round, as a multiple of
#: `exclude_within` -- which is itself half a terminal cell, so this reaches a
#: couple of cells either side of the trace.
REFINE_MULTIPLE = 4.0

#: Stop when no parameter moves more than this between rounds (metres of slip).
DEFAULT_TOL = 0.01


def predicted_los(model, los_stack, frame=None, spacing=DEFAULT_SPACING,
                  block=4096, exclude_within=None):
    """The LOS field `model` predicts on `los_stack`'s own grid.

    Returns an `(ny, nx)` float array in the package's positive-toward-sensor
    convention, ready to hand to
    `slipsolve.sampling.Observations.from_los` as `field`.

    Evaluated on a `spacing`-metre grid via
    `slipsolve.inversion.SlipModel.surface_displacement` and
    interpolated up. The three ENU components are interpolated, **not** the scalar
    LOS: the look vectors already sit on the raster at full resolution, so
    projecting after interpolation keeps whatever across-swath variation the
    geometry has -- on a wide swath, an incidence angle that varies by tens of
    degrees.
    """
    from scipy.interpolate import RegularGridInterpolator

    frame = frame or model.mesh.frame
    if frame is None:
        raise ValueError("predicted_los needs a LocalFrame; the mesh carries none")

    ds = los_stack.ds
    epsg = stack_epsg(ds)
    x_native = np.asarray(ds["x"].values, dtype=float)
    y_native = np.asarray(ds["y"].values, dtype=float)
    gx, gy = np.meshgrid(x_native, y_native)
    fx, fy = _to_frame(gx.ravel(), gy.ravel(), frame, epsg)

    pad = 2.0 * spacing
    bounds = (fx.min() - pad, fx.max() + pad, fy.min() - pad, fy.max() + pad)
    if exclude_within is None:
        # Only the singularity itself has to be avoided, not the near field: the
        # band excluded here becomes a NaN hole that `refine_within` would then be
        # unable to fill. It is measured to the trace, so a sliver of a cell is
        # enough to keep a grid point that falls on the trace out.
        exclude_within = 0.01 * spacing
    field = model.surface_displacement(
        spacing=spacing, bounds=bounds, exclude_within=exclude_within, block=block
    )

    cy = np.asarray(field["y"].values, dtype=float)
    cx = np.asarray(field["x"].values, dtype=float)
    order = np.argsort(cy)                       # the grid is north-up; interp wants ascending

    points = np.column_stack([fy, fx])
    enu = np.empty((fx.size, 3))
    for i, name in enumerate(("ux", "uy", "uz")):
        values = _fill_nearest(np.asarray(field[name].values, dtype=float))
        interp = RegularGridInterpolator(
            (cy[order], cx), values[order], bounds_error=False, fill_value=np.nan
        )
        enu[:, i] = interp(points)

    look = np.stack([
        np.asarray(ds[f"los_{c}"].values, dtype=float).ravel()
        for c in ("east", "north", "up")
    ], axis=1)
    return np.einsum("ij,ij->i", enu, look).reshape(gx.shape)


def iterate_sampling(scenes, mesh, trace, frame, sample_kwargs, coarse_kwargs=None,
                     inversion_kwargs=None, solve_kwargs=None, max_rounds=5,
                     tol=DEFAULT_TOL, spacing=DEFAULT_SPACING, refine_within=None,
                     rms_fraction=0.02, normalize="sqrt_count", mesh_adapt=None,
                     sampling_field="model", verbose=True, make_inversion=None, fixed=()):
    """Run the Wang & Fialko loop: sample, invert, re-sample from the model.

    `scenes` is a `{name: stack}` mapping of gridded LOS products -- put them on
    one lattice first with `slipsolve.resample.resample_all`, or their cell-size
    ladders are not comparable. `sample_kwargs` is `{name: kwargs}` for
    `slipsolve.sampling.Observations.from_los`, normally built from
    `slipsolve.diagnostics.scene_report`.

    Round 0 is deliberately coarse and data-driven -- the paper's "coarsely
    sampled LOS displacement maps" -- and `coarse_kwargs` overrides
    `sample_kwargs` for it alone (default: `width_min` tripled, which costs
    roughly an order of magnitude in samples and is plenty for a first geometry).
    Every later round predicts each scene's LOS from the current model, re-samples
    on that, and re-solves.

    Stops when the slip field moves by no more than `tol` between rounds, or at
    `max_rounds`. Returns `(observations, model, history)`; `history` is a
    list of per-round dicts carrying `n`, `variance_reduction` and
    `max_change`, so that the "stops changing" criterion can be checked rather
    than assumed.

    **Two-way optimization.** `mesh_adapt` turns the loop from
    sample-invert-sample into sample-**remesh**-invert: each round re-sizes the
    elements from the model resolution the current data supports
    (`slipsolve.resolution.target_element_size`) and rebuilds the
    mesh on the new layout. It is a dict, and it must carry `geometry` --
    keyword arguments for `slipsolve.mesh.FaultMesh.from_layout`
    naming what the fault *is* (`bottom_trace=`, `uniform_dip=`, ...), since a
    layout says only where the nodes go. Everything else in the dict is passed to
    `target_element_size`, `structure` (`"rows"`, the default, or
    `"unstructured"` for a layout with no depth levels at all -- see
    `slipsolve.resolution.adapt_layout`), plus `rounds` to stop
    adapting after N rounds and
    `smoothing` to evaluate resolution at a weight other than `solve_kwargs`'.
    Every round solves at `solve_kwargs`' weight, and one weight damps a finer mesh
    less (`slipsolve.regularize.scale_smoothing`): to hold the damping as the mesh
    changes, hold the rank instead (`make_inversion`, `NormalSystem.lam_for_rank`).

    `sampling_field` chooses what the quadtree splits on: `"model"` (the
    default, Wang & Fialko's predicted displacement), `"resolution"` (Lohman &
    Simons -- where a sample would most improve model resolution), or `"both"`,
    the sum of the two standardised fields. The two answer different questions:
    the first avoids spending samples on atmosphere, the second spends them where
    the model is unconstrained. It moves samples rather than adding them.

    `"both"` is not "at least as many samples as either", and cannot be:
    `rms_min` is a fraction of the field's *own global* scatter, so a field that
    is large but smooth raises the split threshold everywhere without raising any
    cell's local scatter.

    On a fixed mesh `max_change` is `max |element_slip - previous|`. When the
    mesh moves, two rounds' elements are not the same elements (even where their
    count is), so it is measured on a fixed `(s, z)` probe lattice instead.

    That probe number has a floor, which is why `mesh_adapt` stops before the
    last round: resampling a piecewise-constant field onto a fixed lattice
    differs by about the slip contrast across element boundaries however little
    the model moved. So `tol` cannot be met while the mesh is moving, and
    `mesh_adapt["rounds"]` defaults to `max_rounds - 1`, so the run finishes on
    a fixed mesh and converges on the exact criterion. Set it to `max_rounds` to
    keep adapting throughout, and expect the loop to run out of rounds rather
    than converge.

    **The other modes.** `make_inversion(mesh, obs)` builds each round's inversion in place of
    `SlipInversion(mesh, obs, **inversion_kwargs)`, which is how an
    `slipsolve.interseismic.InterseismicInversion` with its blocks comes in: its labels
    follow the round's samples. Its back-slip's field is what is split on, so samples go to where
    coupling changes, and not to where blocks rotate. `fixed` is observations to keep every round as they are, such as GNSS.
    `tol` is in the model's own unit, and its default means metres: in m/yr, give `tol=1e-4` or the loop stops at once.
    `trace` may be a `slipsolve.trace.TraceSet`, and `mesh_adapt["sheets"]` remeshes a
    joined mesh sheet by sheet. A series is sampled from the last round's fields, which are in
    `history[-1]["fields"]`, by `TrackSeries.from_los(..., field=)`.
    """
    from .inversion import SlipInversion

    if make_inversion is not None and inversion_kwargs:
        raise ValueError("give make_inversion or inversion_kwargs, not both")

    def build(mesh, obs):
        return make_inversion(mesh, obs) if make_inversion is not None else SlipInversion(mesh, obs, **inversion_kwargs)

    fixed = list(fixed)
    scenes = dict(scenes)
    if not scenes:
        raise ValueError("Need at least one scene to sample")
    missing = set(scenes) - set(sample_kwargs)
    if missing:
        raise ValueError(f"sample_kwargs has no entry for {sorted(missing)}")

    inversion_kwargs = dict(inversion_kwargs or {})
    solve_kwargs = dict(solve_kwargs or {})
    if sampling_field not in ("model", "resolution", "both"):
        raise ValueError(
            f"Unknown sampling_field {sampling_field!r}; expected 'model', "
            "'resolution' or 'both'"
        )
    adapt = _adapt_spec(mesh_adapt, max_rounds, mesh=mesh)
    probe = _probe_lattice(mesh) if (adapt or sampling_field != "model") else None
    if refine_within is None:
        refine_within = REFINE_MULTIPLE * max(
            float(kw.get("exclude_within", 0.0)) for kw in sample_kwargs.values()
        )

    def sample(name, stack, field=None, **extra):
        kwargs = dict(sample_kwargs[name])
        kwargs.update(extra)
        return Observations.from_los(
            stack, name=name, frame=frame, trace=trace, field=field,
            refine_within=refine_within if field is not None else 0.0, **kwargs
        )

    coarse = dict(coarse_kwargs) if coarse_kwargs is not None else None
    parts = []
    for name, stack in scenes.items():
        extra = coarse if coarse is not None else {
            "width_min": 3.0 * float(sample_kwargs[name].get("width_min", 1000.0))
        }
        parts.append(sample(name, stack, **extra))

    obs = Observations.concat(parts + fixed, normalize=normalize)
    inversion = build(mesh, obs)
    model = inversion.solve(**solve_kwargs)
    history = [_entry(0, obs, model, mesh, "data", float("nan"))]
    if verbose:
        _report(history[-1])

    for round_index in range(1, int(max_rounds) + 1):
        _warn_if_degenerate(model, round_index)
        previous = model._element_modes().copy()
        previous_mesh = mesh.digest()
        previous_probe = None if probe is None else _probe_slip(mesh, model, probe)

        # One factorization for the whole round: the sampling field needs it for
        # every scene and the remesh needs it once, and they are the same matrix.
        report = (None if (adapt is None and sampling_field == "model")
                  else _round_report(inversion, adapt, solve_kwargs))
        fields = {}
        for name, stack in scenes.items():
            fields[name] = _split_field(model, inversion, stack, frame, spacing,
                                        sampling_field, adapt, solve_kwargs,
                                        report=report)
        parts = [sample(name, stack, field=fields[name],
                        rms_min=model_rms_min(fields[name], rms_fraction))
                 for name, stack in scenes.items()]

        if adapt is not None and round_index <= adapt["rounds"]:
            mesh = _adapt_mesh(mesh, inversion, trace, frame, adapt, solve_kwargs,
                               report=report)

        obs = Observations.concat(parts + fixed, normalize=normalize)
        inversion = build(mesh, obs)
        model = inversion.solve(**solve_kwargs)

        # A remesh can keep the element count and still move every element: compare on the probe lattice then too.
        if previous_probe is not None and mesh.digest() != previous_mesh:
            change = float(np.abs(
                _probe_slip(mesh, model, probe) - previous_probe).max())
        else:
            change = float(np.abs(model._element_modes() - previous).max())
        history.append(_entry(round_index, obs, model, mesh,
                              sampling_field if sampling_field != "model" else "model",
                              change))
        history[-1]["fields"] = fields
        if len(history) > 2:
            history[-2].pop("fields", None)
        if verbose:
            _report(history[-1])
        if change <= tol:
            break

    return obs, model, history


def _entry(round_index, obs, model, mesh, field, change):
    """One row of the loop's history, including what the mesh was that round."""
    return {"round": round_index, "n": obs.n, "field": field,
            "variance_reduction": model.variance_reduction,
            "max_change": change, "converged": model.converged,
            "n_elements": int(mesh.n_elements), "n_nodes": int(mesh.n_nodes)}


def _adapt_spec(mesh_adapt, max_rounds, mesh=None):
    """Validate the mesh-adaptation request, or `None` when there is none."""
    if mesh_adapt is None:
        return None
    spec = dict(mesh_adapt)
    # Pin "conserve" to the starting mesh, once. `adapt_layout` resolves it
    # against whatever mesh it is handed, and `_fit_budget` accepts any build
    # within 5% of the target without bisecting -- so resolved each round, round
    # N's target would be round N-1's result and the element count would drift
    # in a random walk with no restoring force. Resolved here, every round aims
    # at the same integer.
    if spec.get("budget", "conserve") == "conserve" and mesh is not None:
        spec["budget"] = [int(sheet.n_elements) for sheet in mesh.sheets()] if "sheets" in spec else int(mesh.n_elements)
    # Same trap one level down: `target_element_size` and `kernel_element_size`
    # default their clamps to `current.min()/max_ratio` and `current.max()*ratio`,
    # recomputed from this round's mesh, so the clamp would follow the drift and
    # the size spread would widen without bound. Pin them to the starting mesh
    # too, unless the caller was explicit.
    if mesh is not None:
        from .resolution import element_size
        current = element_size(mesh)
        ratio = float(spec.get("max_ratio", 3.0))
        spec.setdefault("size_min", float(current.min()) / ratio)
        spec.setdefault("size_max", float(current.max()) * ratio)
    if "sheets" in spec:
        count = len(mesh.sheets()) if mesh is not None else len(spec["sheets"])
        if len(spec["sheets"]) != count or not all("trace" in sheet for sheet in spec["sheets"]):
            raise ValueError(f"mesh_adapt['sheets'] needs one dict with a 'trace' (and 'geometry' if it has one) for each of the mesh's {count} sheets")
    elif "geometry" not in spec:
        raise ValueError(
            "mesh_adapt needs a 'geometry' entry: a layout says where the nodes "
            "go, not what the fault is, so rebuilding the mesh needs the same "
            "keywords FaultMesh.curved took (bottom_trace=, uniform_dip=, "
            "segments=/dips=, edge_length=, ...)"
        )
    # Adapt for all but the last round by default, so the loop ends on a fixed
    # mesh where `max |element_slip - previous|` is exact. Re-meshing perturbs a
    # piecewise-constant slip field at element boundaries whatever the model
    # does, so a centimetre tolerance is unreachable while the mesh is still
    # moving, and a loop that adapts every round can only stop on `max_rounds`.
    spec.setdefault("rounds", max(1, int(max_rounds) - 1))
    spec.setdefault("smoothing", None)
    # Checked here rather than at the first re-mesh: that happens after round
    # zero's sampling and solve, which on a real run is minutes in, and a typo
    # should not cost that.
    if spec.get("size_from", "diagonal") not in ("diagonal", "kernel"):
        raise ValueError(
            f"mesh_adapt['size_from'] must be 'diagonal' or 'kernel', got "
            f"{spec['size_from']!r}"
        )
    if spec.get("structure", "rows") not in ("rows", "unstructured"):
        raise ValueError(
            f"mesh_adapt['structure'] must be 'rows' or 'unstructured', got "
            f"{spec['structure']!r}"
        )
    return spec


def _adapt_smoothing(adapt, solve_kwargs):
    """The weight resolution is evaluated at.

    `mesh_adapt["smoothing"]` if given, otherwise the weight the run solves at.
    Both the sampling field and the remesh read it here, so they always use the
    same damping.
    """
    smoothing = adapt.get("smoothing") if adapt else None
    if smoothing is None:
        smoothing = solve_kwargs.get("smoothing", 0.3)
    return float(smoothing)


def _round_report(inversion, adapt, solve_kwargs):
    """One `resolution_report` for the whole round.

    One factorization serves every scene's sampling field and the remesh: the
    report carries the diagonal (as `resolution`), the kernels and `diag(N)`,
    which is everything both callers need.
    """
    from .resolution import resolution_report

    keys = ("ss_ratio", "ds_ratio", "boundary_ratio", "sides", "smooth_weighting")
    passed = {k: solve_kwargs[k] for k in keys if k in solve_kwargs}
    return resolution_report(inversion, _adapt_smoothing(adapt, solve_kwargs),
                             **passed)


def _split_field(model, inversion, stack, frame, spacing, sampling_field, adapt,
                 solve_kwargs, report=None):
    """What the quadtree splits on this round.

    `report` is the round's shared `resolution_report`; it is required
    whenever `sampling_field` is not `"model"`, so that the factorization is
    not repeated per scene.
    """
    from .resolution import resolution_gain

    if sampling_field == "model":
        return predicted_los(model, stack, frame, spacing=spacing)

    resolution = report
    # No `spacing=`: the gain has its own, much coarser default. It is a smooth
    # field used only to rank locations, and it costs a full design matrix at
    # every probe point where the predicted field costs one forward model.
    gain = resolution_gain(model, stack, resolution, frame=frame)
    if sampling_field == "resolution":
        return gain
    # Standardise both before combining: one is metres of LOS and the other a sum
    # of squared Green's functions, so their raw magnitudes are unrelated.
    #
    # Added, not maximised. A pointwise max reads like "split where either field
    # would", and it is not: the quadtree splits on a cell's *scatter*, and the
    # max of two fields can be flatter than both where one of them clips the
    # other's variation. A sum's within-cell variance is
    # var(a) + var(b) + 2cov(a, b), so it loses only to a strong anticorrelation.
    predicted = predicted_los(model, stack, frame, spacing=spacing)
    finite = np.isfinite(predicted)
    scale = predicted[finite].std() if finite.any() else 0.0
    if scale == 0:
        return gain
    return (predicted - predicted[finite].mean()) / scale + gain


def _adapt_mesh(mesh, inversion, trace, frame, adapt, solve_kwargs, report=None):
    """Re-size the elements from model resolution and rebuild on the new layout."""
    from .mesh import FaultMesh
    from .resolution import (adapt_layout, element_resolution,
                             kernel_element_size, target_element_size)

    if report is None:
        report = _round_report(inversion, adapt, solve_kwargs)
    smoothing = _adapt_smoothing(adapt, solve_kwargs)

    if adapt.get("size_from", "diagonal") == "kernel":
        # The averaging-kernel width: a lambda-stable length that never
        # degenerates, unlike (target / r) on the diagonal. See
        # `kernel_element_size`.
        sizes = kernel_element_size(
            inversion, smoothing, report=report,
            **{k: v for k, v in adapt.items()
               if k in ("fraction", "reduce", "size_min", "size_max")}
        )
    else:
        sizes = target_element_size(
            mesh, element_resolution(inversion, report),
            **{k: v for k, v in adapt.items()
               if k in ("target", "gain", "max_ratio", "size_min", "size_max")}
        )
    options = dict(balance=adapt.get("balance", MAX_COUNT_RATIO),
                   **{k: v for k, v in adapt.items() if k in ("structure", "iterations", "seed")})
    if "sheets" in adapt:
        sheets = mesh.sheets()
        parts = np.split(np.asarray(sizes), np.cumsum([sheet.n_elements for sheet in sheets])[:-1])
        budgets = adapt.get("budget", "conserve")
        budgets = budgets if isinstance(budgets, (list, tuple)) else [budgets] * len(sheets)
        return FaultMesh.join([
            FaultMesh.from_layout(adapt_layout(sheet, part, budget=budget, **options), spec["trace"], frame, **spec.get("geometry", {}))
            for sheet, part, budget, spec in zip(sheets, parts, budgets, adapt["sheets"])])
    layout = adapt_layout(mesh, sizes, budget=adapt.get("budget", "conserve"), **options)
    return FaultMesh.from_layout(layout, trace, frame, **adapt["geometry"])


def _probe_lattice(mesh, n_along=200, n_down=40):
    """A fixed `(s, z)` grid to compare two slip fields on.

    Differencing `element_slip` directly only works while the mesh is the same
    one. Sampling both fields on a lattice that belongs to neither makes the
    number mean the same thing across a re-mesh -- and it stays in metres of
    slip, so `tol` keeps its meaning.
    """
    params = _laid_end_to_end(mesh, mesh.params, "joined_nodes")
    s = np.linspace(params[:, 0].min(), params[:, 0].max(), int(n_along))
    z = np.linspace(params[:, 1].min(), params[:, 1].max(), int(n_down))
    ss, zz = np.meshgrid(s, z)
    return np.column_stack([ss.ravel(), zz.ravel()])


def _probe_slip(mesh, model, probe):
    """`model`'s slip at fixed `(s, z)` points, `(n_probe, 2)`, or `(n_probe, 3)` with opening.

    Every component, because `element_slip` carries both shear ones -- which keeps this
    the same quantity the fixed-mesh path differences, so `tol` means "no
    component moved more than this" in either mode rather than two different
    things.

    Nearest centroid rather than a barycentric lookup. Under `basis="element"`
    the slip is piecewise constant per element, so this *is* the field; the
    convergence metric compares like with like either way, which is what this
    function exists for.

    Under `basis="node"` it is not the field. The parameters are a
    continuous tent function over the triangulation and `element_slip` is its
    per-triangle mean, so a centroid lookup returns a Voronoi mosaic of those
    means. Harmless for a convergence check and wrong for anything drawn or
    differenced: it manufactures element-scale facets that neither model has.
    Use `sample_slip` for that -- it expands each basis the way that basis
    is defined. This one is left as it is on purpose, so that `max_change`
    keeps its meaning.
    """
    from scipy.spatial import cKDTree

    index = cKDTree(_laid_end_to_end(mesh, mesh.element_params, "joined_elements")).query(probe)[1]
    return model._element_modes()[index]


def _laid_end_to_end(mesh, params, counts):
    """`(s, z)` with a joined mesh's sheets one after another, since each one's `s` starts near zero: for a probe."""
    if counts not in mesh.attrs:
        return params
    edges = np.cumsum([0, *mesh.attrs["joined_nodes"]])
    lengths = [np.ptp(mesh.params[a:b, 0]) for a, b in zip(edges[:-1], edges[1:])]
    out = np.array(params, dtype=float)
    start = 0
    for count, offset in zip(mesh.attrs[counts], np.cumsum([0.0, *lengths[:-1]])):
        out[start:start + count, 0] += offset
        start += count
    return out


def sample_slip(model, s, z, component="magnitude"):
    """`model`'s slip at arbitrary `(s, z)` points, as its basis defines it.

    For anything a person looks at: a figure, or the difference between two
    models that do not share a mesh. Both coordinates are **metres**, and `z` is
    *elevation* -- negative downwards -- because that is what
    `slipsolve.mesh.FaultMesh.params` holds. Points outside the mesh come back
    `nan`.

    Each basis is expanded the way it is actually defined, which is the whole
    point of the function:

    * `basis="node"` -- linear interpolation over `mesh.triangles` in
      `mesh.params`. A tent basis *is* P1 on that triangulation, so this is
      the field itself and not an approximation of it. The two components are
      interpolated separately and combined afterwards, because `magnitude` is
      a hypot of two linear functions and is not itself linear.
    * `basis="element"` -- the value of the triangle *containing* the point.
      Note that is not the nearest centroid: where a large element abuts a small
      one the two disagree, and only the containing triangle is the field.

    A unit mismatch is otherwise silent: a kilometre lattice against a metre
    mesh misses the mesh or collapses onto a sliver of it at the origin, and
    matplotlib's `LinearTriInterpolator` reports a miss as a *masked* array
    whose `np.asarray` is the fill value rather than `nan`, which reads as
    agreement. Every path here fills with `nan`, so a point off the mesh is
    visible rather than quietly zero.

    `component` takes the same names as
    `slipsolve.plot.plot_slip`, so a sampled field and a drawn one mean
    the same thing.
    """
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    tensile = getattr(model, "tensile", False)
    allowed = ["dip", "magnitude", "strike"] + (["opening", "tensile"] if tensile else [])
    if component not in allowed:
        raise ValueError(f"component must be one of {sorted(allowed)}, not {component!r}")
    s = np.asarray(s, dtype=float)
    z = np.asarray(z, dtype=float)
    if s.shape != z.shape:
        raise ValueError(f"s and z must have the same shape, got {s.shape} and "
                         f"{z.shape}")

    mesh = model.mesh
    params = np.asarray(mesh.params, dtype=float)
    tri = Triangulation(params[:, 0], params[:, 1],
                        np.asarray(mesh.triangles, dtype=int))

    opening = component in ("opening", "tensile")
    if getattr(getattr(model, "basis", None), "name", None) == "node":
        parts = [np.ma.filled(LinearTriInterpolator(tri, np.asarray(v, float))(s, z),
                              np.nan)
                 for v in ((model.opening,) if opening else (model.strike_slip, model.dip_slip))]
    else:
        # Containing triangle, not nearest centroid: -1 marks a point outside
        # the hull, which is the same "no answer here" the interpolator gives.
        index = tri.get_trifinder()(s, z)
        outside = index < 0
        element = (np.asarray(model.element_opening, dtype=float)[:, None] if opening
                   else np.asarray(model.element_slip, dtype=float))
        parts = []
        for column in range(element.shape[1]):
            values = element[np.where(outside, 0, index), column]
            parts.append(np.where(outside, np.nan, values))

    if opening:
        return parts[0]
    strike, dip = parts
    if component == "strike":
        return strike
    if component == "dip":
        return dip
    return np.hypot(strike, dip)


def model_rms_min(field, fraction=0.02):
    """A split threshold for a *predicted* field, as a fraction of its own scatter.

    `rms_min` means something different once
    `slipsolve.sampling.Observations.from_los` is splitting on a
    model: it is no longer a noise level -- there is no noise -- but a statement
    about how finely the predicted shape should be resolved. So the value from
    `slipsolve.diagnostics.scene_report`, which is measured from the data's
    noise floor, is the wrong number and must not be reused.
    """
    values = np.asarray(field, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("The predicted field is empty; nothing to set a threshold from")
    return float(fraction) * float(finite.std())


#: Below this peak slip the model that drives the sampling is not a model.
_DEGENERATE_SLIP = 1e-3


def _warn_if_degenerate(model, round_index):
    """Warn when the model about to steer the sampling is essentially zero.

    A flat model predicts a flat field, `model_rms_min` then returns roughly
    zero, and the quadtree splits on floating-point noise -- so the loop *appears*
    to converge (nothing changes between rounds, because nothing is there) on a
    model that explains none of the data. The usual cause is too large a
    smoothing weight, which can flatten the model while the variance reduction
    still looks respectable.
    """
    import warnings

    peak = float(np.abs(model.element_slip).max())
    if peak < _DEGENERATE_SLIP:
        warnings.warn(
            f"round {round_index} is being sampled from a model with a peak slip of "
            f"{peak:.2e} m and VR {model.variance_reduction:.1f}% -- effectively zero, "
            "so the predicted field carries no signal to sample. Lower the smoothing "
            "weight; the loop will otherwise 'converge' on nothing.",
            RuntimeWarning, stacklevel=3,
        )


def _fill_nearest(values):
    """Fill NaN holes from the nearest finite sample.

    The forward model returns NaN in a narrow band along the outcrop, where a
    dislocation solution is singular. Left alone, that band would be interpolated
    into a much wider hole on the fine raster, invalidating exactly the near-fault
    pixels `refine_within` exists to keep.
    """
    from scipy.ndimage import distance_transform_edt

    missing = ~np.isfinite(values)
    if not missing.any():
        return values
    if missing.all():
        raise ValueError("The forward model returned no finite values")
    index = distance_transform_edt(missing, return_distances=False, return_indices=True)
    return values[tuple(index)]


def _report(entry):
    change = entry["max_change"]
    change = "     -- " if not np.isfinite(change) else f"{change:7.4f} m"
    flag = "" if entry["converged"] else "   (solver did not converge)"
    # The mesh is in the line because it can move between rounds, and a sample
    # count read beside a silently changed element count means nothing.
    mesh = (f"  mesh={entry['n_elements']}el/{entry['n_nodes']}n"
            if "n_elements" in entry else "")
    print(f"  round {entry['round']}  {entry['field']:>10}  "
          f"n={entry['n']:6d}{mesh}  VR={entry['variance_reduction']:6.2f}%  "
          f"max change {change}{flag}", flush=True)
