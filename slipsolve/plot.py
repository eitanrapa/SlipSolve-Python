"""Figures for a slip inversion: the model, the fit, the sampling, the L-curve.

Slip on a vertical fault is best read on an *unrolled* section (along-strike
distance against depth) rather than in 3-D. The unrolling is exact, since the
fault is parameterized by exactly those two coordinates, and it wastes no space
on a projection that would show a nearly edge-on plane. That panel stays correct
for a dipping fault too, but it projects the dip away by construction, so
`plot_slip_3d` is the view that shows where the fault actually goes, and
`plot_model_3d` the perspective view of a whole model with its surface trace.
For a synthetic test, `plot_comparison` sets the input model, the inverted one
and their difference side by side.

Every function returns `(fig, ax)` and draws nothing on import.
"""

import warnings

import numpy as np

from .compare import compare_with_truth, split_triangle


def _traces(trace, frame):
    """`(x, y)` (m) of a `FaultTrace`, or of each of a `TraceSet` or list of them."""
    traces = [] if trace is None else getattr(trace, "traces", trace if isinstance(trace, (list, tuple)) else [trace])
    return [t.to_local(frame) for t in traces]


def _slip_component(model, component):
    """The per-element field named by `component`.

    Shared by the 2-D and 3-D views so the two cannot drift apart: they are
    meant to be compared by eye, which only works if "strike slip" means the
    same array and the same colour scale in both.
    """
    element = model.element_slip
    values = {
        "magnitude": np.hypot(*element.T),
        "strike": element[:, 0],
        "dip": element[:, 1],
    }
    if getattr(model, "tensile", False):
        values["opening"] = values["tensile"] = model.element_opening
    if component not in values:
        raise ValueError(f"component must be one of {sorted(values)}")
    return values[component]


def _scale_slip(coll, value, component, vmin, vmax):
    """Symmetric diverging scale for a signed component, plain range otherwise.

    A signed field needs zero pinned to the middle of the colour map, or the
    colour of "no slip" drifts with the data range and two models stop being
    comparable. Opening that never closes is not signed: it takes the plain
    range, from zero.
    """
    if component in ("opening", "tensile") and np.min(value) >= -1e-6 * np.abs(value).max():
        top = float(np.max(value)) or 1.0
        coll.set_clim(0.0 if vmin is None else vmin, top if vmax is None else vmax)
    elif component != "magnitude":
        limit = np.abs(value).max() or 1.0
        coll.set_cmap("RdBu_r")
        coll.set_clim(-limit if vmin is None else vmin, limit if vmax is None else vmax)
    else:
        coll.set_clim(vmin, vmax)


def _bar_label(component):
    return "Opening (m)" if component in ("opening", "tensile") else "Slip (m)"


def _slip_title(model, component, drawn=None):
    """Title for a slip panel.

    `max` quotes the value actually drawn, not `model.max_slip`. Those differ
    when a nodal model is drawn per element: each triangle then shows the mean
    of its three nodes while `max_slip` is the peak of the continuous tent
    field, which can be well above anything on the colour bar. The nodal peak
    is still reported, in brackets and labelled, because it is the peak of the
    field and the more conventional headline.
    """
    if component in ("opening", "tensile"):
        head = f"opening -- VR {model.variance_reduction:.1f}%, volume {model.opening_volume:.2g} m^3"
    else:
        head = f"{component} slip -- VR {model.variance_reduction:.1f}%"
        if np.isfinite(model.moment_magnitude):                  # a source that only opens has none
            head += f", Mw {model.moment_magnitude:.2f}"
    # the panel's own component: its peak over the nodes where the model lives on them
    on_nodes = getattr(getattr(model, "basis", None), "name", None) == "node"
    nodal = float(np.abs(_nodal_component(model, component) if on_nodes
                         else _slip_component(model, component)).max())
    if drawn is None:
        return head + f", max {nodal:.2f} m"
    peak = float(np.abs(np.asarray(drawn)).max())
    if abs(nodal - peak) <= 0.01 * max(abs(nodal), 1e-9):
        return head + f", max {peak:.2f} m"
    return head + f", max {peak:.2f} m drawn ({nodal:.2f} m nodal)"


def plot_slip(model, component="magnitude", ax=None, cmap="magma_r",
              vmin=None, vmax=None, title=None, kernels=None, shading="auto"):
    """Slip on the unrolled fault: along-strike distance against depth.

    `component` is `"magnitude"` (of the shear slip), `"strike"`, `"dip"` or, for a
    tensile model, `"opening"`. Elements are
    drawn as true triangles, so the mesh itself is visible and a bad element
    cannot hide behind interpolation.

    `kernels` takes a `slipsolve.resolution.resolution_report` and draws the
    resolving length as a bar on the panel, with the median along-strike kernel
    width in the title. Worth doing whenever the figure will be read for
    structure: the resolving length is often many elements long, so a slip map
    drawn at element scale shows more detail than the data support, and nothing
    in the picture itself says so.

    `shading` decides how a triangle is coloured, and it is not cosmetic:

    * `"auto"` (default): Gouraud for a nodal model, flat for an element
      one. Each draws the field the model actually holds.
    * `"flat"`: one colour per triangle from the element mean, whatever the
      basis. Use it only to put a nodal and an element model on the same footing
      for a side-by-side.

    A nodal model is not drawn flat by default. Its slip is expanded in
    piecewise-linear tents, so it varies linearly across every triangle;
    colouring each one constant draws the piecewise-constant field of
    constant-slip elements instead, and a reader cannot tell the difference by
    looking. For `"strike"` and `"dip"` the Gouraud interpolation is not a
    smoothing convenience, it is the exact field, and it keeps the peak in the
    title and the top of the colour scale the same number. `"magnitude"` is the
    interpolation of the nodes' magnitudes, which is the exact field's peak at the
    nodes but above it inside a triangle whose components change sign: read the
    components for where slip is small.

    `plot_slip_edges` is the other view of a nodal model: slip along the
    element edges, which shows the gradients a shaded triangle hides.

    A model of several faults gets a panel for each, on one colour scale (and
    `(fig, axes)` is returned); into a given `ax` they go side by side.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    mesh = model.mesh
    is_nodal = getattr(getattr(model, "basis", None), "name", None) == "node"
    nodal = (_nodal_component(model, component)
             if is_nodal and shading != "flat" else None)
    value = _slip_component(model, component)

    if len(mesh.sheets()) > 1:
        return _plot_sheets(model, component, ax, cmap, vmin, vmax, title, nodal, value)

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3.2))

    if nodal is not None:
        # Gouraud, because a nodal field really is linear across a triangle:
        # interpolating from the three nodal values is the exact field, and flat
        # shading would draw a different, piecewise-constant model.
        coll = ax.tripcolor(mesh.params[:, 0] / 1e3, mesh.params[:, 1] / 1e3,
                            mesh.triangles, nodal, shading="gouraud", cmap=cmap)
        _scale_slip(coll, nodal, component, vmin, vmax)
        drawn = nodal
    else:
        coll = PolyCollection(mesh.param_vertices / 1e3, array=value, cmap=cmap,
                              edgecolors="none")
        _scale_slip(coll, value, component, vmin, vmax)
        ax.add_collection(coll)
        drawn = value

    ax.set_xlim(mesh.params[:, 0].min() / 1e3, mesh.params[:, 0].max() / 1e3)
    ax.set_ylim(mesh.params[:, 1].min() / 1e3, 0.0)
    ax.set_xlabel("Distance along strike (km)")
    ax.set_ylabel(mesh.attrs.get("section_label", "Depth (km)"))
    ax.set_aspect("equal")

    heading = _slip_title(model, component, drawn) if title is None else title
    if kernels is not None:
        width = float(np.median(np.asarray(kernels["width_along"].values)))
        heading += f"\nresolving length {width / 1e3:.0f} km along strike"
        # Drawn at the top-left, one kernel width long: anything narrower than
        # the bar is the regularizer's shape, not the data's.
        x0 = mesh.params[:, 0].min() / 1e3 + 0.02 * np.ptp(mesh.params[:, 0]) / 1e3
        y0 = 0.12 * mesh.params[:, 1].min() / 1e3
        ax.plot([x0, x0 + width / 1e3], [y0, y0], "-", color="0.15", lw=3,
                solid_capstyle="butt", zorder=5)
        ax.annotate("resolving length", (x0, y0), textcoords="offset points",
                    xytext=(0, 5), fontsize=8, color="0.15", zorder=5)
    ax.set_title(heading)
    plt.colorbar(coll, ax=ax, label=_bar_label(component), pad=0.02)
    return ax.figure, ax


def _plot_sheets(model, component, ax, cmap, vmin, vmax, title, nodal, value):
    """`plot_slip` for several faults: a panel for each that has the component, on one colour scale, or side by side
    in a given `ax`."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    sheets = model.mesh.sheets()
    nodes = np.cumsum([0] + [sheet.n_nodes for sheet in sheets])
    elements = np.cumsum([0] + [sheet.n_elements for sheet in sheets])
    names = [sheet.attrs.get("name") or f"fault {k + 1}" for k, sheet in enumerate(sheets)]
    everything = nodal if nodal is not None else value
    splits = nodes if nodal is not None else elements
    owns = [everything[splits[k]:splits[k + 1]] for k in range(len(sheets))]
    # a dike that only opens has no panel in a slip plot, and a fault that only slips none in the opening one
    least = 1e-6 * np.abs(everything).max()
    shown = [k for k, own in enumerate(owns) if np.abs(own).max() > least] or list(range(len(sheets)))
    if component == "magnitude":
        vmin = 0.0 if vmin is None else vmin                            # one scale for all the panels
        vmax = float(np.abs(everything).max()) or 1.0 if vmax is None else vmax
    given = ax is not None
    if given:
        axes = [ax] * len(shown)
    else:
        figure, axes = plt.subplots(len(shown), 1, figsize=(12, 3.0 * len(shown)), squeeze=False,
                                    layout="constrained")
        axes = list(axes[:, 0])
    offset, depth, colls = 0.0, 0.0, []
    for k, panel in zip(shown, axes):
        sheet, own = sheets[k], owns[k]
        x = (sheet.params[:, 0] - sheet.params[:, 0].min()) / 1e3 + (offset if given else 0.0)
        y = sheet.params[:, 1] / 1e3
        if nodal is not None:
            coll = panel.tripcolor(x, y, sheet.triangles, own, shading="gouraud", cmap=cmap)
        else:
            coll = PolyCollection(np.stack([x[sheet.triangles], y[sheet.triangles]], axis=-1), array=own,
                                  cmap=cmap, edgecolors="none")
            panel.add_collection(coll)
        _scale_slip(coll, everything, component, vmin, vmax)
        colls.append(coll)
        label = f"{names[k]}, max {np.abs(own).max():.2f} m"
        if given:
            panel.annotate(label, (x.mean(), 0.0), textcoords="offset points", xytext=(0, 3), ha="center",
                           fontsize=8)
            offset = x.max() + 0.1 * max(np.ptp(x), 2.0)
        else:
            panel.set_xlim(x.min(), x.max())
            panel.set_ylim(y.min(), 0.0)
            panel.set_aspect("equal")
            panel.set_ylabel(sheet.attrs.get("section_label", "Depth (km)"))
            panel.set_title(label)
        depth = min(depth, y.min())
    heading = _slip_title(model, component) if title is None else title
    if given:
        ax.set_xlim(0.0, offset - 0.1 * max(np.ptp(x), 2.0))
        ax.set_ylim(depth, -0.08 * depth)
        ax.set_aspect("equal")
        ax.set_xlabel("Distance along strike (km)")
        ax.set_ylabel("Depth or down-dip distance (km)")
        ax.set_title(heading)
        plt.colorbar(colls[0], ax=ax, label=_bar_label(component), pad=0.02)
        return ax.figure, ax
    axes[-1].set_xlabel("Distance along strike (km)")
    figure.suptitle(heading)
    figure.colorbar(colls[0], ax=axes, label=_bar_label(component), pad=0.02)
    return figure, axes


def plot_slip_3d(model, component="magnitude", ax=None, cmap="magma_r",
                 vmin=None, vmax=None, title=None, exaggeration=4.0,
                 view=(22.0, -70.0), trace=None, edgecolors="0.4"):
    """Slip on the fault surface in three dimensions, in local-frame kilometres.

    What `plot_slip` cannot show: the unrolled section is parameterized by
    arc length and depth, so it projects the dip away by construction. On a
    curved or dipping mesh (especially one built from a bottom trace, where the
    dip varies along strike and may reverse) this is the view that shows where
    the fault actually goes.

    Slip is drawn per element, on the same colour scale `plot_slip` uses, so
    the two figures can be read against each other.

    `exaggeration` stretches every axis except the longest one. A fault is
    usually far longer along strike than it is deep, so at true scale
    (`exaggeration=1`) it renders as an unreadable sliver. Because the two
    short axes are stretched together, the apparent dip is preserved whenever
    the fault strikes near a grid axis, which is the case this default is chosen
    for; on a fault striking diagonally the across-strike direction has
    components on both stretched and unstretched axes, and the dip is then
    distorted like any vertically exaggerated section.

    `view` is `(elevation, azimuth)` in degrees. The default looks along
    strike from slightly above; `(60, -90)` looks down on the surface, which is
    where a dip reversal is easiest to see.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    mesh = model.mesh
    value = _slip_component(model, component)

    if ax is None:
        ax = plt.figure(figsize=(13, 6)).add_subplot(projection="3d")
    elif not hasattr(ax, "add_collection3d"):
        raise TypeError(
            "plot_slip_3d needs a 3-D axes; make one with "
            "fig.add_subplot(projection='3d')"
        )

    coll = Poly3DCollection(mesh.vertices / 1e3, cmap=cmap,
                            edgecolors=edgecolors, linewidths=0.15)
    # Poly3DCollection ignores `array=` in the constructor, unlike PolyCollection.
    coll.set_array(value)
    _scale_slip(coll, value, component, vmin, vmax)
    ax.add_collection3d(coll)

    nodes = mesh.nodes / 1e3
    ax.set_xlim(nodes[:, 0].min(), nodes[:, 0].max())
    ax.set_ylim(nodes[:, 1].min(), nodes[:, 1].max())
    ax.set_zlim(nodes[:, 2].min(), nodes[:, 2].max())

    span = nodes.max(axis=0) - nodes.min(axis=0)
    stretch = np.full(3, float(exaggeration))
    stretch[int(np.argmax(span))] = 1.0
    # Guard a degenerate axis (a single depth level, say) so the box stays valid.
    ax.set_box_aspect(np.maximum(span / span.max() * stretch, 1e-3))

    if mesh.frame is not None:
        for tx, ty in _traces(trace, mesh.frame):
            ax.plot(tx / 1e3, ty / 1e3, np.zeros_like(tx), "r-", lw=1.4, zorder=5)

    ax.view_init(elev=view[0], azim=view[1])
    ax.set_xlabel("East (km)", labelpad=18)
    ax.set_ylabel("North (km)", labelpad=8)
    ax.set_zlabel("Depth (km)", labelpad=2)
    ax.tick_params(labelsize=7, pad=1)
    ax.set_title(_slip_title(model, component, value) if title is None else title)
    # A roomier pad than the flat panels use: a 3-D axes reserves no space for
    # its z label, so a tight colorbar lands on top of "Depth (km)".
    ax.figure.colorbar(coll, ax=ax, label=_bar_label(component), shrink=0.6, pad=0.10)
    return ax.figure, ax


def plot_mesh(mesh, trace=None, color="area", axes=None, cmap="viridis",
              label=None):
    """The fault discretisation itself: map view beside the unrolled section.

    Takes a bare `slipsolve.mesh.FaultMesh`, no solved model needed: this is
    the figure to look at *before* committing to an inversion, which is when the
    mesh can still be changed.

    `color` is `"area"` (the default), `"depth"`, `"dip"`, or a
    per-element array with `label` naming it, which is how model resolution
    is drawn; resolution is the field this figure is most worth reading for
    on an irregular mesh. Element area is the other one: it is what grading
    changes, and it should be read against the sample spacing from
    `plot_samples`, since elements much smaller than the data that constrain
    them are what the smoothing weight then has to paper over.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    fields = {
        "area": (mesh.areas / 1e6, "Element area (km²)"),
        "depth": (-mesh.centroids[:, 2] / 1e3, "Centroid depth (km)"),
        "dip": (mesh.dip, "Dip (deg)"),
    }
    if isinstance(color, str):
        if color not in fields:
            raise ValueError(
                f"color must be one of {sorted(fields)}, or a per-element array")
        value, label = fields[color]
    else:
        value = np.asarray(color, dtype=float)
        if value.shape != (mesh.n_elements,):
            raise ValueError(
                f"color has {value.shape} entries for {mesh.n_elements} elements")
        label = label or "value"

    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(12, 7.5),
                               gridspec_kw={"height_ratios": [2, 1]})
    map_ax, sec_ax = axes

    map_ax.add_collection(PolyCollection(
        mesh.vertices[:, :, :2] / 1e3, array=value, cmap=cmap,
        edgecolors="0.35", linewidths=0.2,
    ))
    if mesh.frame is not None:
        for tx, ty in _traces(trace, mesh.frame):
            map_ax.plot(tx / 1e3, ty / 1e3, "r-", lw=1.4, zorder=3)
    map_ax.autoscale_view()
    map_ax.set_aspect("equal")
    map_ax.set_xlabel("East (km)")
    map_ax.set_ylabel("North (km)")
    # The element-size *range*, not `edge_length`: a graded or adapted mesh has no
    # single edge length, and the attribute reads 0 on a mesh that never had one.
    size = np.sqrt(2.0 * mesh.areas) / 1e3
    map_ax.set_title(
        f"{mesh.n_elements} elements, {mesh.n_nodes} nodes "
        f"({mesh.attrs.get('kind', '?')}/{mesh.attrs.get('layout', 'uniform')}, "
        f"{size.min():.1f}-{size.max():.1f} km)"
    )

    sec = PolyCollection(mesh.param_vertices / 1e3, array=value, cmap=cmap,
                         edgecolors="0.35", linewidths=0.2)
    sec_ax.add_collection(sec)
    sec_ax.set_xlim(mesh.params[:, 0].min() / 1e3, mesh.params[:, 0].max() / 1e3)
    sec_ax.set_ylim(mesh.params[:, 1].min() / 1e3, 0.0)
    sec_ax.set_aspect("equal")
    sec_ax.set_xlabel("Distance along strike (km)")
    sec_ax.set_ylabel("Depth (km)")

    plt.colorbar(sec, ax=list(axes), label=label, pad=0.02)
    return sec_ax.figure, axes


def plot_fit(model, track=None, cmap="RdBu_r", trace=None, ramp=True):
    """Data, model and residual for one track, as map panels.

    Sharing one colour scale between data and model is the point: an
    independently scaled model panel can make a poor fit look convincing. The
    residual gets its own, tighter, scale.

    The residual is observed minus modelled, so it reads in the same sense as
    the data panel beside it: red where there is more displacement than the model
    accounts for, not less.

    When the inversion solved a nuisance ramp, the figure gains a second row
    (`ramp=False` keeps the three-panel form): the ramp on its own, the data
    with that ramp taken out, and the fault's own prediction. The top row shows
    the fit; the bottom row shows *what was fitted with*. That separation is the
    only way to see the failure mode `slipsolve.regularize.ramp_columns`
    warns about (unbounded ramp columns drifting into the coseismic signal),
    because it leaves variance reduction untouched while the slip model quietly
    goes wrong. The ramp panel deliberately shares the data panel's colour
    scale, so how much of the data the ramp is carrying can be read off directly;
    the deramped pair share their own, since between them that is the comparison
    that matters.
    """
    import matplotlib.pyplot as plt

    obs = model.obs
    track = track or obs.tracks[0]
    sel = obs.track_mask(track)
    if not sel.any():
        # Otherwise this surfaces as "zero-size array to reduction operation
        # maximum" from the colour-scale line below, which names nothing. The
        # usual cause is a track name read off a different Observations than the
        # one the model carries, such as a stale notebook variable.
        raise ValueError(
            f"No observations for track {track!r}. This model has {obs.tracks}. "
            "Track names come from the Observations the model was built on; "
            "use model.obs.tracks, or omit track= for the first one."
        )
    x = obs.ds["x"].values[sel] / 1e3
    y = obs.ds["y"].values[sel] / 1e3

    data = model.data[sel]
    prediction = model.prediction[sel]
    residual = model.residual[sel]
    ramp_surface = model.ramp_prediction[sel]
    show_ramp = bool(ramp) and model.ramp.size > 0

    limit = np.abs(np.concatenate([data, prediction])).max() or 1.0
    res_limit = np.abs(residual).max() or 1.0
    panels = [
        ("Data", data, limit),
        ("Model", prediction, limit),
        ("Residual", residual, res_limit),
    ]
    if show_ramp:
        deramped_data = data - ramp_surface
        fault = prediction - ramp_surface
        # One scale for the two deramped panels: they are the comparison.
        flat = np.abs(np.concatenate([deramped_data, fault])).max() or 1.0
        panels += [
            ("Ramp", ramp_surface, limit),
            ("Data - ramp", deramped_data, flat),
            (f"Model - ramp ({'source' if getattr(model, 'tensile', False) else 'slip'} only)", fault, flat),
        ]

    rows = 2 if show_ramp else 1
    fig, axes = plt.subplots(rows, 3, figsize=(15, 4.4 * rows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (name, value, span) in zip(axes.ravel(), panels):
        sc = ax.scatter(x, y, c=value, s=9, cmap=cmap, vmin=-span, vmax=span)
        for tx, ty in _traces(trace, obs.frame):
            ax.plot(tx / 1e3, ty / 1e3, "k-", lw=1.2)
        ax.set_aspect("equal")
        ax.set_xlabel("East (km)")
        ax.set_title(name)
        plt.colorbar(sc, ax=ax, label="LOS (m)", pad=0.02)
    for ax in axes[:, 0]:
        ax.set_ylabel("North (km)")

    title = f"{track}: RMS residual {np.sqrt(np.mean(residual ** 2)):.4f} m"
    if show_ramp:
        # How much of the data the nuisance columns are carrying, in the units
        # the panels are drawn in: the number to weigh against peak slip when
        # deciding whether the ramp degree is too generous.
        title += (f" | ramp spans {np.ptp(ramp_surface):.3f} m of "
                  f"{np.ptp(data):.3f} m")
    fig.suptitle(title)
    fig.tight_layout()
    return fig, (axes if show_ramp else axes[0])


def plot_samples(obs, trace=None, ax=None, cmap="RdBu_r"):
    """Quadtree samples coloured by displacement and sized by cell.

    Cell size is the diagnostic: it should shrink toward the fault. If it does
    not, the roughness threshold is above the signal and the sampler is behaving
    like a fixed stride.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 6))
    x = obs.ds["x"].values / 1e3
    y = obs.ds["y"].values / 1e3
    value = obs.ds["los"].values
    limit = np.abs(value).max() or 1.0
    cell = np.asarray(obs.ds["cell_size"].values, dtype=float)
    size = 4.0 + 40.0 * (cell / cell.max() if cell.max() > 0 else np.ones_like(cell))     # points have no cell

    sc = ax.scatter(x, y, c=value, s=size, cmap=cmap, vmin=-limit, vmax=limit,
                    edgecolors="none")
    for tx, ty in _traces(trace, obs.frame):
        ax.plot(tx / 1e3, ty / 1e3, "k-", lw=1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("East (km)")
    ax.set_ylabel("North (km)")
    ax.set_title(f"{obs.n} samples from {', '.join(obs.tracks)} (marker size = cell)")
    plt.colorbar(sc, ax=ax, label="LOS (m)", pad=0.02)
    return ax.figure, ax


def plot_l_curve(curve, ax=None):
    """Model roughness against misfit, one point per smoothing weight.

    The corner is the conventional choice: to its left the fit stops improving
    and the model only gets rougher. Deliberately left to the eye: automatic
    corner detection on a short discrete sweep is unreliable.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5))
    rough = curve["roughness"].values
    misfit = curve["rms_misfit"].values
    ax.plot(rough, misfit, "o-", color="0.3")
    for r, m, lam, ok in zip(rough, misfit, curve["smoothing"].values,
                             curve["converged"].values):
        ax.annotate(f"{lam:g}" + ("" if ok else " (!)"), (r, m),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Model roughness")
    ax.set_ylabel("RMS misfit (m)")
    ax.set_title("L-curve (labels are smoothing weights; ! = unconverged)")
    ax.grid(alpha=0.3)
    return ax.figure, ax


def plot_coverage(report, ax=None, name=None):
    """Valid area on each side of the trace, against along-strike distance.

    A scalar coverage fraction cannot express the failure this is for: a scene
    can have a fair share of its samples on each side of the trace and still
    miss one side entirely along much of the fault, which is a resolution limit
    no sampling parameter can repair. Shaded spans mark the stretches with data
    on one side only.

    Takes the `xarray.Dataset` from `slipsolve.diagnostics.scene_report`.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3.4))

    s = report["along"].values / 1e3
    left = report["valid_left"].values / 1e6
    right = report["valid_right"].values / 1e6

    ax.fill_between(s, 0, left, color="#3b6ea5", alpha=0.75, label="left of trace")
    ax.fill_between(s, 0, -right, color="#a5553b", alpha=0.75, label="right of trace")
    ax.axhline(0.0, color="0.2", lw=1)

    one_sided = ~report["two_sided"].values
    if one_sided.any() and s.size > 1:
        step = float(np.diff(s).mean())
        for centre in s[one_sided]:
            ax.axvspan(centre - step / 2, centre + step / 2,
                       color="0.6", alpha=0.25, lw=0)

    ax.set_xlabel("Along-strike distance (km)")
    ax.set_ylabel("Valid area (km²)")
    title = "Coverage either side of the trace (grey = one side only)"
    ax.set_title(title if name is None else f"{name}: {title}")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    return ax.figure, ax


def _nodal_component(model, component):
    """Per-node slip, for a model whose parameters actually live on nodes."""
    basis = getattr(model, "basis", None)
    if getattr(basis, "name", None) != "node":
        raise ValueError(
            "this view draws the nodal parameters themselves, so it needs a "
            f"model solved with basis='node' (this one is "
            f"{getattr(basis, 'name', 'unknown')!r}). Use plot_slip for an "
            "element-constant model."
        )
    strike = np.asarray(model.strike_slip, dtype=float)
    dip = np.asarray(model.dip_slip, dtype=float)
    values = {"magnitude": np.hypot(strike, dip), "strike": strike, "dip": dip}
    if getattr(model, "tensile", False):
        values["opening"] = values["tensile"] = np.asarray(model.opening, dtype=float)
    if component not in values:
        raise ValueError(f"component must be one of {sorted(values)}")
    return values[component]


def plot_slip_edges(model, component="magnitude", ax=None, cmap="magma_r",
                    vmin=None, vmax=None, segments=12, linewidth=2.0,
                    title=None):
    """Nodal slip drawn along the mesh edges, varying linearly between nodes.

    A nodal basis represents slip as a continuous field, linear across every
    element, and this draws that field along the mesh edges: each edge is
    subdivided into `segments` pieces coloured by the interpolated value, so
    the gradient between two nodes is visible rather than averaged away (as it
    is by `plot_slip` with `shading="flat"`).

    Reading it: a smooth model shows colour changing gradually along every edge.
    Adjacent edges disagreeing sharply at a shared node is the nodal signature of
    an under-smoothed solve, the same thing `roughness` scores, but localised
    so you can see *where*.

    Needs `basis="node"`; an element-constant model has no nodal values to
    interpolate and raises rather than inventing some.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    mesh = model.mesh
    value = _nodal_component(model, component)
    params = np.asarray(mesh.params, dtype=float)[:, :2] / 1e3
    if value.size != params.shape[0]:
        raise ValueError(
            f"{value.size} nodal values against {params.shape[0]} nodes -- the "
            "model and its mesh disagree"
        )

    triangles = np.asarray(mesh.triangles)
    edges = {(min(a, b), max(a, b))
             for tri in triangles
             for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))}
    edges = np.array(sorted(edges), dtype=int)

    # Subdivide every edge once, vectorised: node ends -> `segments` pieces, each
    # coloured by the value at its own midpoint.
    t = np.linspace(0.0, 1.0, int(segments) + 1)
    start, end = params[edges[:, 0]], params[edges[:, 1]]
    points = start[:, None, :] + (end - start)[:, None, :] * t[None, :, None]
    pieces = np.stack([points[:, :-1, :], points[:, 1:, :]], axis=2)
    pieces = pieces.reshape(-1, 2, 2)

    v0, v1 = value[edges[:, 0]], value[edges[:, 1]]
    mid = 0.5 * (t[:-1] + t[1:])
    shade = (v0[:, None] + (v1 - v0)[:, None] * mid[None, :]).ravel()

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3.2))
    coll = LineCollection(pieces, array=shade, cmap=cmap, linewidths=linewidth)
    _scale_slip(coll, shade, component, vmin, vmax)
    ax.add_collection(coll)

    ax.set_xlim(params[:, 0].min(), params[:, 0].max())
    ax.set_ylim(params[:, 1].min(), 0.0)
    ax.set_xlabel("Distance along strike (km)")
    ax.set_ylabel("Depth (km)")
    ax.set_aspect("equal")
    ax.set_title(_slip_title(model, component) if title is None else title)
    plt.colorbar(coll, ax=ax, label=_bar_label(component), pad=0.02)
    return ax.figure, ax


def plot_comparison(model, truth, names=None, cmap="magma_r"):
    """The input model of a synthetic test, the inverted one and their difference, inverted minus true.

    `truth` is `(mesh, slip)` for each input fault (see `slipsolve.compare.compare_with_truth`, which does the work).
    Each input fault has a column for its slip or opening, and one each for strike and dip slip if it is oblique.
    The rows are the input, the inverted model on the same axes and colour scale, and their difference on a scale of
    the same size, so a small error looks small.
    """
    import matplotlib.pyplot as plt

    pieces = compare_with_truth(model, truth, names=names)
    columns = [(piece, name) for piece in pieces for name in piece.quantities]
    spans = []
    for piece, _ in columns:
        step = piece.s[1] - piece.s[0]
        low = np.array([piece.s[0], piece.d[0]]) - 0.5 * step
        high = np.array([piece.s[-1], piece.d[-1]]) + 0.5 * step
        spans.append((low / 1e3, high / 1e3))
    width = 8.5 if len(columns) == 1 else 6.5
    height = max(min(max((width - 1.6) * (h[1] - lo[1]) / (h[0] - lo[0]) for lo, h in spans), 4.5), 1.4)
    fig, axes = plt.subplots(3, len(columns), figsize=(width * len(columns), 3 * (height + 0.75) + 0.6),
                             squeeze=False, layout="constrained")
    for k, ((piece, name), (low, high)) in enumerate(zip(columns, spans)):
        true = piece.value(piece.input_values, name)
        inverted = piece.value(piece.inverted, name)
        true_grid = piece.value(piece.true, name)
        difference = inverted - true_grid
        parameters = piece.value(piece.parameters, name)        # their peak is the model's: the summary's
        peak = np.abs(parameters).max()
        top = max(np.abs(true).max(), peak) or 1.0
        signed = name in ("strike slip", "dip slip") or min(true.min(), parameters.min()) < -1e-3 * top
        scale = dict(cmap="RdBu_r", vmin=-top, vmax=top) if signed else dict(cmap=cmap, vmin=0.0, vmax=top)
        rms, largest = piece.error(name)
        anywhere = piece.on_inverted | piece.on_input
        head = f"{piece.name}: " if len(pieces) > 1 else ""

        step = piece.s[1] - piece.s[0]
        edges = [(np.append(c, c[-1] + step) - 0.5 * step) / 1e3 for c in (piece.s, piece.d)]
        given = axes[0, k].pcolormesh(*edges, np.ma.masked_where(~piece.on_input, true_grid), **scale)
        axes[1, k].pcolormesh(*edges, np.ma.masked_where(~piece.on_inverted, inverted), **scale)
        delta = axes[2, k].pcolormesh(*edges, np.ma.masked_where(~anywhere, difference), cmap="RdBu_r",
                                      vmin=-top, vmax=top)
        axes[0, k].set_title(f"{head}input {name}, max {np.abs(true).max():.2f} m", fontsize=10)
        axes[1, k].set_title(f"{head}inverted {name}, max {peak:.2f} m", fontsize=10)
        axes[2, k].set_title(f"{head}inverted $-$ true: rms {rms:.2f} m, largest {largest:.2f} m", fontsize=10)
        for ax in axes[:, k]:
            ax.set_xlim(low[0], high[0])
            ax.set_ylim(high[1], low[1])                        # down is down
            ax.set_aspect("equal")
            ax.set_ylabel(piece.axis_label if k == 0 or not piece.axis_label.startswith("Depth") else "")
        axes[2, k].set_xlabel("Distance along strike (km)")
        fig.colorbar(given, ax=axes[:2, k], label=f"{name} (m)", shrink=0.8, pad=0.02)
        fig.colorbar(delta, ax=axes[2, k], label="inverted $-$ true (m)", pad=0.02)

    notes = []
    for piece in pieces:
        parts = [] if piece.moment_ratio is None else [f"moment {piece.moment_ratio:.2f} of the input's"]
        parts += [] if piece.volume_ratio is None else [f"volume {piece.volume_ratio:.2f} of the input's"]
        if piece.outside > 0.01:
            parts.append(f"{100 * piece.outside:.0f}% of the input lies beyond the inverted fault")
        notes.append((f"{piece.name}: " if len(pieces) > 1 else "") + ", ".join(parts))
    fig.suptitle("Synthetic test: " + "; ".join(notes), fontsize=11)
    return fig, axes


def _outline(mesh):
    """The boundary edges of a mesh, `(n, 2, 3)` in km."""
    triangles = mesh.triangles
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    return mesh.nodes[edges[count == 1]] / 1e3


def _beside(azimuth):
    """A viewing azimuth a little to one side of `azimuth`, far enough (18 degrees) from the east and north axes that
    neither is seen nearly end on."""
    for offset in (35.0, -35.0, 25.0, -25.0, 50.0, -50.0):
        if 45.0 - abs((azimuth + offset) % 90.0 - 45.0) >= 18.0:                   # degrees from the nearest axis
            return azimuth + offset
    return azimuth + 35.0


def plot_model_3d(model, trace=None, reference=None, exaggeration=None, view=None, cmap="magma_r", title=None,
                  trace_label="surface trace"):
    """A perspective view of the model: slip and/or opening on the fault surfaces, below the ground.

    One panel for the slip and one for the opening, if the model has both. `trace` is drawn on the ground,
    and `reference`, a mesh or a list of them, is outlined: the input faults of a synthetic test. The two horizontal
    axes have one scale. Depth is stretched only for a fault much longer than it is deep, by `exaggeration`, which is
    then stated in the title. `view` is `(elevation, azimuth)`; by default the view is from the side that the fault
    with the most slip dips toward. For a model solved under a DEM, the ground is drawn from the DEM, the faults
    where they lie under it, and the vertical axis is elevation.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    mesh = model.mesh
    terrain = None
    if (getattr(model, "options", None) or {}).get("topography"):
        from .topography import TopographyTDE
        terrain = TopographyTDE.from_description(model.options["topography"])

    def under(points):
        """Points of the model, where they are under the ground of the DEM."""
        if terrain is None:
            return points
        with warnings.catch_warnings():                    # the inversion has said what it had to say about these
            warnings.simplefilter("ignore")
            return terrain.drape(points)

    slip = np.hypot(*model.element_slip.T)
    opening = model.element_opening
    pieces = mesh.vertices
    if getattr(getattr(model, "basis", None), "name", None) == "node":     # linear across an element: draw it so
        bary = split_triangle(4)
        nodal = np.column_stack([model.strike_slip, model.dip_slip, model.opening])[mesh.triangles]
        nodal = np.einsum("tcb,ebm->etcm", bary, nodal).mean(axis=2).reshape(-1, 3)
        pieces = np.einsum("tcb,ebx->etcx", bary, mesh.vertices).reshape(-1, 3, 3)
        fields = {"slip": np.hypot(nodal[:, 0], nodal[:, 1]), "opening": nodal[:, 2]}
        peaks = {"slip": model.max_slip, "opening": model.max_opening if model.tensile else 0.0}
    else:
        fields = {"slip": slip, "opening": opening}
        peaks = {"slip": slip.max(), "opening": opening.max()}
    top = max(peaks["slip"], np.abs(opening).max(), peaks["opening"]) or 1.0
    shown = [name for name in ("slip", "opening") if np.abs(fields[name]).max() > 0.1 * top] or ["slip"]

    reference = [] if reference is None else [reference] if hasattr(reference, "triangles") else list(reference)
    if mesh.frame is not None:
        reference = [other if other.frame is None else other.in_frame(mesh.frame) for other in reference]
    pieces = under(pieces)
    points = np.concatenate([under(mesh.nodes)] + [under(other.nodes) for other in reference]) / 1e3
    low, high = points.min(axis=0), points.max(axis=0)
    deepest = max(-low[2], 0.1)
    half = max(0.55 * (high - low)[:2].max(), 0.6 * deepest)
    middle = 0.5 * (low + high)[:2]
    if exaggeration is None:
        exaggeration = max(1, int(round(0.35 * 2 * half / deepest)))

    sheets = mesh.sheets()
    ends = np.cumsum([0] + [sheet.n_elements for sheet in sheets])
    if view is None:
        weight = mesh.areas * (slip + np.abs(opening))
        best = int(np.argmax([weight[a:b].sum() for a, b in zip(ends[:-1], ends[1:])]))
        normal = sheets[best].areas @ sheets[best].normals
        normal = normal if normal[2] >= 0 else -normal
        flat = np.hypot(*normal[:2]) < 0.1 * abs(normal[2])
        view = (25.0, -60.0 if flat else _beside(np.degrees(np.arctan2(normal[1], normal[0]))))

    traces = []
    for x, y in _traces(trace, mesh.frame) if mesh.frame is not None else []:
        along = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        at = np.linspace(0.0, along[-1], 300)
        x, y = np.interp(at, along, x), np.interp(at, along, y)
        traces.append((x / 1e3, y / 1e3, np.zeros_like(x) if terrain is None else terrain.ground(x, y) / 1e3))

    if terrain is None:
        ring = middle + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
        ground, summit = [np.column_stack([ring, np.zeros(5)])], 0.0
    else:                                                       # the edges of the surface elements in the box
        surface = np.column_stack([terrain.points, terrain.point_heights]) / 1e3
        inside = np.all(np.abs(surface[terrain.triangles].mean(axis=1)[:, :2] - middle) <= half, axis=1)
        corners = surface[terrain.triangles[inside]]
        ground = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
        summit = max(float(corners[..., 2].max(initial=0.0)), 0.0)

    fig = plt.figure(figsize=(7.2 * len(shown), 6.5))
    axes = []
    for k, name in enumerate(shown):
        ax = fig.add_subplot(1, len(shown), k + 1, projection="3d")
        axes.append(ax)
        ax.computed_zorder = False              # outlines and the trace go over the surface, not behind it
        value = fields[name]
        coll = Poly3DCollection(pieces / 1e3, cmap=cmap, linewidths=0.2, zorder=1)
        coll.set_array(value)
        coll.set_clim(min(0.0, value.min()), peaks[name] or 1.0)
        ax.add_collection3d(coll)
        coll.set_edgecolor("face")              # no seams between the pieces; needs the axes, so after adding
        for sheet in sheets:
            ax.add_collection3d(Line3DCollection(under(_outline(sheet) * 1e3) / 1e3, colors="0.15", linewidths=0.8,
                                                 zorder=2))
        for i, other in enumerate(reference):
            ax.add_collection3d(Line3DCollection(under(_outline(other) * 1e3) / 1e3, colors="#1f77b4", linewidths=1.8,
                                                 linestyles="--", zorder=4, label="input model" if i == 0 else None))
        for i, (x, y, z) in enumerate(traces):
            ax.plot(x, y, z, color="#c0392b", lw=2.8, label=trace_label if i == 0 else None, zorder=3)
        ax.add_collection3d(Line3DCollection(ground, colors="0.7" if terrain is None else "#a08b6c",
                                             linewidths=0.8 if terrain is None else 0.4, zorder=0,
                                             label=None if terrain is None else "ground (DEM)"))
        if len(sheets) > 1:
            for sheet, label in zip(sheets, (s.attrs.get("name") for s in sheets)):
                if label:
                    x, y = sheet.nodes[:, :2].mean(axis=0) / 1e3
                    ax.text(x, y, 0.08 * deepest, label, ha="center", fontsize=9, zorder=5)
        ax.set_xlim(middle[0] - half, middle[0] + half)
        ax.set_ylim(middle[1] - half, middle[1] + half)
        bottom = -1.02 * deepest
        ax.set_zlim(bottom, 1.05 * summit)
        ax.set_box_aspect((1.0, 1.0, (deepest + summit) * exaggeration / (2 * half)), zoom=1.15)
        ax.view_init(elev=view[0], azim=view[1])
        ax.set_xlabel("East (km)")
        ax.set_ylabel("North (km)")
        if terrain is None:
            ax.set_zlabel("Depth (km)")
            ax.zaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}"))
            ax.locator_params(axis="z", nbins=4)
        else:                                                   # round elevations; z itself is from the datum
            datum = terrain.datum / 1e3
            ticks = MaxNLocator(4).tick_values(bottom + datum, summit + datum)
            ticks = ticks[(ticks >= bottom + datum) & (ticks <= summit + datum)]
            ax.set_zticks(ticks - datum, labels=[f"{tick:g}" for tick in ticks])
            ax.set_zlabel("Elevation (km)")
        ax.tick_params(labelsize=8, pad=1)
        # below the box: beside it, it would run into the depth axis from some viewpoints
        fig.colorbar(coll, ax=ax, label=f"{name.capitalize()} (m)", orientation="horizontal", shrink=0.55, aspect=35,
                     pad=0.02)
        if k == 0 and (reference or traces or terrain is not None):
            ax.legend(loc="upper left", fontsize=8)
    if title is None:
        title = f"Best-fit model: VR {model.variance_reduction:.1f}%"
        if "slip" in shown and np.isfinite(model.moment_magnitude):
            title += f", Mw {model.moment_magnitude:.2f}, peak slip {peaks['slip']:.2f} m"
        if "opening" in shown:
            title += f", opening volume {model.opening_volume:.2g} m$^3$, peak opening {peaks['opening']:.2f} m"
    if exaggeration != 1:
        title += f"  (depth exaggerated {exaggeration}x)"
    fig.suptitle(title, fontsize=11)
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.04, top=0.93, wspace=0.08)
    return fig, axes
