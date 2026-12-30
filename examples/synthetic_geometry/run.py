"""Find a fault's trace and its curved shape from synthetic InSAR, and compare both with the truth.

    python run.py                      # writes three figures and prints the comparison (about 3 minutes)

geometry.png shows the trace and the dip against depth, comparison.png the input slip, the inverted slip and their
difference (inverted minus true), and model_3d.png the best-fit fault in perspective with the input fault outlined.

The fault is listric: it leaves the ground at 80 degrees and flattens to 40 degrees at 15 km, under a bent
trace. It slips obliquely. Two interferograms see it, with correlated and white noise, an offset and a ramp.
The inversion is given only the data, a rough sketch of the trace and the depth range.

1. `refine_trace` moves the sketch onto the step in the displacement.
2. `GeometryInversion` finds how the dip goes down from that trace, adding curvature only as the data require.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter

from slipsolve import (FaultMesh, FaultSurface, FaultTrace, GeometryInversion, HalfSpaceTDE, LosGrid, Observations,
                       refine_trace)
from slipsolve.plot import plot_comparison, plot_model_3d, plot_slip

MAX_DEPTH = 15e3
WORKERS = None                      # processes for the geometry search's Green's functions


def true_dip(depth):
    return 80.0 - 40.0 * depth / MAX_DEPTH


def truth():
    """The trace, the frame, the fault and the slip that the data are made from."""
    x = np.linspace(-22e3, 22e3, 23)
    y = 0.12 * np.abs(x - 4e3) - 1500.0 + 500.0 * np.sin(2 * np.pi * x / 18e3)
    frame = FaultTrace.from_lonlat([20.0, 20.001], [40.0, 40.0]).local_frame()
    lon, lat = frame.to_lonlat(x, y)
    trace = FaultTrace(lon, lat, name="truth")

    edge = 3e3
    along = trace.resample(edge, frame)
    xr_, yr_ = along.to_local(frame)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xr_), np.diff(yr_)))])
    depths = np.linspace(0.0, MAX_DEPTH, 7)
    fine = np.linspace(0.0, MAX_DEPTH, 1501)
    cot = 1.0 / np.tan(np.radians(true_dip(fine)))
    offset = np.concatenate([[0.0], np.cumsum(0.5 * (cot[1:] + cot[:-1]) * np.diff(fine))])
    cross = np.interp(depths, fine, offset)[:, None] * np.ones(s.size)      # toward the trace's left
    mesh = FaultMesh.curved(trace, frame, surface=FaultSurface(s, -depths[::-1], cross[::-1]),
                            edge_length=edge, depths=depths, max_depth=MAX_DEPTH)

    s_e, z_e = mesh.element_params.T
    patch = np.exp(-(((s_e - 0.5 * s.max()) / 13e3) ** 2)) * np.clip(1.0 + z_e / 13e3, 0.0, 1.0)
    slip = np.concatenate([-1.4 * patch, 1.4 * patch])                     # right-lateral and reverse
    return trace, frame, mesh, slip


def interferograms(mesh, slip, frame, spacing=250.0, seed=0):
    """Ascending and descending LOS grids, 72 by 48 km."""
    x = np.arange(-36e3, 36e3 + 1, spacing)
    y = np.arange(24e3, -24e3 - 1, -spacing)                                # north-up rows
    xx, yy = np.meshgrid(x, y)
    enu = HalfSpaceTDE().forward(mesh, slip, xx.ravel(), yy.ravel())
    rng = np.random.default_rng(seed)
    grids = {}
    for name, look in (("asc", (-0.58, -0.13, 0.80)), ("desc", (0.58, -0.13, 0.80))):
        look = np.array(look) / np.linalg.norm(look)
        los = (enu @ look).reshape(xx.shape)
        smooth = gaussian_filter(rng.standard_normal(xx.shape), 3e3 / spacing)      # atmosphere, a few km across
        los = los + 0.006 * smooth / smooth.std() + rng.normal(0.0, 0.004, xx.shape)
        los += 0.02 + 2e-7 * xx - 1e-7 * yy                                          # offset and ramp
        ds = xr.Dataset(
            {"los": (("pair", "y", "x"), los[None].astype(np.float32)),
             **{f"los_{c}": (("y", "x"), np.full(xx.shape, v)) for c, v in zip(("east", "north", "up"), look)}},
            coords={"pair": [0], "y": y, "x": x},
            attrs={"frame": frame.to_dict(), "direction": name},
        )
        grids[name] = LosGrid(ds)
    return grids


def rms_distance(trace, other, frame):
    x, y = trace.resample(200.0, frame).to_local(frame)
    return float(np.sqrt(np.mean(other.distance(x, y, frame) ** 2)))


def main():
    true_trace, frame, true_mesh, slip = truth()
    grids = interferograms(true_mesh, slip, frame)

    # a sketch of the trace: five points, each a few hundred metres off
    xt, yt = true_trace.to_local(frame)
    pick = [0, 5, 11, 17, 22]
    lon, lat = frame.to_lonlat(xt[pick], yt[pick] + np.array([500.0, -600.0, 600.0, -400.0, 300.0]))
    sketch = FaultTrace(lon, lat, name="sketch")

    found = refine_trace(grids, sketch, frame)
    print(found.summary())
    trace = found.trace
    print(f"rms distance to the true trace: sketch {rms_distance(sketch, true_trace, frame):.0f} m, "
          f"refined {rms_distance(trace, true_trace, frame):.0f} m\n")

    obs = Observations.concat([
        Observations.from_los(grid, name=name, frame=frame, trace=trace,
                              rms_min=0.012, width_min=2.5e3, width_max=20e3, exclude_within=1.5e3)
        for name, grid in grids.items()])
    print(obs)

    fit = GeometryInversion(trace, obs, max_depth=MAX_DEPTH, edge_length=5e3, down_dip_levels=4,
                            ramp="linear", workers=WORKERS).fit(slip_edge_length=3e3, verbose=True)
    print()
    print(fit.summary())

    length = fit.problem.shape.length
    places = np.array([0.25, 0.5, 0.75]) * length
    depths = np.array([1e3, 4e3, 7e3, 10e3, 13e3])
    print("\ndepth (km)   true   " + "   ".join(f"fit at s={s / 1e3:4.1f} km" for s in places))
    for z in depths:
        row = "   ".join(f"{d:8.1f} +/- {e:4.1f}" for d, e in zip(fit.dip(places, z), fit.dip_std(places, z)))
        print(f"{z / 1e3:8.0f}   {true_dip(z):6.1f}   {row}")

    fig = plt.figure(figsize=(12, 8), constrained_layout=True)
    top = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0])

    ax = fig.add_subplot(top[0, 0])
    ds = grids["desc"].ds
    ax.pcolormesh(ds["x"] / 1e3, ds["y"] / 1e3, ds["los"][0] * 100, cmap="RdBu_r", vmin=-100, vmax=100,
                  shading="nearest", rasterized=True)
    for t, style, label in ((sketch, "k--", "sketch"), (true_trace, "k-", "true"), (trace, "y-", "refined")):
        x, y = t.to_local(frame)
        ax.plot(x / 1e3, y / 1e3, style, lw=1.2, label=label)
    ax.set(xlim=(-30, 30), ylim=(-12, 16), aspect="equal", title="descending LOS (cm) and the trace")
    ax.legend(loc="upper left", fontsize=8)

    ax = fig.add_subplot(top[0, 1])
    z = np.linspace(0.0, MAX_DEPTH, 60)
    s = np.full_like(z, 0.5 * length)
    dip, std = fit.dip(s, z), fit.dip_std(s, z)
    ax.plot(true_dip(z), z / 1e3, "k-", label="true")
    ax.plot(dip, z / 1e3, "C3-", label="fit, mid-fault")
    ax.fill_betweenx(z / 1e3, dip - 2 * std, dip + 2 * std, color="C3", alpha=0.2, lw=0, label="±2 std")
    ax.axvline(fit.planar_dip, color="0.6", ls=":", label="best uniform dip")
    ax.set(xlabel="dip (degrees)", ylabel="depth (km)", title="dip against depth")
    ax.invert_yaxis()
    ax.legend(fontsize=8)

    plot_slip(fit.model, ax=fig.add_subplot(top[1, :]), title="slip on the fitted fault")
    fig.savefig("geometry.png", dpi=150)

    fig, _ = plot_comparison(fit.model, [(true_mesh, slip)])
    fig.savefig("comparison.png", dpi=150, bbox_inches="tight")
    fig, _ = plot_model_3d(fit.model, trace=trace, reference=true_mesh)
    fig.savefig("model_3d.png", dpi=150, bbox_inches="tight")
    print("\nwrote geometry.png, comparison.png and model_3d.png")


if __name__ == "__main__":
    main()
