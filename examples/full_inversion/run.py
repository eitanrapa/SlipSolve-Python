"""The full inversion, from displacement grids to a fault or dike model, with nothing assumed about its geometry.

On a synthetic case (no download; the grids are written to out/demo_data and read back as yours would be):

    python run.py                    # an earthquake on a buried fault
    python run.py --demo rupture     # an earthquake that breaks the surface
    python run.py --demo dike        # a buried dike
    python run.py --demo rupture --topography    # the same under mountains, with a DEM
    python run.py --demo two         # an earthquake and a dike, both found in the data
    python run.py --demo points      # the same two, given as points on them: only the slip is solved for

On your own data, give --track once for each interferogram or offset map: a name, the displacement, and the east,
north and up components of the look vector from the ground to the satellite (GMT .grd, netCDF or GeoTIFF). --trace (once
for each fault), --surfaces (points on each fault or dike) and --sources (how many there are) say what you know:

    python run.py --track asc  asc_los.grd  asc_e.grd  asc_n.grd  asc_u.grd \\
                  --track desc desc_los.grd desc_e.grd desc_n.grd desc_u.grd \\
                  --units mm [--sign -1] [--trace fault.kml] [--dem elevation.grd] [--out results]

What `slipsolve.invert` does with them:

1. A trace you give is moved onto the step in the data, if a fault along the moved trace fits better. Without one, the
   step is looked for and the trace drawn along it.
2. With no step the source is buried: a Bayesian inversion finds the best single rectangle.
3. Distributed slip and/or opening are solved for on a fault built from that, curved only if the data require it.

Several faults are found one after another, each in what the others leave, and solved for together. A fault given as
points is not searched for: the surface through the points is meshed, finely where the data resolve detail, and the
slip on it solved for linearly.

With --dem the free surface is the ground itself (boundary elements) and a fault along a trace follows it; depths are
then measured from --datum, an elevation.

Besides the model and its fit to each track, every run draws the best-fit model in perspective (model_3d.png). A
synthetic case also draws the input model, the inverted one and the difference, inverted minus true (comparison.png),
and outlines the input faults in the perspective view.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")          # the inversion runs its own threads, which BLAS threads would fight

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from slipsolve import (CovarianceModel, FaultMesh, FaultTrace, HalfSpaceTDE, JointResult, LocalFrame, LosGrid,
                       TopographyTDE, correlated_field, invert)
from slipsolve.compare import compare_with_truth
from slipsolve.plot import plot_comparison, plot_fit, plot_model_3d, plot_slip
from slipsolve.readers import read_offsets

UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001}

#: The synthetic sources: centre (m), strike, dip (below 90 toward the left of the strike direction), length, top and
#: bottom (m), and strike slip (positive left-lateral), dip slip (positive reverse) and opening (m).
_RUPTURE = ((0.0, 0.0), 45.0, 80.0, 24e3, 0.0, 12e3, (-1.5, 0.0, 0.0))
_NEARBY_DIKE = ((12e3, -8e3), 10.0, 85.0, 10e3, 1.5e3, 6e3, (0.0, 0.0, 1.2))
DEMOS = {
    "buried": [((0.0, 0.0), 30.0, 45.0, 14e3, 2e3, 8e3, (0.0, 1.0, 0.0))],
    "rupture": [_RUPTURE],
    "dike": [((0.0, 0.0), 10.0, 88.0, 10e3, 1.5e3, 5e3, (0.0, 0.0, 1.5))],
    "two": [_RUPTURE, _NEARBY_DIKE],
    "points": [_RUPTURE, _NEARBY_DIKE],
}


# -- data --------------------------------------------------------------------------------------------------------------

def load_track(name, los, east, north, up, units, sign):
    """One displacement grid and its look vector, from GMT/netCDF grids or GeoTIFFs, positive toward the satellite."""
    if Path(los).suffix.lower() in (".tif", ".tiff"):
        return read_offsets(los, east, north, up, sign=sign, scale=UNITS[units], name=name)
    return LosGrid.from_grd(los, east, north, up, units=units, sign=sign)


def demo_ground(kind):
    """The demo's terrain, elevation (m) at local `(x, y)`: a volcano over the dike, otherwise mountains beside the
    fault."""
    def ground(x, y):
        if kind == "dike":
            return 1800.0 * np.exp(-np.hypot(x - 1e3, y) ** 2 / (2 * 4e3 ** 2))
        return (1800.0 * np.exp(-((x - 6e3) ** 2 + (y + 2e3) ** 2) / (2 * 5e3 ** 2))
                + 900.0 * np.exp(-((x + 9e3) ** 2 / (2 * 3e3 ** 2) + (y - 8e3) ** 2 / (2 * 7e3 ** 2))))
    return ground


def write_grid(path, values, lon, lat):
    grid = xr.DataArray(values.astype(np.float32), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name="z")
    grid.to_netcdf(path, engine="scipy")


def make_source(frame, centre, strike, dip, length, top, bottom, components):
    """The mesh of a synthetic source, its slip (tapered toward the ends) and its surface trace."""
    end = 0.5 * length * np.array([np.sin(np.radians(strike)), np.cos(np.radians(strike))])
    x, y = np.array([[centre[0] - end[0], centre[0] + end[0]], [centre[1] - end[1], centre[1] + end[1]]])
    trace = FaultTrace(*frame.to_lonlat(x, y))
    mesh = FaultMesh.curved(trace, frame, uniform_dip=dip, top_depth=top, max_depth=bottom, edge_length=2e3)
    s = mesh.element_params[:, 0]                                       # distance along strike
    taper = np.clip(1.6 * (1.0 - ((s - s.mean()) / (0.55 * length)) ** 4), 0.0, 1.0)
    return mesh, np.concatenate([value * taper for value in components]), trace


def points_on(mesh, frame, n, noise, seed):
    """`n` random points on `mesh`, `noise` m off it, as lon, lat and depth in km: what you might have of a fault."""
    rng = np.random.default_rng(seed)
    v = mesh.vertices
    cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = np.linalg.norm(cross, axis=1)
    pick = rng.choice(len(v), size=n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    p = (1 - r1) * v[pick, 0] + r1 * (1 - r2) * v[pick, 1] + r1 * r2 * v[pick, 2]
    p = p + rng.normal(0.0, noise, (n, 1)) * cross[pick] / area[pick, None]
    lon, lat = frame.to_lonlat(p[:, 0], p[:, 1])
    return np.column_stack([lon, lat, np.maximum(-p[:, 2], 0.0) / 1e3])


def make_demo(kind, folder, spacing=250.0, half=30e3, topography=False):
    """Write two synthetic interferograms of `DEMOS[kind]` as grids (and, for "points", the points file); returns their
    `--track` lists, the truth and the points file. With `topography`, the data are those of the source under
    `demo_ground`, and the DEM is written too."""
    frame = LocalFrame(40.0, 12.0)
    sources = [make_source(frame, *source) for source in DEMOS[kind]]

    lon_ends, lat_ends = frame.to_lonlat(np.array([-half, half]), np.array([-half, half]))
    n = int(round(2 * half / spacing)) + 1
    lon, lat = np.linspace(*lon_ends, n), np.linspace(*lat_ends, n)
    x, y = frame.to_local(*[v.ravel() for v in np.meshgrid(lon, lat)])
    seen = np.ones(x.size, dtype=bool)
    for (mesh, _, trace), source in zip(sources, DEMOS[kind]):
        if source[4] == 0.0:                                            # no data on a surface break itself
            seen &= trace.distance(x, y, frame) > 60.0
    folder.mkdir(parents=True, exist_ok=True)
    if topography:
        (mesh, _, trace), (top, bottom) = sources[0], DEMOS[kind][0][4:6]
        ground = demo_ground(kind)
        # finer surface elements than the inversion will use; depths below sea level
        engine = TopographyTDE(ground, frame, trace if top == 0.0 else None, footprint=mesh.nodes[:, :2],
                               depth=bottom, top_depth=top, datum=0.0, element_size=700.0, max_elements=3500)
        print(f"computing the synthetic data over the terrain: {engine}", flush=True)
        dem_lon, dem_lat = np.linspace(*lon_ends, 2 * n - 1), np.linspace(*lat_ends, 2 * n - 1)
        gx, gy = frame.to_local(*np.meshgrid(dem_lon, dem_lat))
        write_grid(folder / "dem.grd", ground(gx, gy), dem_lon, dem_lat)
    else:
        engine = HalfSpaceTDE()
    enu = np.full((x.size, 3), np.nan)
    at = np.flatnonzero(seen)
    for part in np.array_split(at, max(1, at.size // 4000)):
        enu[part] = sum(engine.forward(mesh, slip, x[part], y[part]) for mesh, slip, _ in sources)

    rng = np.random.default_rng(1)
    noise = CovarianceModel(sill=0.006 ** 2, range_m=6e3, nugget=0.0)           # 6 mm of atmosphere, 6 km across
    tracks = []
    for i, (name, look) in enumerate((("asc", (-0.60, -0.11, 0.79)), ("desc", (0.62, -0.11, 0.78)))):
        look = np.array(look) / np.linalg.norm(look)
        los = (enu @ look).reshape(n, n) + rng.normal(0.0, 0.004, (n, n)) + 0.01 * (i + 1)     # white noise, offset
        los += correlated_field((n, n), spacing, noise, seed=10 + i)
        files = []
        for part, values in zip(("los", "e", "n", "u"), (los, *(np.full((n, n), v) for v in look))):
            path = folder / f"{name}_{part}.grd"
            write_grid(path, values, lon, lat)
            files.append(str(path))
        tracks.append([name, *files])

    truth, names = [], ("fault", "dike") if len(sources) > 1 else ("source",)
    for name, (mesh, slip, _), source in zip(names, sources, DEMOS[kind]):
        centre, strike, dip, length, top, bottom, components = source
        n3 = len(slip) // 3
        shear, opening = np.hypot(slip[:n3], slip[n3:2 * n3]), slip[2 * n3:]
        truth.append({"name": name, "mesh": mesh, "input": slip, "centre": frame.to_lonlat(*centre),
                      "text": f"{name}: strike {strike:g}, dip {dip:g}, {length / 1e3:g} km long, {top / 1e3:g} to "
                              f"{bottom / 1e3:g} km deep; strike slip, dip slip, opening {components} m",
                      "moment": 30e9 * np.sum(mesh.areas * shear), "slip": shear.max(),
                      "volume": np.sum(mesh.areas * opening), "opening": opening.max()})

    surfaces = None
    if kind == "points":
        surfaces = folder / "faults.txt"
        with open(surfaces, "w") as f:
            f.write("# lon lat depth_km; a segment for each fault or dike\n")
            for header, (mesh, _, _), count in zip(("main fault", "nearby dike"), sources, (300, 150)):
                f.write(f"> {header}\n")
                np.savetxt(f, points_on(mesh, frame, count, 150.0, seed=count), fmt="%.5f %.5f %.3f")
    return tracks, truth, surfaces


# -- results -----------------------------------------------------------------------------------------------------------

def write_results(result, out, truth=None):
    """The model, its geometry and the figures, into `out`; returns the names of the files written. For a synthetic
    case, `truth` is what `make_demo` made the data from."""
    model = result.model
    (out / "summary.txt").write_text(result.summary() + "\n")
    model.save(out / "model.slip.zip")
    model.to_text(out / "slip_elements.txt")
    written = ["summary.txt", "model.slip.zip", "slip_elements.txt"]

    if isinstance(result, JointResult):                     # several faults: a trace and dip for each that has one
        parts = [(f"-{fault.name}", fault.trace, fault.geometry) for fault in result.faults]
        traces = [fault.trace for fault in result.faults if fault.trace is not None]
    else:
        fit = result.geometry
        parts = [("", fit.surface_trace(), fit)]            # a buried fault: where it would crop out, carried up
        traces = [parts[0][1]]
        if result.trace_fit is not None:                    # the trace found on, or moved to, the step in the data
            found = result.trace_fit.trace
            np.savetxt(out / "trace_step.txt", np.column_stack([found.lon, found.lat]), fmt="%.6f", header="lon lat")
            written.append("trace_step.txt")
    for tag, surface, fit in parts:
        if surface is not None:
            np.savetxt(out / f"trace{tag}.txt", np.column_stack([surface.lon, surface.lat]), fmt="%.6f",
                       header="lon lat")
            written.append(f"trace{tag}.txt")
        if hasattr(fit, "problem"):                         # a geometry that was solved for
            depth, s = np.meshgrid(fit.problem.depths, np.linspace(0.0, fit.problem.shape.length, 41), indexing="ij")
            table = np.column_stack([v.ravel() for v in (s / 1e3, depth / 1e3, fit.dip(s, depth),
                                                         fit.dip_std(s, depth))])
            np.savetxt(out / f"dip{tag}.txt", table, fmt="%.3f",
                       header="along_strike_km depth_km dip_deg dip_std_deg")
            written.append(f"dip{tag}.txt")

    shown = ["magnitude"] if np.any(model.element_slip) else []
    shown += ["opening"] if model.tensile and np.any(model.opening) else []
    for component in shown:
        fig, _ = plot_slip(model, component)
        name = "slip.png" if component == "magnitude" else "opening.png"
        fig.savefig(out / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(name)

    for track in model.obs.tracks:
        fig, _ = plot_fit(model, track=track, trace=traces)
        fig.savefig(out / f"fit_{track}.png", dpi=150)
        plt.close(fig)
        written.append(f"fit_{track}.png")

    buried = not isinstance(result, JointResult) and result.route == "rectangle"
    fig, _ = plot_model_3d(model, trace=traces, reference=[t["mesh"] for t in truth] if truth else None,
                           trace_label="up-dip projection" if buried else "surface trace")
    fig.savefig(out / "model_3d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append("model_3d.png")
    if truth:
        fig, _ = plot_comparison(model, [(t["mesh"], t["input"]) for t in truth], names=[t["name"] for t in truth])
        fig.savefig(out / "comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append("comparison.png")
    return written


def compare(result, truth):
    """The synthetic case's answer against what it was made from."""
    if isinstance(result, JointResult):
        frame = result.model.mesh.frame
        found = []
        for fault in result.faults:
            x, y = fault.mesh.nodes[:, 0].mean(), fault.mesh.nodes[:, 1].mean()
            found.append((fault.name, frame.to_lonlat(x, y), fault.max_slip, fault.max_opening))
    else:
        model = result.model
        found = [("source", None, model.max_slip, model.max_opening if model.tensile else 0.0)]
    pieces = compare_with_truth(result.model, [(t["mesh"], t["input"]) for t in truth])
    for true, piece in zip(truth, pieces):
        print(f"\ntrue {true['text']}")
        name, _, slip, opening = min(found, key=lambda f: 0.0 if f[1] is None
                                     else np.hypot(*np.subtract(f[1], true["centre"])))
        label = "" if len(truth) == 1 else f"found as {name}: "
        if true["moment"] > 0:
            print(f"{label}moment {piece.moment_ratio:.2f} of the true one; peak slip {slip:.2f} m "
                  f"(true {true['slip']:.2f})")
        if true["volume"] > 0:
            print(f"{label}opening volume {piece.volume_ratio:.2f} of the true one; peak opening {opening:.2f} m "
                  f"(true {true['opening']:.2f})")
        print(f"{label}rms of inverted minus true {piece.rms:.2f} m, over the slipping area")


# -- run ---------------------------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = parser.add_argument_group("data")
    data.add_argument("--track", nargs=5, action="append", metavar=("NAME", "LOS", "EAST", "NORTH", "UP"),
                      help="one interferogram or offset map; repeat for each")
    data.add_argument("--units", choices=sorted(UNITS), default="m", help="of the displacement grids (default m)")
    data.add_argument("--sign", type=int, choices=(1, -1), default=1,
                      help="1 if the displacement is positive toward the satellite (default), -1 if away")
    data.add_argument("--trace", action="append", help="surface trace, if you know it: .kml, or two columns of lon lat; "
                      "repeat for several faults")
    data.add_argument("--surfaces", help="faults and dikes of known geometry: points on them, lon lat depth_km, a "
                      "segment (> name) for each")
    data.add_argument("--demo", choices=sorted(DEMOS), default="buried", help="synthetic case, used without --track")
    data.add_argument("--topography", action="store_true", help="put the synthetic case under mountains, with a DEM")
    data.add_argument("--dem", help="ground elevation in metres (GMT .grd, netCDF or GeoTIFF): the free surface")
    data.add_argument("--datum", type=float, metavar="M",
                      help="with --dem, the elevation depths are measured from (default: the ground where the signal is)")
    model = parser.add_argument_group("model (the defaults are chosen from the data)")
    model.add_argument("--sources", type=int, metavar="N", help="how many faults and dikes there are, those of --trace "
                       "and --surfaces among them (default: those given, or 1)")
    model.add_argument("--source", choices=("auto", "shear", "opening", "mixed"), default="auto")
    model.add_argument("--ramp", choices=("none", "offset", "linear", "quadratic"), default="linear",
                       help="nuisance ramp of each track (default linear)")
    model.add_argument("--max-depth", type=float, metavar="KM", help="bottom of the fault")
    model.add_argument("--margin", type=float,
                       help="extra length and width of the fault over the source's, as a fraction (default 0.4; a "
                            "surface of --surfaces is extended past its points only if this is given)")
    model.add_argument("--flat", action="store_true", help="keep the fault flat: skip the search for curvature")
    model.add_argument("--particles", type=int, default=1000,
                       help="of the Bayesian inversion for a buried source (default 1000; fewer is faster)")
    parser.add_argument("--workers", type=int, help="cores to use (default: all of them, up to 8)")
    parser.add_argument("--out", type=Path, default=Path("out"), help="where to write (default out/)")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dem, datum, surfaces, sources = args.dem, args.datum, args.surfaces, args.sources
    if args.track:
        tracks, truth, units, sign = args.track, None, args.units, args.sign
        if args.topography:
            parser.error("--topography is for the synthetic cases; give your own DEM with --dem")
    else:
        if args.topography and len(DEMOS[args.demo]) > 1:
            parser.error("--topography is for the demos of one source")
        print(f"no --track: making the synthetic '{args.demo}' case in {args.out / 'demo_data'}", flush=True)
        tracks, truth, points = make_demo(args.demo, args.out / "demo_data", topography=args.topography)
        units, sign = "m", 1
        surfaces = surfaces or points
        sources = 2 if args.demo == "two" and sources is None else sources
        if args.topography:
            dem, datum = str(args.out / "demo_data" / "dem.grd"), 0.0 if datum is None else datum
    grids = {name: load_track(name, *files, units, sign) for name, *files in tracks}
    traces = [FaultTrace.from_file(path) for path in args.trace or []]
    trace = None if not traces else traces[0] if len(traces) == 1 else traces

    result = invert(grids, trace, surfaces=surfaces, n_sources=sources, source=args.source, ramp=args.ramp,
                    margin=args.margin, max_depth=None if args.max_depth is None else 1e3 * args.max_depth,
                    particles=args.particles, workers=args.workers,
                    fit_kwargs={"families": ()} if args.flat else None, verbose=True, dem=dem, datum=datum)

    written = write_results(result, args.out, truth)
    print("\n" + result.summary())
    if truth:
        compare(result, truth)
    print(f"\nwritten to {args.out}/: " + ", ".join(written))


if __name__ == "__main__":
    main()
