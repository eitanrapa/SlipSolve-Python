# SlipSolve user manual

<p class="byline">Yuri Fialko, 27 December 2026. Revised on 30 December 2026 to match the version on GitHub.</p>

## Overview

SlipSolve (Python package `slipsolve`) turns InSAR, pixel-offset and GNSS displacements into slip and opening on a
triangulated fault or dike. It needs no starting model: `invert` finds the fault’s trace in the data, or for a buried
source the best rectangle, and then solves for the fault’s shape and the slip on it.

**`invert` is experimental.** It has been tried on some fifty simulated sources, four earthquakes and one magma
intrusion. Check the trace and the dip it finds before you use the slip.

| You want to know | Use | Section |
|---|---|---|
| A fault model from the data, with or without a trace | `invert` | [Automatic workflow](#automatic-workflow) |
| Slip on faults or dikes you give as points | `invert(..., surfaces=...)` | [Faults of given geometry](#faults-of-given-geometry) |
| Several faults or dikes together | `invert` with several traces or surfaces, or `n_sources` | [Several faults and dikes](#several-faults-and-dikes) |
| Where a buried fault or dike is | `RectangleInversion` | [A buried source: the best rectangle](#a-buried-source-the-best-rectangle) |
| Slip on a fault of known shape | `FaultMesh` and `SlipInversion` | [Slip inversion and opening mode](#slip-inversion-and-opening-mode) |
| Opening of a dike, sill or crack | `SlipInversion(..., tensile=True)` | [Slip inversion and opening mode](#slip-inversion-and-opening-mode) |
| Where the fault or dike reaches the surface | `refine_trace`, `find_trace`, `find_traces` | [Surface trace from displacement discontinuities](#surface-trace-from-displacement-discontinuities) |
| How the fault dips along strike and with depth | `GeometryInversion` | [Curvilinear fault geometry inversion](#curvilinear-fault-geometry-inversion) |
| What a ground surface that is not flat changes | `invert(..., dem=...)`, `TopographyTDE` | [A DEM as the free surface](#a-dem-as-the-free-surface) |

![With or without a trace, invert takes the data to a slip model](workflow.svg)

The forward model uses triangular dislocations (Nikkhoo and Walter, 2015) in a half-space, a layered crust or a 3-D
heterogeneous one. Slip comes from a bounded, smoothed least-squares solve. The package is a Python translation and
extension of the MATLAB code [SlipSolve-Curve](https://github.com/x3zou/SlipSolve-Curve) by Xiaoyu Zou.

For academic use, cite: Rapaport Bruck E. and Fialko Y., 2026. *Fast and accurate resolution-driven slip inversion on
curved fault meshes in heterogeneous elastic media*, in prep.

## Installation

SlipSolve needs Python 3.10 or later. Install it from the
[GitHub repository](https://github.com/eitanrapa/SlipSolve-Python), which also holds the examples and the tests:

```bash
git clone https://github.com/eitanrapa/SlipSolve-Python.git
cd SlipSolve-Python
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
python -c "import slipsolve"
```

On RHEL 9 the default `python3` is 3.9, which is too old.
[RHEL provides](https://docs.redhat.com/en/documentation/red_hat_enterprise_linux/9/html/installing_and_using_dynamic_programming_languages/assembly_introduction-to-python_installing-and-using-dynamic-programming-languages)
`python3.11` from 9.2 and `python3.12` from 9.4. Run `sudo dnf install git python3.11` first.

With conda or miniforge, which also works on older RHEL releases:

```bash
git clone https://github.com/eitanrapa/SlipSolve-Python.git
cd SlipSolve-Python
conda env create -f environment.yml
conda activate slipsolve
pip install -e .
```

To update later, run `git pull` in the `SlipSolve-Python` folder and then the same `pip install` line again.

The required packages install automatically: numpy (1.25 or later), scipy, xarray (2025.6.1 or later, below 2026.9),
zarr (2.18 or later), h5py, rioxarray, pyproj, matplotlib, threadpoolctl and numba. The `[dev]` extra adds pytest,
pytest-xdist and `cutde`, which the tests use as an independent check of the dislocation solution.

A run uses the machine’s cores. `numba` compiles the dislocation kernels the first time they run, which takes a few
seconds, once. pip has no `numba` for Macs with an Intel processor: there the slower numpy code runs, unless you install
with conda, which has it. Set `SLIPSOLVE_THREADS` to use fewer cores (1 when many inversions run side by side), or
`SLIPSOLVE_NUMBA=0` to run the numpy code instead.

## Quick start

The script below runs a complete inversion from GMT grids and a fault trace. It is `slip_inversion.py` in the folder
`examples/manual`, which holds this manual’s longer scripts as files. Copy it beside your data and run
`python slip_inversion.py`. Take the scripts from that folder, not from this PDF: copying from here can lose the
indentation that Python needs.

It expects the trace, `fault.txt`, and for each track the displacement and the three components of the look vector
(`asc_los.grd`, `asc_e.grd`, `asc_n.grd`, `asc_u.grd`, and the same for `desc`).

To try it before you have data, let `make_data.py` write synthetic grids:

```bash
cd examples/manual
python make_data.py  # writes the folders rupture, mapped, dike and buried
cd rupture
python ../slip_inversion.py
```

The folder `rupture` holds an earthquake of magnitude 6.67, with 1.50 m of right-lateral slip on a fault that is 24 km
long, reaches 12 km depth and dips 80°.

<!-- run: rupture main slip_inversion.py -->
```python
import numpy as np

from slipsolve import (FaultMesh, FaultTrace, LosGrid, Observations, SlipInversion,
                       blocked_cv_curve, resample_all, scene_report)
from slipsolve.plot import plot_fit, plot_slip

trace = FaultTrace.from_file("fault.txt")  # or a KML file
frame = trace.local_frame()  # one local frame for every object
mesh = FaultMesh.curved(trace, frame, uniform_dip=80, max_depth=15e3, edge_length=2.5e3)

def scene(name, direction):
    return LosGrid.from_grd(f"{name}_los.grd", f"{name}_e.grd", f"{name}_n.grd",
                            f"{name}_u.grd", units="m", sign=1,
                            direction=direction, look_direction="right")

scenes = resample_all({"asc": scene("asc", "ascending"),
                       "desc": scene("desc", "descending")}, frame)

parts = []
for name, grid in scenes.items():
    report = scene_report(grid, trace, frame, mesh=mesh, min_distance=20e3)
    settings = {k: report.attrs[k] for k in ("rms_min", "width_min", "exclude_within")}
    print(name, settings)
    parts.append(Observations.from_los(grid, name=name, frame=frame, trace=trace,
                                       **settings))
obs = Observations.concat(parts)
print(obs)

inversion = SlipInversion(mesh, obs, ramp="linear", basis="node")
curve = blocked_cv_curve(inversion, np.geomspace(0.03, 30, 9), polarity=(-1, 0, 0))
best = curve.attrs["best_smoothing"]
print("smoothing:", best, "interior:", curve.attrs["interior"])

model = inversion.solve(smoothing=best, polarity=(-1, 0, 0))  # right-lateral
print(model)
model.save("model.slip.zip")
model.to_text("slip_model.txt")

fig, ax = plot_slip(model)
fig.savefig("slip.png", dpi=150, bbox_inches="tight")
fig, ax = plot_fit(model)
fig.savefig("fit.png", dpi=150, bbox_inches="tight")
```

Change these four things for your data:

- `uniform_dip`, `max_depth` and `edge_length` describe the fault.
- `units` and `sign` describe the grids: displacement must end up positive toward the satellite (see
  [Input data](#input-data)).
- `polarity=(-1, 0, 0)` forces right-lateral slip. Use `(1, 0, 0)` for left-lateral, or leave it out.
- `min_distance` is how far from the trace the noise is measured. Delete it for scenes reaching well beyond four fault
  depths.

Check that the script prints `interior: True`. Otherwise widen the range of smoothing weights.

On the synthetic grids the script gives Mw 6.67, as planted, and explains 99.8% of the variance. Its peak slip is 1.95 m,
where 1.50 m was planted.

**Draw the trace longer than the rupture.** Slip is held near zero at the fault’s ends, so the trace in `rupture` runs
5 km past each end of the earthquake. On a trace that stopped where the earthquake does, slip piled up inside the ends,
to 3.2 m.

To see the software find a trace and a curved fault without any files of your own, run
`python examples/synthetic_geometry/run.py`.

## Automatic workflow

`invert` needs only the displacement grids. It finds the fault or dike, then solves for its shape and for the slip or
opening on it.

| What you or the data provide | What `invert` does first |
|---|---|
| A trace, `trace=...` | moves it onto the step in the data, if a fault along the moved trace fits the data better than one along yours |
| No trace, but a step in the data | draws the trace along the step |
| No step: the source is buried | finds the best rectangle and its uncertainty, and starts from it |

All three then run `GeometryInversion`: distributed slip or opening on a fault that is curved only if the data require
it.

<!-- run: rupture auto automatic.py -->
```python
from slipsolve import FaultTrace, LosGrid, invert

def scene(name, direction):
    return LosGrid.from_grd(f"{name}_los.grd", f"{name}_e.grd", f"{name}_n.grd",
                            f"{name}_u.grd", units="m", sign=1,
                            direction=direction, look_direction="right")

if __name__ == "__main__":
    grids = {"asc": scene("asc", "ascending"),
             "desc": scene("desc", "descending")}
    # if you have a trace, add trace=FaultTrace.from_file("fault.txt")
    result = invert(grids, verbose=True)
    print(result.summary())
    result.model.save("auto.slip.zip")
    result.model.to_text("auto_slip_model.txt")
    # also: result.mesh, result.trace, result.geometry
```

This is `automatic.py`. In the folder `rupture`, without the trace, its summary reads:

```text
No trace was given; one was drawn along the discontinuity in the data.
A step is seen along 100% of it (median jump: asc -74.4 cm, desc +53.0 cm).
A quick single-rectangle fit puts the source between 0.0 and 11.9 km depth, dipping 79 deg toward NW, and explains 100% of the signal's variance.
The fault is continued 4.2 km past each end of the trace, so that slip is not forced to zero where the trace stops, and reaches 16.6 km depth.
Uniform dip 79.7 deg, +/- 0.5 from the noise alone (dipping to the trace's left).
A varying dip is not required: the best curved fault gains 1.1 in log evidence, and 141.4 was needed.
The trace was taken as known to about 250 m; the fault lies 56 m from it (rms).
On it: variance reduction 99.9%; Mw 6.66, peak slip 1.71 m.
Solved for slip.
```

The planted fault dips 80°, with Mw 6.67 and 1.50 m of slip.

The script `examples/full_inversion/run.py` runs the whole inversion, on synthetic data or on your grids. It writes the
model, tables of the slip, trace and dip, and figures, among them `model_3d.png`, a perspective view of the best-fit
model. For synthetic data it also writes `comparison.png` (input, inverted, and inverted minus true) and outlines the
input faults on the perspective view:

```bash
cd examples/full_inversion
python run.py --demo rupture  # synthetic; or buried (default), dike
python run.py --demo two  # an earthquake and a dike, both found in the data
python run.py --demo points  # the same two as points: only the slip is solved for
python run.py --demo rupture --topography  # under mountains, with a DEM

python run.py --track asc  asc_los.grd  asc_e.grd  asc_n.grd  asc_u.grd \
              --track desc desc_los.grd desc_e.grd desc_n.grd desc_u.grd \
              --units mm --out results
```

Add `--sign -1` if your displacement is positive away from the satellite. Say what you know about the sources with
`--trace` (once for each fault), `--surfaces faults.txt` and `--sources N`, and give the ground with
`--dem elevation.grd`. The synthetic cases gave:

| Case | Moment or volume, found / true | Dip, found (true) | Peak, found (true) |
|---|---|---|---|
| `rupture` | 0.97 | 79.7° (80°) | 1.71 m (1.50 m) |
| `buried` | 1.02 | 45.6° (45°) | 1.47 m (1.00 m) |
| `dike` | 1.03 | 88.3° (88°) | 2.32 m (1.50 m) |
| `two`: the earthquake | 1.02 | 79.5° (80°) | 1.68 m (1.50 m) |
| `two`: the dike | 0.99 | 84.7° (85°) | 1.72 m (1.20 m) |
| `points`: the earthquake | 0.99 | given | 1.54 m (1.50 m) |
| `points`: the dike | 0.96 | given | 1.25 m (1.20 m) |
| `rupture --topography` | 0.99 | 81.0° (80°) | 1.70 m (1.50 m) |

Moment, volume and dip come out well. Peak slip or opening does not, except where the points gave the source’s exact
outline.

### How it decides

- A step counts as a trace when 4 or more profiles in a row show it, along at least 30% of the line, mostly with one
  sense.
- Without a step, the up-dip projection of the best rectangle stands in for the trace. The rectangle and its
  uncertainties set the fault’s position, strike, dip and depth range.
- The source is shear, opening or both, whichever the rectangle’s fit favours; both only if that gains 5 in log
  likelihood, and 3 for every 100 samples, and each is a tenth of the motion or more. On a trace, “both” is then asked
  again on a fault that follows the trace, because a fault that bends can need some opening only because a rectangle is
  flat: both are kept only if they gain 5 in log evidence there and the smaller makes a fifth of the motion. Set
  `source="shear"`, `"opening"` or `"mixed"` to decide yourself.
- Each major slip component keeps the sense the rectangle found. Override with
  `solve_kwargs={"polarity": (0, 0, 0)}`.
- Slip is held at zero at the fault’s ends and buried edges, so the fault is made larger than the source found: a buried
  one is 1.4 times as long and as wide as the best rectangle. On a trace it continues past each end by 20% of the
  trace’s length (at least 2 km), down to 1.4 times the rectangle’s depth, or deeper if the data clearly ask: a
  rectangle of uniform slip can stop well short of slip that dies out downward, so one mesh along the trace is taken
  2.5 times as deep and the evidence is found with slip held at zero from each of its depth levels down in turn. The
  fault goes deeper only if that gains at least 5 in log evidence, and 3 for every 100 samples (as curvature must), and
  then to the shallowest level that does about as well as any (`max_depth` settles the depth instead). `margin` sets the
  sizes.
- Before testing for curvature, the mesh is refined until a flat fault fits about as well as one rectangle. Curvature is
  then accepted only if the rectangle misfits more than 1.3 times worse than distributed slip on a flat fault, and the
  gain passes the usual bar.
- A trace that comes from the data, drawn there or moved onto the step, is taken as known to about 250 m, and the fault
  may move with it. A flat fault held to a trace that is a little wrong bends to make up for it, so a bend must gain
  more there: 8 in log evidence for every 100 samples, not 3. The summary says how far the fault lies from the trace.
  With `dem=` the fault stays on the trace.

### Arguments and result

| `invert` argument | Default | Meaning |
|---|---|---|
| `trace` | none | the surface trace, if you know it; a list for several faults |
| `surfaces` | none | faults and dikes of given geometry: points, or a file of them |
| `n_sources` | those given, else 1 | how many faults and dikes there are |
| `points` | none | GNSS offsets, from `gnss_points` or `Observations.from_points`, beside the grids |
| `source` | `"auto"` | `"shear"`, `"opening"` or `"mixed"`; with several sources, a list gives one each |
| `max_depth`, `edge_length` | from the source | bottom of the fault and element size, m |
| `margin` | 0.4 | extra length and width of the fault, as a fraction of the source’s; a supplied surface is extended only if you set it |
| `dem`, `datum` | none | the ground as the free surface, and the elevation depths are measured from |
| `topography_kwargs` | none | passed to `TopographyTDE`, such as `element_size` and `max_elements` |
| `rms_min`, `width_min`, `width_max` | from the data | quadtree sampling |
| `ramp` | `"linear"` | removed from each grid |
| `refine` | `True` | move a given trace onto the step where the data show it is off |
| `particles` | 1000 | Monte Carlo particles for a buried source |
| `workers` | threads, up to 8 | above 1, the geometry search uses processes: keep the `__main__` guard |
| `solve_kwargs`, `geometry_kwargs`, `fit_kwargs` | none | passed to `SlipInversion.solve`, `GeometryInversion` and its `fit` |

The result holds `route`, `source`, `trace`, `rectangle`, `geometry`, `model`, `mesh`, `observations` and `summary()`.
`route` is `"given"`, `"step"` or `"rectangle"`. If you gave no `n_sources` and the data ask for a second fault,
`another` holds its trace. With several faults, or a surface you supply, `route` is `"joint"` and the result is a
`JointResult`, described below.

With `points=`, every station is weighted by its own error, and what the model still leaves at the stations beyond
their errors is estimated once and added to all of them. The grids are needed too: they show where the source is.

### What the summary warns of

| It says | What to do |
|---|---|
| The distributed fit leaves more in the data than the rectangle it started from | The fault is not where the source is: check the trace on the data, or give the geometry. Or there is more than one source: `n_sources=2`. A magma body that empties into a dike is a second one |
| The dip reaches the end of the range searched | Do not trust the geometry: give it, or `dip_bounds=` in `geometry_kwargs` |
| The data do not settle the dip | Give the dip if something else shows it; the slip changes little between those named |
| There may be another fault | `n_sources=2`, or both traces |
| One map has a step that is the same all along, and no other map shows it | An error of the unwrapping, most likely, so it was not taken for a fault. Correct that map or mask the part. If it is a fault, give its trace |
| The data do not settle which of the buried sources slip and which open | Give `source=`, one kind for each, if something else shows it |

## Faults of given geometry

Give points on a fault or dike and `invert` solves only for the slip or opening on it. No geometry is searched for.

<!-- run: points points -->
```python
result = invert(grids, surfaces="faults.txt", verbose=True)
print(result.summary())
```

The file holds longitude, latitude and depth in km (positive down), with one GMT segment for each fault or dike:

```text
> main fault
-117.600  35.770   0.0
-117.530  35.705   0.0
-117.585  35.748   8.0
> intrusion dike top=1.5
...
```

- A header gives a name and, if you like, a kind (`fault`, `dike`, `sill` or `mixed`), `top=` and `bottom=` in km, and
  `smoothness=`. Without a kind, the data decide.
- An `(n, 3)` array, a `PointSurface` or a list of them works too.
- A smooth surface is passed through the points, as stiff as cross-validation on them allows. It may be curved or
  listric but cannot fold back on itself, so cut a ring dike into pieces. Points along one line fix no surface: give
  that line as `trace=`.
- The surface is as large as the points. Its top reaches the ground when the points come within 200 m of it. `margin=`
  extends it past them.
- Triangles are sized by what the data resolve and by the surface’s curvature: small near the top, larger at depth, 1500
  at most. `edge_length=` sets the size instead, with finer triangles only where the surface bends.
- Slip is held at zero along an edge only if freeing it gains under 3 in log evidence.

In the example script’s synthetic case (`run.py --demo points`), a 24 × 12 km fault (1.5 m of slip) and a buried dike
(1.2 m of opening) were given as points with 150 m of noise. The fit explained 99.8% of the variance, the fault’s moment
was 0.99 of true and the dike’s volume 0.96 of true. Peak slip came out 1.54 m against 1.5 m, and peak opening 1.25 m
against 1.2 m.

## Several faults and dikes

<!-- run: several several -->
```python
result = invert(grids, [trace_a, trace_b])  # two faults on their traces
result = invert(grids, surfaces="faults.txt")  # any number of given surfaces
result = invert(grids, n_sources=2)  # two sources, found in the data
result = invert(grids, surfaces=main, n_sources=2)  # one given, one more to find
```

The number of sources is not detected. Give `n_sources`, or a trace or surface for each. If you give neither and the
data have a step along another line, the summary says where.

Faults that break the surface are found first, all of them by the steps in the data. What is then still missing is found
one after another, each in what the others leave unexplained. Two buried sources are then searched for at once, because
the first one found makes up for the other: every pair of thousands of rectangles is tried, in every combination of slip
and opening. That takes a few minutes.

Each traced or found fault gets its dip and curvature as a single fault does, with the slip on the others left free. All
slip and opening are then solved for together, with the smoothing chosen by blocked cross-validation.

The result is a `JointResult`. `result.faults` lists each fault with its mesh, slip, moment, volume, dip and depths.
`result.model` holds them all on one mesh, one sheet each, and slip does not pass from one sheet to another.

- Depths are less certain with several faults than with one, and the data may not settle the dip of the weaker one at
  all: the summary then says which dips fit about as well.
- Of two buried sources the weaker one is only roughly placed: its depth can be off by up to 5 km.
- From two maps alone it can be impossible to tell a fault that slips from a crack that opens. The summary says so. Give
  `source=` if you know, for example `source=["opening", "opening"]` for a crack beside a body that empties.

In the two-source demo (`run.py --demo two`) the fault’s moment came out 1.02 of true and the dike’s volume 0.99 of
true.

## Input data

Displacement is positive toward the satellite, look vectors point from the ground to the satellite, and everything is in
metres. Check both signs on every new product: a wrong sign gives a plausible model, not an error.

| Data | How to load it |
|---|---|
| GMT `.grd` displacement and look grids | `LosGrid.from_grd(los, look_e, look_n, look_u, units="m", sign=1, direction=..., look_direction=...)` |
| LiCSAR interferogram | `slipsolve.readers.read_licsar(folder, pair)` |
| Pixel offsets as GeoTIFF with east, north, up coefficient rasters | `slipsolve.readers.read_offsets(value, east, north, up, sigma=None)` |
| GNSS offsets (Nevada Geodetic Laboratory files or CSV) | `read_gnss_offsets(path)`, then `gnss_points(table, frame)` |
| Any other point data | `Observations.from_points(x, y, values, look, std, frame=frame)` |

- A grid from `grdmath phase 4 DIV PI DIV <wavelength> MUL` is positive away from the satellite: load it with `sign=-1`.
- `units` can be `"m"`, `"cm"` or `"mm"`. Geographic grids are reprojected to UTM on loading.
- `Observations.from_points` takes longitude and latitude; for local metres, add `epsg=None`.
- A GNSS component is a point whose look vector is (1, 0, 0), (0, 1, 0) or (0, 0, 1).

### Sampling

`Observations.from_los` reduces each grid with a quadtree. A cell splits while its standard deviation exceeds `rms_min`,
between `width_min` and `width_max`. `exclude_within` drops samples near the trace. Always set it, because the
dislocation solution is singular on the fault.

Each sample is the mean of its cell, and the inversions model it as one: for cells near the fault they average the
Green’s functions over 4 or 16 points of the cell. `Observations.from_los(..., quadrature=False)` treats each sample as
a point instead.

`scene_report(grid, trace, frame, mesh=mesh)` measures the far-field noise and proposes these settings. Put all scenes
on one lattice first with `resample_all`, so that the same settings sample them alike.

### Combining tracks and noise

`Observations.concat` gives each track equal total weight by default (`normalize="sqrt_count"`). Use
`weights={"gnss": 2.0}` to change the balance.

InSAR noise is correlated over kilometres. To account for it, follow [Using a noise model](#using-a-noise-model). The
geometry inversion estimates a noise model itself by default.

With `normalize="none"` a GNSS row weighs one over its error in metres, several hundred, against 1 for an InSAR sample.
Give the InSAR a noise model as well, or the stations decide nearly everything.

For interferograms with separately unwrapped pieces, sample with `regions="connected"` to solve one offset per piece.

## Fault geometry and conventions

The order of the trace vertices sets the left side of the fault, depth is negative, and positive strike slip is
left-lateral.

<!-- run: rupture mesh -->
```python
trace = FaultTrace.from_file("fault.txt")  # or FaultTrace.from_lonlat(lon, lat)
frame = trace.local_frame()  # pass this one frame to everything

mesh = FaultMesh.vertical(trace, frame, max_depth=20e3, edge_length=3e3)
mesh = FaultMesh.curved(trace, frame, uniform_dip=70, max_depth=20e3, edge_length=3e3)
mesh = FaultMesh.curved(trace, frame, segments=3, dips=(70, 80, 90), max_depth=20e3,
                        edge_length=3e3)
mesh = FaultMesh.curved(trace, frame, bottom_trace="bottom.txt", bottom_depth=15e3,
                        max_depth=20e3, edge_length=3e3)
both = FaultMesh.join([mesh_a, mesh_b])  # several faults in one inversion
```

| Quantity | Convention |
|---|---|
| Coordinates | metres in one local transverse Mercator frame: x east, y north, z up |
| Depth | `z` is zero at the surface and negative below; `max_depth` arguments are positive |
| Left side | looking along the trace from its first vertex to its last |
| Dip | below 90 the fault dips to the left of the trace, above 90 to the right |
| `strike_slip` | positive is left-lateral; right-lateral faults are negative |
| `dip_slip` | positive moves the left block up-dip: reverse on a left-dipping fault, normal on a right-dipping one |
| `opening` | positive when the two faces move apart |

Reversing the trace swaps left and right but does not change the sense of strike slip. In the element table,
`strike_deg` points backwards along the trace and `dip_deg` is folded into 0 to 90.

For data more than about a degree of longitude from the middle of the trace, add `frame_looks=True` to `SlipInversion`.
It rotates the look vectors into the frame, whose y axis is grid north.

## Slip inversion and opening mode

`SlipInversion` builds the Green’s functions once. Each `solve` then returns a model at one smoothing weight.

<!-- run: rupture main -->
```python
inversion = SlipInversion(mesh, obs, ramp="quadratic", basis="node")
model = inversion.solve(smoothing=0.3, polarity=(-1, 0, 0))
```

- `basis="element"` (default) gives constant slip on each triangle. `basis="node"` gives continuous slip with about half
  as many parameters.
- `ramp` removes an offset (`"offset"`), plane (`"linear"`) or higher surface (`"quadratic"`, `"cubic"`) from each track,
  jointly with the slip. A dict sets it per track.
- `sides` holds slip near zero on the bottom and end edges. `strike` and `dip` bound each component in metres.
- `engine` is `HalfSpaceTDE()` by default. `LayeredTDE` handles a layered crust.

### Choosing the smoothing weight

The smoothing weight changes the model more than the mesh does. Choose it with blocked cross-validation, which holds out
contiguous blocks along strike:

<!-- run: rupture main -->
```python
curve = blocked_cv_curve(inversion, np.geomspace(0.03, 30, 9), polarity=(-1, 0, 0))
model = inversion.solve(smoothing=curve.attrs["best_smoothing"], polarity=(-1, 0, 0))
```

The best weight must lie inside the range tested (`curve.attrs["interior"]`). `inversion.l_curve` and `gcv_curve` are
alternatives. `resolution_report(inversion, smoothing)` shows what the data resolve.

Without `smoothing`, `solve` uses 0.3. With a noise model the data weights are very different, so it chooses the
smoothing by cross-validation instead.

### Using a noise model

InSAR noise is correlated over kilometres. A noise model accounts for this, and `posterior_covariance` then gives
uncertainties in metres. Fit it to the residuals of a first solve.

The code continues the Quick start script, from its `parts`, `obs`, `mesh` and `model`.

<!-- run: rupture main -->
```python
from slipsolve import fit_reml, posterior_covariance

noise = fit_reml(obs, model.residual, ramp="linear")  # residuals of the first solve
weighted_obs = Observations.concat(parts, normalize="none")
inversion = SlipInversion(mesh, weighted_obs, ramp="linear", basis="node",
                          covariance=noise)
model = inversion.solve(polarity=(-1, 0, 0))  # smoothing by cross-validation
sigma = posterior_covariance(inversion, model.smoothing)  # metres
```

- `normalize="none"` lets the noise model set the weights. The inversion refuses the other choices.
- With a noise model, `solve` holds the fault edges more firmly and picks the smoothing by blocked cross-validation. Give
  `smoothing` or `boundary_ratio` to choose your own.

On the synthetic grids this gave Mw 6.65 and a peak of 2.17 m, with standard deviations of 0.06 m at most. They cover the
noise alone: the peak is 0.7 m too high, because a smooth model with fixed edges cannot follow a rupture with sharp ones.

`scene_covariance` is the other way to get a model, from the far field of each scene. It needs a wide area free of
signal, and warns when the fitted correlation range is longer than the data can show.

### Opening (tensile) mode

For dikes, sills and cracks, build the inversion with `tensile=True`. Each element or node then gets opening as well as
strike slip and dip slip.

The code below takes the place of everything after `print(obs)` in the Quick start script. The whole script is `dike.py`:
run it in the folder `dike`. The trace there is the line where the dike’s plane would reach the surface.

<!-- run: dike opening dike.py -->
```python
mesh = FaultMesh.curved(trace, frame, uniform_dip=88, top_depth=500,
                        max_depth=8e3, edge_length=1.5e3)
inversion = SlipInversion(mesh, obs, tensile=True, ramp="linear",
                          basis="node")
model = inversion.solve(smoothing=0.3, strike=(0, 0), dip=(0, 0),
                        opening=(0, 10))
print(model)
print(model.max_opening, model.opening_volume)
```

- `strike=(0, 0)` and `dip=(0, 0)` switch shear off. Leave them out to solve shear and opening together.
- `opening=(low, high)` bounds opening in metres. The default is (-10, 10); (0, 10) forbids closing.
- `ts_ratio`, set on `SlipInversion`, scales the smoothing of opening against that of shear.
- Moment and `moment_magnitude` measure shear only. For a pure dike the moment is zero and the magnitude reads `nan`:
  report `opening_volume`.
- The half-space, layered and DEM engines compute opening; rigidity contrasts and 3-D heterogeneity do not. Dip sweeps,
  production runs and the postseismic mode solve shear only. The interseismic mode has its own opening, for steep locked
  faults.

The dike in the folder `dike` opens by 1.50 m between 1.5 and 5 km depth. The script gives 1.10 times its volume, and a
peak opening of 2.30 m.

## Surface trace from displacement discontinuities

A fault or dike that breaks the surface leaves a step in the displacements. `refine_trace` moves a mapped trace onto
that step where the data show it is off; a trace the step positions agree with, to within about half a pixel, is left as
it is. `find_traces` and `find_trace` draw one when you have no mapped trace.

The code of this section and the next is `trace_and_dip.py`: run it in the folder `mapped`.

<!-- run: mapped trace trace_and_dip.py -->
```python
from slipsolve import FaultTrace, LosGrid, find_trace, find_traces, refine_trace

def scene(name, direction):
    return LosGrid.from_grd(f"{name}_los.grd", f"{name}_e.grd", f"{name}_n.grd",
                            f"{name}_u.grd", units="m", sign=1,
                            direction=direction, look_direction="right")

mapped = FaultTrace.from_file("fault.txt")
frame = mapped.local_frame()
grids = {"asc": scene("asc", "ascending"), "desc": scene("desc", "descending")}

found = refine_trace(grids, mapped, frame)  # full-resolution grids, not samples
print(found.summary())
trace = found.trace  # use it for the mesh and for sampling

lines = find_traces(grids, frame)  # without a mapped trace: every line
drawn = find_trace(grids, frame)  # or one line through the whole scene
```

- `find_traces` returns a list, the line with the most motion across it first. It tests each place at each strike for a
  jump, follows the strongest for as long as it stands above the rest of the scene, then the strongest elsewhere.
- `find_trace` draws one through-going line along the strongest gradients. It suits a rupture with gaps in it. Where two
  faults nearly meet, its line can go from one to the other.

In the folder `mapped`, the earthquake is that of the Quick start and the mapped trace is about 300 m off:

| Trace | Distance from the true trace, rms |
|---|---|
| Mapped trace as given | 296 m |
| `refine_trace` from the mapped trace | 50 m |
| `find_traces`, without a mapped trace (it follows 87% of the rupture) | 47 m |
| `find_trace`, without a mapped trace | 62 m |

A trace that was already right was left as it is.

**Check a mapped trace with `refine_trace`; do not replace it blindly.** On one real earthquake it repaired a stretch
that was 1 km off, but it also moved another stretch that had been right. Look at the moved trace on the data.

### How a step is accepted

Each grid is profiled across the trace at stations 1 km apart. A step counts only if it is at least 5 standard errors.
It must also fit better than a kink, a smooth curve or the blurred step of a buried source. Where the data are too
curved for straight lines, as beside a gently dipping fault, each side gets a parabola.

Accepted positions that agree with their neighbours become a smooth correction to your trace. Elsewhere the trace stays
as you gave it.

| Argument | Default | What it does |
|---|---|---|
| `half_width` | 4000 m | reach of the profiles on each side; your trace should be within half of this |
| `station_spacing` | 1000 m | distance between profiles |
| `bin_width` | one pixel | resolution across the trace |
| `min_step` | 0 m | smaller jumps are ignored |
| `threshold` | 5 | standard errors a step must reach |
| `position_sigma` | `half_width / 4` | how far the true trace may be from yours |
| `correlation_length` | two station spacings | how far a correction carries along strike; longer is smoother |

### Reading the result

<!-- run: mapped trace trace_and_dip.py -->
```python
print(found.fraction_detected)  # share of the length with a step
print(found.offset, found.offset_std)  # shift at each station, m, positive to the left
print(found.step["asc"])  # jump across the trace in one track, metres
```

- The trace moves only where the data show a step. A blind section, or a top more than a few hundred metres down, leaves
  it unchanged.
- `refine_trace` keeps the ends of your trace. It does not lengthen a fault.
- Decorrelated strips and unwrapping errors can hide a step or mimic one. Mask them first. `find_trace` bridges narrow
  gaps in the data, but a hole about 2 km wide can still hide the step.
- A block of one map that the unwrapping left a whole fringe off has a step along its edge too. That step is the same all
  along and only one map shows it. `found.seam` names the map if a line looks like that. With one map there is no telling.
- `find_trace` and `find_traces` order a line roughly west to east. The order sets the left side, so check it.
  `FaultTrace(trace.lon[::-1], trace.lat[::-1])` flips it.

## Curvilinear fault geometry inversion

`GeometryInversion` finds how a fault goes down from its surface trace. It solves for the dip as a smooth function of
distance along strike and of depth. It adds curvature only if the data require it.

The code continues from the previous section and uses the refined trace.

<!-- run: mapped trace trace_and_dip.py -->
```python
from slipsolve import GeometryInversion, Observations, resample_all

scenes = resample_all(grids, frame)
obs = Observations.concat([
    Observations.from_los(grid, name=name, frame=frame, trace=trace,
                          rms_min=0.01, width_min=2e3, exclude_within=1e3)
    for name, grid in scenes.items()])

search = GeometryInversion(trace, obs, max_depth=16e3, edge_length=5e3, ramp="linear",
                           trace_sigma=250.0)  # leave it out for a well-mapped trace
fit = search.fit(slip_edge_length=2.5e3, verbose=True)
print(fit.summary())
print(fit.dip(s=12e3, depth=5e3), fit.dip_std(s=12e3, depth=5e3))  # degrees
fit.model.save("fitted.slip.zip")  # slip on the fitted fault
```

### What the search does

1. It finds the best uniform dip, starting from a grid of 15° to 165°.
2. It estimates the data noise from the residuals, and repeats both until the dip stays.
3. It tries faults that curve down dip, along strike, or both, with several stiffnesses.
4. It keeps the uniform dip unless a curved fault is clearly better. Otherwise it takes the smoothest curved fault close
   to the best.
5. It solves for the slip on the chosen surface. With a noise model, the default, blocked cross-validation picks the
   smoothing.

Clearly better means a gain in log evidence of at least 5, and at least 3 per 100 data samples (8 per 100 with
`trace_sigma`). The top of the fault follows your trace; with `trace_sigma` the whole fault may move by about that much.
Deeper levels follow a smoother version of the trace, and the dip is held stiffer with depth.

### Reading the result of the search

On the synthetic earthquake, a flat fault that dips 80°, the script printed:

```text
Uniform dip 80.2 deg, +/- 0.4 from the noise alone (dipping to the trace's left).
A varying dip is not required: the best curved fault gains 1.7 in log evidence, and 46.0 was needed.
The trace was taken as known to about 250 m; the fault lies 83 m from it (rms).
On it: variance reduction 99.8%; Mw 6.65, peak slip 1.64 m.
```

The synthetic example in `examples/synthetic_geometry` has a dip that falls from 80° to 40°. It gives:

```text
Curved fault: the dip varies with depth, 55.1 to 84.7 deg (rms change over a down-dip width 37.7 deg).
It gains 24.5 in log evidence over the best uniform dip (66.6 deg, +/- 0.7 from the noise alone).
On it: variance reduction 99.8%; Mw 6.59, peak slip 1.86 m.
```

| Depth | True dip | Fitted dip and standard deviation |
|---|---|---|
| 1 km | 77.3° | 80.5 ± 2.2° |
| 4 km | 69.3° | 68.8 ± 2.0° |
| 7 km | 61.3° | 60.4 ± 1.0° |
| 10 km | 53.3° | 56.0 ± 3.7° |
| 13 km | 45.3° | 54.9 ± 5.3° |

Near the bottom the fit is 10° from the truth, about two standard deviations.

![The synthetic example. Top left: sketched, true and refined traces. Top right: true and fitted dip against depth, with a band of two standard deviations. Bottom: slip on the fitted fault.](geometry.png)

![The same fit in perspective (model_3d.png). The dashed line outlines the input fault. The two part toward the bottom, where slip is small and the data say little about the dip.](geometry_3d.png){.narrow}

| Result | Meaning |
|---|---|
| `curved`, `family` | whether the dip varies, and how |
| `dip(s, depth)`, `dip_std(s, depth)` | dip and its standard deviation, degrees; below 90 is a dip to the left |
| `planar_dip`, `planar_dip_std` | the best uniform dip |
| `dips_alike` | the uniform dips that fit the data about as well |
| `at_limit` | the end of the range of dips that the fit reached, if it did: do not trust that geometry |
| `gain` | log evidence gained over the uniform dip |
| `candidates` | every geometry tried |
| `mesh`, `inversion`, `model` | the fitted fault and the slip on it |
| `mesh_at(edge_length=...)` | the same surface at another element size |
| `surface_trace()` | the fitted fault carried up to the surface, as a `FaultTrace` |
| `shift`, `strike_change`, `bend` | with `shift_sigma` or `trace_sigma`, how far (m) and by what angles (degrees) the fault departs from the trace in map view |

### Settings you may want to change

| Set on | Argument | Default | Effect |
|---|---|---|---|
| `GeometryInversion` | `max_depth`, `top_depth` | 20 km, 0 | depth range, fixed during the search |
| `GeometryInversion` | `edge_length` | 5 km | element length at depth in the search mesh |
| `GeometryInversion` | `ramp` | `"none"` | offset or ramp removed from each track |
| `GeometryInversion` | `covariance` | `"auto"` | noise model; `None` treats samples as independent |
| `GeometryInversion` | `trace_sigma` | off | how well the trace is known, metres: lets the fault move with it |
| `GeometryInversion` | `trace_smoothing` | 2 | how strongly bends in the trace fade with depth |
| `GeometryInversion` | `depth_smoothing` | 1 | how much the dip stiffens with depth |
| `GeometryInversion` | `dip_bounds` | 10 to 170 | the range of dips searched, degrees |
| `GeometryInversion` | `engine` | `HalfSpaceTDE()` | or a `LayeredTDE` |
| `GeometryInversion` | `shift_sigma` | off | lets a blind fault move sideways, metres |
| `GeometryInversion` | `tilt_sigma`, `bend` | off | with `shift_sigma`, let the strike differ from the trace’s and the fault bend in map view |
| `GeometryInversion` | `dip_prior` | none | `(mean, sd)` of the average dip, degrees |
| `GeometryInversion` | `pivot` | none | `(depth, dip)` about which the dip turns a blind fault |
| `GeometryInversion` | `reference` | none | a flat source’s displacements, such as `RectangleFit.predict(obs)`; curvature must then explain what it misses |
| `GeometryInversion` | `workers` | threads, up to 8 | above 1, processes instead: guard the script with `if __name__ == "__main__":` |
| `fit` | `required_gain` | see above | raise it to demand more evidence for curvature |
| `fit` | `families` | all three | `()` returns the best uniform dip only |
| `fit` | `initial_dip` | searched | a first guess, degrees |
| `fit` | `keep_dip` | none | where to start unless another dip is much better, degrees |
| `fit` | `slip_edge_length` | search mesh | finer mesh for the final slip |
| `fit` | `solve_kwargs` | none | `polarity`, `strike`, `dip`, `opening`, `smoothing` for the final solve |

### Smoothing of the final slip

With a noise model, the default, `fit.model` takes the smoothing that blocked cross-validation picks. With
`covariance=None` the evidence picks it instead. To set it yourself, give `smoothing` in the `solve_kwargs` of `fit`; its
scale depends on the data weights.

### Dikes and sills

Solve for opening alone with `tensile=True` and `shear=False`. A small source can look bent when it is only small, so
give the best rectangle as the `reference`: a bend must then explain what a flat rectangle misses. The code is the second
part of `dike.py`, after that of [Opening (tensile) mode](#opening-tensile-mode).

<!-- run: dike opening dike.py -->
```python
from slipsolve import GeometryInversion, RectangleInversion

samples = Observations.concat(parts, normalize="none")
flat = RectangleInversion(samples, source="opening", particles=0).fit()
fit = GeometryInversion(trace, samples, max_depth=8e3, top_depth=500.0, edge_length=3e3,
                        ramp="linear", tensile=True, shear=False,
                        reference=flat.predict(samples)).fit(
    slip_edge_length=1.5e3, solve_kwargs={"opening": (0, 10)})
print(fit.summary())
```

In the folder `dike` it found a flat dike that dips 87.9° ± 0.2°, where 88° was planted, with 1.12 times the true volume.
The peak opening, 3.44 m, is more than twice the true 1.50 m: trust the volume, not the peak.

Check any curvature that barely passes. Re-run with a larger `exclude_within` and see whether it survives.

### What to trust

- Resolution falls with depth. Where there is little slip, the prior fills in the dip.
- `dip_std` holds for the chosen noise model, mesh and priors, and real errors are larger. On 16 simulated flat ruptures
  whose trace was drawn from the data, the dips were off by 1° in the middle and 6.5° at most, where 0.5° and 2° were
  printed.
- “A varying dip is not required” means the data cannot tell. It does not mean the fault is planar.
- The depth range is not solved for. Set `max_depth` below the deepest slip, and try another value.
- A geometry far from every uniform dip can be missed. Check with `initial_dip` and `verbose=True`.
- A blind fault has no step to refine. Use `invert`, which starts from the best rectangle, or give the up-dip projection
  with `top_depth` and `shift_sigma`.

## A buried source: the best rectangle

`RectangleInversion` finds the one rectangle, with uniform slip or opening, that best explains the data, and how well
each of its numbers is known. It needs no trace, so it suits a source that does not reach the surface: a blind fault, a
buried dike or a sill. `invert` runs it when the data show no step.

This is `buried_source.py`: run it in the folder `buried`.

<!-- run: buried rectangle buried_source.py -->
```python
from slipsolve import LocalFrame, LosGrid, Observations, RectangleInversion

def scene(name, direction):
    return LosGrid.from_grd(f"{name}_los.grd", f"{name}_e.grd", f"{name}_n.grd",
                            f"{name}_u.grd", units="m", sign=1,
                            direction=direction, look_direction="right")

grids = {"asc": scene("asc", "ascending"), "desc": scene("desc", "descending")}
frame = LocalFrame(40.0, 12.0)  # longitude, latitude near the source
obs = Observations.concat(
    [Observations.from_los(grid, name=name, frame=frame, rms_min=0.008, width_min=1e3,
                           width_max=5e3)
     for name, grid in grids.items()], normalize="none")

rect = RectangleInversion(obs).fit()
print(rect.summary())
print(rect.quantile("depth", [0.025, 0.975]))  # range of the centre's depth, m
dips = rect.samples["dip"]  # every posterior draw
trace = rect.trace()  # the up-dip projection, a FaultTrace
```

The planted source is a blind thrust: strike 30°, dip 45°, 14 km long, from 2 to 8 km depth, with 1.0 m of reverse slip
that tapers off toward its ends. The script printed:

```text
One rectangle with uniform slip; most probable value (95% range):
  centre          lon 39.9605, lat 12.0221
  depth of top    2.0 (2.0 to 2.1) km, of centre 5.1 (5.0 to 5.1) km
  length, width   13.8 (13.7 to 13.9) km, 8.4 (8.3 to 8.6) km
  strike          30 (30 to 30) deg
  dip             46 (45 to 47) deg toward WNW (the left of the strike direction)
  slip            strike -0.02 (-0.05 to 0.00) m, dip 1.01 (0.99 to 1.02) m, Mw 6.30 (6.29 to 6.30)
Variance reduction 99.8%; noise asc: 6.6 mm, 14.3 km, desc: 4.7 mm, 9.0 km.
[4997.23725468 5137.71859673]
```

The ranges are this narrow because the source is nearly one rectangle. With real data the uncertainty is larger, since a
real source is not one rectangle.

### How it searches

- It tries thousands of random rectangles and refines the best by least squares. Many rectangles can fit nearly as well,
  so it then breeds new ones from those it found (differential evolution) and keeps any that fits clearly better.
- It then samples all the rectangles that fit, by sequential Monte Carlo. Slip and ramps are solved for each one, so only
  position, size and orientation are sampled.
- With `source="auto"` it tries slip, opening and both, and keeps what the data favour.

| `RectangleInversion` argument | Default | Meaning |
|---|---|---|
| `source` | `"auto"` | `"shear"`, `"opening"` or `"mixed"` |
| `max_depth` | 0.3 of the data’s extent, 10 to 40 km | deepest allowed top |
| `region`, `length`, `width` | from the data | limits on the centre and size, m |
| `slip_sigma` | 10 times the largest signal | width of the slip prior, m |
| `covariance` | `"auto"` | noise model, estimated from the residuals |
| `particles` | 1000 | 0 stops after the search: a quick look without ranges |
| `trace` | none | where a step shows the source at the surface; a starting point, not a limit |

Sample the data without a trace and concatenate with `normalize="none"`, as above.

## A DEM as the free surface

Given a DEM, `invert` makes the ground itself the traction-free surface in place of a flat one. The `grids` are those of
the [Automatic workflow](#automatic-workflow).

<!-- run: topo dem -->
```python
result = invert(grids, dem="dem.grd", verbose=True)
```

For your own mesh, pass the engine to `SlipInversion`, with the `trace`, `frame`, `mesh` and `obs` of the Quick start
script:

<!-- run: topo engine -->
```python
from slipsolve import SlipInversion, TopographyTDE

# for a buried source, give footprint= (its map outline) instead of trace=
engine = TopographyTDE("dem.grd", frame, trace=trace, depth=15e3)
model = SlipInversion(mesh, obs, engine=engine).solve(smoothing=0.3)
```

- **File.** The DEM is a GMT `.grd`, netCDF or GeoTIFF file, a `DataArray`, or a function of local x, y, with heights in
  metres. It should cover the data and reach a few source depths beyond the source.
- **Depths.** They are measured from `datum=`, an elevation: by default the median ground height along the trace or, for a
  buried source, where the signal is. A fault along a trace follows the ground. For points you supply, the default is sea
  level, and a surface that reaches depth 0 follows the ground. Negative depths are taken as 0, with a warning.
- **Volcanoes.** A buried source cannot rise above the datum, so set `datum=` to the summit’s height.
- **Method.** The ground is meshed with boundary elements. It is solved draped on the DEM and flat, and the difference is
  added to the half-space answer. A flat DEM therefore gives the half-space answer exactly.
- **Accuracy.** Against the exact solution for a half-space tilted by 20°, displacements were within 1.4 to 3.4% rms.
  Ignoring the slope, they were 28 to 54% off.
- **Limits.** A homogeneous half-space only, not a layered or heterogeneous crust. Opening works too.
- **Plots.** `plot_model_3d` draws the ground from the DEM, with the faults under it and elevation on the vertical axis.

In a test on a synthetic rupture under mountains up to 1.8 km high, the run found a dip of 81.0° (true 80°), explained
99.9% of the variance and gave 0.99 of the true moment. A dike under similar mountains came out at 88.2° (true 88°), with
1.12 times the true volume and a peak opening of 1.82 m (true 1.50 m). Under real mountains expect less: in simulated
earthquakes under 1.5 to 2 km of relief the magnitude came out up to 0.09 too small and the dip up to 2.2° off.

![The rupture under mountains (run.py --demo rupture --topography). The wire mesh is the ground from the DEM, and the dashed line outlines the input fault.](topography_3d.png){.narrow}

## Outputs and plots

Each solve returns a `SlipModel`. It holds the slip, the fit statistics, the mesh and the data.

<!-- run: rupture main -->
```python
from slipsolve import SlipModel

print(model)  # variance reduction, peak slip, Mw, roughness
model.save("model.slip.zip")  # everything except the Green's functions
again = SlipModel.load("model.slip.zip")

model.to_text("slip_model.txt")  # one row per triangle
model.to_vertex_text("vertices")  # vert_nodes.txt and vert_elements.txt
model.to_grd("grids", spacing=500.0)  # ux.grd, uy.grd, uz.grd
```

### What a model holds

| Attribute | Meaning |
|---|---|
| `strike_slip`, `dip_slip`, `opening` | metres, per element or node |
| `element_slip`, `element_opening` | metres, per triangle, for either basis |
| `max_slip`, `max_opening` | largest shear slip and opening, metres |
| `opening_volume` | cubic metres; closing counts against opening |
| `moment()`, `moment_magnitude` | shear moment in N m, and Mw |
| `variance_reduction` | percent of the data’s variance explained |
| `rms_misfit` | metres |
| `data`, `prediction`, `residual` | per sample, metres |
| `ramp`, `ramp_labels` | fitted offsets and ramps, by track |
| `converged` | false if the solver did not finish; text exports are then refused |

The half-space solution has no rigidity of its own, so `moment()` assumes 30 GPa. To change it, give
`moment(shear_modulus=...)` a value or give `SlipInversion` a `velocity_model`.

### Text files

The files are tab-delimited with one header line.

| File | Columns |
|---|---|
| `slip_model.txt` | `element_id`, `longitude_deg`, `latitude_deg`, `depth_m`, `strike_deg`, `dip_deg`, `strike_slip_m`, `dip_slip_m`, `area_m2`, `shear_modulus_pa` |
| `vert_nodes.txt` | `node_id`, `longitude_deg`, `latitude_deg`, `depth_m`, `along_strike_m`, `strike_slip_m`, `dip_slip_m`, `area_m2`, `shear_modulus_pa` |
| `vert_elements.txt` | `element_id`, `node_1`, `node_2`, `node_3`, counted from 1 |

A model with opening adds an `opening_m` column to the first two files. `slip_model.txt` has the layout of
SlipSolve-Curve’s `simple_triangular_model.txt`, so existing GMT scripts can read it. With several faults it also has a
`fault` column, counted from 1.

### Predicting displacements

<!-- run: rupture main -->
```python
x, y = frame.to_local(lon, lat)  # degrees to local metres
enu = model.forward(x, y)  # east, north, up
los = model.forward(x, y, look=(look_e, look_n, look_u))  # along the line of sight
field = model.surface_displacement(spacing=500.0, pad=20e3)  # grid of ux, uy, uz
```

`surface_displacement` leaves gaps next to the trace, where the solution is singular.

### Plots

<!-- run: rupture main -->
```python
from slipsolve.plot import plot_comparison, plot_fit, plot_model_3d, plot_slip

fig, ax = plot_slip(model)  # or component="strike", "dip", "opening"
fig.savefig("slip.png", dpi=150, bbox_inches="tight")
fig, ax = plot_fit(model, track="desc")  # data, model and residual
fig, ax = plot_model_3d(model, trace=trace)  # perspective view of the best-fit model
fig, ax = plot_comparison(model, truth)  # synthetic test; truth is (mesh, slip)
```

| Function in `slipsolve.plot` | Shows |
|---|---|
| `plot_slip(model)` | slip on the unrolled fault, distance along strike against depth; a panel for each of several faults |
| `plot_slip_3d(model)` | slip on the fault surface in three dimensions |
| `plot_model_3d(model, trace=...)` | the best-fit model in perspective below the ground (the DEM’s, if one was used), with the trace; `reference=` outlines other faults on it |
| `plot_comparison(model, truth)` | for a synthetic test: the input model, the inverted one and inverted minus true |
| `plot_slip_edges(model)` | slip at the nodes, drawn along the mesh edges |
| `plot_mesh(mesh, trace=...)` | the mesh, to check before inverting |
| `plot_fit(model, track=...)` | data, model and residual maps of one track |
| `plot_samples(obs)` | the quadtree samples |
| `plot_l_curve(curve)` | roughness against misfit |
| `plot_coverage(report)` | valid data on each side of the trace, from `scene_report` |

`plot_comparison` draws the input, the inverted model and their difference on one grid: distance along strike against
depth on the input fault (down-dip distance if that fault is nearly flat). Where one of the two has no fault its slip
counts as zero, so slip placed beyond the input fault shows in the difference. The rms is taken where either model
exceeds a tenth of the input’s peak. Opening gets its own column, as do strike and dip slip for an oblique input.

![The rupture test (run.py --demo rupture). The shallow part is recovered well. The differences sit at the input fault’s ends and bottom, where the smooth solution spreads the input’s sharp edges outward.](comparison.png){.narrow}

## Resolution and uncertainty

These calls need the `inversion` object or a model fresh from `solve`, not one loaded from disk.

<!-- run: rupture main -->
```python
from slipsolve import resolution_report
from slipsolve.uncertainty import monte_carlo

report = resolution_report(inversion, model.smoothing)  # what the data resolve
fig, ax = plot_slip(model, kernels=report)  # adds a resolving-length bar

ensemble = monte_carlo(model, n=50)  # solves again with resampled noise
print(ensemble.std.max())  # largest standard deviation
print(ensemble.apply(lambda m: m.moment_magnitude).std())
```

`monte_carlo` shows how far noise moves the answer, not how far the answer is from the truth. By default it takes the
fit’s own misfit for the noise, with random signs, so what the model cannot fit counts as noise too. Give `noise=noise`,
with the noise model of [Using a noise model](#using-a-noise-model), to draw from that model instead.

On the synthetic earthquake the largest standard deviation of slip is 0.16 m the first way and 0.07 m the second. That of
the magnitude is below 0.01.

## Parameter and function reference

Lengths are in metres and angles in degrees. The settings for trace finding and the geometry inversion are in their own
sections.

### Loading and sampling

| `LosGrid.from_grd` | Default | Meaning |
|---|---|---|
| `units` | `"m"` | `"m"`, `"cm"` or `"mm"` |
| `sign` | 1 | -1 if the grid is positive away from the satellite |
| `look_convention` | `"target_to_sensor"` | or `"sensor_to_target"` |
| `direction`, `look_direction` | none | ascending or descending, left or right; used to check the look vectors |

| `Observations.from_los` | Default | Meaning |
|---|---|---|
| `rms_min` | 0.005 | cells split while their standard deviation is larger |
| `width_min`, `width_max` | 1000, 20000 | smallest and largest cell |
| `exclude_within` | 0 | drops samples this close to the trace; always set it |
| `refine_within` | 0 | splits down to `width_min` within this distance of the trace |
| `min_valid_fraction` | 0.5 | drops cells that are mostly empty |
| `stat` | `"mean"` | or `"median"` of each cell |
| `regions` | none | `"connected"` solves one offset per unwrapped piece |
| `pair` | 0 | which interferogram of a stack |
| `quadrature` | `True` | lets the inversions model each sample as the mean of its cell |

| `Observations.concat` | Default | Meaning |
|---|---|---|
| `normalize` | `"sqrt_count"` | equal weight per track; also `"count"`, or `"none"` with a noise model |
| `weights` | none | scales tracks by name, such as `{"gnss": 2.0}` |

### Fault mesh

| `FaultMesh` constructor | Fault shape |
|---|---|
| `vertical(trace, frame)` | vertical |
| `curved(trace, frame, uniform_dip=...)` | one dip |
| `curved(trace, frame, segments=..., dips=...)` | a dip for each segment along strike |
| `curved(trace, frame, bottom_trace=..., bottom_depth=...)` | a surface joining two traces |
| `join([mesh_a, mesh_b])` | several faults |

The common arguments are `max_depth` (20000), `top_depth` (0) and `edge_length` (3000). For `curved`, `bias_w` above 1
makes the depth levels finer near the top.

### Inversion

| `SlipInversion` | Default | Meaning |
|---|---|---|
| `engine` | `HalfSpaceTDE()` | or a layered, DEM or heterogeneous engine |
| `ramp` | `"none"` | `"offset"`, `"linear"`, `"quadratic"`, `"cubic"`, or a dict by track |
| `basis` | `"element"` | or `"node"` |
| `covariance` | none | a noise model for each track; needs `normalize="none"` |
| `velocity_model` | none | layered rigidity for moment and Mw |
| `tensile`, `ts_ratio` | off, 1 | adds opening; its smoothing relative to shear |
| `frame_looks` | off | rotates look vectors, for wide areas |

| `inversion.solve` | Default | Meaning |
|---|---|---|
| `smoothing` | 0.3, or cross-validated with a noise model | larger is smoother; its scale depends on the data weights |
| `ss_ratio`, `ds_ratio` | 1, 3 | relative smoothing of strike slip and dip slip |
| `polarity` | none | sign of each component, such as `(-1, 0, 0)` |
| `strike`, `dip`, `opening` | (-10, 10) | limits in metres |
| `sides` | bottom, left, right | edges held near zero slip |
| `boundary_ratio` | 1, or more with a noise model | how firmly the edges are held |
| `method` | `"active_set"` | or `"lsq_linear_dense"`, `"lsq_linear"` |

### Choosing smoothing and checking

| Function | Gives |
|---|---|
| `resample_all(scenes, frame)` | all scenes on one lattice, about 309 m apart by default |
| `scene_report(grid, trace, frame)` | noise floor and sampling settings |
| `blocked_cv_curve(inversion, weights)` | cross-validated smoothing |
| `gcv_curve(inversion, weights)` | generalised cross-validation |
| `inversion.l_curve(weights)` | misfit and roughness for each weight |
| `resolution_report(inversion, smoothing)` | resolving lengths |
| `posterior_covariance(inversion, smoothing)` | standard deviations; needs a noise model |

### Other modes

The package also has modes this manual does not cover. Each has a guide in `docs/guide/`, also at
[eitanrapa.github.io/SlipSolve-Python](https://eitanrapa.github.io/SlipSolve-Python/).

| Topic | Guide |
|---|---|
| Layered crust and topography | `elastic-models.md` |
| 3-D heterogeneity | `heterogeneity.md` |
| Rigidity contrast across the fault | `bimaterial.md` |
| Postseismic and interseismic time series | `time-dependent.md` |
| Comparing many dips | `dip-sweeps.md` |
| Long batch runs | `production.md` |

## Testing, limitations and troubleshooting

### Running the tests

```bash
OMP_NUM_THREADS=1 pytest -n auto  # in parallel; needs the [dev] extra
```

The whole suite passed on this version, on macOS with Python 3.11: 1,124 tests without numba and 1,130 with it. Allow about
an hour on a six-core machine, less with numba.

### Known limitations

- **Peak slip and peak opening are not reliable.** In this manual’s synthetic cases they came out 1.0 to 2.3 times the
  true values. Moment and volume are better constrained: within about 12%.
- **One map is not enough to trust a found trace.** The edge of a block that the unwrapping left a fringe off can pass
  for a fault. With a second map over it, the mistake is recognised.
- **The number of sources is not detected.** Give `n_sources`, or a trace or surface for each. Of two buried sources the
  weaker one is only roughly placed.
- **Slip or opening.** From maps alone the two can fit alike. The summary says so; `source=` settles it.
- **The printed error of a dip is the noise’s alone**, and too small: about 0.5° is printed where 1° to 6° is true.
- **Curvature can be missed.** Of four simulated faults that flatten with depth, two came out flat, with the right size
  and a mean dip 3° to 4° off. “Flat” means that the data do not ask for a bend.
- **Smoothing can be too strong.** If the summary says that the distributed fit leaves more than the rectangle, pass
  `solve_kwargs={"smoothing": value}` with a value below `result.model.smoothing`.
- **A source found in the data dips by about 10° at least.** Give a flat sill as points.
- **A supplied surface cannot fold back on itself.** Cut a ring dike into pieces.
- **A data gap can hide a step.** A surface rupture is then treated as buried. Give the trace if you know it.
- **`invert` needs at least one map.** It cannot work from GNSS stations alone.
- **Opening works with the half-space, layered and DEM engines only**, and a DEM only with a homogeneous half-space.
- **A DEM run is slower.** With the DEM the synthetic rupture took about four times as long, and the dike more than twice.
- **Most tests use synthetic data**, and none has been run on RHEL 9. Check results on real data against independent
  information.

### Troubleshooting

| What you see | Likely cause | What to do |
|---|---|---|
| `requires a different Python` from pip | the system Python on RHEL 9 is 3.9 | use `python3.11` or conda |
| `unexpected keyword argument 'zarr_format'` on saving | xarray 2026.9 beside zarr 2 | `pip install "xarray<2026.9"` |
| slip with the wrong sense | sign of the data or look vectors | check `sign` and `look_convention` |
| `interior: False` | smoothing range too narrow | widen the range |
| `Observations were concatenated with normalize=...` | noise model with count weights | pass `normalize="none"` |
| `No blocks survive`, or `Only 0 blocks survive` | scene too small for the noise estimate | lower `min_distance` |
| `No step found in the data` | buried top, or trace too far off | check the trace; raise `half_width` |
| `Refusing to write an unconverged model` | the solver stopped early | raise `max_iter` or the smoothing weight |
| `the active-set solve was refused` | badly conditioned problem | a fallback solver ran; check the model |
| a script with `workers` above 1 fails to start | missing guard | add `if __name__ == "__main__":` |
| `invert` takes a dike for a fault, or the reverse | the data hardly tell them apart | set `source="shear"`, `"opening"` or `"mixed"` |
| a second fault is missing | the number of sources is not detected | give `n_sources`, or a trace or surface for each |
| points are far `from the fitted surface` | noisy or folded points, or two faults in one segment | check the mesh, or cut the points into segments |
| with `dem=`, a buried source under a volcano fits poorly | it cannot rise above the datum | set `datum=` to the summit’s height |
