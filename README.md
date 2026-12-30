# slipsolve-python

Geodetic slip inversion on triangular fault meshes. Given gridded InSAR
line-of-sight displacement, pixel offsets and GNSS, a mapped fault trace and a model
of its dip, `slipsolve` solves a bounded, regularized least-squares problem for the
slip on a vertical, dipping or curved fault, with Green's functions for a
homogeneous half-space, a layered crust or a 3-D heterogeneous one. It is a Python
translation of, and extension to, the MATLAB package
[SlipSolve-Curve](https://github.com/x3zou/SlipSolve-Curve).

For academic use, please cite: 
Rapaport Bruck E. and Fialko Y., 2026. Fast and accurate resolution-driven slip inversion
on curved fault meshes in heterogeneous elastic media, *In Prep*.

**Documentation: <https://eitanrapa.github.io/SlipSolve-Python/>**, and a
[user manual](docs/SlipSolve-manual.pdf) (PDF).

## Features

- Faults built from a surface trace: vertical, a dip per segment, a digitised bottom
  edge or a fitted surface; slip per element or per node; graded or unstructured meshes.
- Triangular dislocations (Nikkhoo & Walter 2015), layered Green's functions from the
  package's own wavenumber-domain tables, 3-D heterogeneity on voxels, rigidity
  contrasts across the fault, topography (a DEM as a boundary-element free surface, or the
  elevation shift), and Earth's curvature and gravity as a correction for the far field.
- Quadtree sampling of LOS grids, driven by the data, a model's prediction or model
  resolution; pixel offsets and GNSS as further tracks; correlated noise models.
- Smoothing, zero-slip edges, bounds and slip polarity, and per-track ramps solved
  jointly with the slip.
- The smoothing weight chosen by effective rank, blocked cross-validation, GCV or the
  L-curve; resolution, posterior covariance and checkerboard calibration.
- Per-segment dip sweeps scored by the marginal likelihood, with bootstrap intervals.
- The surface trace found or refined from the displacement step, and the fault's dip field found by
  a non-linear inversion that adds curvature only as far as the data require it.
- Opening (tensile) dislocations for dikes and sills, alone or beside shear slip.
- Faults and dikes given as points, meshed by what the data resolve; several faults inverted together.
- Postseismic and interseismic modes: slip that changes with time from dated series
  (`TimeDependentInversion`), rigid blocks plus back-slip with coupling bounds from velocities
  (`InterseismicInversion`), and signals beside the slip: viscoelastic relaxation of a layered crust
  (`RelaxationTables`) and the far field of a regional block model (`RegionalModel`).

## Install

```bash
pip install "slipsolve-python @ git+https://github.com/eitanrapa/SlipSolve-Python.git"
```

or, with every optional dependency, `conda env create -f environment.yml` and
`pip install -e .` in the clone. Extras: `[dev]` (tests) and `[docs]` (this
documentation). The import name is `slipsolve`.

## Example

```python
from slipsolve import FaultMesh, FaultTrace, LosGrid, Observations, SlipInversion

trace = FaultTrace.from_file("fault.kml")
frame = trace.local_frame()                      # one local frame for every object
mesh = FaultMesh.vertical(trace, frame, max_depth=20e3, edge_length=3e3)

asc = LosGrid.from_grd("los_asc.grd", "look_e.grd", "look_n.grd", "look_u.grd")
obs = Observations.from_los(asc, name="asc", frame=frame, trace=trace,
                            rms_min=0.006, width_min=1e3, exclude_within=2e3)

inversion = SlipInversion(mesh, obs, ramp="linear")
model = inversion.solve(smoothing=0.3, polarity=(-1, 0, 0))   # right-lateral
print(model.moment_magnitude, model.variance_reduction)
model.save("model.slip.zip")
```

Positive strike-slip is left-lateral, LOS is positive toward the sensor and look
vectors point from the ground to the sensor; see the
[conventions](https://eitanrapa.github.io/SlipSolve-Python/guide/conventions/). The
[getting-started page](https://eitanrapa.github.io/SlipSolve-Python/getting-started/)
has a complete synthetic example that runs as it is.

With nothing but the data, `invert` (experimental) finds the fault or dike: along the displacement discontinuity,
or, if there is none, as the best buried rectangle of a Bayesian inversion, which then serves as the
prior for distributed slip and/or opening on a fault curved only if the data require it
([guide](https://eitanrapa.github.io/SlipSolve-Python/guide/automatic/)):

```python
from slipsolve import invert

result = invert({"asc": asc, "desc": desc}, verbose=True)     # full-resolution grids
print(result.summary())
```

Faults and dikes of known geometry can be given as points on them: they are meshed, finely where the data resolve detail,
and only the slip or opening is solved for. Several faults are solved for together, given as surfaces or traces, or
found in the data:

```python
invert(grids, surfaces="faults.txt")        # lon lat depth_km, one segment for each fault or dike
invert(grids, [trace_a, trace_b])
invert(grids, n_sources=2)
```

[`examples/full_inversion`](examples/full_inversion/) is a script that does this on synthetic data or on your grids and
writes the model and figures.

When the trace or the dip is not well known, find them from the data
([guide](https://eitanrapa.github.io/SlipSolve-Python/guide/unknown-geometry/)):

```python
from slipsolve import GeometryInversion, refine_trace

trace = refine_trace([asc, desc], mapped_trace).trace         # onto the displacement step
obs = Observations.from_los(asc, name="asc", frame=frame, trace=trace, exclude_within=1.5e3)
fit = GeometryInversion(trace, obs, max_depth=18e3, ramp="linear").fit()
print(fit.summary())                                          # curved only if the data require it
```

[`examples/synthetic_geometry`](examples/synthetic_geometry/) runs this on synthetic data, with no
download, and compares the result with the truth. For dikes and sills, `SlipInversion(..., tensile=True)`
solves for opening.

## Examples on real data

[`examples/`](examples/) solves three recent earthquakes end to end from public data with the production recipe
(`slipsolve.production`). Each folder downloads its data, runs the inversion, and describes the model and what the
run should give.

## Credits and licence

slipsolve is a Python translation of, and extension to,
[SlipSolve-Curve](https://github.com/x3zou/SlipSolve-Curve) by Xiaoyu Zou (MATLAB,
MIT), which is itself descended from
[SlipSolve](https://github.com/ZeyuJin/geodetic_inversion) by Zeyu Jin. It is neither
of those; the `-python` in the distribution name says which one you are installing.

Yuri Fialko added the automatic workflow (`invert`), the search for a fault's trace and dip in the data, terrain as a
boundary-element free surface, opening dislocations, and the compiled and threaded kernels.

MIT. See [`LICENSE`](LICENSE), which retains Xiaoyu Zou's original copyright notice as
that licence requires.
