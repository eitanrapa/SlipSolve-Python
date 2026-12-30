# Trace and dip from the data

Most of `slipsolve` takes the fault's geometry as given. Two tools find it instead:

- [`refine_trace`](../api/geometry-search.md#slipsolve.discontinuity.refine_trace) and
  [`find_trace`](../api/geometry-search.md#slipsolve.discontinuity.find_trace) put the surface
  trace of a fault or dike on the step in the displacement data;
- [`GeometryInversion`](../api/geometry-search.md#slipsolve.geometry.GeometryInversion) finds how
  the fault goes down from that trace, as a curved surface that is no rougher than the data require.

```python
from slipsolve import FaultTrace, GeometryInversion, Observations, refine_trace

mapped = FaultTrace.from_file("sketch.kml")
frame = mapped.local_frame()

found = refine_trace({"asc": asc, "desc": desc}, mapped, frame)     # full-resolution grids
print(found.summary())
trace = found.trace

obs = Observations.concat([
    Observations.from_los(grid, name=name, frame=frame, trace=trace,
                          rms_min=0.006, width_min=2e3, exclude_within=1.5e3)
    for name, grid in (("asc", asc), ("desc", desc))])

fit = GeometryInversion(trace, obs, max_depth=18e3, edge_length=5e3, ramp="linear").fit(verbose=True)
print(fit.summary())
fit.model            # the slip on the fitted fault (a SlipModel)
fit.dip()            # the dip field, degrees
```

`examples/synthetic_geometry` runs the whole chain on synthetic data.

## The trace

A fault that breaks the surface offsets the displacement field across its trace, and so does a
dike that reaches it. At stations a kilometre apart along the given trace, each grid is profiled
across strike. At each candidate position every track is fitted with its own straight line on each
side. A station counts only if the data call for a sharp jump: at least `threshold` (5) standard
errors, and a better fit than a kink without a jump, than a smooth curve, and than the same step
blurred as a buried source blurs it. The accepted positions, which must agree with their neighbours,
are joined by a smooth correction to the given trace.

So the trace **moves only where the data show a step**. It is kept where they show none: along a
blind section, a dike or fault whose top is more than a few hundred metres down, a decorrelated
gap, or an offset below the noise. `found.detected` and `found.offset_std` say which is which.

The step positions scatter by something like half a pixel. A given trace that they agree with to
within that is returned unchanged (`found.kept`): it is moved only if the data gain 3 in log
evidence by a smooth correction to it (`min_gain`; 0 moves it in any case).

| Argument | Meaning |
|---|---|
| `half_width` | how far each side of the trace the profiles reach (4 km); the given trace should be within half of this of the true one |
| `station_spacing` | distance between profiles (1 km) |
| `bin_width` | across-strike resolution; a pixel by default |
| `min_step` | ignore jumps smaller than this, in metres |
| `position_sigma` | how far the true trace may be from the given one (`half_width / 4`) |
| `correlation_length` | how far along strike a correction carries (two stations); longer is smoother |

The result is a [`TraceFit`](../api/geometry-search.md#slipsolve.discontinuity.TraceFit): the
refined `trace`, the `initial` one, the offset between them and its standard deviation at each
station, and each track's jump there (`step`). Give the grids at full resolution, not quadtree
samples. The ends of the trace are kept: `refine_trace` does not lengthen a fault.

`find_trace(grids, frame)` needs no sketch: it follows the strongest displacement gradients, extends
the line past both ends for as long as it finds steps, and refines it. It draws one through-going
trace. For a segmented rupture, or a step not much above the noise, sketch a line by hand and give it
to `refine_trace`. In either case, look at the result on the data before using it.

A decorrelated strip or a phase-unwrapping error along the fault can look like a step or hide one.
Mask those first.

## The dip

With the trace fixed, the unknown is the **dip field** `dip(s, depth)`: how the dip varies along
strike and with depth. It is a natural cubic spline on a few knots. At a given geometry the slip is
linear in the data, so slip and ramp are integrated out, which leaves the marginal likelihood of the
geometry ([`GeometryEvidence`](../api/geometry-search.md#slipsolve.evidence.GeometryEvidence)); no
smoothing weight has to be chosen before geometries are compared.

**Smoothness.** A Gaussian prior acts on the gradient of the dip, never on the dip itself. Its size,
`tau`, is the dip change in degrees (one standard deviation) expected over one down-dip width.

**Curvature only if the data require it.** The search fits a uniform dip first, then faults that
curve only down dip (`"listric"`), only along strike (`"along-strike"`) or both, each over a ladder
of `tau`. The uniform dip is kept unless the best curved fault beats it by 5 in natural-log evidence
*and* by 3 per 100 data samples. If it does, the smoothest curved fault within 5 of the best is chosen.
The second condition is there because the evidence alone trusts the model more than it deserves: the
slip is piecewise linear and the crust idealised, and those errors can be "explained" by a little
curvature.

**The trace is honoured, and smoothness grows with depth**, as resolution falls:

- the top of the fault is the trace itself, on elements `top_edge_length` long;
- each deeper level follows the trace smoothed more (`trace_smoothing`: at depth `z`, bends shorter
  than about `2z` are damped), on elements growing to `edge_length`;
- the prior on dip variation stiffens with depth (`depth_smoothing`: by a factor of 2 at the bottom).

| Argument | Meaning |
|---|---|
| `max_depth`, `top_depth` | the depth range, fixed during the search |
| `edge_length`, `top_edge_length`, `down_dip_levels` | the mesh used for the search |
| `engine` | `HalfSpaceTDE()` (default) or a `LayeredTDE` |
| `ramp` | per-track ramps, as for [`SlipInversion`](inversion.md#ramps-and-offsets) |
| `covariance` | the noise: `"auto"` (default) estimates a correlated model per track from the residuals; or give your own; `None` takes it as independent |
| `trace_smoothing`, `depth_smoothing` | how fast smoothness grows with depth |
| `knots` | `(along strike, in depth)` knots of the dip field |
| `shear`, `tensile` | which dislocations are solved for; see [Opening](opening.md) |
| `shift_sigma` | lets the whole fault move sideways from the trace, for a blind fault |
| `tilt_sigma`, `bend` | with `shift_sigma`, let the strike differ from the trace's, and the fault bend in map view |
| `dip_prior` | `(mean, sd)` of the average dip, degrees |
| `pivot` | `(depth, dip)` about which the dip turns a blind fault |
| `reference` | a flat source's displacements (`RectangleFit.predict(obs)`); curvature must then explain what it misses |
| `workers` | by default threads; above 1, processes for the Green's functions, and the script then needs `if __name__ == "__main__":` |

`fit()` takes `required_gain` (to ask more or less of curvature), `families`, `taus`, `initial_dip`,
`solve_kwargs` for the final slip solve (`polarity`, `strike`, `dip`, `smoothing`), and
`slip_edge_length` / `slip_depths` for a finer mesh for the final slip model. The final smoothing is
cross-validated when a noise model weights the data, and otherwise the one the evidence favours.

### The result

A [`GeometryFit`](../api/geometry-search.md#slipsolve.geometry.GeometryFit):

| Attribute | Meaning |
|---|---|
| `curved`, `family` | whether the data required the dip to vary, and how |
| `dip(s, depth)`, `dip_std(s, depth)` | the dip and its standard deviation, degrees |
| `planar_dip`, `planar_dip_std` | the best uniform dip |
| `gain`, `best_curved_gain` | log evidence over the uniform dip |
| `candidates` | every fitted geometry with its evidence and curvature |
| `covariance` | the noise model used |
| `mesh`, `inversion`, `model` | the fitted fault and the slip on it |
| `mesh_at(edge_length=...)` | the same surface meshed at any resolution |

Dips are measured as in [Conventions](conventions.md#dip-and-strike): below 90 the fault dips toward
the trace's left, above 90 toward its right. Plot the model with
`slipsolve.plot.plot_slip` and `plot_slip_3d`.

### What to trust

- Resolution falls with depth. In synthetic tests with a few millimetres of noise, the dip was
  recovered to a few degrees or better over most of the slipping area, but it was off by more than
  10 degrees near the bottom of one fault that curved both down dip and along strike.
- `dip_std` is conditional on the noise model, the mesh, the slip prior and the chosen family.
  Errors in those can move the dip by more than it says.
- Where there is little slip there is little information on the dip, and the smoothness prior fills
  it in. Read the dip field together with the slip.
- "A varying dip is not required" means that the data cannot tell, not that the fault is planar.
- The depth range is not solved for. Choose `max_depth` below the deepest slip, and try another.
- Each family is searched from the best uniform dip. A geometry far from any uniform dip can be
  missed; `initial_dip` and `verbose=True` help to check.
- A blind fault's trace cannot be refined from a step. [`invert`](automatic.md) starts it from the
  best rectangle; or give the up-dip projection with `top_depth` and `shift_sigma`.

To compare a few geometries of your own choosing instead, see [Dip sweeps](dip-sweeps.md).
