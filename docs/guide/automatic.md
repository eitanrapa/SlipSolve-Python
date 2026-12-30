# The automatic workflow

[`invert`](../api/geometry-search.md#slipsolve.auto.invert) needs only the data. It finds where the
fault or dike is, then solves for its shape and for the slip or opening on it. Where you know more, say so: the
[trace](#what-invert-decides-and-how-to-override-it), the [surface itself](#faults-of-given-geometry), or
[how many sources](#several-faults-and-dikes) there are.

1. A trace you give is refined on the step in the data, where there is one.
2. Without one, the data are searched for a displacement discontinuity, and the trace is drawn
   along it ([Trace and dip from the data](unknown-geometry.md)).
3. With no discontinuity the source is buried. A Bayesian inversion finds the best single
   rectangle, and the distributed fit starts from it.

The last step is always [`GeometryInversion`](unknown-geometry.md): distributed slip and/or opening
on a fault that is curved only if the data require it.

```python
from slipsolve import invert

if __name__ == "__main__":
    result = invert({"asc": asc, "desc": desc}, verbose=True)   # full-resolution grids; trace= if you have one
    print(result.summary())
    result.model.save("model.slip.zip")                        # also result.mesh, result.trace, result.geometry
```

`result.route` is `"given"`, `"step"` or `"rectangle"`.

The script `examples/full_inversion/run.py` does all of this on synthetic data or on your grids, and writes the
model, the figures and tables of the slip, trace and dip. Among the figures, `model_3d.png`
(`slipsolve.plot.plot_model_3d`) shows the best-fit model in perspective; for synthetic data `comparison.png`
(`plot_comparison`) shows the input model, the inverted one and inverted minus true.

## What `invert` decides, and how to override it

| Choice | Default | Override |
| --- | --- | --- |
| Shear, opening or both | whichever the best rectangle favours; both only if that gains 5 in log likelihood and each is a tenth of the motion or more; on a trace, "both" is asked again (below) | `source="shear"`, `"opening"` or `"mixed"` |
| Sense of slip | each major component keeps the sense the rectangle found | `solve_kwargs={"polarity": (0, 0, 0)}` |
| Depth and element size | from the source | `max_depth=`, `edge_length=` |
| Room for slip to taper | the fault is 1.4 times as long and as wide as the best rectangle | `margin=` (0.4) |
| Geometry | searched for | `surfaces=` (points on each fault) |
| Number of sources | those given, else 1 | `n_sources=` |
| Quadtree sampling | from the noise, pixel and extent of each grid | `rms_min=`, `width_min=`, `width_max=` |
| Moving a given trace onto the step | if the moved trace fits better | `refine=False` |
| Curvature | only if the data require it | `fit_kwargs={"families": ()}` for a flat fault |

`geometry_kwargs` go to `GeometryInversion`, and override what `invert` chose.

Slip is held at zero at the ends and buried edges of the fault mesh, so the mesh is made larger than
the source that was found. A buried fault is `1 + margin` times as long and as wide as the best
rectangle, and at least as deep as its uncertainty allows. On a trace, the fault goes on past each
end by `margin / 2` of the trace's length (at least 2 km), down to `1 + margin` times the
rectangle's depth.

One rectangle can mislead about a traced fault, so two things are asked again of flat-dipping meshes
that follow the trace, by the evidence:

- **Depth.** A rectangle of uniform slip can stop well short of slip that dies out downward. So one
  mesh along the trace is taken 2.5 times as deep as the rectangle suggests, and the evidence is
  found with slip held at zero from each of its depth levels down in turn. The fault goes deeper
  than the rectangle's depth and margin only if that gains clearly (at least 5 in log evidence, and
  3 for every 100 samples, as curvature must), and then to the shallowest level that does about as
  well as any. `max_depth=` settles the depth instead.
- **Slip and opening.** A fault that bends can need some opening only because a rectangle is flat.
  Where the rectangle wants both, they are kept only if, along the trace, they gain 5 in log evidence
  and the smaller makes a fifth of the motion.

The mesh does not grow further than that if slip reaches its edge.

A given trace is moved onto the step in the data only if a fault along the moved trace fits the
data better than one along yours, each at the dip that suits it. The step places a trace only to a
fraction of a pixel, which is enough to make a good trace worse, and a rough trace makes a flat fault
fit badly enough to look curved. The summary says which was used.

## Faults of given geometry

`invert(..., surfaces=...)` takes points on a fault or dike and solves only for the slip or opening on it, linearly.
No geometry is searched for.

```python
result = invert(grids, surfaces="faults.txt", verbose=True)
```

`faults.txt` holds longitude, latitude and depth in km (positive down), in the GMT multi-segment form, one segment for
each fault or dike:

```
> main fault
-117.600  35.770   0.0
-117.530  35.705   0.0
-117.585  35.748   8.0
...
> intrusion dike top=1.5
...
```

A header gives a name and, if you like, a kind (`fault`, `dike`, `sill` or `mixed`; without one the data say),
`top=` and `bottom=` in km, and `smoothness=`. An `(n, 3)` array, a
[`PointSurface`](../api/geometry-search.md#slipsolve.supplied.PointSurface) or a list of them serves too.

- **The surface** through the points is smooth, as stiff as cross-validation on the points allows, so it may be curved,
  listric or bent. A steep one is the offset from a straight strike line as a function of distance along it and depth,
  a gentle one the depth over the map; neither can fold back on itself (cut a ring dike into pieces). Points along a
  single line fix no surface: give that line as `trace=`.
- **Its size** is that of the points. The top is carried up to the ground when the points come within 200 m of it (or
  5 % of their depth range). `margin=` extends it past the points.
- **The triangles** are set by what the data resolve there (from the model resolution matrix) and by the surface's
  curvature: small near the top and where the data are dense, growing with depth, 1500 at most. `edge_length=` sets
  the size instead, with finer triangles only where the surface bends.
- **Edges.** Slip is not forced to zero at the edges of a supplied surface unless the data agree: each edge is tested
  by the evidence, and held only where freeing it gains little (under 3 in log evidence).
- **Kind.** Slip, opening or both by the evidence; both only if that gains 5 and the smaller makes a fifth of the
  motion, since a surface a little off its place shows up as a little of the other kind.

The points' misfit to the surface is reported; points that do not lie near one smooth surface draw a warning.

## Several faults and dikes

```python
result = invert(grids, [trace_a, trace_b])          # two faults on their traces
result = invert(grids, surfaces="faults.txt")       # any number of given surfaces
result = invert(grids, n_sources=2)                 # two sources, found in the data
result = invert(grids, surfaces=main, n_sources=2)  # one given, and one more to find
```

With several traces, their faults are first solved together as vertical ones, so that each fault's search starts
from what the others leave. Sources not given are found one after another, each in what the ones before it leave
unexplained: a trace along a discontinuity, or else a buried rectangle. Each traced or found fault then gets its dip
and curvature as a single fault does, fitted to the data less what the others predict. At the end all the slip and
opening are solved for together, the kind of each is chosen again with the shapes known, and the smoothing is chosen
by the evidence (ABIC) rather than by cross-validation, which smooths far too much here. The result is a
[`JointResult`](../api/geometry-search.md#slipsolve.joint.JointResult): `result.faults` (each with its mesh, slip,
moment, volume, dip and depths) and `result.model`, whose mesh holds every fault as a separate sheet.

The number of sources is not found by itself: give it. Faults are separate sheets; slip does not carry from one to
another where they meet. The depth of each traced fault is judged on the data less what the others predict, so
with several faults depths are less certain than with one.

## With a DEM

`invert(..., dem="elevation.grd")` makes the ground the free surface
([`TopographyTDE`](elastic-models.md#a-dem-as-the-free-surface-boundary-elements)). A fault
found along a trace follows the ground. Depths, `max_depth` among them, are then below
`datum=`, an elevation: by default the median ground height along the trace or, for a buried
source, where the signal is. With `surfaces=` the default is sea level, and a surface that reaches
depth 0 follows the ground; points with negative depths are taken as depth 0, with a warning.
A buried source cannot rise above the datum, so under a volcano
set it to the summit's height. `topography_kwargs=` go to the engine (`element_size`,
`max_elements`, `nu`). The rectangle search, which only starts things off, moves each point's
surface to its own height instead. On two cores the examples take 4 to 8 minutes with a DEM and
2 to 4 without.

## A buried source: the best rectangle

[`RectangleInversion`](../api/geometry-search.md#slipsolve.rectangle.RectangleInversion) finds the
one rectangle with uniform slip or opening that best explains the data, and how well each of its
numbers is known. `invert` runs it when the data show no step.

```python
from slipsolve import LocalFrame, Observations, RectangleInversion

frame = LocalFrame(lon0, lat0)             # a point near the source
obs = Observations.concat(
    [Observations.from_los(grid, name=name, frame=frame, rms_min=0.008, width_min=1e3, width_max=5e3)
     for name, grid in (("asc", asc), ("desc", desc))], normalize="none")   # no trace

rect = RectangleInversion(obs).fit()
print(rect.summary())
rect.quantile("depth", [0.025, 0.975])     # posterior range of the centre's depth, m
rect.samples["dip"]                        # every posterior draw
rect.trace()                               # the up-dip projection, a FaultTrace
```

The centre, length, width, strike and dip are sampled by tempered sequential Monte Carlo. Slip,
opening and ramps enter linearly and are solved for each draw. By default the noise model is
estimated from the residuals of the best rectangle, so it includes what one rectangle cannot
explain. The ranges hold for that noise model and the assumption of one uniform rectangle; real
uncertainties are larger.

## Limits

- A rectangle is one source: give `n_sources=` for more.
- A gap in the data can hide a step, and a surface rupture is then treated as buried. Give the
  trace if you know it.
- Peak slip or opening depends on the smoothing; moment and volume are better constrained.
