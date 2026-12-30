# The automatic workflow

[`invert`](../api/geometry-search.md#slipsolve.auto.invert) needs only the data. It finds where the
fault or dike is, then solves for its shape and for the slip or opening on it. Where you know more, say so: the
[trace](#what-invert-decides-and-how-to-override-it), the [surface itself](#faults-of-given-geometry), or
[how many sources](#several-faults-and-dikes) there are.

**This mode is experimental.** It has been tried on some fifty simulated sources, four earthquakes and one magma
intrusion. Check the trace and the dip it found before you use the slip, and read the [limits](#limits).

1. A trace you give is refined on the step in the data, where there is one.
2. Without one, the data are searched for displacement discontinuities, and the trace is drawn
   along the one with the most motion across it ([Trace and dip from the data](unknown-geometry.md)).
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
| Shear, opening or both | whichever the best rectangle favours; both only if that gains 5 in log likelihood, and 3 for every 100 samples, and each is a tenth of the motion or more; on a trace, "both" is asked again (below) | `source="shear"`, `"opening"` or `"mixed"` |
| Sense of slip | each major component keeps the sense the rectangle found | `solve_kwargs={"polarity": (0, 0, 0)}` |
| Depth and element size | from the source | `max_depth=`, `edge_length=` |
| Room for slip to taper | the fault is 1.4 times as long and as wide as the best rectangle | `margin=` (0.4) |
| Geometry | searched for | `surfaces=` (points on each fault) |
| Number of sources | those given, else 1 | `n_sources=` |
| Quadtree sampling | from the noise, pixel and extent of each grid | `rms_min=`, `width_min=`, `width_max=` |
| Moving a given trace onto the step | if the moved trace fits better | `refine=False` |
| Curvature | only if the data require it | `fit_kwargs={"families": ()}` for a flat fault |

`geometry_kwargs` go to `GeometryInversion`, and override what `invert` chose.

For a layered crust give `geometry_kwargs={"engine": LayeredTDE(tables)}`. The distributed fit then uses it; the
rectangle search stays in a uniform half-space. The magnitude in the summary takes a rigidity of 30 GPa all the same:
`result.model.moment(crust)`, with the [`VelocityModel`](elastic-models.md#rigidity-in-the-moment) of the tables, uses the crust's own.

Slip is held at zero at the ends and buried edges of the fault mesh, so the mesh is made larger than
the source that was found. A buried fault is `1 + margin` times as long and as wide as the best
rectangle, and at least as deep as its uncertainty allows. On a trace, the fault goes on past each
end by `margin / 2` of the trace's length (at least 2 km), down to `1 + margin` times the
rectangle's depth.

One rectangle can mislead about a traced fault, so two things are asked again of flat-dipping meshes
that follow the trace, by the evidence:

- **Depth.** A rectangle of uniform slip can stop well short of slip that dies out downward. So one
  mesh along the trace is taken 2.5 times as deep as the rectangle suggests, at the dip that suits
  the trace (looked for from the rectangle's, which is far out where a trace bends), and the evidence
  is found with slip held at zero from each of its depth levels down in turn. The fault goes deeper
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

A trace that comes from the data, drawn there or moved onto the step, is taken as known to about 250 m, and the fault
may move with it (`geometry_kwargs=dict(trace_sigma=...)`). Held to such a trace, a flat fault bends to make up for its
errors, so a bend must gain more there: 8 in log evidence for every 100 samples, not 3. The summary says how far the
fault lies from the trace. With `dem=` it stays on it, as the ground's elements are built to it; the bend's gain is
asked all the same.

## With GNSS stations

`invert(grids, points=stations)` fits stations together with the grids; the rows come from
[`gnss_points` or `Observations.from_points`](observations.md), in the frame you pass. Every row is weighted by its own
error. What the model still leaves at the stations beyond their errors is estimated once and added to all of them, so
that a few precise stations close to the fault do not decide its shape. The grids are needed: they show where the source
is.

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

Faults that break the surface are found first, all of them by the discontinuities in the data themselves. What is then
still missing of `n_sources` is found one after another, each in what the ones before it leave unexplained: a trace
along a discontinuity, or else a buried rectangle. Of two buried sources, the first one found makes up for the other:
where each is, and whether it slips or opens, can come out wrong. So they are then searched for all at once: every pair
of thousands of rectangles is tried, in every combination of slip and opening, and the new set is kept if it leaves less
in the data with the slip free to vary. That takes a few minutes. With several traces, the dips to start from are chosen together, from
a coarse grid. Each line found in the data is then drawn again without the motion of the other faults, which can hide
part of it. Each traced or found fault gets its dip as a single fault does, with the slip on the others left free, so
that their errors are not explained by its shape, and only when all the dips are known is each asked whether it bends.
A new shape with which all of them together fit clearly worse than before is not taken.
At the end all the slip and opening are solved for together, the kind of each is chosen again with the shapes known,
and the smoothing is cross-validated, as for one fault: the evidence (ABIC) can choose far too little of it on real
data. The result is a
[`JointResult`](../api/geometry-search.md#slipsolve.joint.JointResult): `result.faults` (each with its mesh, slip,
moment, volume, dip and depths) and `result.model`, whose mesh holds every fault as a separate sheet.

The number of sources is not found by itself: give it. If you did not, and the data, or what the one fault leaves in
them, have a step along another line, `result.another` holds that line and the summary says where it is. Faults are
separate sheets; slip does not carry from one to another where they meet. With several faults depths are less certain
than with one, and the data may not settle the dip of the weaker one at all: the summary then says which dips fit about
as well.

## What the summary warns of

| It says | What to do |
| --- | --- |
| The distributed fit leaves more in the data than the rectangle it started from, or the rectangles | The fault is not where the source is: check the trace on the data, or give the geometry. Or there is more than one source: `n_sources=2`. A magma body that empties into a dike is a second one |
| The dip reaches the end of the range searched | Do not trust the geometry: give it, or `dip_bounds=` or a noise model in `geometry_kwargs` |
| The data do not settle the dip | Give the dip if something else shows it; the slip changes little between those named |
| There may be another fault | `n_sources=2`, or both traces |
| One map has a step that is the same all along, and no other map shows it | An error of the unwrapping, most likely, so it was not taken for a fault. Correct that map or mask the part. If it is a fault, give its trace |
| The data do not settle which of the buried sources slip and which open | Give `source=`, one kind for each, if something else shows it: a crack beside a body that empties, for example, is `source=["opening", "opening"]` |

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
- The error printed for a dip is the noise's alone, and too small. In tests on 16 flat faults the dips found were off by
  1 degree in the middle and 6.5 at most, where 0.5 and 2 were printed.
- A mildly bent fault can come out flat: "flat" means that the data do not ask for a bend.
- A source found in the data dips by about 10 degrees at least. Give a flat sill as [points](#faults-of-given-geometry).
- Of two buried sources the weaker one is only roughly placed, and its size depends most on the smoothing.
