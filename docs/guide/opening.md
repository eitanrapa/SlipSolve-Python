# Opening (tensile) mode

Dikes, sills and opening cracks move the two faces of a surface apart. Build the inversion with
`tensile=True` and every element (or node) gets an opening dislocation beside its strike slip and dip
slip.

```python
from slipsolve import SlipInversion

inversion = SlipInversion(mesh, obs, tensile=True, ramp="linear", basis="node")

# a dike: opening only, and no closing
model = inversion.solve(smoothing=0.3, strike=(0, 0), dip=(0, 0), opening=(0, 10))
print(model.max_opening, model.opening_volume)

# or a fault that may also have opened or closed as it slipped
model = inversion.solve(smoothing=0.3, opening=(-2, 2))
```

## Conventions

- **Opening is positive when the faces move apart**, and negative when they close. It is the
  component of the jump along the element's normal.
- The parameters are ordered `[strike-slip, dip-slip, opening, ramp]`, each block over every element
  or node.
- `opening=(low, high)` bounds it, in metres; the default is `(-10, 10)`. A third `polarity` flag does
  the same job: `polarity=(0, 0, 1)` forbids closing.
- `strike=(0, 0)` and `dip=(0, 0)` turn shear off, for a pure dike or sill.
- `ts_ratio` scales the smoothing of opening relative to `ss_ratio` and `ds_ratio`. It is an argument
  of `SlipInversion`, not of `solve`, so that the resolution and uncertainty tools see the same value.

## Results

| Attribute | Meaning |
|---|---|
| `model.opening` | opening of each basis function, metres |
| `model.element_opening` | opening per element, whatever the basis |
| `model.max_opening` | the opening of largest size, with its sign |
| `model.opening_volume` | \(\int \text{opening}\; dA\), m³; closing counts against it |

`moment`, `moment_magnitude`, `max_slip` and `slip_magnitude` are of the **shear** slip alone.
`plot_slip(model, "opening")` draws the opening.

## Which parts take it

`HalfSpaceTDE`, `LayeredTDE` and `TopographyTDE` compute opening. The wrappers around them (curvature,
rigidity contrast, 3-D heterogeneity, the elevation shift) do not, and `tensile=True` refuses them.
`DipSweep`, the production recipe and the time-dependent modes solve shear only.

The geometry of a dike is found the same way as a fault's, with
[`GeometryInversion`](unknown-geometry.md)`(..., tensile=True, shear=False)`:

```python
fit = GeometryInversion(trace, obs, max_depth=10e3, top_depth=1e3, tensile=True, shear=False).fit(
    solve_kwargs={"opening": (0, 10)})
```

The bound given to the final solve does not act during the geometry search, which leaves the sign of
the opening free.
