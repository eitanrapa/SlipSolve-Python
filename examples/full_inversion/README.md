# The full inversion

From displacement grids to a fault or dike model with `slipsolve.invert`: the trace (yours, or found on the step in
the data), a Bayesian rectangle where there is no step, then distributed slip and/or opening on a fault that is curved
only if the data require it. It needs no download.

    python run.py                    # synthetic: an earthquake on a buried fault
    python run.py --demo rupture     # synthetic: an earthquake that breaks the surface
    python run.py --demo dike        # synthetic: a buried dike
    python run.py --demo rupture --topography    # synthetic: the same under mountains, with a DEM
    python run.py --demo two         # synthetic: an earthquake and a dike, both found in the data
    python run.py --demo points      # synthetic: the same two given as points; only the slip is solved for

The points demo takes about two minutes on two cores. The rupture takes the shortest of the other routes; the buried
sources also run the Bayesian search, and take longer (minutes to tens of minutes). Each synthetic run ends by comparing
its answer with what it was made from.

It needs the slipsolve of this repository: `pip install -e .` in its top folder.

## Your data

One `--track` for each interferogram or offset map: a name, the displacement, and the east, north and up components of
the look vector from the ground to the satellite.

    python run.py --track asc  asc_los.grd  asc_e.grd  asc_n.grd  asc_u.grd \
                  --track desc desc_los.grd desc_e.grd desc_n.grd desc_u.grd \
                  --units mm --out results

- Grids are GMT `.grd` or netCDF, in lon/lat or metres, or GeoTIFF. Give them at full resolution; the sampling is done
  for you.
- Check `--units` (`m` by default, `cm`, `mm`) and `--sign` (`1` if positive toward the satellite, `-1` if away). A
  wrong sign flips the slip.
- `--trace fault.kml` (or a text file of lon lat) if you know where the fault is; repeat it for several faults. Without
  it the trace is found from the data.
- `--surfaces faults.txt` if you know the geometry: `lon lat depth_km` points on each fault or dike, one `> name` segment
  each (`> main fault`, `> north dike`). No geometry is searched for.
- `--sources 2` for how many faults and dikes there are, those of `--trace` and `--surfaces` among them. The number is not
  detected.
- `--source opening` for a dike or sill, `shear` for a fault; `auto` (default) lets the data say.
- `--dem elevation.grd` to take the ground itself as the free surface (metres, positive up, covering the data and
  some 20 km beyond). Depths are then measured from `--datum`, an elevation in metres; by default that of the ground
  where the signal is, or sea level with `--surfaces`. A buried source cannot rise above the datum: under a volcano, set
  it to the summit's height.
- `--max-depth 20` (km), `--margin 0.4` (how much longer and wider than the source the fault is made), `--flat` (no
  curvature, quicker), `--particles 300` (quicker search for a buried source). `python run.py --help` lists them all.

## What it writes

| file | what |
| --- | --- |
| `summary.txt` | the route taken and what was found |
| `slip.png`, `opening.png` | slip and opening, a panel for each fault that has it |
| `fit_<track>.png` | data, model and residual of each track |
| `model_3d.png` | the best-fit model in perspective; in a synthetic case with the input faults outlined |
| `comparison.png` | synthetic cases only: the input model, the inverted one and inverted minus true |
| `slip_elements.txt` | one row per triangle: position, strike, dip, strike slip, dip slip, (opening), (fault) |
| `trace.txt` | lon lat of the model's fault at the surface: longer than the rupture (`--margin`); a buried fault is carried up to the surface |
| `trace_step.txt` | the trace found on the step in the data; or yours, moved onto it if that fits better (only when there is one) |
| `dip.txt` | dip and its standard deviation along strike and with depth |
| `model.slip.zip` | the model, for `slipsolve.SlipModel.load` |

With several faults, `trace-<name>.txt` and `dip-<name>.txt` are written for each fault that has them.

Station data (GNSS) can be fitted with the grids through `invert`'s `points=`; see
[The automatic workflow](../../docs/guide/automatic.md).
