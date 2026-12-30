# Trace and curved geometry from synthetic data

Needs no download. It makes two synthetic interferograms of oblique slip on a listric fault (80 degrees at the
surface, 40 degrees at 15 km) under a bent trace, with correlated and white noise, an offset and a ramp. It then

1. moves a rough sketch of the trace onto the step in the displacement (`refine_trace`),
2. finds how the dip goes down from that trace (`GeometryInversion`), and
3. prints the dip against the truth and draws `geometry.png` (the traces, dip against depth, and the slip),
   `comparison.png` (the input slip, the inverted slip and inverted minus true) and `model_3d.png` (the
   best-fit fault in perspective, with the input fault outlined).

    python run.py

To use it on your own data, replace `interferograms` with your grids (`slipsolve.readers.read_licsar`,
`read_offsets`, `LosGrid.from_grd`), and `sketch` with your mapped trace (`FaultTrace.from_file`). See the guide
page [Trace and dip from the data](../../docs/guide/unknown-geometry.md).
