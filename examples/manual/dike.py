# A script of the user manual, written by manual/build.py from manual/manual.md.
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

mesh = FaultMesh.curved(trace, frame, uniform_dip=88, top_depth=500,
                        max_depth=8e3, edge_length=1.5e3)
inversion = SlipInversion(mesh, obs, tensile=True, ramp="linear",
                          basis="node")
model = inversion.solve(smoothing=0.3, strike=(0, 0), dip=(0, 0),
                        opening=(0, 10))
print(model)
print(model.max_opening, model.opening_volume)

from slipsolve import GeometryInversion, RectangleInversion

samples = Observations.concat(parts, normalize="none")
flat = RectangleInversion(samples, source="opening", particles=0).fit()
fit = GeometryInversion(trace, samples, max_depth=8e3, top_depth=500.0, edge_length=3e3,
                        ramp="linear", tensile=True, shear=False,
                        reference=flat.predict(samples)).fit(
    slip_edge_length=1.5e3, solve_kwargs={"opening": (0, 10)})
print(fit.summary())
