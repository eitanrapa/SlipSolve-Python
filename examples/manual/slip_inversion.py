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
