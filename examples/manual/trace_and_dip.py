# A script of the user manual, written by manual/build.py from manual/manual.md.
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

print(found.fraction_detected)  # share of the length with a step
print(found.offset, found.offset_std)  # shift at each station, m, positive to the left
print(found.step["asc"])  # jump across the trace in one track, metres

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
