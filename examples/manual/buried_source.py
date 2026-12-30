# A script of the user manual, written by manual/build.py from manual/manual.md.
from slipsolve import LocalFrame, LosGrid, Observations, RectangleInversion

def scene(name, direction):
    return LosGrid.from_grd(f"{name}_los.grd", f"{name}_e.grd", f"{name}_n.grd",
                            f"{name}_u.grd", units="m", sign=1,
                            direction=direction, look_direction="right")

grids = {"asc": scene("asc", "ascending"), "desc": scene("desc", "descending")}
frame = LocalFrame(40.0, 12.0)  # longitude, latitude near the source
obs = Observations.concat(
    [Observations.from_los(grid, name=name, frame=frame, rms_min=0.008, width_min=1e3,
                           width_max=5e3)
     for name, grid in grids.items()], normalize="none")

rect = RectangleInversion(obs).fit()
print(rect.summary())
print(rect.quantile("depth", [0.025, 0.975]))  # range of the centre's depth, m
dips = rect.samples["dip"]  # every posterior draw
trace = rect.trace()  # the up-dip projection, a FaultTrace
