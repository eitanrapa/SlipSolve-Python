# A script of the user manual, written by manual/build.py from manual/manual.md.
from slipsolve import FaultTrace, LosGrid, invert

def scene(name, direction):
    return LosGrid.from_grd(f"{name}_los.grd", f"{name}_e.grd", f"{name}_n.grd",
                            f"{name}_u.grd", units="m", sign=1,
                            direction=direction, look_direction="right")

if __name__ == "__main__":
    grids = {"asc": scene("asc", "ascending"),
             "desc": scene("desc", "descending")}
    # if you have a trace, add trace=FaultTrace.from_file("fault.txt")
    result = invert(grids, verbose=True)
    print(result.summary())
    result.model.save("auto.slip.zip")
    result.model.to_text("auto_slip_model.txt")
    # also: result.mesh, result.trace, result.geometry
