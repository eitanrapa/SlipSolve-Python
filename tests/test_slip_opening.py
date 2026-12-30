"""Opening in the interseismic mode: what holds the blocks' motion across a steep fault.

Two blocks closing on a locked upright fault have a closed form, so the size, the shape and the sign are tested
against it. The rest is what a user would notice: no step in velocity across a locked fault, and block rates that
come back.
"""

import warnings

import numpy as np
import pytest

from slipsolve import (EulerPole, FaultMesh, FaultTrace, HalfSpaceTDE, InterseismicInversion, InterseismicModel, Observations,
                       gnss_observations, monte_carlo)
from slipsolve.interseismic import _axes_at
from slipsolve.inversion import assemble_design, regularization_blocks

_MM = 1e-3
_CLOSING = 4.0 * _MM        # m/yr: how fast the two blocks close
_SIDEWAYS = 20.0 * _MM      # right-lateral
_DEEP = 18e3


def _tilt(degrees):
    """Moves a fault north with depth, so that it dips `degrees` to the north."""
    return lambda s, z: -z / np.tan(np.radians(degrees))


def _sway(s, z):
    """Upright on the whole, its patches leaning up to 20 degrees either way."""
    return z * np.tan(np.radians(20.0)) * np.sin(2 * np.pi * s / 40e3)


def _fault(cross=None, edge=4.5e3):
    """An east-running fault, moved north by `cross(s, z)`: `(trace, mesh)`."""
    trace = FaultTrace(np.array([-120.8, -119.2]), np.array([36.0, 36.0]), name="ew")
    frame = trace.local_frame()
    flat = FaultMesh.vertical(trace, frame, max_depth=_DEEP, edge_length=edge)
    nodes = flat.nodes.copy()
    if cross is not None:
        nodes[:, 1] += cross(flat.params[:, 0], flat.params[:, 1])
    return trace, FaultMesh(nodes, flat.triangles, flat.params, frame=frame, attrs=flat.attrs)


def _rows(trace, mesh, x, y, heights=None, **kwargs):
    """Three-component rows at `(x, y)`, and which side of the trace each is on."""
    zero = np.zeros(np.size(x))
    if heights is not None:
        kwargs.update(elevation=np.broadcast_to(heights, zero.shape), datum=0.0)
    obs = gnss_observations(*mesh.frame.to_lonlat(x, y), zero, zero, zero, 1e-3, 1e-3, 3e-3, mesh.frame, **kwargs)
    left = trace.side(obs.ds["x"].values, obs.ds["y"].values, mesh.frame) > 0
    return obs, np.where(left, "north", "south")


def _far_rows(trace, mesh, **kwargs):
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-90e3, 90e3, 7), [-80e3, -50e3, 50e3, 80e3]))
    return _rows(trace, mesh, x, y, **kwargs)


def _poles(frame, sideways=_SIDEWAYS, closing=_CLOSING):
    """The north block moving east and south, the south one still."""
    east, north, _ = _axes_at([frame.origin_lon, frame.origin_lat])
    return {"north": EulerPole(sideways * east - closing * north), "south": EulerPole(0.0 * north)}


def _rigid(inv, poles):
    """The rows' velocities under the blocks' rotations alone."""
    ds = inv.obs.ds
    lon, lat = inv.obs.frame.to_lonlat(ds["x"].values, ds["y"].values)
    out = np.zeros(inv.obs.n)
    for name, pole in poles.items():
        rows = inv.blocks == name
        out[rows] = sum(v[rows] * ds[f"look_{c}"].values[rows] for v, c in zip(pole.velocity(lon, lat), "enu"))
    return out


def _with_data(inv, data, **kwargs):
    obs = Observations(inv.obs.ds.assign(los=("obs", np.asarray(data, dtype=float))))
    return InterseismicInversion(inv.mesh, obs, blocks=inv.blocks, faults=("north", "south"), **kwargs)


def _locked(inv, poles):
    """The back-slip of a fault locked everywhere, as a parameter vector."""
    return -np.concatenate(inv.long_term_slip(poles))


# -- the closed form --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lift", [False, True])
def test_closing_blocks_on_a_locked_upright_fault_are_the_closed_form(lift):
    """`-(c / pi) (atan u - u / (1 + u^2))` across and `(c / pi) / (1 + u^2)` up, `u = y / D`: no step at the trace."""
    trace = FaultTrace(np.array([-132.0, -108.0]), np.array([36.0, 36.0]), name="long")   # so mid-length is 2-D
    frame = trace.local_frame()
    depth = 15e3
    mesh = FaultMesh.vertical(trace, frame, max_depth=depth, edge_length=15e3)
    y = np.array([-60e3, -20e3, -5e3, -1e3, 1e3, 5e3, 20e3, 60e3])
    y0 = np.interp(0.0, *trace.to_local(frame))
    u = y / depth
    axis = _axes_at([frame.origin_lon, frame.origin_lat])[1]
    poles = {"north": EulerPole(-axis * _CLOSING / 2), "south": EulerPole(axis * _CLOSING / 2)}
    expected = {(0.0, 1.0, 0.0): -_CLOSING / np.pi * (np.arctan(u) - u / (1 + u ** 2)),
                (0.0, 0.0, 1.0): _CLOSING / np.pi / (1 + u ** 2) * lift}
    for look, want in expected.items():
        obs = Observations.from_points(np.full(y.size, 3e3), y0 + y, np.zeros(y.size), look, 1e-3, name="n", frame=frame, epsg=None)
        blocks = np.where(y > 0, "north", "south")
        inv = InterseismicInversion(mesh, obs, blocks=blocks, faults=("north", "south"), frame_looks=False, lift=lift)
        assert inv.opens.all()
        middle = np.abs(mesh.params[:, 0] - mesh.params[:, 0].mean()) < 300e3
        assert np.allclose(inv.long_term_slip(poles)[1][middle], -_CLOSING, rtol=2e-3), "closing: negative"
        rigid = -np.sign(y) * _CLOSING / 2 * look[1]
        assert np.abs(rigid + inv.g @ _locked(inv, poles) - want).max() < 0.01 * _CLOSING, look


@pytest.mark.parametrize("cross", [None, _sway, _tilt(82.0)], ids=["upright", "wavy", "leaning"])
def test_a_locked_steep_fault_leaves_no_step(cross):
    """300 m either side of the trace the ground moves as one, whichever way the blocks push."""
    trace, mesh = _fault(cross)
    tx, ty = trace.to_local(mesh.frame)
    x = np.repeat([-20e3, 1e3, 25e3], 2)
    obs, blocks = _rows(trace, mesh, x, np.interp(x, tx, ty) + np.tile([300.0, -300.0], 3))
    poles = _poles(mesh.frame)

    def step(**kwargs):
        inv = InterseismicInversion(mesh, obs, blocks=blocks, faults=("north", "south"), **kwargs)
        moving = (_rigid(inv, poles) + inv.g @ _locked(inv, poles)).reshape(3, 3, 2)       # east, north, up; site; side
        return moving[:, :, 0] - moving[:, :, 1]

    assert np.abs(step()).max() < 0.08 * _CLOSING
    left = step(opening=False)
    assert left[1].mean() == pytest.approx(-_CLOSING, abs=0.2 * _CLOSING), "sideways slip alone leaves the whole closing"


def test_a_fault_that_opens_moves_its_sides_straight_apart():
    """The slip vector is horizontal and across the fault, also on a leaning patch."""
    trace, mesh = _fault(_tilt(45.0))
    tx, ty = trace.to_local(mesh.frame)
    y0 = np.interp(1e3, tx, ty)
    obs, blocks = _rows(trace, mesh, np.full(2, 1e3), y0 + np.array([200.0, -200.0]))
    far, sides = _far_rows(trace, mesh)
    obs, blocks = Observations.concat([obs, far], normalize="none"), np.r_[blocks, sides]
    inv = InterseismicInversion(mesh, obs, blocks=blocks, faults=("north", "south"), opening=True, lift=True)
    n = mesh.n_nodes
    moved = (inv.g[:6, n:] @ np.ones(n)).reshape(3, 2)
    assert np.allclose(moved[:, 0] - moved[:, 1], [0.0, 1.0, 0.0], atol=0.04)


# -- the matrix ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("basis, cross", [("node", None), ("element", _sway)])
def test_only_the_openings_columns_change(basis, cross):
    """On a straight fault, or with a slip per element: at a bend a node that opens has its own strike (below)."""
    trace, mesh = _fault(cross)
    obs, blocks = _far_rows(trace, mesh)
    kwargs = dict(blocks=blocks, faults=("north", "south"), basis=basis)
    inv = InterseismicInversion(mesh, obs, **kwargs)
    ds = obs.ds
    plain = assemble_design(HalfSpaceTDE(), mesh, inv.basis, (ds["x"].values, ds["y"].values, *obs.frame_looks()))
    n = inv.basis.n_basis
    assert np.allclose(inv.g[:, :n], plain[:, :n], rtol=0, atol=1e-12)
    assert not np.allclose(inv.g[:, n:], plain[:, n:], rtol=0, atol=1e-4)
    assert np.array_equal(InterseismicInversion(mesh, obs, opening=False, **kwargs).g, plain)
    # A dipping fault takes dip-slip: nothing changes, and nothing is assembled twice.
    trace, dipping = _fault(_tilt(50.0))
    slips = InterseismicInversion(dipping, obs, **kwargs)
    assert not slips.opens.any()
    assert np.array_equal(slips.g, assemble_design(HalfSpaceTDE(), dipping, slips.basis, (ds["x"].values, ds["y"].values, *obs.frame_looks())))


def test_at_a_bend_a_node_has_one_slip_vector():
    """The trace turns by some 30 degrees: locked, the blocks move as one there, whatever each element's own strike."""
    trace = FaultTrace(np.array([-120.8, -120.0, -119.2]), np.array([35.8, 36.0, 35.75]), name="bent")
    mesh = FaultMesh.vertical(trace, trace.local_frame(), max_depth=_DEEP, edge_length=4.5e3)
    top = mesh.nodes[mesh.params[:, 1] == 0.0]                       # the mesh cuts the corner, so measure from it
    top = top[np.argsort(top[:, 0])]
    turn = np.argmax(np.abs(np.diff(np.arctan2(*np.diff(top[:, :2], axis=0).T[::-1])))) + 1
    x = np.repeat(top[turn, 0] + np.array([-1.5e3, 0.3e3, 1.5e3]), 2)
    obs, _ = _rows(trace, mesh, x, np.interp(x, top[:, 0], top[:, 1]) + np.tile([300.0, -300.0], 3))
    blocks = np.tile(["north", "south"], 9)
    poles = _poles(mesh.frame)
    steps = []
    for opening in (None, False):
        inv = InterseismicInversion(mesh, obs, blocks=blocks, faults=("north", "south"), opening=opening)
        moving = (_rigid(inv, poles) + inv.g @ _locked(inv, poles)).reshape(3, 3, 2)
        steps.append(np.abs(moving[:2, :, 0] - moving[:2, :, 1]).max())
    assert steps[0] < 0.03 * _SIDEWAYS, "the motion past each other does not turn into motion across"
    assert steps[1] > 0.2 * _SIDEWAYS


def test_heights_lower_the_opening_with_the_fault():
    trace, mesh = _fault()
    kwargs = dict(faults=("north", "south"))
    high, blocks = _far_rows(trace, mesh, heights=100.0)            # on one of the levels, so nothing is interpolated
    flat, _ = _far_rows(trace, mesh)
    raised = InterseismicInversion(mesh, high, blocks=blocks, **kwargs)
    lowered = InterseismicInversion(mesh.lowered(100.0), flat, blocks=blocks, **kwargs)
    assert np.allclose(raised.g, lowered.g, rtol=0, atol=1e-12)
    assert not np.allclose(raised.g, InterseismicInversion(mesh, flat, blocks=blocks, **kwargs).g, rtol=0, atol=1e-6)


@pytest.fixture(scope="module")
def layered():
    """A layered engine on one uniform layer, which is the half-space."""
    from slipsolve import wavenumber as wn
    from slipsolve.crust import VelocityModel
    from slipsolve.layered_tde import LayeredTDE

    model = VelocityModel.uniform(vp=6000.0, vs=3464.1016, rho=2700.0)
    tops, _, _ = wn.layer_stack(model)
    z = wn.depth_grid(tops, z_max=40e3, first=50.0, growth=2.0, spacing=2000.0, deep_spacing=8000.0)
    r = wn.distance_grid(per_decade=20)
    return LayeredTDE(wn.RemainderTables.compute(model, z=z, r=r, n_k=2048, surface_z=z, surface_r=r))


@pytest.mark.parametrize("basis", ["node", "element"])
def test_the_layered_engine_opens_too(layered, basis):
    trace, mesh = _fault(edge=9e3)
    obs, blocks = _far_rows(trace, mesh)
    kwargs = dict(blocks=blocks, faults=("north", "south"), basis=basis, lift=True)
    here = InterseismicInversion(mesh, obs, engine=layered, **kwargs)
    n = here.basis.n_basis
    assert np.allclose(here.g[:, :n], InterseismicInversion(mesh, obs, engine=layered, opening=False, **kwargs).g[:, :n], rtol=0, atol=1e-12)
    # Tents are integrated here and averaged there, but a uniform opening is the same thing.
    want = InterseismicInversion(mesh, obs, engine=HalfSpaceTDE(nu=0.25), **kwargs)
    ones = np.r_[np.zeros(n), np.ones(n)]
    assert np.allclose(here.g @ ones, want.g @ ones, rtol=0, atol=5e-3 * np.abs(want.g @ ones).max())
    # What a solved model says of its rows is what it was solved with, tents and all.
    poles = _poles(mesh.frame)
    model = _with_data(here, _rigid(here, poles) + here.g @ _locked(here, poles), engine=layered, basis=basis).solve(smoothing=1e3)
    ds = obs.ds
    look = tuple(ds[f"look_{c}"].values for c in "enu")
    assert np.abs(model.opening).max() > 0.5 * _MM
    assert np.allclose(model.forward(ds["x"].values, ds["y"].values, look=look), model.fault_prediction, rtol=0, atol=1e-9)


def test_curvature_is_added_to_the_slip_alone():
    from slipsolve import curvature as cv
    from slipsolve.crust import VelocityModel

    trace, mesh = _fault(lambda s, z: np.where(s > 75e3, 1.0, 0.0) * _tilt(50.0)(s, z), edge=9e3)
    obs, blocks = _far_rows(trace, mesh)
    uniform = VelocityModel.uniform(vp=6000.0, vs=3464.1016, rho=2700.0)
    tables = cv.CurvatureTables.compute(uniform, r_max=250e3, nr=101, z_min=500.0, z_max=18500.0, nz=10, k_taper=5e-4)
    engine = cv.Curvature(HalfSpaceTDE(), tables)
    faults = [[(None, 75e3, "north", "south"), (75e3, None, "north", "south")]]
    kwargs = dict(blocks=blocks, faults=faults)
    added = InterseismicInversion(mesh, obs, engine=engine, **kwargs).g - InterseismicInversion(mesh, obs, **kwargs).g
    kwargs["opening"] = False
    slip_only = InterseismicInversion(mesh, obs, engine=engine, **kwargs).g - InterseismicInversion(mesh, obs, **kwargs).g
    n = mesh.n_nodes
    opens = np.r_[np.zeros(n, dtype=bool), mesh.params[:, 0] < 75e3]
    assert np.allclose(added[:, ~opens], slip_only[:, ~opens], rtol=0, atol=1e-12) and np.abs(slip_only).max() > 1e-6
    assert np.abs(added[:, opens]).max() < 1e-15


# -- a solve ------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def solved():
    """An upright fault locked to about 12 km between blocks that slide past and close on each other, and its solution."""
    trace, mesh = _fault()
    rng = np.random.default_rng(2)
    x, y = rng.uniform(-90e3, 90e3, 400), rng.uniform(-80e3, 80e3, 400)
    keep = np.flatnonzero(trace.distance(x, y, mesh.frame) > 2e3)[:120]
    obs, blocks = _rows(trace, mesh, x[keep], y[keep])
    probe = InterseismicInversion(mesh, obs, blocks=blocks, faults=("north", "south"))
    poles = _poles(mesh.frame)
    coupling = np.clip((mesh.params[:, 1] + 14e3) / 4e3, 0.0, 1.0)
    data = _rigid(probe, poles) + probe.g @ (np.tile(coupling, 2) * _locked(probe, poles)) + rng.normal(0.0, 1.0, obs.n) / obs.ds["weight"].values * 0.3
    inv = _with_data(probe, data)
    return dict(inv=inv, poles=poles, coupling=coupling, data=data, mesh=mesh,
                model=inv.solve(smoothing=3e3, sides=("bottom",)))


def test_the_closing_and_the_rate_come_back(solved):
    model = solved["model"]
    row = model.fault_table().iloc[0]
    assert row["across_as"] == "opening" and row["dip_rate"] == 0.0
    assert row["across_rate"] == pytest.approx(-1e3 * _CLOSING, abs=0.3)
    assert row["strike_rate"] == pytest.approx(-1e3 * _SIDEWAYS, abs=0.5)
    assert np.all(model.dip_slip == 0.0)
    shallow, deep = solved["mesh"].params[:, 1] > -6e3, solved["mesh"].params[:, 1] < -16e3
    assert np.median(model.opening[shallow]) == pytest.approx(_CLOSING, abs=0.25 * _CLOSING), "back-slip: against the closing"
    assert np.median(model.coupling[shallow]) > 0.8 and np.median(model.coupling[deep]) < 0.2
    assert model.rms_misfit < 1.0 * _MM and model.converged
    # Left as a step in velocity at the trace, the closing is in the blocks alone, and they get it wrong.
    without = _with_data(solved["inv"], solved["data"], opening=False).solve(smoothing=3e3, sides=("bottom",))
    other = without.fault_table().iloc[0]
    assert other["across_as"] == "nothing" and np.all(without.opening == 0.0)
    assert abs(other["across_rate"] + 1e3 * _CLOSING) > 3 * abs(row["across_rate"] + 1e3 * _CLOSING) + 0.3
    assert without.rms_misfit > model.rms_misfit


def test_the_moment_is_the_slips(solved):
    from slipsolve.uncertainty import with_solution

    model = solved["model"]
    n = model.basis.n_basis
    slip_only = with_solution(model, np.r_[model.x[:n], np.zeros(n), model.ramp])
    assert np.abs(model.opening).max() > 2.0 * _MM
    assert model.moment() == slip_only.moment() and np.array_equal(model.deficit_rate, slip_only.deficit_rate)
    assert np.allclose(model.deficit_rate, np.abs(model.strike_slip))


@pytest.mark.parametrize("basis", ["node", "element"])
@pytest.mark.parametrize("frame_looks", [True, False])
def test_every_prediction_has_the_opening(solved, basis, frame_looks):
    inv = _with_data(solved["inv"], solved["data"], basis=basis, frame_looks=frame_looks)
    model = inv.solve(smoothing=3e3, sides=("bottom",))
    ds = inv.obs.ds
    x, y, look = ds["x"].values, ds["y"].values, tuple(ds[f"look_{c}"].values for c in "enu")
    assert np.abs(model.opening).max() > 2.0 * _MM
    assert np.allclose(model.forward(x, y, look=look), model.fault_prediction, rtol=0, atol=1e-9)
    n = inv.obs.n // 3
    enu = model.forward(x[:n], y[:n])
    assert np.allclose(enu.T.ravel(), model.fault_prediction, rtol=0, atol=1e-9)
    grid = model.surface_displacement(spacing=25e3, pad=40e3)
    gx, gy = (v.ravel() for v in np.meshgrid(grid["x"].values, grid["y"].values))
    drawn = np.column_stack([grid[name].values.ravel() for name in ("ux", "uy", "uz")])
    ok = np.isfinite(drawn).all(axis=1)
    assert ok.sum() > 20 and np.allclose(drawn[ok], model.forward(gx[ok], gy[ok]), rtol=0, atol=1e-7)
    assert grid["ux"].attrs["units"] == "m"


def test_a_saved_model_keeps_its_opening(solved, tmp_path):
    model = solved["model"]
    back = InterseismicModel.load(model.save(tmp_path / "opening.slip.zip"))
    for name in ("strike_slip", "dip_slip", "opening", "coupling"):
        assert np.allclose(getattr(back, name), getattr(model, name), equal_nan=True), name
    assert back.roughness == pytest.approx(model.roughness) and back.moment() == pytest.approx(model.moment())
    x, y = np.array([5e3, -20e3]), np.array([12e3, -9e3])
    assert np.allclose(back.forward(x, y), model.forward(x, y))
    table = model.to_dataset()
    assert np.allclose(table["coefficient_opening"].values, model.opening) and np.all(table["coefficient_dip_slip"].values == 0.0)
    # A file from before there was any opening reads as it did: its second component is dip-slip.
    del back.options["opens"]
    assert np.all(back.opening == 0.0) and np.allclose(back.dip_slip, model.opening)


def test_the_other_tools_read_it(solved):
    from slipsolve import resolution as R

    model = solved["model"]
    copies = monte_carlo(model, n=3, noise="weights", seed=1)
    assert np.abs(copies.apply(lambda m: m.opening).std(axis=0)).max() > 0.0
    assert np.all(copies.apply(lambda m: m.dip_slip) == 0.0)
    # Limits it wants to pass, on the opening alone: the count is of the parameters, whatever they are called.
    held = model.inversion.solve(smoothing=3e3, coupling=None, dip=(0.01, 0.02), strike=(-1.0, 1.0))
    assert np.all(held.dip_slip == 0.0) and R.bound_fraction(held) > 0.4


# -- set by hand, and engines without it --------------------------------------------------------------------------------
def test_opening_can_be_set_by_hand():
    trace, mesh = _fault(_tilt(45.0))
    obs, blocks = _far_rows(trace, mesh)
    poles = _poles(mesh.frame, sideways=0.0)

    def made(**kwargs):
        return InterseismicInversion(mesh, obs, blocks=blocks, faults=("north", "south"), **kwargs)

    slips = made()
    assert not slips.opens.any() and np.allclose(slips.long_term_slip(poles)[1], _CLOSING / np.cos(np.radians(45.0)), rtol=2e-3)
    for kwargs in (dict(opening=True), dict(opening=[True]), dict(dip_slip=False), dict(dip_slip=[False], opening=[None])):
        opens = made(**kwargs)
        assert opens.opens.all(), kwargs
        assert np.allclose(opens.long_term_slip(poles)[1], -_CLOSING, rtol=2e-3), "the closing itself, not over the cosine"
    neither = made(dip_slip=False, opening=False)
    assert not neither.opens.any() and np.all(neither.long_term_slip(poles)[1] == 0.0)
    with pytest.raises(ValueError, match="dip-slip or opening, not both"):
        made(dip_slip=True, opening=True)
    with pytest.raises(ValueError, match="opening has 2 entries for 1"):
        made(opening=[True, False])
    with pytest.raises(ValueError, match="need faults="):
        InterseismicInversion(mesh, obs, blocks=blocks, opening=True)


def test_an_engine_that_cannot_open_says_so():
    from slipsolve.bimaterial import Bimaterial, RigidityContrast

    trace, mesh = _fault(edge=9e3)
    obs, blocks = _far_rows(trace, mesh)
    engine = Bimaterial(RigidityContrast(trace, ratio=1.5, frame=mesh.frame))
    kwargs = dict(blocks=blocks, faults=("north", "south"), engine=engine)
    with pytest.warns(RuntimeWarning, match="stays a step in velocity"):
        left = InterseismicInversion(mesh, obs, **kwargs)
    assert not left.opens.any() and np.all(left.long_term_slip(_poles(mesh.frame))[1] == 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = InterseismicInversion(mesh, obs, opening=False, **kwargs)
    assert np.array_equal(left.g, quiet.g)
    with pytest.raises(ValueError, match="gives slip only"):
        InterseismicInversion(mesh, obs, opening=True, **kwargs)

    class OverTerrain(HalfSpaceTDE):
        """The closed form used in its own way: not to be taken for the closed form."""

    with pytest.warns(RuntimeWarning, match="stays a step in velocity"):
        InterseismicInversion(mesh, obs, blocks=blocks, faults=("north", "south"), engine=OverTerrain())


# -- one sheet, two kinds -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("basis", ["node", "element"])
def test_smoothing_stops_where_dip_slip_meets_opening(basis):
    """A fault upright in the west and dipping in the east: each kind smooth in itself, and no row between them."""
    trace, mesh = _fault(lambda s, z: np.where(s > 75e3, 1.0, 0.0) * _tilt(50.0)(s, z))
    obs, blocks = _far_rows(trace, mesh)
    faults = [[(None, 75e3, "north", "south"), (75e3, None, "north", "south")]]
    inv = InterseismicInversion(mesh, obs, blocks=blocks, faults=faults, basis=basis)
    n = inv.basis.n_basis
    assert 0 < inv.opens.sum() < n
    assert inv.solve(smoothing=1e3).options["opening"] == [True, False]
    smooth, _ = regularization_blocks(inv)
    cut, inv.opens = inv.opens, None
    whole, _ = regularization_blocks(inv)
    zero, rest = np.zeros(n), np.zeros(inv.n_ramp)
    two_levels = np.where(cut, -3.0, 2.0)
    assert np.abs(whole @ np.r_[zero, two_levels, rest]).max() > 0.1
    assert np.abs(smooth @ np.r_[zero, two_levels, rest]).max() < 1e-12
    field = np.random.default_rng(0).normal(size=n)
    assert np.allclose(smooth @ np.r_[field, zero, rest], whole @ np.r_[field, zero, rest], rtol=0, atol=1e-14), "strike-slip is one field"
    # Away from the seam the second component is smoothed as before.
    inside = np.r_[zero, np.where(cut, field, 0.0), rest]
    seam = np.flatnonzero(np.abs((smooth - whole).toarray()).sum(axis=1) > 0)
    elsewhere = np.setdiff1d(np.arange(smooth.shape[0]), seam)
    assert 0 < seam.size < 0.3 * smooth.shape[0]
    assert np.allclose((smooth @ inside)[elsewhere], (whole @ inside)[elsewhere], rtol=0, atol=1e-14)
    # All of one kind: the operator is what it always was.
    inv.opens = np.ones(n, dtype=bool)
    assert np.abs(regularization_blocks(inv)[0] - whole).max() == 0.0
