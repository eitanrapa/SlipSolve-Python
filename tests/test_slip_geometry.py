"""The trace found from the step in the data, and the non-linear fault geometry inversion."""

import numpy as np
import pytest

import slip_synthetic as ss
from slipsolve import CovarianceModel, FaultMesh, FaultSurface, FaultTrace, HalfSpaceTDE, Observations
from slipsolve.discontinuity import find_trace, find_traces, refine_trace
from slipsolve._tde import tde_disp_hs_unit_many
from slipsolve.geometry import DipField, GeometryInversion, _FaultShape, _in_band, _Offsets, _SIDES, _snap_elements
from slipsolve.rectangle import default_ramp
from slipsolve.trace import _arc_length

FRAME = FaultTrace.from_lonlat([-68.6, -68.2], [10.5, 10.5]).local_frame()
EPSG = 32619


def _trace(x, y, name="t"):
    lon, lat = FRAME.to_lonlat(np.asarray(x, float), np.asarray(y, float))
    return FaultTrace(lon, lat, name=name)


def _bent(x=np.linspace(-20e3, 20e3, 41)):
    return _trace(x, 0.15 * np.abs(x - 3e3) - 1.5e3)


def _rms_to(a, b):
    x, y = a.resample(200.0, FRAME).to_local(FRAME)
    return float(np.sqrt(np.mean(b.distance(x, y, FRAME) ** 2)))


# -- the trace from the step ---------------------------------------------------------------------------------------
def _step_rasters(trace, burial=0.0, jump=1.0, spacing=200.0, noise=0.01, seed=0):
    """Two tracks over a strike-slip fault slipping from `burial` to 8 km: the screw-dislocation profile,
    continuous unless `burial` is zero."""
    x, y = ss._grid(FRAME, EPSG, 26e3, 14e3, spacing)
    xx, yy = np.meshgrid(x, y)
    fx, fy = FRAME.from_epsg(xx.ravel(), yy.ravel(), EPSG)
    s, cross = trace.to_curvilinear(fx, fy, FRAME)
    cross = np.where(cross == 0, 1.0, cross)
    u = jump / np.pi * (np.arctan(8e3 / cross) - (np.arctan(burial / cross) if burial else 0.0))
    # the slip stops at the ends of the trace: beyond them, measure along the end segments and taper it off
    tx, ty = trace.to_local(FRAME)
    length = _arc_length(tx, ty)[-1]
    for tip, inner, end in ((0, 1, 0.0), (-1, -2, length)):
        d = np.array([tx[tip] - tx[inner], ty[tip] - ty[inner]])
        d /= np.hypot(*d)
        beyond = np.maximum((fx - tx[tip]) * d[0] + (fy - ty[tip]) * d[1], 0.0)
        s = np.where(np.abs(s - end) < 1.0, end + np.sign(end - 1.0) * beyond, s)
    u *= 0.5 * (1.0 - np.tanh((np.abs(s - 0.5 * length) - 0.5 * length) / 400.0))
    u = u.reshape(xx.shape)
    rng = np.random.default_rng(seed)
    looks = {"asc": (-0.6, -0.1, 0.79), "desc": (0.6, -0.1, 0.79)}
    return {name: ss._stack(look[0] * u + rng.normal(0.0, noise, u.shape), x, y, look, EPSG, name)
            for name, look in looks.items()}


def _sketch(trace):
    x, y = trace.to_local(FRAME)
    at = [0, 10, 23, 31, 40]
    return _trace(x[at], y[at] + np.array([600.0, -700.0, 650.0, -500.0, 450.0]), name="sketch")


def test_refine_trace_moves_a_sketch_onto_the_step():
    true = _bent()
    found = refine_trace(_step_rasters(true), _sketch(true), FRAME)
    assert _rms_to(_sketch(true), true) > 300.0
    assert _rms_to(found.trace, true) < 100.0
    assert found.fraction_detected > 0.9
    assert np.all(found.offset_std[found.detected] < 300.0)
    # the jump is the left side minus the right, along each track's look
    assert np.nanmedian(found.step["asc"]) * np.nanmedian(found.step["desc"]) < 0
    assert "Step found" in found.summary()


def test_refine_trace_leaves_a_good_trace_alone_and_moves_a_displaced_one():
    """The picked positions scatter about the true trace; that scatter must not roughen a trace that is right."""
    true = _bent()
    data = _step_rasters(true)
    found = refine_trace(data, true, FRAME)
    assert found.kept and found.fraction_detected > 0.9
    assert _rms_to(found.trace, true) < 1.0 and np.all(found.offset == 0.0)
    assert "unchanged" in found.summary()
    x, y = true.to_local(FRAME)
    shifted = refine_trace(data, _trace(x, y + 300.0), FRAME)
    assert not shifted.kept
    assert _rms_to(shifted.trace, true) < 100.0


def test_refine_trace_keeps_the_given_trace_over_a_buried_source():
    true = _bent()
    sketch = _sketch(true)
    found = refine_trace(_step_rasters(true, burial=1500.0), sketch, FRAME)
    assert found.fraction_detected == 0.0
    assert _rms_to(found.trace, sketch) < 5.0
    assert "unchanged" in found.summary()


def test_refine_trace_sees_nothing_in_noise():
    true = _bent()
    found = refine_trace(_step_rasters(true, jump=0.0), _sketch(true), FRAME)
    assert found.fraction_detected < 0.05


def _gentle_normal_fault(top=0.0, dip=36.0, spacing=250.0, noise=0.004, seed=0):
    """Two tracks over a gently dipping normal fault that slips most 2.4 km below its top, with nothing seen within
    300 m of its trace, and that trace."""
    trace = _trace([-14e3, 14e3], [0.0, 0.0])
    mesh = FaultMesh.curved(trace, FRAME, uniform_dip=dip, top_depth=top, max_depth=top + 6e3, edge_length=1e3)
    s, z = mesh.element_params.T
    depth = -z - top
    along = np.sqrt(np.clip(1.0 - ((s - 14e3) / 14e3) ** 2, 0.0, 1.0))
    slip = 1.6 * along * np.clip(1.0 - ((depth - 2.4e3) / 3.7e3) ** 2, 0.0, 1.0)
    x, y = ss._grid(FRAME, EPSG, 22e3, 12e3, spacing)
    xx, yy = np.meshgrid(x, y)
    fx, fy = FRAME.from_epsg(xx.ravel(), yy.ravel(), EPSG)
    enu = HalfSpaceTDE().forward(mesh, np.concatenate([0.0 * slip, -slip]), fx, fy)
    rng = np.random.default_rng(seed)
    out = {}
    for name, look in {"asc": (-0.61, -0.12, 0.78), "desc": (0.60, -0.12, 0.79)}.items():
        los = (enu @ look).reshape(xx.shape) + rng.normal(0.0, noise, xx.shape)
        los[trace.distance(fx, fy, FRAME).reshape(xx.shape) < 300.0] = np.nan
        out[name] = ss._stack(los, x, y, look, EPSG, name)
    return out, trace


def test_a_gently_dipping_rupture_is_seen_though_the_ground_beside_it_curves():
    found = refine_trace(*_gentle_normal_fault(), FRAME)
    assert found.fraction_detected > 0.9
    assert found.seam is None
    hidden = refine_trace(*_gentle_normal_fault(top=1500.0), FRAME)
    assert hidden.fraction_detected < 0.1


def test_find_trace_draws_the_trace_from_the_data():
    true = _bent()
    found = find_trace(_step_rasters(true), FRAME)
    assert _rms_to(found.trace, true) < 150.0
    assert _rms_to(true, found.trace) < 250.0       # ... and most of its length


@pytest.mark.parametrize("seed", [2, 3])
def test_a_drawn_trace_does_not_zigzag_from_pixel_to_pixel(seed):
    true = _bent()
    found = find_traces(_step_rasters(true, spacing=250.0, noise=0.03, seed=seed), FRAME, most=1)[0]     # 500 m pixels
    assert _rms_to(found.trace, true) < 75.0


def test_points_of_a_refined_trace_lie_apart():
    """The stations' points and the trace's own, a hair from one another, would fold the line where it is moved."""
    x = np.linspace(-20e3, 20e3, 81)
    found = refine_trace(_step_rasters(_trace(x, 0.0 * x)), _trace(x * (1.0 - 1e-6), 200.0 + 0.0 * x), FRAME)
    x, y = found.trace.to_local(FRAME)
    assert np.hypot(np.diff(x), np.diff(y)).min() > 90.0


# -- the dip field and the mesh --------------------------------------------------------------------------------------
def test_dip_field_is_a_partition_of_unity():
    field = DipField([0.0, 20e3, 40e3], [0.0, 5e3, 15e3], np.full(9, 70.0))
    s, z = np.meshgrid(np.linspace(-1e3, 41e3, 7), np.linspace(0.0, 16e3, 5))
    np.testing.assert_allclose(field.basis(s, z).sum(axis=1), 1.0)
    np.testing.assert_allclose(field(s, z), 70.0)


def test_offsets_integrate_the_dip():
    s = np.array([0.0, 10e3, 40e3])
    z = np.array([0.0, 6e3, 15e3])
    offsets = _Offsets(s, z, np.array([0.0, 20e3, 40e3]), np.array([0.0, 8e3, 15e3]))
    np.testing.assert_allclose(offsets(np.full(9, 60.0), 100.0), z / np.tan(np.radians(60.0)) + 100.0)
    theta = np.random.default_rng(0).uniform(40.0, 140.0, 9)
    h, jac = offsets(theta, jacobian=True)
    for k in (0, 4, 8):
        step = np.zeros(9)
        step[k] = 1e-4
        np.testing.assert_allclose(jac[:, k], (offsets(theta + step) - h) / 1e-4, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("dip", [90.0, 55.0, 130.0])
def test_fault_shape_follows_the_trace_at_the_top(dip):
    x = np.linspace(-20e3, 20e3, 81)
    trace = _trace(x, 800.0 * np.sin(2 * np.pi * x / 9e3))
    shape = _FaultShape(trace, FRAME, np.array([0.0, 2e3, 5e3, 9e3, 14e3]), 1.5e3, 4e3, 2.0)
    offsets = _Offsets(shape.s, shape.z, np.array([0.0, shape.length]), np.array([0.0, 14e3]))
    mesh = shape.mesh(offsets(np.full(4, dip)))
    top = mesh.nodes[shape.z == 0]
    assert trace.distance(top[:, 0], top[:, 1], FRAME).max() < 1e-6
    # no edge nearly but not exactly vertical: the Green's functions would lose all accuracy there
    v = mesh.vertices
    assert not any(_in_band(v[:, i], v[:, j]).any() for i, j in _SIDES)
    # elements are finer at the top than at depth
    widest = [np.ptp(v[:, :, 0], axis=1)[np.abs(mesh.centroids[:, 2] + z) < 1.5e3].mean() for z in (1e3, 11.5e3)]
    assert widest[0] < widest[1]


# -- the geometry inversion ----------------------------------------------------------------------------------------
def _problem(dip_of_depth, seed=3, dike=False):
    trace = _trace(np.linspace(-15e3, 15e3, 7), np.linspace(-15e3, 15e3, 7) * 0.2)
    resampled = trace.resample(2.5e3, FRAME)
    s = _arc_length(*resampled.to_local(FRAME))
    depths = np.linspace(0.0, 12e3, 7)
    fine = np.linspace(0.0, 12e3, 1201)
    cot = 1.0 / np.tan(np.radians(dip_of_depth(fine)))
    h = np.interp(depths, fine, np.concatenate([[0.0], np.cumsum(0.5 * (cot[1:] + cot[:-1]) * np.diff(fine))]))
    surface = FaultSurface(s, -depths[::-1], np.tile(h[::-1, None], (1, s.size)))
    mesh = FaultMesh.curved(trace, FRAME, surface=surface, edge_length=2.5e3, depths=depths, max_depth=12e3)
    slip = ss.tapered_slip(mesh, peak=-1.5, along_centre=0.5, along_width=18e3, locking_depth=11e3, rake=45.0)
    if dike:
        opening = ss.tapered_slip(mesh, peak=1.0, along_centre=0.5, along_width=15e3, locking_depth=8e3)
        slip = np.concatenate([np.zeros(2 * mesh.n_elements), opening[: mesh.n_elements]])
    tracks = []
    for i, geometry in enumerate(("asc", "desc")):
        stack = ss.forward_los_stack(mesh, slip, trace, FRAME, geometry=geometry, spacing=2500.0,
                                     half_x=45e3, half_y=40e3, noise=0.003, seed=seed + i)
        tracks.append(Observations.from_los(stack, name=geometry, frame=FRAME, trace=trace, rms_min=0.008,
                                            width_min=2500.0, width_max=16e3, exclude_within=1500.0))
    return trace, Observations.concat(tracks)


def _fit(trace, obs, **kwargs):
    problem = GeometryInversion(trace, obs, max_depth=12e3, edge_length=5e3, down_dip_levels=4,
                                knots=(2, 3))
    return problem.fit(families=("listric",), taus=(10.0,), **kwargs)


def test_uniform_dip_stays_uniform():
    trace, obs = _problem(lambda z: np.full_like(z, 65.0))
    fit = _fit(trace, obs)
    assert not fit.curved and fit.family == "planar"
    assert abs(fit.planar_dip - 65.0) < 2.0
    np.testing.assert_allclose(fit.dip(), fit.planar_dip)
    assert fit.model.variance_reduction > 95.0
    assert "not required" in fit.summary()


def test_listric_fault_is_found_when_the_data_require_it():
    trace, obs = _problem(lambda z: 80.0 - 40.0 * z / 12e3)
    fit = _fit(trace, obs)
    assert fit.curved and fit.family == "listric"
    assert "do not settle the dip" not in fit.summary()            # that is about uniform dips, which a bend beats
    assert fit.gain > fit.required_gain
    shallow, deep = fit.dip(s=15e3, depth=2e3), fit.dip(s=15e3, depth=9e3)
    assert shallow - deep > 12.0                    # truth: 73 and 50 degrees
    assert np.all(fit.dip_std(s=15e3, depth=[2e3, 9e3]) > 0)
    # the fitted surface can be meshed at any resolution, with the trace at its top
    mesh = fit.mesh_at(edge_length=3e3)
    top = mesh.nodes[np.isclose(mesh.nodes[:, 2], 0.0)]
    assert trace.distance(top[:, 0], top[:, 1], FRAME).max() < 1e-6


def test_a_trace_a_little_off_is_put_right_and_does_not_bend_the_fault():
    """A flat fault below a trace that is off by up to 300 m, now to one side and now to the other, as one drawn along a
    step in the data is."""
    trace, obs = _problem(lambda z: np.full_like(z, 65.0))
    x, y = trace.resample(1e3, FRAME).to_local(FRAME)
    drawn = _trace(x, y + 300.0 * np.sin(2.0 * np.pi * np.linspace(0.0, 1.0, x.size)))

    def fit(**kwargs):
        problem = GeometryInversion(drawn, obs, max_depth=12e3, edge_length=5e3, down_dip_levels=4, knots=(4, 3),
                                    **kwargs)
        return problem.fit(families=("both",), taus=(10.0,))

    def off(fit):
        top = fit.mesh.nodes[np.isclose(fit.mesh.nodes[:, 2], 0.0)]
        return float(np.sqrt(np.mean(trace.distance(top[:, 0], top[:, 1], FRAME) ** 2)))

    held, free = fit(), fit(trace_sigma=250.0)
    assert held.trace_moved == 0.0 and 100.0 < free.trace_moved < 400.0
    assert off(free) < 0.6 * off(held)                                              # it finds the true trace
    assert not free.curved and free.best_curved_gain < held.best_curved_gain
    assert held.required_gain == max(5.0, 0.03 * obs.n) and free.required_gain == max(5.0, 0.08 * obs.n)
    assert free.alike_within == held.alike_within == held.required_gain             # what counts as alike is the same
    assert abs(free.planar_dip - 65.0) < 2.0
    assert "The trace was taken as known to about 250 m" in free.summary()
    with pytest.raises(ValueError, match="not both"):
        fit(trace_sigma=250.0, shift_sigma=500.0)


def test_a_dip_the_data_do_not_settle_is_said_to_be_open():
    """Under noise three times the signal most dips fit alike."""
    trace, obs = _problem(lambda z: np.full_like(z, 65.0))
    fit = _fit(trace, obs)
    assert fit.dips_alike == [60.0] and fit.at_limit is None                       # the grid is 15 degrees apart
    assert "settle" not in fit.summary()

    los = obs.ds["los"].values
    noise = np.random.default_rng(1).normal(0.0, 3.0 * los.std(), los.size)
    noisy = Observations(obs.ds.assign(los=("obs", los + noise)))
    fit = _fit(trace, noisy)
    assert len(fit.dips_alike) > 4 and {60.0, 90.0} <= set(fit.dips_alike)
    assert "do not settle the dip" in fit.summary()


def test_a_kept_dip_gives_way_only_to_a_much_better_one():
    trace, obs = _problem(lambda z: np.full_like(z, 65.0))
    problem = GeometryInversion(trace, obs, max_depth=12e3, edge_length=5e3, down_dip_levels=4)
    flat = problem.shape.mesh(problem.offsets(np.full(problem.s_knots.size * problem.depth_knots.size, 60.0)))
    problem._prepare()
    scorer = problem._scorer(flat, None)
    problem._maximise = lambda candidate, phi, lin, scorer: (phi, lin)             # where it starts from is the test
    for keep, start in ((None, 0.0), 60.0), ((75.0, 10.0), 60.0), ((75.0, 1e4), 75.0):
        _, phi, _, scan = problem._planar([60.0, 75.0, 150.0], scorer, False, {}, keep)
        assert phi[0] == pytest.approx(start)
        assert scan[60.0] > scan[75.0] + 10.0 > scan[150.0]


def test_a_dip_at_the_end_of_its_range_is_warned_of():
    trace, obs = _problem(lambda z: np.full_like(z, 55.0))
    problem = GeometryInversion(trace, obs, max_depth=12e3, edge_length=5e3, down_dip_levels=4,
                                dip_bounds=(75.0, 105.0))
    with pytest.warns(RuntimeWarning, match="end of its range"):
        fit = problem.fit(families=())
    assert fit.at_limit == 75.0 and "do not trust this geometry" in fit.summary()


def test_a_first_noise_model_replaces_independent_noise():
    trace, obs = _problem(lambda z: np.full_like(z, 65.0))
    noise = {name: CovarianceModel(sill=0.01 ** 2, range_m=10e3, nugget=1e-5) for name in ("asc", "desc")}
    problem = GeometryInversion(trace, obs, max_depth=12e3, edge_length=5e3, down_dip_levels=4, first_noise=noise)
    fit = problem.fit(families=())
    assert abs(fit.planar_dip - 65.0) < 2.0
    assert fit.covariance is not noise                          # only what to start from: the residuals give the noise


def test_the_slip_on_other_faults_is_free_beside_this_one():
    """Two parallel faults seen together: alone, the first one's dip makes up for the second."""
    from slipsolve.joint import _Source, beside

    trace, first = _problem(lambda z: np.full_like(z, 65.0))
    x, y = trace.to_local(FRAME)
    mesh = FaultMesh.curved(_trace(x + 3e3, y - 14e3), FRAME, uniform_dip=90, max_depth=10e3, edge_length=3e3)
    slip = ss.tapered_slip(mesh, peak=2.0, along_centre=0.5, along_width=20e3, locking_depth=9e3, rake=0.0)
    d = first.ds
    enu = HalfSpaceTDE().forward(mesh, slip, d["x"].values, d["y"].values)
    look = np.column_stack([d[f"look_{c}"].values for c in "enu"])
    both = Observations(d.assign(los=("obs", d["los"].values + np.einsum("ij,ij->i", enu, look))))
    other = _Source("given", "other", "shear")
    other.mesh, other.used = mesh, "shear"
    alone = _fit(trace, both)
    problem = GeometryInversion(trace, both, max_depth=12e3, edge_length=5e3, down_dip_levels=4,
                                others=beside([other], both, None, default_ramp(both)))
    fit = problem.fit(families=())
    assert abs(fit.planar_dip - 65.0) < 3.0 and abs(alone.planar_dip - 65.0) > 8.0
    assert fit.beside.shape == (both.n,) and np.abs(fit.beside).max() > 0.1
    with pytest.raises(ValueError, match="others"):
        GeometryInversion(trace, both, others=(np.zeros((3, 2)), np.eye(2)))


def test_dip_of_an_opening_only_dike():
    trace, obs = _problem(lambda z: np.full_like(z, 75.0), dike=True)
    problem = GeometryInversion(trace, obs, max_depth=12e3, edge_length=5e3, down_dip_levels=4, tensile=True,
                                shear=False)
    fit = problem.fit(families=(), solve_kwargs=dict(opening=(0.0, 5.0)))
    assert abs(fit.planar_dip - 75.0) < 3.0
    np.testing.assert_allclose(fit.model.strike_slip, 0.0, atol=1e-9)
    np.testing.assert_allclose(fit.model.dip_slip, 0.0, atol=1e-9)
    assert 0.5 < fit.model.max_opening < 2.0
    assert "opening" in fit.summary()


def test_arguments_are_checked():
    trace, obs = _problem(lambda z: np.full_like(z, 90.0))
    with pytest.raises(ValueError, match="nothing to solve"):
        GeometryInversion(trace, obs, shear=False)
    with pytest.raises(ValueError, match="top_edge_length"):
        GeometryInversion(trace, obs, edge_length=2e3, top_edge_length=3e3)
    with pytest.raises(ValueError, match="covariance"):
        GeometryInversion(trace, obs, covariance="guess")


def test_an_edge_a_hair_off_vertical_is_made_vertical():
    """The triangle solution is wrong by factors of millions for an edge around a millionth of a degree off vertical,
    which a trace smoothed by slightly different amounts at two depths produces."""
    flat = np.array([[[0.0, 0.0, 0.0], [1200.0, 0.0, 0.0], [0.0, 0.0, -1500.0]]])
    x = np.linspace(-6e3, 6e3, 41)
    y, z = np.full_like(x, 700.0), np.zeros_like(x)
    want = tde_disp_hs_unit_many(x, y, z, flat)
    for angle in (1e-7, 6e-7, 1e-6, 1e-4, 5e-3):
        leaning = flat.copy()
        leaning[0, 2, 1] = 1500.0 * np.tan(np.radians(angle))
        np.testing.assert_allclose(tde_disp_hs_unit_many(x, y, z, _snap_elements(leaning)), want, rtol=0, atol=1e-12)
