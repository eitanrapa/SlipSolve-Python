"""The trace found from the step in the data, and the non-linear fault geometry inversion."""

import numpy as np
import pytest

import slip_synthetic as ss
from slipsolve import FaultMesh, FaultSurface, FaultTrace, Observations
from slipsolve.discontinuity import find_trace, refine_trace
from slipsolve._tde import tde_disp_hs_unit_many
from slipsolve.geometry import DipField, GeometryInversion, _FaultShape, _in_band, _Offsets, _SIDES, _snap_elements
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


def test_find_trace_draws_the_trace_from_the_data():
    true = _bent()
    found = find_trace(_step_rasters(true), FRAME)
    assert _rms_to(found.trace, true) < 150.0
    assert _rms_to(true, found.trace) < 250.0       # ... and most of its length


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
    assert fit.gain > fit.required_gain
    shallow, deep = fit.dip(s=15e3, depth=2e3), fit.dip(s=15e3, depth=9e3)
    assert shallow - deep > 12.0                    # truth: 73 and 50 degrees
    assert np.all(fit.dip_std(s=15e3, depth=[2e3, 9e3]) > 0)
    # the fitted surface can be meshed at any resolution, with the trace at its top
    mesh = fit.mesh_at(edge_length=3e3)
    top = mesh.nodes[np.isclose(mesh.nodes[:, 2], 0.0)]
    assert trace.distance(top[:, 0], top[:, 1], FRAME).max() < 1e-6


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
