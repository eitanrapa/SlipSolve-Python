"""A DEM as the traction-free surface: the boundary-element engine `TopographyTDE`.

Oracles: the half-space solution itself for flat ground; and, for ground tilted 20 degrees, the half-space solution
rotated to the slope, which is exact.
"""

import numpy as np
import pytest
import xarray as xr

from slipsolve import (FaultMesh, FaultTrace, HalfSpaceTDE, LocalFrame, LosGrid, Observations, SlipInversion,
                       SlipModel, Topography, TopographyTDE, invert)
from slipsolve._tde import _element_basis_many
from slipsolve.basis import make_basis
from slipsolve.geometry import GeometryInversion, _Triangles
from slipsolve.inversion import assemble_design
from slipsolve.sampling import cell_points
from slipsolve.topography import _exact_fields, _point_fields

FRAME = LocalFrame(-116.0, 34.0)
LOOK = np.array([0.38, -0.09, 0.92])
SLOPE = np.radians(20.0)


def _flat(x, y):
    return np.zeros_like(x) + 137.0


def _slope(x, y):
    return x * np.tan(SLOPE)


def _trace(x0, half):
    return FaultTrace(*FRAME.to_lonlat(np.array([x0, x0]), np.array([-half, half])))


def _points(n=300, half=15e3, seed=3):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(-half, half, (2, n))
    return np.where(np.abs(x) < 100.0, 100.0, x), y


@pytest.fixture(scope="module")
def rupture():
    """A fault dipping 60 degrees that breaks the surface along x = 3 km."""
    return FaultMesh.curved(_trace(3000.0, 8e3), FRAME, uniform_dip=120.0, max_depth=8e3, edge_length=2.5e3)


@pytest.fixture(scope="module")
def buried():
    return FaultMesh.curved(_trace(0.0, 5e3), FRAME, uniform_dip=40.0, top_depth=4e3, max_depth=9e3, edge_length=2.5e3)


def _rms(a, b):
    return np.sqrt(np.mean((a - b) ** 2) / np.mean(b ** 2))


def _modes(mesh, *values):
    return np.concatenate([np.full(mesh.n_elements, v) for v in values])


def test_point_sources_are_the_dislocation_far_away():
    rng = np.random.default_rng(1)
    triangle = np.array([[0.0, 0, -5000], [1000, 100, -5200], [200, 900, -4300]])
    sources = np.stack([triangle, triangle + [3000, -1000, 200]])
    receivers = rng.normal(size=(6, 3)) * 30e3
    normals = rng.normal(size=(6, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    traction, displacement = _point_fields(sources, receivers, normals, 0.27)
    at = np.tile(np.arange(6), (2, 1))
    exact_t, exact_u = _exact_fields(sources, receivers[at], normals[at], np.full((2, 6), 1.0), 0.27)
    for ours, exact in ((traction, np.transpose(exact_t, (2, 3, 1, 0))),
                        (displacement, np.transpose(exact_u, (2, 3, 1, 0)))):
        assert np.abs(ours - exact).max() < 1e-3 * np.abs(exact).max()


def test_flat_ground_is_the_half_space(rupture, buried):
    x, y = _points()
    look = [np.full(x.size, v) for v in LOOK]
    half_space = HalfSpaceTDE()
    for mesh, kwargs in ((rupture, {"trace": _trace(3000.0, 8e3)}),
                         (buried, {"footprint": buried.nodes[:, :2]})):
        engine = TopographyTDE(_flat, FRAME, depth=9e3, max_elements=700, **kwargs)
        assert engine.datum == pytest.approx(137.0)
        slip = _modes(mesh, 1.0, -0.3, 0.2)
        exact = half_space.forward(mesh, slip, x, y)
        assert np.abs(engine.forward(mesh, slip, x, y) - exact).max() < 1e-12
        assert np.array_equal(engine.los_matrix(mesh, x, y, *look, tensile=True),
                              half_space.los_matrix(mesh, x, y, *look, tensile=True))
        assert np.array_equal(engine.displacement(mesh, x[:20], y[:20]), half_space.displacement(mesh, x[:20], y[:20]))


def test_flat_ground_above_the_datum_is_the_half_space_that_much_deeper(buried):
    """A buried source may then come up to the datum, where the two flat surfaces would otherwise touch it."""
    height = 800.0
    nodes = buried.nodes.copy()
    nodes[:, 2] += buried.nodes[:, 2].max() * -1.0                              # the top edge at the datum
    shallow = FaultMesh(nodes, buried.triangles, buried.params, frame=FRAME)
    nodes = shallow.nodes.copy()
    nodes[:, 2] -= height
    deeper = FaultMesh(nodes, buried.triangles, buried.params, frame=FRAME)
    engine = TopographyTDE(lambda x, y: np.full_like(x, height), FRAME, footprint=shallow.nodes[:, :2], depth=9e3,
                           datum=0.0, max_elements=700)
    x, y = _points()
    slip = _modes(shallow, 1.0, -0.3, 0.2)
    exact = HalfSpaceTDE().forward(deeper, slip, x, y)
    assert _rms(HalfSpaceTDE().forward(shallow, slip, x, y), exact) > 0.2                   # 800 m matters here
    # not to the last digit: far from the source the engine's ground comes down to the datum
    assert np.abs(engine.forward(shallow, slip, x, y) - exact).max() < 5e-3 * np.abs(exact).max()
    look = [np.full(x.size, v) for v in LOOK]
    g = engine.los_matrix(shallow, x, y, *look, tensile=True)
    assert np.abs(g - HalfSpaceTDE().los_matrix(deeper, x, y, *look, tensile=True)).max() < 5e-3 * np.abs(g).max()


class _Unbounded(TopographyTDE):
    """The slope as it is out to the mesh's edge, without the flattening far from the source."""

    def height(self, x, y, scale=0.0):
        return self.topography(np.asarray(x, float), np.asarray(y, float), self.frame, scale) - self.datum


def _on_the_slope(vertices, slip, x, y):
    """The exact displacement on the tilted ground: the half-space solution, rotated to it."""
    turn = np.array([[np.cos(SLOPE), 0, np.sin(SLOPE)], [0, 1, 0], [-np.sin(SLOPE), 0, np.cos(SLOPE)]])
    normal, strike, dip = _element_basis_many(vertices)
    n = len(vertices)
    vector = slip[:n, None] * strike + slip[n:2 * n, None] * dip + slip[2 * n:, None] * normal
    turned = vertices @ turn.T
    normal, strike, dip = _element_basis_many(turned)
    vector = vector @ turn.T
    slip = np.concatenate([(vector * axis).sum(axis=1) for axis in (strike, dip, normal)])
    points = np.column_stack([x, y, _slope(x, y)]) @ turn.T
    turned = np.where(np.abs(turned) < 1e-6, 0.0, turned)
    return HalfSpaceTDE().forward(_Triangles(turned), slip, points[:, 0], points[:, 1]) @ turn


@pytest.mark.parametrize("case", ["buried", "rupture"])
def test_tilted_ground_matches_the_rotated_solution(case, rupture, buried):
    mesh, kwargs = ((rupture, {"trace": _trace(3000.0, 8e3)}) if case == "rupture"
                    else (buried, {"footprint": buried.nodes[:, :2]}))
    x, y = _points()
    if case == "rupture":
        x = np.where(np.abs(x - 3000.0) < 100.0, 3100.0, x)
    slip = _modes(mesh, 1.0, 0.5, 0.0)
    engine = _Unbounded(_slope, FRAME, depth=9e3, datum=0.0, max_elements=1500, **kwargs)
    exact = _on_the_slope(engine.drape(mesh.vertices), slip, x, y)
    assert _rms(HalfSpaceTDE().forward(mesh, slip, x, y), exact) > 0.2             # the ground matters here
    ours = engine.forward(mesh, slip, x, y)
    assert _rms(ours, exact) < 0.04
    look = [np.full(x.size, v) for v in LOOK]
    g = engine.los_matrix(mesh, x, y, *look, tensile=True)
    assert np.abs(g @ slip - ours @ LOOK).max() < 1e-4 * np.abs(ours).max()        # matrix and forward agree


def test_the_rupture_follows_the_ground_and_stays_planar(rupture):
    engine = TopographyTDE(_slope, FRAME, _trace(3000.0, 8e3), depth=9e3, datum=0.0, max_elements=700)
    draped = engine.drape(rupture.vertices).reshape(-1, 3)
    top = np.abs(rupture.vertices.reshape(-1, 3)[:, 2]) < 1.0
    assert np.allclose(draped[top, 2], 3000.0 * np.tan(SLOPE), rtol=1e-3)
    centred = draped - draped.mean(axis=0)
    assert np.linalg.svd(centred, compute_uv=False)[-1] < 1.0                      # one plane
    dip = np.degrees(np.arctan2(*np.ptp(draped[:, [2, 0]], axis=0)))
    assert dip == pytest.approx(60.0, abs=0.5)


def _hill(x, y):
    return 1500.0 * np.exp(-((x - 4e3) ** 2 + (y - 1e3) ** 2) / (2 * 4e3 ** 2))


#: A surface mesh that is solved in a few seconds.
COARSE = {"depth": 8e3, "datum": 0.0, "max_elements": 1600}


def _smallest_angle(engine):
    """The smallest angle (degrees) of the surface's triangles, in map view."""
    p = engine.points[engine.triangles]
    u, v = np.roll(p, -1, axis=1) - p, np.roll(p, 1, axis=1) - p
    across = np.abs(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])
    return np.degrees(np.arctan2(across, (u * v).sum(axis=-1))).min()


def test_a_finely_digitised_trace_gives_what_its_line_does(rupture):
    # a point every 70 m or so, some behind the one before, as in a line drawn along the step in a map
    rng = np.random.default_rng(1)
    y = np.linspace(-8e3, 8e3, 228)
    y[1:-1] += rng.normal(0.0, 70.0, 226)
    fine = FaultTrace(*FRAME.to_lonlat(3000.0 + rng.normal(0.0, 30.0, 228), y))
    slip = _modes(rupture, -1.0, 0.5)
    at = _points()
    at = tuple(v[np.abs(at[0] - 3000.0) > 1e3] for v in at)
    engines = [TopographyTDE(_hill, FRAME, trace, **COARSE) for trace in (_trace(3000.0, 8e3), fine)]
    straight, digitised = (engine.forward(rupture, slip, *at) for engine in engines)
    assert _smallest_angle(engines[1]) > 15.0
    assert _rms(digitised, straight) < 0.01


def test_two_faults_that_cross_add():
    n = 60
    lines = [(np.zeros(n), np.linspace(-9e3, 9e3, n)), (np.linspace(-4e3, 7e3, n), np.linspace(-2.7e3, 1.3e3, n))]
    traces = [FaultTrace(*FRAME.to_lonlat(x, y)) for x, y in lines]
    meshes = [FaultMesh.vertical(trace, FRAME, max_depth=8e3, edge_length=2e3) for trace in traces]
    slips = [_modes(mesh, amount, 0.0) for mesh, amount in zip(meshes, (-1.0, 0.8))]
    at = _points()
    clear = np.min([trace.distance(*at, FRAME) for trace in traces], axis=0) > 1e3
    at = tuple(v[clear] for v in at)
    apart = sum(TopographyTDE(_hill, FRAME, trace, **COARSE).forward(mesh, slip, *at)
                for trace, mesh, slip in zip(traces, meshes, slips))
    members = [(mesh.nodes[mesh.triangles].mean(axis=1), k) for k, mesh in enumerate(meshes)]
    engine = TopographyTDE(_hill, FRAME, traces, members=members, **COARSE)
    together = engine.forward(FaultMesh.join(meshes), np.concatenate([slips[0][:meshes[0].n_elements],
                              slips[1][:meshes[1].n_elements], np.zeros(sum(m.n_elements for m in meshes))]), *at)
    assert _smallest_angle(engine) > 10.0
    assert _rms(together, apart) < 0.006


def test_a_source_above_the_ground_is_pushed_under_it(buried):
    cx, cy = buried.nodes[:, :2].mean(axis=0)
    valley = lambda x, y: -7e3 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 3e3 ** 2))
    engine = TopographyTDE(valley, FRAME, footprint=buried.nodes[:, :2], depth=9e3, datum=0.0, max_elements=700)
    with pytest.warns(UserWarning, match="above the ground"):
        moved = engine.drape(buried.vertices)
    assert np.all(moved[..., 2] <= engine.ground(moved[..., 0], moved[..., 1]))


def test_cell_averages_are_folded_in(buried):
    """The engine averages before it solves for its surface; the result is the average of its values."""
    x, y = _points(40, 12e3)
    engine = TopographyTDE(_slope, FRAME, footprint=buried.nodes[:, :2], depth=9e3, datum=0.0, max_elements=700)
    rng = np.random.default_rng(5)
    ds = xr.Dataset({name: ("obs", values) for name, values in
                     (("x", x), ("y", y), ("cell_size", np.full(x.size, 4e3)))})
    ds["quad_x"] = (("obs", "quad"), x[:, None] + rng.uniform(-1e3, 1e3, (x.size, 20)))
    ds["quad_y"] = (("obs", "quad"), y[:, None] + rng.uniform(-1e3, 1e3, (x.size, 20)))
    ds["quad_w"] = (("obs", "quad"), np.tile(np.repeat([1 / 4, 1 / 16], [4, 16]), (x.size, 1)))
    quadrature = cell_points(ds, np.linspace(0.0, 30e3, x.size))
    basis = make_basis(buried, "node")
    look = [np.full(x.size, v) for v in LOOK]
    cells = assemble_design(engine, buried, basis, (x, y, *look), quadrature=quadrature)
    at_points = assemble_design(engine, buried, basis, (quadrature.x, quadrature.y,
                                                        *(v[quadrature.rows] for v in look)))
    assert np.abs(cells - quadrature.average(at_points)).max() < 1e-4 * np.abs(cells).max()


def test_a_saved_model_predicts_without_the_dem(tmp_path, buried):
    x, y = _points(150)
    engine = TopographyTDE(_slope, FRAME, footprint=buried.nodes[:, :2], depth=9e3, datum=0.0, max_elements=700)
    truth = _modes(buried, 0.0, 1.0)
    look = LOOK / np.linalg.norm(LOOK)
    obs = Observations.from_points(x, y, engine.forward(buried, truth, x, y) @ look, look, 0.005, frame=FRAME,
                                   epsg=None, name="gps")
    model = SlipInversion(buried, obs, engine=engine).solve(smoothing=0.1, sides=())
    assert model.variance_reduction > 95.0
    loaded = SlipModel.load(model.save(tmp_path / "model.slip.zip"))
    px, py = _points(50, seed=9)
    assert np.abs(model.forward(px, py) - HalfSpaceTDE().forward(buried, model._element_modes(), px, py)).max() > 0.02
    assert np.allclose(loaded.forward(px, py), model.forward(px, py), rtol=0, atol=1e-6)


def test_the_dem_is_read_and_averaged(tmp_path):
    lon = np.linspace(-116.3, -115.7, 601)
    lat = np.linspace(33.7, 34.3, 601)
    height = 1000.0 + 500.0 * (lon[None, :] + 116.0) + 300.0 * (lat[:, None] - 34.0)
    height[:20, :20] = np.nan                                                      # a gap, filled from its edge
    path = tmp_path / "dem.grd"
    xr.DataArray(height, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name="z").to_netcdf(path, engine="scipy")
    ground = Topography(str(path))
    x, y = _points(100, 20e3)
    expected = 1000.0 + 500.0 * (FRAME.to_lonlat(x, y)[0] + 116.0) + 300.0 * (FRAME.to_lonlat(x, y)[1] - 34.0)
    assert np.abs(ground(x, y, FRAME) - expected).max() < 0.5
    assert np.abs(ground(x, y, FRAME, scale=2000.0) - expected).max() < 0.5      # averaging keeps a plane
    assert np.isfinite(ground(np.array([-27e3]), np.array([-32e3]), FRAME)).all()


def test_a_buried_source_at_the_datum_serves_the_geometry_search(buried):
    """The search asks for bare triangles, not a mesh, also where the reference surface is moved."""
    nodes = buried.nodes.copy()
    nodes[:, 2] -= buried.nodes[:, 2].max()
    engine = TopographyTDE(lambda x, y: np.full_like(x, 800.0), FRAME, footprint=nodes[:, :2], depth=9e3, datum=0.0,
                           max_elements=700)
    x, y = _points(60)
    look = [np.full(x.size, v) for v in LOOK]
    triangles = _Triangles(nodes[buried.triangles])
    assert engine._lifts(triangles.vertices).min() > 0.0
    assert np.isfinite(engine.los_matrix(triangles, x, y, *look)).all()


def test_a_fault_stays_on_a_doubtful_trace_the_ground_is_built_to(rupture):
    """The boundary elements do not move with the fault; a bend is still held to what a doubtful trace asks."""
    trace, look = _trace(3000.0, 8e3), LOOK / np.linalg.norm(LOOK)
    x, y = _points(200)
    los = HalfSpaceTDE().forward(rupture, _modes(rupture, -1.0, 0.0), x, y) @ look
    obs = Observations.from_points(x, y, los, look, 0.005, frame=FRAME, epsg=None, name="gps")
    engine = TopographyTDE(lambda x, y: np.zeros_like(x), FRAME, trace, depth=8e3, datum=0.0, max_elements=700)

    def problem(engine):
        return GeometryInversion(trace, obs, engine=engine, max_depth=8e3, edge_length=4e3, down_dip_levels=3,
                                 trace_sigma=250.0)

    assert problem(HalfSpaceTDE()).sideways(np.linspace(0.0, 16e3, 5)).shape[1] >= 2
    held = problem(engine)
    assert held.sideways(np.linspace(0.0, 16e3, 5)).shape[1] == 0
    fit = held.fit(initial_dip=120.0, families=(), max_iter=2)
    assert fit.trace_moved == 0.0 and fit.required_gain == 0.08 * obs.n
    assert "taken as known" not in fit.summary()


def test_invert_a_traced_rupture_under_a_hill(rupture):
    def hill(x, y):                                  # on the trace: most samples lie below the ground there
        return 800.0 * np.exp(-((x - 3000.0) ** 2 + y ** 2) / (2 * 4e3 ** 2))

    trace = _trace(3000.0, 8e3)
    engine = TopographyTDE(hill, FRAME, trace, depth=8e3, datum=0.0, max_elements=1200)
    grids = _grids(engine, rupture)
    result = invert(grids, trace, dem=hill, datum=0.0, topography_kwargs={"max_elements": 1600}, edge_length=3e3,
                    fit_kwargs={"families": ()})
    assert result.route == "given"
    assert result.model.variance_reduction > 97.0
    assert result.model.moment() == pytest.approx(30e9 * rupture.areas.sum() * 1.0, rel=0.25)


def _grids(engine, mesh):
    """Two look directions of 1 m of strike slip on `mesh`, with 3 mm of noise."""
    n = mesh.n_elements
    slip = np.concatenate([np.full(n, -1.0), np.zeros(n)])
    x = np.arange(-18e3, 18e3 + 1.0, 900.0) + 13.0
    xx, yy = np.meshgrid(x, x[::-1] + 24.0)
    enu = engine.forward(mesh, slip, xx.ravel(), yy.ravel())
    noise = np.random.default_rng(1).normal(0.0, 0.003, (2,) + xx.shape)
    out = {}
    for i, look in enumerate(((-0.60, -0.11, 0.79), (0.62, -0.11, 0.78))):
        look = np.array(look) / np.linalg.norm(look)
        out[f"track{i}"] = LosGrid(xr.Dataset(
            {"los": (("pair", "y", "x"), ((enu @ look).reshape(xx.shape) + noise[i])[None]),
             **{f"los_{c}": (("y", "x"), np.full(xx.shape, v)) for c, v in zip(("east", "north", "up"), look)}},
            coords={"pair": [0], "y": x[::-1] + 24.0, "x": x}, attrs={"frame": FRAME.to_dict()}))
    return out


def test_invert_points_supplied_under_a_hill():
    def hill(x, y):
        return 800.0 * np.exp(-((x - 3000.0) ** 2 + y ** 2) / (2 * 4e3 ** 2))

    mesh = FaultMesh.curved(_trace(0.0, 6e3), FRAME, uniform_dip=70.0, max_depth=7e3, edge_length=2e3)
    engine = TopographyTDE(hill, FRAME, footprint=mesh.nodes[:, :2], depth=7e3, datum=0.0, max_elements=1200)
    lon, lat = FRAME.to_lonlat(mesh.nodes[:, 0], mesh.nodes[:, 1])
    points = np.column_stack([lon, lat, -mesh.nodes[:, 2] / 1e3])
    result = invert(_grids(engine, mesh), surfaces=points, dem=hill, topography_kwargs={"max_elements": 1600},
                    edge_length=3e3, fit_kwargs={"families": ()})
    assert result.faults[0].how == "surface"
    assert result.model.variance_reduction > 97.0
    assert result.faults[0].moment == pytest.approx(30e9 * mesh.areas.sum() * 1.0, rel=0.25)
