"""Faults and dikes given as points, meshed by what the data resolve and solved linearly; and several at once."""

import numpy as np
import pytest
import xarray as xr

from slipsolve import FaultMesh, FaultTrace, HalfSpaceTDE, LocalFrame, LosGrid, SlipModel, invert
from slipsolve.supplied import PointSurface, fit_surface, quadtree_mesh, read_surfaces

FRAME = LocalFrame(-68.4, 10.5)
LOOKS = {"asc": (-0.60, -0.11, 0.79), "desc": (0.62, -0.11, 0.78)}


def _lonlat_depth(x, y, z):
    lon, lat = FRAME.to_lonlat(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return np.column_stack([lon, lat, -np.asarray(z, dtype=float) / 1e3])


def _points_on(mesh, n, noise, seed=0):
    """Random points on `mesh`, off it by `noise` m along its normals, as lon, lat, depth (km)."""
    rng = np.random.default_rng(seed)
    v = mesh.vertices
    cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    pick = rng.choice(len(v), size=n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    p = (1 - r1)[:, None] * v[pick, 0] + (r1 * (1 - r2))[:, None] * v[pick, 1] + (r1 * r2)[:, None] * v[pick, 2]
    p = p + rng.normal(0.0, noise, n)[:, None] * (cross[pick] / (2 * area[pick])[:, None])
    return _lonlat_depth(p[:, 0], p[:, 1], np.minimum(p[:, 2], 0.0))


def _trace(x, y):
    return FaultTrace(*FRAME.to_lonlat(np.asarray(x, dtype=float), np.asarray(y, dtype=float)))


def _source(x, y, dip, top, bottom, strike_slip=0.0, opening=0.0):
    """A mesh and its slip, tapered toward the ends and buried edges."""
    mesh = FaultMesh.curved(_trace(x, y), FRAME, uniform_dip=dip, top_depth=top, max_depth=bottom, edge_length=1.5e3)
    s, z = mesh.element_params[:, 0], -mesh.element_params[:, 1]
    length = np.ptp(mesh.params[:, 0])
    a = np.clip(1.6 * (1.0 - ((s - mesh.params[:, 0].mean()) / (0.55 * length)) ** 4), 0.0, 1.0)
    a *= np.clip(1.5 * (1.0 - (z / bottom) ** 3), 0.0, 1.0)
    zero = np.zeros(mesh.n_elements)
    return mesh, np.concatenate([strike_slip * a, zero, opening * a])


def _grids(sources, half=22e3, spacing=400.0, noise=0.003, seed=0):
    x = np.arange(-half, half + 1.0, spacing) + 13.0           # off the traces, where dislocations are singular
    y = x[::-1] + 24.0
    xx, yy = np.meshgrid(x, y)
    engine = HalfSpaceTDE()
    enu = sum(engine.forward(mesh, slip, xx.ravel(), yy.ravel()) for mesh, slip in sources)
    rng = np.random.default_rng(seed)
    out = {}
    for name, look in LOOKS.items():
        look = np.array(look) / np.linalg.norm(look)
        los = (enu @ look).reshape(xx.shape) + rng.normal(0.0, noise, xx.shape)
        out[name] = LosGrid(xr.Dataset(
            {"los": (("pair", "y", "x"), los[None]),
             **{f"los_{c}": (("y", "x"), np.full(xx.shape, v)) for c, v in zip(("east", "north", "up"), look)}},
            coords={"pair": [0], "y": y, "x": x}, attrs={"frame": FRAME.to_dict()}))
    return out


def _moment(mesh, slip):
    n = mesh.n_elements
    return 30e9 * np.sum(mesh.areas * np.hypot(slip[:n], slip[n:2 * n]))


def _volume(mesh, slip):
    return np.sum(mesh.areas * slip[2 * mesh.n_elements:])


FAULT = _source([-2e3, 0.0, 1.5e3], [-8e3, 0.0, 8e3], 75.0, 0.0, 9e3, strike_slip=-1.2)
DIKE = _source([8e3, 11e3], [-6e3, 1e3], 85.0, 1.5e3, 6e3, opening=1.0)


# -- reading and meshing ------------------------------------------------------------------------------------------------
def test_surfaces_are_read_from_gmt_segments(tmp_path):
    path = tmp_path / "faults.txt"
    path.write_text("# two sources\n> main fault top=0\nlon lat depth_km\n-68.4 10.5 0\n-68.3 10.6 0\n-68.4 10.5 8\n"
                    "> sill sill bottom=6\n-68.2, 10.4, 5 # a comment\n-68.1, 10.4, 5\n-68.2, 10.5, 5.5\n")
    main, sill = read_surfaces(path)
    assert (main.name, main.kind, main.top) == ("main", "shear", 0.0)
    assert (sill.name, sill.kind, sill.bottom) == ("sill", "opening", 6.0)
    assert len(main.points) == len(sill.points) == 3
    assert [s.name for s in read_surfaces([main, sill])] == ["main", "sill"]
    assert read_surfaces(main.points)[0].points.shape == (3, 3)
    with pytest.raises(ValueError, match="km"):
        PointSurface([[-68.4, 10.5, 0.0], [-68.3, 10.6, 5000.0], [-68.2, 10.5, 1000.0]])
    with pytest.raises(ValueError, match="three"):
        PointSurface([[-68.4, 10.5, 0.0]])


@pytest.mark.parametrize("dip,top,bottom", [(90.0, 0.0, 10e3), (60.0, 0.0, 10e3), (45.0, 3e3, 9e3), (12.0, 4e3, 9e3)])
def test_a_surface_is_fitted_to_noisy_points(dip, top, bottom):
    mesh = FaultMesh.curved(_trace([-6e3, 0.0, 6e3], [-8e3, 0.0, 9e3]), FRAME, uniform_dip=dip, top_depth=top,
                            max_depth=bottom, edge_length=2e3)
    surface = PointSurface(_points_on(mesh, 300, 100.0, seed=1))
    geometry = fit_surface(surface, FRAME)
    assert geometry.reaches_surface == (top == 0.0)
    assert geometry.top == pytest.approx(top, abs=600.0)
    assert geometry.bottom == pytest.approx(bottom, abs=600.0)
    fitted = geometry.mesh(lambda s, w: np.full(np.shape(s), 1e3))
    # distance of the fitted nodes from the true surface, by dense samples of it
    v = mesh.vertices
    r = np.random.default_rng(0).random((200, 2))
    r1, r2 = np.sqrt(r[:, 0]), r[:, 1]
    dense = ((1 - r1)[:, None, None] * v[:, 0] + (r1 * (1 - r2))[:, None, None] * v[:, 1]
             + (r1 * r2)[:, None, None] * v[:, 2]).reshape(-1, 3)
    from scipy.spatial import cKDTree
    distance = cKDTree(dense).query(fitted.nodes)[0]
    assert np.median(distance) < 150.0 and np.quantile(distance, 0.95) < 400.0


def test_the_quadtree_follows_the_size_field_without_hanging_nodes():
    s, w, triangles = quadtree_mesh(20e3, 10e3, lambda s, w: 500.0 + 0.2 * np.asarray(w))
    x = np.column_stack([s, w])[triangles]
    area = 0.5 * ((x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1])
                  - (x[:, 2, 0] - x[:, 0, 0]) * (x[:, 1, 1] - x[:, 0, 1]))
    assert np.all(area > 0) and area.sum() == pytest.approx(20e3 * 10e3)
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    assert set(count) == {1, 2}
    ends = np.column_stack([s, w])[edges[count == 1]]                  # an edge used once lies on the outline
    on = lambda value, at: np.all(value == at, axis=1)
    assert np.all(on(ends[..., 0], 0.0) | on(ends[..., 0], 20e3) | on(ends[..., 1], 0.0) | on(ends[..., 1], 10e3))
    legs = np.sqrt(2.0 * area)
    depth = x[:, :, 1].mean(axis=1)
    assert np.median(legs[depth < 2e3]) < 0.6 * np.median(legs[depth > 8e3])


def test_a_supplied_mesh_survives_a_save(tmp_path):
    geometry = fit_surface(PointSurface(_points_on(FAULT[0], 200, 50.0)), FRAME)
    mesh = geometry.mesh(lambda s, w: np.full(np.shape(s), 2e3))
    again = FaultMesh.from_dataset(mesh.to_dataset())
    np.testing.assert_array_equal(again.params, mesh.params)
    for side in ("top", "bottom", "left", "right"):
        np.testing.assert_array_equal(again.boundary_nodes(side), mesh.boundary_nodes(side))


# -- inversion ------------------------------------------------------------------------------------------------------------
def test_slip_and_opening_are_solved_on_supplied_surfaces(tmp_path):
    grids = _grids([FAULT, DIKE])
    surfaces = [PointSurface(_points_on(FAULT[0], 250, 100.0, seed=2), name="main"),
                PointSurface(_points_on(DIKE[0], 120, 80.0, seed=3), kind="dike", name="dike")]
    result = invert(grids, surfaces=surfaces)
    main, dike = result.faults
    assert [f.name for f in result.faults] == ["main", "dike"]
    assert (main.source, dike.source) == ("shear", "opening")
    assert main.how == dike.how == "surface"
    assert main.moment == pytest.approx(_moment(*FAULT), rel=0.2)
    assert dike.opening_volume == pytest.approx(_volume(*DIKE), rel=0.15)
    assert np.all(main.opening == 0) and np.all(dike.strike_slip == 0)
    assert np.average(main.strike_slip, weights=main.mesh.areas) < 0                      # right-lateral
    assert result.model.variance_reduction > 98.0
    assert "surface supplied" in result.summary()
    # finer where the data resolve more: near the top of the fault
    legs, depth = np.sqrt(2 * main.mesh.areas), -main.mesh.vertices[:, :, 2].mean(axis=1)
    assert np.median(legs[depth < 2e3]) < np.median(legs[depth > 6e3])
    path = tmp_path / "model.slip.zip"
    result.model.save(path)
    loaded = SlipModel.load(path)
    assert [sheet.attrs["name"] for sheet in loaded.mesh.sheets()] == ["main", "dike"]
    np.testing.assert_allclose(loaded.mesh.params, result.mesh.params)


def test_two_faults_are_fitted_on_their_traces(tmp_path):
    other = _source([3e3, 9e3, 14e3], [1e3, -2e3, -5e3], 90.0, 0.0, 7e3, strike_slip=0.8)
    grids = _grids([FAULT, other], spacing=600.0)
    traces = [_trace([-2e3, 0.0, 1.5e3], [-8e3, 0.0, 8e3]), _trace([3e3, 9e3, 14e3], [1e3, -2e3, -5e3])]
    result = invert(grids, traces, fit_kwargs={"families": ()})                      # flat: quicker
    first, second = result.faults
    assert first.how == second.how == "given"
    assert (first.source, second.source) == ("shear", "shear")
    assert first.moment == pytest.approx(_moment(*FAULT), rel=0.25)
    assert second.moment == pytest.approx(_moment(*other), rel=0.25)
    assert first.dip == pytest.approx(75.0, abs=5.0)
    assert second.dip == pytest.approx(90.0, abs=8.0)
    assert result.model.variance_reduction > 98.0
    table = np.loadtxt(result.model.to_text(tmp_path / "slip.txt"), skiprows=1)
    assert set(table[:, -1]) == {1.0, 2.0}


def test_a_source_is_found_beside_a_given_surface():
    grids = _grids([FAULT, DIKE], spacing=600.0)
    surface = PointSurface(_points_on(FAULT[0], 250, 100.0, seed=2), kind="fault", name="main")
    result = invert(grids, surfaces=surface, n_sources=2, particles=300, fit_kwargs={"families": ()})
    main, other = result.faults
    assert (main.how, other.how) == ("surface", "rectangle")
    assert (main.source, other.source) == ("shear", "opening")
    assert main.moment == pytest.approx(_moment(*FAULT), rel=0.25)
    assert other.opening_volume == pytest.approx(_volume(*DIKE), rel=0.3)
    # the dike, not yet found, must not turn into wild slip on the fault while it is looked for
    assert main.max_slip < 2.5


def test_bad_requests_are_refused():
    grids = _grids([FAULT], spacing=2e3)
    with pytest.raises(ValueError, match="n_sources"):
        invert(grids, n_sources=0)
    with pytest.raises(ValueError, match="given"):
        invert(grids, [_trace([0, 1e3], [0, 5e3]), _trace([5e3, 6e3], [0, 5e3])], n_sources=1)
