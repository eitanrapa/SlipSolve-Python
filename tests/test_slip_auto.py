"""The Bayesian rectangle, the automatic workflow built on it, and what they rest on: cell averages, the defaults of a
noise-weighted solve, and the rule that keeps a flat source flat."""

import numpy as np
import pytest
import xarray as xr

import slip_synthetic as ss
from slipsolve import (CovarianceModel, FaultMesh, FaultTrace, GeometryInversion, HalfSpaceTDE, LocalFrame, LosGrid,
                       Observations, RectangleInversion, SlipInversion, invert)
from slipsolve.auto import is_discontinuity
from slipsolve.geometry import _Assembler, _Offsets
from slipsolve.rectangle import rectangle_enu
from slipsolve.sampling import cell_points
from test_slip_geometry import _fit, _problem

FRAME = LocalFrame(-68.4, 10.5)
LOOKS = {"asc": (-0.60, -0.11, 0.79), "desc": (0.62, -0.11, 0.78)}

#: A buried thrust: centre (m), depth of centre (m), length, width (m), strike, dip (degrees), dipping to the left.
RECTANGLE = np.array([1e3, -2e3, 5e3, 12e3, 6e3, 110.0, 45.0])
SLIP = 1.0                                                  # metres of reverse slip


def _grids(enu_at, half=25e3, spacing=500.0, noise=0.003, seed=0):
    """Two LOS rasters of the displacement `enu_at(x, y)` `(n, 3)`."""
    x = np.arange(-half, half + 1.0, spacing)
    y = x[::-1]
    xx, yy = np.meshgrid(x, y)
    enu = enu_at(xx.ravel(), yy.ravel())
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


def _rectangle_field(x, y):
    u = rectangle_enu(x, y, RECTANGLE[None])[0]             # (strike slip, dip slip, opening) x (e, n, u) x points
    return (SLIP * u[1]).T


def _sampled(grids, **kwargs):
    settings = dict(rms_min=0.008, width_min=1500.0, width_max=8e3)
    settings.update(kwargs)
    return Observations.concat([Observations.from_los(g, name=n, frame=FRAME, **settings) for n, g in grids.items()],
                               normalize="none")


@pytest.fixture(scope="module")
def buried():
    grids = _grids(_rectangle_field)
    return grids, _sampled(grids)


# -- cell averages --------------------------------------------------------------------------------------------------
def test_cell_averages_are_predicted_from_points_inside_the_cell():
    def field(x, y):
        return 0.3 * np.arctan((x - 0.4 * y) / 800.0) + 1e-9 * (y - 3e3) ** 2

    def enu_at(x, y):
        return np.column_stack([np.zeros(x.size), np.zeros(x.size), field(x, y)])

    grid = _grids(enu_at, half=12e3, spacing=200.0, noise=0.0)["asc"]
    obs = Observations.from_los(grid, name="asc", frame=FRAME, rms_min=0.02, width_min=1000.0, width_max=6e3)
    up = LOOKS["asc"][2] / np.linalg.norm(LOOKS["asc"])
    x, y = obs.ds["x"].values, obs.ds["y"].values
    points = cell_points(obs.ds, np.zeros(obs.n))                 # every cell taken to be next to the source
    averaged = points.average(field(points.x, points.y) * up)
    at_centre = field(x, y) * up
    observed = obs.ds["los"].values
    error = lambda a: np.sqrt(np.mean((a - observed) ** 2))
    assert error(averaged) < 0.1 * error(at_centre)
    np.testing.assert_allclose(points.average(np.ones(points.x.size)), 1.0)
    # far from the source one point per sample will do
    assert cell_points(obs.ds, np.full(obs.n, 1e9)) is None


def test_design_is_the_same_on_threads(buried):
    _, obs = buried
    trace = FaultTrace(*FRAME.to_lonlat(np.array([-6e3, 6e3]), np.array([0.0, -4e3])))
    mesh = FaultMesh.curved(trace, FRAME, uniform_dip=50, top_depth=1e3, max_depth=6e3, edge_length=3e3)
    points = tuple(np.asarray(obs.ds[n].values, dtype=float) for n in ("x", "y", "look_e", "look_n", "look_u"))
    quadrature = cell_points(obs.ds, np.zeros(obs.n))
    designs = []
    for workers in (1, None):
        assemble = _Assembler(HalfSpaceTDE(), points, None, 2, workers, quadrature)
        if workers is None:
            assemble.threads = 3
        designs.append(assemble([mesh.vertices])[0])
        assemble.close()
    np.testing.assert_array_equal(designs[0], designs[1])


# -- noise-weighted solves ------------------------------------------------------------------------------------------
def test_noise_model_solve_holds_its_edges_and_chooses_its_smoothing(buried):
    _, obs = buried
    # through the up-dip projection of the rectangle, and along its strike
    along = np.array([np.sin(np.radians(RECTANGLE[5])), np.cos(np.radians(RECTANGLE[5]))])
    crop = RECTANGLE[:2] - RECTANGLE[2] / np.tan(np.radians(RECTANGLE[6])) * np.array([-along[1], along[0]])
    ends = crop + np.array([[-12e3], [12e3]]) * along
    mesh = FaultMesh.curved(FaultTrace(*FRAME.to_lonlat(ends[:, 0], ends[:, 1])), FRAME, uniform_dip=45,
                            max_depth=10e3, edge_length=2.5e3)
    noise = {name: CovarianceModel(sill=0.004 ** 2, range_m=3e3, nugget=1e-6) for name in LOOKS}
    model = SlipInversion(mesh, obs, basis="node", covariance=noise).solve(polarity=(0, 1, 0))
    assert model.options["boundary_ratio"] > 100.0
    held = mesh.boundary_nodes("bottom") | mesh.boundary_nodes("left") | mesh.boundary_nodes("right")
    assert np.abs(model.dip_slip[held]).max() < 0.02 * model.dip_slip.max()
    assert model.variance_reduction > 98.0
    assert 0.6 < model.moment() / (30e9 * SLIP * RECTANGLE[3] * RECTANGLE[4]) < 1.5


# -- the rectangle --------------------------------------------------------------------------------------------------
def test_rectangle_inversion_finds_a_buried_source(buried):
    _, obs = buried
    fit = RectangleInversion(obs, particles=0).fit()
    best = fit.best
    assert fit.source == "shear"
    assert np.hypot(best["x"] - RECTANGLE[0], best["y"] - RECTANGLE[1]) < 500.0
    assert abs(best["depth"] - RECTANGLE[2]) < 500.0
    assert abs((best["strike"] - RECTANGLE[5] + 180.0) % 360.0 - 180.0) < 5.0
    assert abs(best["dip"] - RECTANGLE[6]) < 5.0
    assert abs(best["dip_slip"] * best["length"] * best["width"] - SLIP * RECTANGLE[3] * RECTANGLE[4]) < \
        0.1 * SLIP * RECTANGLE[3] * RECTANGLE[4]
    assert fit.variance_reduction > 98.0
    # its prediction at the samples, cells averaged, is the data's
    residual = obs.ds["los"].values - fit.predict(obs)
    assert np.std(residual) < 0.008
    # the up-dip projection lies on the up-dip side and runs along strike
    x, y = fit.trace().to_local(FRAME)
    along = np.array([x[-1] - x[0], y[-1] - y[0]])
    along /= np.linalg.norm(along)
    strike = np.radians(best["strike"])
    assert along @ [np.sin(strike), np.cos(strike)] > 0.999
    left = np.array([-along[1], along[0]])
    offset = (np.array([best["x"] - x.mean(), best["y"] - y.mean()])) @ left
    assert offset == pytest.approx(best["depth"] / np.tan(np.radians(best["dip"])), abs=100.0)


def test_rectangle_posterior_samples(buried):
    _, obs = buried
    fit = RectangleInversion(obs, source="shear", particles=200, seed=1).fit()
    assert np.isfinite(fit.log_evidence) and fit.stages > 1
    low, high = fit.quantile("depth", [0.02, 0.98])
    assert low - 200.0 < RECTANGLE[2] < high + 200.0
    assert fit.std("dip") < 5.0
    assert "rectangle" in fit.summary().lower()


def test_rectangle_search_finds_a_dike_that_reaches_the_surface():
    # its top is on the prior's edge, so its peak is narrow: the search starts from the trace too
    strike, dip, length, width = np.radians(60.0), np.radians(70.0), 16e3, 6e3
    along = np.array([np.sin(strike), np.cos(strike)])
    left = np.array([-along[1], along[0]])
    centre = 0.5 * width * np.cos(dip) * left
    dike = np.array([*centre, 0.5 * width * np.sin(dip), length, width, 60.0, 70.0])
    trace = FaultTrace(*FRAME.to_lonlat(*(np.array([[-0.5], [0.5]]) * length * along).T))

    def enu_at(x, y):
        out = 1.2 * rectangle_enu(x, y, dike[None])[0, 2].T
        out[trace.distance(x, y, FRAME) < 60.0] = np.nan
        return out

    grids = _grids(enu_at, half=20e3, spacing=250.0)
    obs = Observations.concat([Observations.from_los(g, name=n, frame=FRAME, trace=trace, rms_min=0.008,
                                                     width_min=1000.0, width_max=6e3, exclude_within=500.0)
                               for n, g in grids.items()], normalize="none")
    fit = RectangleInversion(obs, particles=0, trace=trace).fit()
    best = fit.best
    assert fit.source == "opening"
    assert best["top"] < 300.0 and abs(best["dip"] - 70.0) < 4.0
    assert abs(best["opening"] * best["width"] / (1.2 * width) - 1.0) < 0.1
    assert fit.variance_reduction > 98.0
    assert "no uncertainties" in fit.summary()


# -- curvature only where a flat source cannot explain the data ------------------------------------------------------
def test_a_flat_reference_that_fits_rules_out_curvature():
    trace, obs = _problem(lambda z: 80.0 - 40.0 * z / 12e3)        # found to be listric without a reference
    truth = obs.ds["los"].values
    fitted = _fit(trace, obs)
    assert fitted.curved
    spared = GeometryInversion(trace, obs, max_depth=12e3, edge_length=5e3, down_dip_levels=4, knots=(2, 3),
                               reference=truth).fit(families=("listric",), taus=(10.0,))
    assert not spared.curved and spared.reference_ratio < 0.1
    assert "rectangle" in spared.summary()
    kept = GeometryInversion(trace, obs, max_depth=12e3, edge_length=5e3, down_dip_levels=4, knots=(2, 3),
                             reference=np.zeros(obs.n)).fit(families=("listric",), taus=(10.0,))
    assert kept.curved and kept.reference_ratio is None
    with pytest.raises(ValueError, match="one displacement per sample"):
        GeometryInversion(trace, obs, reference=truth[:-1])


def test_offsets_keep_the_pivot_in_place():
    s = np.array([0.0, 10e3, 20e3])
    z = np.array([6e3, 6e3, 6e3])
    offsets = _Offsets(s, z, np.array([0.0, 20e3]), np.array([0.0, 6e3, 12e3]), pivot=(6e3, 50.0))
    for theta in (np.full(6, 30.0), np.random.default_rng(1).uniform(30, 150, 6)):
        np.testing.assert_allclose(offsets(theta), 6e3 / np.tan(np.radians(50.0)))


# -- the workflow ---------------------------------------------------------------------------------------------------
class _Found:
    def __init__(self, detected, step):
        self.detected, self.step = np.asarray(detected, dtype=bool), {"asc": np.asarray(step, dtype=float)}


def test_a_discontinuity_needs_a_run_of_steps_of_one_sense():
    assert is_discontinuity(_Found([1, 1, 1, 1, 1, 0, 0, 0], [0.2] * 8))
    assert not is_discontinuity(_Found([1, 1, 1, 0, 0, 0, 0, 0], [0.2] * 8))                 # too few
    assert not is_discontinuity(_Found([1, 0, 1, 0, 1, 0, 1, 0], [0.2] * 8))                 # no run
    assert not is_discontinuity(_Found([1, 1, 1, 1, 1, 0, 0, 0], [0.2, -0.2] * 4))          # no sense
    assert not is_discontinuity(_Found([1] * 4 + [0] * 16, [0.2] * 20))                     # a small part of the line


def test_invert_a_buried_source(buried):
    grids, _ = buried
    result = invert(grids, frame=FRAME, particles=0, fit_kwargs=dict(families=()),
                    geometry_kwargs=dict(down_dip_levels=5, edge_length=3e3))
    assert result.route == "rectangle" and result.source == "shear" and result.trace_fit is None
    assert abs(result.geometry.planar_dip - RECTANGLE[6]) < 5.0
    moment = 30e9 * SLIP * RECTANGLE[3] * RECTANGLE[4]
    assert 0.7 < result.model.moment() / moment < 1.4
    assert result.model.variance_reduction > 98.0
    assert "buried" in result.summary()

    # the fault is 1 + margin times as long and as wide as the best rectangle
    best = result.rectangle.best
    height = best["bottom"] - best["top"]
    depths = -result.model.mesh.nodes[:, 2]
    assert result.trace.length(FRAME) == pytest.approx(1.4 * best["length"], rel=0.01)
    assert depths.min() == pytest.approx(best["top"] - 0.2 * height, abs=300.0)
    assert depths.max() == pytest.approx(best["bottom"] + 0.2 * height, abs=300.0)


def test_invert_follows_a_surface_rupture():
    trace = FaultTrace(*FRAME.to_lonlat(np.array([-14e3, -5e3, 4e3, 14e3]), np.array([-6e3, -2e3, 1e3, 6e3])))
    mesh = FaultMesh.curved(trace, FRAME, uniform_dip=80, max_depth=10e3, edge_length=2e3)
    slip = ss.tapered_slip(mesh, peak=-1.5, along_centre=0.5, along_width=22e3, locking_depth=9e3, rake=0.0)

    def enu_at(x, y):
        clear = trace.distance(x, y, FRAME) > 60.0
        out = np.full((x.size, 3), np.nan)
        out[clear] = HalfSpaceTDE().forward(mesh, slip, x[clear], y[clear])
        return out

    grids = _grids(enu_at, half=24e3, spacing=300.0)
    result = invert(grids, frame=FRAME, fit_kwargs=dict(families=()),
                    geometry_kwargs=dict(down_dip_levels=5, edge_length=3e3))
    assert result.route == "step" and result.source == "shear" and result.trace_fit.detected.sum() >= 4
    x, y = result.trace.to_local(FRAME)
    inside = np.abs(x) < 10e3
    assert np.sqrt(np.mean(trace.distance(x[inside], y[inside], FRAME) ** 2)) < 500.0
    assert result.model.variance_reduction > 95.0
    assert abs(result.geometry.planar_dip - 80.0) < 12.0 or abs(result.geometry.planar_dip - 100.0) < 12.0


def test_invert_refines_a_given_trace():
    trace = FaultTrace(*FRAME.to_lonlat(np.array([-10e3, 0.0, 10e3]), np.array([0.0, 1e3, 0.0])))
    mesh = FaultMesh.curved(trace, FRAME, uniform_dip=90, max_depth=8e3, edge_length=2e3)
    slip = ss.tapered_slip(mesh, peak=-1.0, along_centre=0.5, along_width=18e3, locking_depth=7e3, rake=0.0)

    def enu_at(x, y):
        clear = trace.distance(x, y, FRAME) > 60.0
        out = np.full((x.size, 3), np.nan)
        out[clear] = HalfSpaceTDE().forward(mesh, slip, x[clear], y[clear])
        return out

    x, y = trace.to_local(FRAME)
    sketch = FaultTrace(*FRAME.to_lonlat(x, y + 400.0))
    grids = _grids(enu_at, half=20e3, spacing=300.0)
    settings = dict(frame=FRAME, fit_kwargs=dict(families=()), geometry_kwargs=dict(down_dip_levels=5, edge_length=3e3))
    result = invert(grids, trace=sketch, **settings)
    assert result.route == "given" and not result.trace_fit.kept
    rx, ry = result.trace.to_local(FRAME)
    inside = np.abs(rx) < 7e3
    assert trace.distance(rx[inside], ry[inside], FRAME).mean() < 200.0
    assert result.model.variance_reduction > 95.0

    # a trace that is right is kept, though the step in the data places it only to a fraction of a pixel
    result = invert(grids, trace=trace, **settings)
    assert result.trace_fit.kept and np.all(result.trace_fit.offset == 0)
    rx, ry = result.trace.resample(200.0, FRAME).to_local(FRAME)
    assert trace.distance(rx[np.abs(rx) < 7e3], ry[np.abs(rx) < 7e3], FRAME).max() < 1.0
    assert "unchanged" in result.summary()


def _bent_fault(x_km, y_km):
    """A vertical strike-slip fault that bends, its slip dying out downward: `(trace, mesh, slip, grids)`."""
    trace = FaultTrace(*FRAME.to_lonlat(1e3 * np.array(x_km), 1e3 * np.array(y_km)))
    mesh = FaultMesh.curved(trace, FRAME, uniform_dip=90, max_depth=12e3, edge_length=1.5e3)
    slip = ss.tapered_slip(mesh, peak=-1.5, along_centre=0.5, along_width=26e3, locking_depth=11e3, rake=0.0)

    def enu_at(x, y):
        clear = trace.distance(x, y, FRAME) > 60.0
        out = np.full((x.size, 3), np.nan)
        out[clear] = HalfSpaceTDE().forward(mesh, slip, x[clear], y[clear])
        return out

    return trace, mesh, slip, _grids(enu_at, half=24e3, spacing=400.0)


def test_a_bent_fault_is_asked_again_along_its_trace():
    """One flat rectangle gets two things wrong for a fault that bends and whose slip dies out downward: it wants
    some opening to make up for the bend, and it stops far short of the bottom. Meshes along the trace settle both."""
    trace, mesh, slip, grids = _bent_fault([-9.0, -4.5, 0.0, 0.5, 1.0], [-3.0, -1.5, 0.0, 8.0, 16.0])
    result = invert(grids, trace=trace, frame=FRAME, fit_kwargs=dict(families=()),
                    geometry_kwargs=dict(down_dip_levels=5, edge_length=3e3))
    assert result.rectangle.source == "mixed"                      # the rectangle does ask for both
    assert result.source == "shear" and np.all(result.model.opening == 0)
    assert result.rectangle.best["bottom"] < 5e3                   # the slip goes to 11 km
    assert result.model.mesh.nodes[:, 2].min() < -7e3
    assert result.model.variance_reduction > 98.0
    truth = 30e9 * np.sum(mesh.areas * np.hypot(slip[:mesh.n_elements], slip[mesh.n_elements:2 * mesh.n_elements]))
    assert result.model.moment() == pytest.approx(truth, rel=0.2)


def test_the_rectangle_search_does_not_stop_at_a_lesser_rectangle():
    """Many rectangles fit data like these nearly as well as each other, and least squares from a few of them settled
    70 log units and more short of the best, at a place that changed with the seed. The noise is given, so that log
    likelihoods can be compared with those known to be reachable."""
    trace, _, _, grids = _bent_fault([-9.0, -4.0, 0.0, 2.0, 3.0], [-12.0, -6.0, 0.0, 7.0, 13.0])
    fit = RectangleInversion(_sampled(grids), trace=trace, particles=0,
                             covariance=CovarianceModel(sill=4e-4, range_m=5e3, nugget=1e-6)).fit()
    assert fit.source == "shear"
    assert fit.scores["shear"] > -290.0 and fit.scores["mixed"] > -290.0       # the best known are -282 and -279


def test_invert_checks_its_input():
    with pytest.raises(ValueError, match="no data"):
        invert({})
