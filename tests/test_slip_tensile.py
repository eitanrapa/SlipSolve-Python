"""Opening (tensile) as a third component of the inversion.

The kernels themselves are checked against the half-space solution (`cutde`) and the layered one against the
half-space; here the planted opening of a dike-like source comes back, shear results do not change when opening
is switched on but held at zero, and the tools that split a parameter vector know about the third block.
"""

import numpy as np
import pytest
from slip_synthetic import forward_los_stack

from slipsolve import FaultMesh, FaultTrace, HalfSpaceTDE, Observations, SlipInversion
from slipsolve.basis import NodeBasis
from slipsolve.bimaterial import Bimaterial, RigidityContrast
from slipsolve.inversion import _blocked

_LON = np.array([-68.681, -68.300, -67.900, -67.500, -67.100, -66.700, -66.523])
_LAT = np.array([10.410, 10.490, 10.540, 10.565, 10.595, 10.620, 10.630])


@pytest.fixture(scope="module")
def setup():
    trace = FaultTrace(_LON, _LAT, name="dike")
    frame = trace.local_frame()
    mesh = FaultMesh.curved(trace, frame, uniform_dip=75.0, max_depth=15e3, edge_length=8e3, down_dip_levels=4)
    return trace, frame, mesh


def _planted_opening(mesh, peak=1.5):
    """A smooth patch of opening in the upper middle of the fault; no shear."""
    s, z = mesh.element_params[:, 0], -mesh.element_params[:, 1]
    bump = np.exp(-((s - 0.55 * s.max()) / 30e3) ** 2 - ((z - 5e3) / 6e3) ** 2)
    return np.column_stack([np.zeros_like(bump), np.zeros_like(bump), peak * bump])


@pytest.fixture(scope="module")
def dike(setup):
    trace, frame, mesh = setup
    truth = _planted_opening(mesh)
    obs = Observations.concat(
        [Observations.from_los(
            forward_los_stack(mesh, truth, trace, frame, geometry=g, spacing=5000.0, noise=0.004, seed=3),
            name=g, frame=frame, trace=trace, rms_min=0.008, width_min=6000.0, width_max=30000.0,
            exclude_within=3000.0)
         for g in ("asc", "desc")],
        normalize="sqrt_count")
    return truth, obs


@pytest.mark.parametrize("nu", [0.25, 0.30])
def test_opening_kernels_match_cutde(setup, nu):
    cutde = pytest.importorskip("cutde.halfspace")
    _, _, mesh = setup
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(-60e3, 60e3, 40), rng.uniform(-40e3, 40e3, 40), np.zeros(40)])
    mine = HalfSpaceTDE(nu).displacement(mesh, points[:, 0], points[:, 1], tensile=True)
    theirs = cutde.disp_matrix(points, mesh.vertices, nu)          # (points, xyz, elements, strike/dip/tensile)
    theirs = np.concatenate([theirs[..., k] for k in range(3)], axis=2)
    assert mine.shape == theirs.shape
    np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-9 * np.abs(theirs).max())


def test_opening_moves_the_two_sides_apart(setup):
    trace, frame, _ = setup
    mesh = FaultMesh.vertical(trace, frame, max_depth=60e3, edge_length=4e3)
    top = np.flatnonzero(mesh.nodes[:, 2] > -1.0)
    top = top[np.argsort(mesh.params[top, 0])]
    a, b = mesh.nodes[top[len(top) // 2], :2], mesh.nodes[top[len(top) // 2 + 1], :2]
    middle, along = 0.5 * (a + b), (b - a) / np.linalg.norm(b - a)
    normal = np.array([-along[1], along[0]])                        # the left-hand side of the trace
    points = middle + np.array([[-10.0], [10.0]]) * normal
    slip = np.zeros((mesh.n_elements, 3))
    slip[:, 2] = 1.0
    out = HalfSpaceTDE().forward(mesh, slip, points[:, 0], points[:, 1])
    across = out[:, :2] @ normal
    assert across[1] - across[0] == pytest.approx(1.0, abs=0.01)
    assert across[1] > 0 > across[0]


def test_shear_results_do_not_change_when_opening_is_allowed_but_held_at_zero(dike, setup):
    _, _, mesh = setup
    _, obs = dike
    for basis in ("element", "node"):
        shear = SlipInversion(mesh, obs, ramp="offset", basis=basis).solve(smoothing=0.4)
        both = SlipInversion(mesh, obs, ramp="offset", basis=basis, tensile=True)
        held = both.solve(smoothing=0.4, opening=(0.0, 0.0))
        np.testing.assert_allclose(held.strike_slip, shear.strike_slip, atol=1e-6)
        np.testing.assert_allclose(held.dip_slip, shear.dip_slip, atol=1e-6)
        np.testing.assert_array_equal(held.opening, 0.0)
        assert held.moment() == pytest.approx(shear.moment(), rel=1e-6)


@pytest.mark.parametrize("basis", ["element", "node"])
def test_recovers_a_planted_opening(dike, setup, basis):
    _, _, mesh = setup
    truth, obs = dike
    inversion = SlipInversion(mesh, obs, ramp="offset", basis=basis, tensile=True)
    model = inversion.solve(smoothing=0.2, opening=(0.0, 10.0))
    shear = SlipInversion(mesh, obs, ramp="offset", basis=basis).solve(smoothing=0.2)
    assert model.variance_reduction > 97.0
    # shear alone leaves several times the misfit, and needs metres of rough slip to get even that close
    assert 100.0 - shear.variance_reduction > 2.5 * (100.0 - model.variance_reduction)
    assert shear.max_slip > 3.0 * np.abs(model.element_slip).max()
    assert model.opening.min() >= 0.0
    true_volume = float(np.sum(mesh.areas * truth[:, 2]))
    assert model.opening_volume == pytest.approx(true_volume, rel=0.25)
    assert np.abs(model.element_slip).max() < 0.35
    assert model.max_opening == pytest.approx(1.4, abs=0.6)
    assert model.moment() < 0.25 * shear.moment()                   # the moment is that of shear slip alone
    x, y = obs.ds["x"].values, obs.ds["y"].values
    predicted = model.forward(x, y)
    assert predicted.shape == (obs.n, 3)


def test_the_parameter_vector_has_three_blocks(dike, setup):
    _, _, mesh = setup
    _, obs = dike
    obs = Observations(obs.ds.drop_vars(["quad_x", "quad_y", "quad_w"]))      # point samples: no cell averages
    inversion = SlipInversion(mesh, obs, ramp="offset", basis="node", tensile=True)
    n = NodeBasis(mesh).n_basis
    assert inversion.n_slip == 3 * n and inversion.g.shape == (obs.n, 3 * n)
    # the tent columns are the element columns projected, block by block
    points = [obs.ds[name].values for name in ("x", "y", "look_e", "look_n", "look_u")]
    element = HalfSpaceTDE(0.25).los_matrix(mesh, *points, tensile=True)
    projected = element @ _blocked(NodeBasis(mesh).projection(), 3)
    np.testing.assert_allclose(inversion.g, projected, atol=1e-12)
    model = inversion.solve(smoothing=0.3)
    assert model.x.size == 3 * n + inversion.n_ramp
    text = model.to_dataset()
    assert "opening" in text and "opening_volume" in text.attrs


def test_save_and_load_keep_the_opening(tmp_path, dike, setup):
    _, _, mesh = setup
    _, obs = dike
    model = SlipInversion(mesh, obs, ramp="offset", basis="node", tensile=True).solve(smoothing=0.3)
    loaded = type(model).load(model.save(tmp_path / "model.slip.zip"))
    np.testing.assert_allclose(loaded.opening, model.opening)
    np.testing.assert_allclose(loaded.strike_slip, model.strike_slip)
    assert loaded.tensile and loaded.roughness == pytest.approx(model.roughness)


def test_the_resolution_and_uncertainty_tools_count_three_blocks(dike, setup):
    from slipsolve import resolution, uncertainty
    from slipsolve.selection import NormalSystem

    _, _, mesh = setup
    _, obs = dike
    inversion = SlipInversion(mesh, obs, ramp="offset", basis="node", tensile=True)
    n = inversion.basis.n_basis
    diagonal = resolution.resolution_diagonal(inversion, 0.3)
    assert diagonal["opening"].size == n and 0 < diagonal.attrs["effective_rank"] < 3 * n
    report = resolution.resolution_report(inversion, 0.3)
    assert "opening" in report
    model = inversion.solve(smoothing=0.3, opening=(0.0, 5.0))
    assert 0.0 <= resolution.bound_fraction(model) <= 1.0
    ensemble = uncertainty.monte_carlo(model, n=3, noise="weights")
    assert ensemble.x.shape == (3, inversion.n_param)
    assert np.all(ensemble.x[:, 2 * n:3 * n] >= -1e-9)              # the solve's own limits on opening
    again = uncertainty.with_solution(model, model.x)
    np.testing.assert_array_equal(again.ramp, model.ramp)
    np.testing.assert_array_equal(again.opening, model.opening)
    system = NormalSystem(inversion, opening=(0.0, 5.0))
    lam = 0.3
    np.testing.assert_allclose(system.solve(lam), model.x, atol=2e-3)
    assert 0 < system.rank(lam) < 3 * n


def test_plots_and_samples_know_about_opening(dike, setup):
    import matplotlib

    matplotlib.use("Agg")
    from slipsolve.plot import plot_slip
    from slipsolve.predict import sample_slip

    _, _, mesh = setup
    _, obs = dike
    model = SlipInversion(mesh, obs, ramp="offset", basis="node", tensile=True).solve(smoothing=0.3)
    plot_slip(model, component="opening")
    values = sample_slip(model, mesh.element_params[:, 0], mesh.element_params[:, 1], component="opening")
    np.testing.assert_allclose(values, model.element_opening, atol=1e-6)
    shear = SlipInversion(mesh, obs, ramp="offset", basis="node").solve(smoothing=0.3)
    with pytest.raises(ValueError, match="component must be"):
        plot_slip(shear, component="opening")


def test_what_cannot_compute_opening_says_so(dike, setup):
    trace, frame, mesh = setup
    _, obs = dike
    contrast = Bimaterial(RigidityContrast(trace, ratio=1.5, frame=frame))
    with pytest.raises(ValueError, match="does not compute opening"):
        SlipInversion(mesh, obs, engine=contrast, tensile=True)
    with pytest.raises(ValueError, match="tensile=True"):
        SlipInversion(mesh, obs).solve(opening=(0.0, 1.0))
