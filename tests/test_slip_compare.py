"""A synthetic test's inverted model against its input, inverted minus true, and the figures that show it.

The expected differences are worked out by hand: faults of a few elements, with values given rather than solved for.
"""

from copy import copy
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from slip_synthetic import forward_los_stack, tapered_slip

matplotlib.use("Agg")  # before pyplot is imported anywhere

import matplotlib.pyplot as plt  # noqa: E402

from slipsolve import FaultMesh, FaultTrace, HalfSpaceTDE, LocalFrame, Observations, SlipInversion  # noqa: E402
from slipsolve.compare import compare_with_truth  # noqa: E402
from slipsolve.plot import plot_comparison, plot_model_3d  # noqa: E402
from slipsolve.topography import TopographyTDE  # noqa: E402

FRAME = LocalFrame(12.0, 40.0)                                 # longitude, latitude
LON, LAT = np.array([12.0, 12.2]), np.array([40.0, 40.0])      # 17 km, west to east


def vertical(lon=LON, lat=LAT, frame=FRAME, depth=8e3):
    return FaultMesh.vertical(FaultTrace(lon, lat), frame, max_depth=depth, edge_length=2e3)


def model_of(mesh, strike=0.0, dip=0.0, opening=0.0, nodal=False):
    """What `compare_with_truth` reads of a `SlipModel`, with the values given."""
    n = mesh.n_nodes if nodal else mesh.n_elements
    strike, dip, opening = (np.broadcast_to(np.asarray(v, dtype=float), n).copy() for v in (strike, dip, opening))

    def element(values):
        return values[mesh.triangles].mean(axis=1) if nodal else values

    return SimpleNamespace(mesh=mesh, strike_slip=strike, dip_slip=dip, opening=opening,
                           element_slip=np.column_stack([element(strike), element(dip)]),
                           element_opening=element(opening),
                           basis=SimpleNamespace(name="node" if nodal else "element"))


def slip_of(mesh, strike=0.0, dip=0.0, opening=None):
    """The stacked vector that `forward` takes, the same on every element."""
    parts = [strike, dip] if opening is None else [strike, dip, opening]
    return np.concatenate([np.full(mesh.n_elements, value, dtype=float) for value in parts])


def test_a_model_equal_to_its_input_has_no_difference():
    mesh = vertical()
    (piece,) = compare_with_truth(model_of(mesh, 1.0, 0.5), (mesh, slip_of(mesh, 1.0, 0.5)))
    assert piece.on_input.all() and piece.on_inverted.all()
    assert np.abs(piece.difference).max() < 1e-12
    assert piece.moment_ratio == pytest.approx(1.0)
    assert piece.volume_ratio is None
    assert piece.outside == 0.0 and piece.rms < 1e-12


def test_the_difference_is_inverted_minus_true():
    mesh = vertical()
    (piece,) = compare_with_truth(model_of(mesh, 2.0, 0.5), (mesh, slip_of(mesh, 1.0, 0.5)))
    assert np.allclose(piece.difference, [1.0, 0.0, 0.0])
    assert piece.moment_ratio == pytest.approx(np.hypot(2.0, 0.5) / np.hypot(1.0, 0.5))
    assert piece.rms == pytest.approx(1.0)


def test_opening_is_compared_too():
    mesh = vertical()
    (piece,) = compare_with_truth(model_of(mesh, opening=0.5), (mesh, slip_of(mesh, opening=1.0)))
    assert np.allclose(piece.difference, [0.0, 0.0, -0.5])
    assert piece.volume_ratio == pytest.approx(0.5)
    assert piece.moment_ratio is None


def test_dip_slip_is_compared_in_the_input_faults_sense():
    """The same motion on a fault wound the other way has dip slip of the other sign, and is no difference."""
    mesh, turned = vertical(), vertical(LON[::-1], LAT[::-1])
    assert (mesh.normals @ turned.normals[0]).max() < 0

    x, y = np.array([3e3, -4e3, 12e3]), np.array([2e3, -6e3, 5e3])
    engine = HalfSpaceTDE()                                    # the same motion, on the engine's own say
    same = engine.forward(mesh, slip_of(mesh, 1.0, 0.5), x, y)
    assert np.allclose(engine.forward(turned, slip_of(turned, 1.0, -0.5), x, y), same, atol=1e-6)
    assert not np.allclose(engine.forward(turned, slip_of(turned, 1.0, 0.5), x, y), same, atol=1e-2)

    (piece,) = compare_with_truth(model_of(turned, 1.0, -0.5), (mesh, slip_of(mesh, 1.0, 0.5)))
    assert piece.rms < 1e-9 and np.abs(piece.difference).max() < 1e-9


def test_an_input_built_in_another_map_frame_is_moved_into_the_models():
    given = vertical()
    mesh = vertical(frame=LocalFrame(12.15, 40.1))             # the same ground, seen from 17 km away
    (piece,) = compare_with_truth(model_of(mesh, 1.0), (given, slip_of(given, 1.0)))
    assert piece.outside == 0.0
    assert piece.rms < 0.05


def test_where_the_inverted_fault_stops_short_the_input_slip_is_missing():
    given, half = vertical(), vertical(np.array([12.0, 12.1]))
    (piece,) = compare_with_truth(model_of(half, 1.0), (given, slip_of(given, 1.0)))
    missing = piece.on_input & ~piece.on_inverted
    assert missing.sum() / piece.on_input.sum() == pytest.approx(0.5, abs=0.04)
    assert np.allclose(piece.difference[missing][:, 0], -1.0)
    assert piece.outside == pytest.approx(0.5, abs=0.06)
    assert piece.rms == pytest.approx(np.sqrt(0.5), abs=0.04)


@pytest.mark.parametrize("short, seen", [(150.0, False), (1500.0, True)])
def test_a_gap_under_a_quarter_element_at_the_edge_is_not_a_difference(short, seen):
    given = vertical()
    end = FRAME.to_lonlat(FRAME.to_local(LON[1], LAT[1])[0] - short, 0.0)[0]
    mesh = vertical(np.array([LON[0], end]))                   # elements of 2 km: a quarter is 500 m
    (piece,) = compare_with_truth(model_of(mesh, 1.0), (given, slip_of(given, 1.0)))
    assert (np.abs(piece.difference).max() > 0.5) == seen


def test_nodal_values_are_interpolated_across_an_element():
    mesh = vertical()
    model = model_of(mesh, 1.0 - mesh.nodes[:, 2] / 8e3, nodal=True)        # 1 m at the top, 2 m at the bottom
    (piece,) = compare_with_truth(model, (mesh, slip_of(mesh, 1.0)))
    expected = np.broadcast_to(piece.d[:, None] / 8e3, piece.inverted.shape[:2])
    assert np.allclose(piece.difference[..., 0], expected, atol=1e-9)
    assert piece.parameters[:, 0].max() == pytest.approx(2.0)


def test_each_inverted_sheet_is_compared_with_the_input_nearest_its_slip():
    fault, dike = vertical(), vertical(np.array([12.3, 12.4]), np.array([40.1, 40.1]), depth=4e3)
    mesh = FaultMesh.join([dike, fault])                       # not in the order of the inputs
    strike = np.concatenate([np.zeros(dike.n_elements), np.full(fault.n_elements, 1.2)])
    opening = np.concatenate([np.full(dike.n_elements, 0.8), np.zeros(fault.n_elements)])
    first, second = compare_with_truth(model_of(mesh, strike, opening=opening),
                                       [(fault, slip_of(fault, 1.0)), (dike, slip_of(dike, opening=1.0))],
                                       names=["fault", "dike"])
    assert first.name == "fault" and np.allclose(first.difference, [0.2, 0.0, 0.0])
    assert second.name == "dike" and np.allclose(second.difference, [0.0, 0.0, -0.2])


def test_a_sill_is_laid_out_down_dip():
    sill = FaultMesh.curved(FaultTrace(LON, LAT), FRAME, uniform_dip=10.0, top_depth=3e3, max_depth=4e3,
                            edge_length=2e3)
    (piece,) = compare_with_truth(model_of(sill, opening=1.0), (sill, slip_of(sill, opening=1.0)))
    width = 1e3 / np.sin(np.radians(10.0))
    assert piece.axis_label.startswith("Down-dip")
    assert 0.0 < piece.d[0] < 100.0
    assert piece.d[-1] == pytest.approx(width, abs=100.0)
    assert np.abs(piece.difference).max() < 1e-9


def test_slip_must_fit_the_input_mesh():
    mesh = vertical()
    with pytest.raises(ValueError, match="for each of the mesh's"):
        compare_with_truth(model_of(mesh, 1.0), (mesh, np.ones(mesh.n_elements + 1)))


# -- the figures -------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module", params=["element", "node"])
def solved(request):
    trace = FaultTrace(LON, LAT, name="test_fault")
    frame = trace.local_frame()
    mesh = FaultMesh.vertical(trace, frame, max_depth=8e3, edge_length=4e3)
    truth = tapered_slip(mesh, peak=-2.0)
    obs = Observations.concat([
        Observations.from_los(
            forward_los_stack(mesh, truth, trace, frame, geometry=g, spacing=3000.0, half_x=40e3, half_y=30e3),
            name=g, frame=frame, trace=trace,
            rms_min=0.01, width_min=3000.0, width_max=12000.0, exclude_within=1000.0,
        )
        for g in ("asc", "desc")
    ])
    model = SlipInversion(mesh, obs, basis=request.param).solve(smoothing=0.5)
    return trace, mesh, truth, model


def test_the_moment_ratio_is_that_of_the_models_own_moment(solved):
    _, mesh, truth, model = solved
    (piece,) = compare_with_truth(model, (mesh, truth))
    given = 30e9 * np.sum(mesh.areas * np.hypot(*truth.reshape(2, -1)))
    assert piece.moment_ratio == pytest.approx(model.moment() / given, rel=1e-9)


def test_plot_comparison_has_the_input_the_inverted_model_and_their_difference(solved):
    _, mesh, truth, model = solved
    fig, axes = plot_comparison(model, (mesh, truth))
    assert axes.shape == (3, 1)                                # strike slip only: one column
    titles = [ax.get_title() for ax in axes[:, 0]]
    assert titles[0].startswith("input slip") and titles[1].startswith("inverted slip")
    assert titles[2].startswith("inverted $-$ true: rms")
    for ax in axes[:, 0]:
        bottom, top = ax.get_ylim()
        assert bottom > top                                    # depth increases downward
    plt.close(fig)


def test_plot_model_3d_draws_the_model_below_the_ground(solved):
    trace, mesh, _, model = solved
    fig, axes = plot_model_3d(model, trace=trace, reference=mesh)
    assert len(axes) == 1                                      # no opening: one panel
    assert axes[0].get_zlim()[1] == 0.0 and axes[0].get_zlim()[0] < -7.9
    assert [text.get_text() for text in axes[0].get_legend().get_texts()] == ["input model", "surface trace"]
    fig.canvas.draw()                                          # the 3-D projection runs
    plt.close(fig)


def test_plot_model_3d_draws_the_ground_of_a_dem_and_the_trace_on_it(solved):
    trace, mesh, _, model = solved
    x0, y0 = mesh.nodes[:, :2].mean(axis=0)

    def hill(x, y):                                            # from 300 m up to 1 km over the middle of the fault
        return 300.0 + 700.0 * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / 6e3 ** 2)

    engine = TopographyTDE(hill, trace.local_frame(), trace, footprint=mesh.nodes[:, :2], depth=8e3, top_depth=0.0,
                           datum=0.0, element_size=2e3, max_elements=800)
    model = copy(model)                                        # only the drawing: the slip is the flat model's
    model.options = {**model.options, "topography": engine.description()}

    fig, axes = plot_model_3d(model, trace=trace)
    (ax,) = axes
    assert ax.get_zlabel() == "Elevation (km)"
    assert ax.get_zlim()[1] > 0.9 and ax.get_zlim()[0] < -7.9
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["surface trace", "ground (DEM)"]
    height = ax.lines[0].get_data_3d()[2]                      # km: the trace climbs the hill and comes down
    assert height.max() == pytest.approx(1.0, abs=0.1) and height.min() < 0.6
    fig.canvas.draw()
    plt.close(fig)
