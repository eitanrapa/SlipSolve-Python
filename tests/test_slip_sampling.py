"""Pins the quadtree sampler and the `Observations` container.

Two properties matter beyond "it returns some points". First, the cells must
actually *adapt* -- fine where the field is rough, coarse where it is smooth --
or the decimation is just a stride. Second, the look vectors must be averaged
over exactly the pixels the displacement was averaged over; in the reference that
consistency is arranged by replaying stored cell index lists, and getting it
wrong would pair a displacement with a viewing geometry from somewhere else.
"""

import numpy as np
import pytest
from slip_synthetic import analytic_los_stack

from slipsolve import FaultTrace
from slipsolve.sampling import Observations

_LON = np.array([-68.681, -68.300, -67.900, -67.500, -67.100, -66.700, -66.523])
_LAT = np.array([10.410, 10.490, 10.540, 10.565, 10.595, 10.620, 10.630])


@pytest.fixture
def trace():
    return FaultTrace(_LON, _LAT, name="test_fault")


@pytest.fixture
def frame(trace):
    return trace.local_frame()


def _sample(trace, frame, **kwargs):
    stack = analytic_los_stack(trace, frame, spacing=kwargs.pop("spacing", 1000.0),
                              noise=kwargs.pop("noise", 0.0),
                              nan_rows=kwargs.pop("nan_rows", 0),
                              sign=kwargs.pop("sign", 1))
    kwargs.setdefault("rms_min", 0.008)
    kwargs.setdefault("width_min", 2500.0)
    kwargs.setdefault("width_max", 20000.0)
    kwargs.setdefault("exclude_within", 3000.0)
    return Observations.from_los(stack, frame=frame, trace=trace, **kwargs)


# -- adaptivity --------------------------------------------------------------

def test_cells_are_fine_near_the_fault_and_coarse_far_away(trace, frame):
    """The point of a quadtree: resolution follows the field, not a fixed stride."""
    obs = _sample(trace, frame)
    d = trace.distance(obs.ds["x"].values, obs.ds["y"].values, frame)
    near = obs.ds["cell_size"].values[d < 15e3]
    far = obs.ds["cell_size"].values[d > 60e3]
    assert near.size > 10 and far.size > 10
    assert near.mean() < 0.5 * far.mean()


def test_decimation_is_substantial(trace, frame):
    obs = _sample(trace, frame)
    assert obs.ds.attrs["n_raw_valid"] > 50 * obs.n


def test_a_smooth_field_needs_far_fewer_samples(trace, frame):
    """Raising the roughness threshold must coarsen the mesh of cells."""
    fine = _sample(trace, frame, rms_min=0.002)
    coarse = _sample(trace, frame, rms_min=0.05)
    assert coarse.n < fine.n


def test_cell_size_bounds_are_respected(trace, frame):
    obs = _sample(trace, frame, width_min=4000.0, width_max=16000.0)
    # cell_size is the mean of the two side lengths, so the bounds are on that.
    assert obs.ds["cell_size"].min() >= 3500.0
    assert obs.ds["cell_size"].max() <= 16500.0


# -- consistency -------------------------------------------------------------

def test_look_vectors_stay_unit_length(trace, frame):
    """Averaging three components of a unit vector shortens it; we renormalise.

    If this drifts, ``los_up == cos(incidence)`` stops holding and every
    projected Green's function is scaled by a slowly varying factor.
    """
    obs = _sample(trace, frame)
    norm = np.sqrt(obs.ds["look_e"] ** 2 + obs.ds["look_n"] ** 2 + obs.ds["look_u"] ** 2)
    np.testing.assert_allclose(norm.values, 1.0, atol=1e-12)


def test_samples_avoid_the_fault_trace(trace, frame):
    """Green's functions are singular on the fault, so samples must be kept off it."""
    obs = _sample(trace, frame, exclude_within=5000.0)
    d = trace.distance(obs.ds["x"].values, obs.ds["y"].values, frame)
    assert d.min() > 5000.0


def test_exclusion_needs_a_trace(trace, frame):
    stack = analytic_los_stack(trace, frame, spacing=2000.0)
    with pytest.raises(ValueError, match="needs a trace"):
        Observations.from_los(stack, frame=frame, exclude_within=1000.0)


def test_sign_attribute_is_provenance_and_is_not_re_applied(trace, frame):
    """`attrs["sign"]` must not touch `los`. The sampler takes it as-is.

    A stack's `los` is positive toward the sensor whatever `sign` was passed,
    because `slipsolve._geo.phase_to_los` applied it when the stack was built.
    Multiplying by it a second time would square it to +1 and silently undo the
    very correction `sign=-1` exists to make.

    That is not cosmetic: it fits a slip model with the wrong sense of motion on
    every track at once, and the variance reduction cannot reveal it. Two stacks
    holding the same displacement must sample identically no matter what they
    are labelled.
    """
    positive = _sample(trace, frame, sign=1)
    negative = _sample(trace, frame, sign=-1)
    np.testing.assert_allclose(negative.ds["los"].values, positive.ds["los"].values,
                               rtol=1e-6)


def test_sign_attribute_is_validated(trace, frame):
    """Still read far enough to reject a value that means nothing."""
    stack = analytic_los_stack(trace, frame, spacing=1500.0)
    stack.ds.attrs["sign"] = 0
    with pytest.raises(ValueError, match="sign attribute"):
        Observations.from_los(stack, frame=frame, trace=trace, exclude_within=3000.0)


def test_missing_swath_is_dropped_not_averaged(trace, frame):
    """NaN rows must not leak into a cell mean."""
    obs = _sample(trace, frame, nan_rows=40)
    assert np.all(np.isfinite(obs.ds["los"].values))
    assert obs.n > 100


def test_mostly_invalid_cells_are_discarded(trace, frame):
    strict = _sample(trace, frame, nan_rows=60, min_valid_fraction=0.95)
    loose = _sample(trace, frame, nan_rows=60, min_valid_fraction=0.05)
    assert strict.n <= loose.n


# -- container ---------------------------------------------------------------

def test_concat_weighting_modes(trace, frame):
    obs = _sample(trace, frame)
    before = obs.ds["weight"].values.copy()
    ds = obs.ds.copy(deep=True)
    ds["track"] = ("obs", np.full(obs.n, "other", dtype=object))
    ds.attrs["tracks"] = ["other"]
    other = Observations(ds)

    for mode, expected in (("none", 1.0),
                           ("sqrt_count", 1.0 / np.sqrt(obs.n)),
                           ("count", 1.0 / obs.n)):
        merged = Observations.concat([obs, other], normalize=mode)
        assert merged.n == 2 * obs.n
        np.testing.assert_allclose(merged.ds["weight"].values, expected, rtol=1e-12)

    # one track in two pieces is one track of twice the rows
    twice = Observations.concat([obs, obs])
    np.testing.assert_allclose(twice.ds["weight"].values, 1.0 / np.sqrt(2 * obs.n), rtol=1e-12)

    # concat must not reach back into its inputs: Dataset.copy() is shallow, and
    # the same object appearing twice would otherwise be scaled twice.
    np.testing.assert_array_equal(obs.ds["weight"].values, before)

    with pytest.raises(ValueError, match="normalize must be"):
        Observations.concat([obs], normalize="magic")


def test_concat_applies_named_track_weights(trace, frame):
    obs = _sample(trace, frame)
    merged = Observations.concat([obs], normalize="none", weights={"track": 3.0})
    np.testing.assert_allclose(merged.ds["weight"].values, 3.0)


def test_concat_keeps_the_sampling_method_across_tracks(trace, frame):
    """`field` must survive concat even when the per-scene numbers differ.

    `combine_attrs="drop_conflicts"` compares the `quadtree` dicts whole, and
    `rms_min`/`width_min`/`exclude_within` are measured *per scene* -- so any
    real multi-track set conflicts and would lose the key entirely, `field`
    with it. A model-driven set would then read back as a coarse data-driven one,
    silently: the L-curve it produces is right, but labelled and filed as the
    wrong kind. Single-track sets never exercise this.
    """
    a = _sample(trace, frame, name="A", rms_min=0.008, width_min=2500.0)
    b = _sample(trace, frame, name="B", rms_min=0.011, width_min=3500.0)
    for obs in (a, b):                      # what a model-driven round stamps
        obs.ds.attrs["quadtree"] = {**obs.ds.attrs["quadtree"], "field": "model"}

    combined = Observations.concat([a, b])

    assert combined.ds.attrs["quadtree"]["field"] == "model"
    # ...and only what they agree on: the per-scene numbers are not shared.
    assert "rms_min" not in combined.ds.attrs["quadtree"]
    # They are kept beside it rather than dropped, so the record survives.
    per_track = combined.ds.attrs["quadtree_per_track"]
    assert per_track["A"]["rms_min"] == pytest.approx(0.008)
    assert per_track["B"]["width_min"] == pytest.approx(3500.0)


def test_concat_refuses_mixed_frames(trace, frame):
    from slipsolve import LocalFrame

    a = _sample(trace, frame)
    b = Observations.from_los(
        analytic_los_stack(trace, frame, spacing=2000.0),
        frame=LocalFrame(-67.0, 10.0), trace=trace,
        rms_min=0.008, width_min=2500.0, width_max=20000.0, exclude_within=3000.0,
    )
    with pytest.raises(ValueError, match="same LocalFrame"):
        Observations.concat([a, b])


def test_persist_round_trip(trace, frame, tmp_path):
    from slip_synthetic import Workspace

    obs = _sample(trace, frame)
    ws = Workspace(tmp_path / "ws")
    stored = obs.persist(ws, "obs")
    assert stored.n == obs.n
    np.testing.assert_allclose(stored.ds["los"].values, obs.ds["los"].values)
    assert stored.tracks == obs.tracks
    assert stored.frame.matches(obs.frame)


def test_empty_result_is_an_error_not_an_empty_set(trace, frame):
    with pytest.raises(ValueError, match="removed every sample"):
        _sample(trace, frame, exclude_within=1e7)


def test_a_geographic_grid_is_sampled_in_metres():
    """The widths are metres on a grid in degrees too: the same field samples as it does on a lattice."""
    from slipsolve.readers import los_grid, on_lattice

    lon = np.arange(-68.5, -67.5, 0.01)
    lat = np.arange(10.9, 10.1, -0.01)
    LON, LAT = np.meshgrid(lon, lat)
    los = 0.6 / np.pi * np.arctan((LAT - 10.5) / 0.05) + 0.003 * np.random.default_rng(0).standard_normal(LON.shape)
    look = [np.full(LON.shape, v / np.sqrt(0.6 ** 2 + 0.1 ** 2 + 0.79 ** 2)) for v in (-0.6, -0.1, 0.79)]
    grid = los_grid(los, lon, lat, look, crs="EPSG:4326", name="geo")
    trace = FaultTrace(np.array([-68.5, -67.5]), np.array([10.5, 10.5]), name="t")
    frame = trace.local_frame()
    kwargs = dict(name="geo", frame=frame, trace=trace, rms_min=0.005, width_min=2000.0, width_max=20000.0,
                  exclude_within=2000.0)
    obs = Observations.from_los(grid, **kwargs)
    ref = Observations.from_los(on_lattice({"geo": grid}, frame, spacing=1000.0,
                                           bounds=(-50e3, 50e3, -40e3, 40e3))["geo"], **kwargs)
    assert 0.5 < obs.n / ref.n < 2.0, (obs.n, ref.n)
    size = obs.ds["cell_size"].values
    assert 2000.0 <= size.min() < 2500.0 and size.max() < 25e3, "cells measured in metres"


def test_concat_normalises_per_track_whatever_the_nesting():
    rng = np.random.default_rng(0)
    trace = FaultTrace(np.array([-68.5, -67.5]), np.array([10.5, 10.5]), name="t")
    frame = trace.local_frame()

    def track(name, n):
        x, y = rng.uniform(-30e3, 30e3, n), rng.uniform(-20e3, 20e3, n)
        return Observations.from_points(x, y, rng.normal(0.0, 0.01, n), (0.0, 0.0, 1.0), np.full(n, 0.01),
                                        name=name, frame=frame, epsg=None)

    a, b, c = track("a", 30), track("b", 120), track("c", 50)
    flat = Observations.concat([a, b, c])
    for nested in (Observations.concat([Observations.concat([a, b]), c]),
                   Observations.concat([Observations.concat([a, b], normalize="none"), c]),
                   Observations.concat([Observations.concat([a, b], normalize="count"), c])):
        np.testing.assert_allclose(nested.ds["weight"].values, flat.ds["weight"].values, rtol=1e-12)
    for name, n in (("a", 30), ("b", 120), ("c", 50)):
        w = flat.ds["weight"].values[flat.track_mask(name)]
        assert np.sum((w * 0.01) ** 2) == pytest.approx(1.0), "every track's total influence is one"
    raw = Observations.concat([flat, track("d", 10)], normalize="none")
    np.testing.assert_allclose(raw.ds["weight"].values[raw.track_mask("a")], 100.0, rtol=1e-12)


def test_a_cell_average_is_modelled_as_an_average(trace, frame):
    """Near the fault a cell's mean differs from the value at its centroid; the inversion models the mean."""
    from slip_synthetic import forward_los_stack, tapered_slip

    from slipsolve import FaultMesh, SlipInversion

    mesh = FaultMesh.vertical(trace, frame, max_depth=15e3, edge_length=6e3)
    truth = tapered_slip(mesh, peak=-2.0)
    stack = forward_los_stack(mesh, truth, trace, frame, spacing=1000.0, half_y=40e3)
    misfit, straddling = {}, {}
    for quadrature in (True, False):
        obs = Observations.from_los(stack, name="asc", frame=frame, trace=trace, rms_min=0.03, width_min=3000.0,
                                    width_max=15000.0, exclude_within=1000.0, quadrature=quadrature)
        residual = SlipInversion(mesh, obs).g @ truth - obs.ds["los"].values
        # a cell that the trace runs through holds a jump, which a few points average less well
        crosses = trace.distance(obs.ds["x"].values, obs.ds["y"].values, frame) < 0.75 * obs.ds["cell_size"].values
        misfit[quadrature] = float(np.sqrt(np.mean(residual[~crosses] ** 2)))
        straddling[quadrature] = float(np.sqrt(np.mean(residual[crosses] ** 2)))
    assert misfit[True] < 0.2 * misfit[False] and straddling[True] < 0.5 * straddling[False], (misfit, straddling)
