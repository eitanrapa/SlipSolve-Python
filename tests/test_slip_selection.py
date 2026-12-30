"""Pins the smoothing-weight selection.

`NormalSystem` must be the system `SlipInversion.solve` minimises, so a weight chosen on
one means the same on the other; a weight and an effective rank must invert each other;
the slabs must partition the rows; and the cross-validation must find an interior
minimum on a planted fault, alone and averaged over shifted partitions. The recovery
check's closed form must be the average over noisy data sets.
"""

import json

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve, cholesky

from slipsolve import FaultMesh, FaultTrace, Observations, SlipInversion
from slipsolve.selection import (NormalSystem, RankChoice, choose_rank, heldout_residuals, recovery_check,
                                 slab_folds)

import slip_synthetic as ss

_LON = np.array([-68.9, -68.65, -68.4, -68.15])
_LAT = np.array([10.50, 10.52, 10.53, 10.55])
SOLVE = dict(ss_ratio=1.0, ds_ratio=3.0, boundary_ratio=1.0, sides=("bottom", "left", "right"),
             polarity=(-1, 0, 0), strike=(-8.0, 8.0), dip=(-3.0, 3.0))


@pytest.fixture(scope="module")
def problem():
    trace = FaultTrace.from_lonlat(_LON, _LAT, name="selection")
    frame = trace.local_frame()
    mesh = FaultMesh.vertical(trace, frame, max_depth=15e3, edge_length=6e3)
    slip = ss.tapered_slip(mesh, peak=-2.0, along_width=25e3, locking_depth=10e3)
    obs = Observations.concat([
        Observations.from_los(
            ss.forward_los_stack(mesh, slip, trace, frame, geometry=geometry, spacing=4000.0,
                                 half_x=70e3, half_y=40e3, noise=0.002, seed=seed),
            name=geometry, frame=frame, trace=trace, rms_min=0.003, width_min=4000.0,
            width_max=30000.0, exclude_within=2000.0)
        for seed, geometry in enumerate(("asc", "desc"))])
    inv = SlipInversion(mesh, obs, basis="node", ramp="offset")
    x, y = frame.to_local(_LON, _LAT)
    direction = (float(x[-1] - x[0]), float(y[-1] - y[0]))
    return inv, obs, direction


def test_normal_system_is_the_solvers_system(problem):
    inv, _, _ = problem
    system = NormalSystem(inv, **SOLVE)
    for lam in (0.3, 3.0):
        x = system.solve(lam)
        reference = inv.solve(smoothing=lam, method="active_set", **SOLVE).x
        np.testing.assert_allclose(x, reference, atol=1e-8 * np.abs(reference).max())


def test_weight_and_rank_invert_each_other(problem):
    inv, _, _ = problem
    system = NormalSystem(inv, **SOLVE)
    ranks = [system.rank(lam) for lam in (0.1, 1.0, 10.0)]
    assert ranks[0] > ranks[1] > ranks[2]
    for rank in (8.0, 20.0):
        assert system.rank(system.lam_for_rank(rank)) == pytest.approx(rank, abs=0.05)
    with pytest.raises(ValueError, match="outside"):
        system.lam_for_rank(1e6)


def test_rank_holds_where_the_normal_matrix_cannot_be_factorised(problem):
    """`lam_for_rank` brackets with a weight of 1e10, where the normal matrix's condition number passes 1/eps."""
    system = NormalSystem(problem[0], **SOLVE)
    limit = system.rank(1e6)
    for lam in (1e8, 1e10, 1e12):
        assert system.rank(lam) == pytest.approx(limit, abs=1e-6)


def test_a_full_covariance_is_refused(problem):
    inv, _, _ = problem
    inv._chol = {"asc": None}
    try:
        with pytest.raises(ValueError, match="per-row weights"):
            NormalSystem(inv, **SOLVE)
    finally:
        inv._chol = None


def test_slabs_partition_the_rows_along_the_fault(problem):
    _, obs, direction = problem
    labels, width = slab_folds(obs, 6, direction)
    assert labels.shape == (obs.n,) and width > 0
    assert set(np.unique(labels)) == set(range(labels.max() + 1))
    axis = np.asarray(direction) / np.linalg.norm(direction)
    t = obs.ds["x"].values * axis[0] + obs.ds["y"].values * axis[1]
    means = [t[labels == k].mean() for k in range(labels.max() + 1)]
    assert np.all(np.diff(means) > 0), "slabs are numbered along the fault"
    shifted, _ = slab_folds(obs, 6, direction, shift=0.5)
    assert not np.array_equal(shifted, labels)
    # a span leaves the extent to its rows; the others join the end slabs
    span = np.zeros(obs.n, bool)
    span[: obs.n // 2] = True
    labels_span, width_span = slab_folds(obs, 6, direction, span=span)
    assert width_span != width and labels_span.shape == (obs.n,)


def test_cross_validation_finds_an_interior_minimum(problem):
    inv, obs, direction = problem
    system = NormalSystem(inv, **SOLVE)
    folds, _ = slab_folds(obs, 6, direction)
    choice = choose_rank(system, folds, ranks=(3.0, 120.0))
    assert isinstance(choice, RankChoice)
    assert 3.0 < choice.rank < 120.0
    assert choice.inside(choice.rank)
    assert choice.table.refine.any(), "a single partition is refined around its minimum"
    json.dumps(choice.to_dict(), default=float)
    # every row of the table is reproduced by the held-out residuals at its weight
    row = choice.table.iloc[len(choice.table) // 2]
    r = heldout_residuals(system, folds, row.lam)
    assert np.sqrt(np.mean(r[np.isfinite(r)] ** 2)) == pytest.approx(row.cv_rms, rel=1e-6)


def test_shifted_partitions_are_averaged(problem):
    inv, obs, direction = problem
    system = NormalSystem(inv, **SOLVE)
    partitions = [slab_folds(obs, 6, direction, shift=k / 3)[0] for k in range(3)]
    choice = choose_rank(system, partitions, ranks=(3.0, 120.0))
    assert len(choice.partition_ranks) == 3
    mean = choice.table[choice.table.partition == -1]
    single = choice.table[choice.table.partition == 0]
    assert len(mean) == len(single)
    stacked = np.mean([choice.table[choice.table.partition == k].cv_rms.to_numpy() for k in range(3)], axis=0)
    np.testing.assert_allclose(mean.cv_rms.to_numpy(), stacked)
    assert 3.0 < choice.rank < 120.0 and choice.inside(choice.rank)


def test_a_track_a_fold_starves_of_its_ramp_sits_that_fold_out(problem):
    """Two training rows for a plane's three columns: the fold's normal equations are singular for that track."""
    inv, obs, direction = problem
    axis = np.asarray(direction) / np.hypot(*direction)
    t = obs.ds["x"].values * axis[0] + obs.ds["y"].values * axis[1]
    lo, width = t.min(), np.ptp(t) / 6
    rng = np.random.default_rng(5)
    along = np.r_[rng.uniform(lo + 0.15 * width, lo + 0.85 * width, 40), lo + 1.3 * width, lo + 1.6 * width]
    across = np.r_[rng.uniform(15e3, 35e3, 40), 20e3, 25e3]
    x, y = along * axis[0] - across * axis[1], along * axis[1] + across * axis[0]
    look = np.array([0.6, -0.1, 0.79]) / np.linalg.norm([0.6, -0.1, 0.79])
    extra = Observations.from_points(x, y, rng.normal(0.0, 0.05, x.size) + 0.2, look, 0.05, name="rg",
                                     frame=inv.mesh.frame, epsg=None)
    both = Observations.concat([obs, extra], normalize="none")
    inversion = SlipInversion(inv.mesh, both, basis="node", ramp={"asc": "offset", "desc": "offset", "rg": "linear"})
    system = NormalSystem(inversion, **SOLVE)
    folds, _ = slab_folds(both, 6, direction)
    track = np.asarray(both.ds["track"].values).astype(str)
    assert np.bincount(folds[track == "rg"], minlength=6)[:2].tolist() == [40, 2]
    choice = choose_rank(system, folds, ranks=(5.0, 60.0))
    held = heldout_residuals(system, folds, choice.lam)
    rg = track == "rg"
    assert np.isnan(held[rg & (folds == 0)]).all(), "trained on two rows for three columns: not scored"
    assert np.isfinite(held[rg & (folds == 1)]).all() and np.isfinite(held[~rg]).all()


@pytest.mark.parametrize("lengths", [None, {"asc": 15e3, "desc": 8e3}])
def test_the_recovery_checks_error_is_the_average_over_noisy_data(problem, lengths):
    """The chosen slip, seen with 3000 draws of the assumed noise and inverted at each weight."""
    inv, obs, _ = problem
    system = NormalSystem(inv, **SOLVE)
    lam = system.lam_for_rank(40.0)
    check = recovery_check(system, lam, lengths)
    x = system.solve(lam)
    D, _, w = system.normal()
    aw = system.A * w[:, None]
    px, py = obs.ds["x"].values, obs.ds["y"].values
    rng = np.random.default_rng(0)
    noise = np.zeros((obs.n, 3000))
    for name in obs.tracks:
        k = np.flatnonzero(obs.ds["track"].values == name)
        length = (lengths or {}).get(name)
        r = np.hypot(px[k, None] - px[k], py[k, None] - py[k])
        c = np.exp(-r / length) if length else np.eye(k.size)
        noise[k] = cholesky(c + 1e-10 * np.eye(k.size), lower=True) @ rng.standard_normal((k.size, 3000))
    data = (aw @ x)[:, None] + check.noise_level * noise
    n2 = 2 * system.n
    area = np.tile(inv.basis.lumped_areas(), 2)
    for row in check.table.iloc[[0, 5, 9, 12, -1]].itertuples():
        back = cho_solve(cho_factor(D + system.damping(row.lam)), aw.T @ data)
        miss = np.mean(area @ (back - x[:, None])[:n2] ** 2)
        assert row.error == pytest.approx(np.sqrt(miss / (area @ x[:n2] ** 2)), rel=0.03)
    np.testing.assert_allclose(check.table.error, np.hypot(check.table.smoothing, check.table.noise))


def test_the_recovery_check_reports_the_best_weight_beside_the_chosen_one(problem):
    inv, obs, direction = problem
    system = NormalSystem(inv, **SOLVE)
    choice = choose_rank(system, slab_folds(obs, 6, direction)[0], ranks=(3.0, 120.0))
    before = choice.to_dict()
    check = recovery_check(system, choice.lam)
    assert choice.to_dict() == before and check.chosen_lam == choice.lam
    assert check.chosen_rank == pytest.approx(choice.rank, rel=1e-6)
    assert check.rank == pytest.approx(system.rank(check.lam), rel=1e-6)
    assert check.error == check.table.error.min() <= check.chosen_error and not check.edge
    assert np.all(np.diff(check.table.lam) > 0) and np.all(np.diff(check.table["rank"]) < 0)
    assert np.all(np.diff(check.table.noise) < 0), "more smoothing lets less noise through"
    json.dumps(check.to_dict())
    shared = recovery_check(system, choice.lam, {"asc": 15e3, "desc": 8e3})
    assert shared.rank < check.rank, "noise that neighbours share is not averaged away, so it asks for more smoothing"
    with pytest.raises(ValueError, match="do not have"):
        recovery_check(system, choice.lam, {"asc": 10e3, "dsc": 10e3})


def test_the_recovery_check_leaves_fixed_slip_out(problem):
    """No dip-slip allowed: the check is that of the strike-slip alone, whatever the dip-slip columns hold."""
    inv, obs, _ = problem
    fixed = {**SOLVE, "polarity": None, "strike": (-8.0, 8.0), "dip": (0.0, 0.0)}
    system = NormalSystem(inv, **fixed)
    lam = 1.0
    check = recovery_check(system, lam)
    n = system.n
    alone = np.r_[0:n, 2 * n:system.P]
    D, _, _ = system.normal()
    at = np.ix_(alone, alone)
    rank = np.trace(cho_solve(cho_factor(D[at] + system.damping(lam)[at]), D[at])[:n, :n])
    assert check.chosen_rank == pytest.approx(rank, rel=1e-6) and check.chosen_rank < system.rank(lam) - 1.0
