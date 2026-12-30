"""Several faults found in the data: separate lines, a second fault in what the first leaves, a second one held on its
trace, and what is said when one fault was asked for and the data hold two."""

from types import SimpleNamespace

import numpy as np
import pytest

from slipsolve import (FaultMesh, FaultTrace, HalfSpaceTDE, LosGrid, RectangleInversion, find_trace, find_traces,
                       invert)
from slipsolve import joint
from slipsolve.auto import is_discontinuity
from slipsolve.discontinuity import _stacks, joins_faults, refine_trace
from slipsolve.joint import (JointResult, _background, _redrawn, _Source, _stands_out, _unexplained,
                             drawn_traces)
from slipsolve.sampling import Observations
from test_slip_supplied import FAULT, FRAME, _grids, _moment, _source, _trace

#: A left-lateral fault across the strike of `FAULT`, with about half its moment.
OTHER_TRACE = _trace([3e3, 9e3, 14e3], [1e3, -2e3, -5e3])
OTHER = _source([3e3, 9e3, 14e3], [1e3, -2e3, -5e3], 90.0, 0.0, 7e3, strike_slip=0.8)
FAULT_TRACE = _trace([-2e3, 0.0, 1.5e3], [-8e3, 0.0, 8e3])
#: Flat faults on coarse meshes: quicker.
QUICK = dict(source="shear", frame=FRAME, fit_kwargs={"families": ()}, geometry_kwargs=dict(down_dip_levels=5,
                                                                                            edge_length=3e3))


@pytest.fixture(scope="module")
def crossing():
    return _grids([FAULT, OTHER])


def _off(trace, truth):
    """The rms distance of `trace` from `truth`, m."""
    x, y = trace.resample(500.0, FRAME).to_local(FRAME)
    return float(np.sqrt(np.mean(truth.distance(x, y, FRAME) ** 2)))


# -- the second trace ------------------------------------------------------------------------------------------------
def test_find_traces_draws_the_second_fault_beside_the_errors_of_the_first(crossing):
    """The first fault's model is 15 percent short, so that what it leaves is largest along that fault."""
    def short(x, y):
        return 0.85 * HalfSpaceTDE().forward(*FAULT, x, y)

    model = SimpleNamespace(mesh=FAULT[0], forward=short)
    left = _unexplained(_stacks(crossing), FRAME, [model], [FAULT_TRACE], 1500.0)
    found = [f for f in find_traces(left, FRAME) if is_discontinuity(f) and _stands_out(f, left)]
    assert found and _off(found[0].trace, OTHER_TRACE) < 400.0
    assert found[0].trace.length(FRAME) > 0.6 * OTHER_TRACE.length(FRAME)


def test_find_traces_sees_no_fault_in_noise_or_over_a_buried_one():
    buried = _source([-2e3, 0.0, 1.5e3], [-8e3, 0.0, 8e3], 75.0, 3e3, 9e3, strike_slip=-1.2)
    for sources in ([(FAULT[0], 0.0 * FAULT[1])], [buried]):
        stacks = _stacks(_grids(sources))
        assert not [f for f in find_traces(stacks, FRAME) if is_discontinuity(f) and _stands_out(f, stacks)]


def test_a_line_along_two_faults_is_not_taken_for_one(crossing):
    """The faults nearly meet, and one line through the strongest gradients follows half of one and all of the other."""
    stacks = _stacks(crossing)
    whole, lines = find_trace(stacks, FRAME), find_traces(stacks, FRAME)
    assert joins_faults(whole, lines, FRAME)
    for truth in (FAULT_TRACE, OTHER_TRACE):
        assert sum(_off(line.trace, truth) < 400.0 for line in lines) == 1                 # each fault once
        assert min(_off(truth, line.trace) for line in lines) < 400.0                      # and most of it
    first, second = drawn_traces(stacks, FRAME, 2)
    assert _off(first.trace, OTHER_TRACE) < 400.0 and _off(second.trace, FAULT_TRACE) < 400.0
    assert [_off(f.trace, FAULT_TRACE) < 400.0 for f in drawn_traces(stacks, FRAME, 2, [OTHER_TRACE])] == [True]
    one, = drawn_traces(_stacks(_grids([FAULT])), FRAME, 2)                           # one fault is not drawn twice
    assert _off(one.trace, FAULT_TRACE) < 800.0 and _off(FAULT_TRACE, one.trace) < 400.0


def test_a_line_cut_short_is_drawn_again_without_the_other_faults_motion(crossing):
    stacks = _stacks(crossing)
    half = FaultTrace(OTHER_TRACE.lon[1:], OTHER_TRACE.lat[1:], name="half")
    obs = Observations.concat([Observations.from_los(g, name=n, frame=FRAME, rms_min=0.01, width_min=1500.0,
                                                     width_max=8e3) for n, g in crossing.items()], normalize="none")
    sources = []
    for trace in (FAULT_TRACE, half):
        s = _Source("step", trace.name, "shear", trace=trace,
                    trace_fit=refine_trace(stacks, trace, FRAME, min_gain=0.0))
        s.used = "shear"
        s.mesh = FaultMesh.curved(trace, FRAME, uniform_dip=90.0, max_depth=8e3, edge_length=2.5e3)
        sources.append(s)
    model = _background(sources, obs, HalfSpaceTDE(), "offset")
    found = _redrawn(sources[1], 1, model, stacks, FRAME)
    assert found is not None and _off(found.trace, OTHER_TRACE) < 400.0
    assert found.trace.length(FRAME) > 1.3 * half.length(FRAME)
    assert _redrawn(sources[0], 0, model, stacks, FRAME) is None                 # the other was whole already


# -- the whole route -------------------------------------------------------------------------------------------------
def test_two_faults_are_found_in_the_data(crossing):
    result = invert(crossing, n_sources=2, **QUICK)
    first, second = sorted(result.faults, key=lambda f: _off(f.trace, FAULT_TRACE))
    assert first.how == second.how == "step"
    assert _off(first.trace, FAULT_TRACE) < 1500.0 and _off(second.trace, OTHER_TRACE) < 1500.0
    assert first.moment == pytest.approx(_moment(*FAULT), rel=0.25)
    assert second.moment == pytest.approx(_moment(*OTHER), rel=0.35)
    assert np.average(first.strike_slip, weights=first.mesh.areas) < 0 < np.average(
        second.strike_slip, weights=second.mesh.areas)                                  # right-lateral, left-lateral
    assert abs(second.dip - 90.0) < 15.0
    assert result.rms < result.rectangles_rms and "WARNING" not in result.summary() and not result.alike


def test_a_fault_keeps_its_shape_when_the_new_one_makes_the_fit_of_all_worse(crossing, monkeypatch, capsys):
    def reshaped(how, trace, *args, **kwargs):
        """In place of the search for a shape: the first fault's own, and for the second one on a line 8 km away."""
        astray = _off(trace, OTHER_TRACE) < 1500.0
        x, y = trace.to_local(FRAME)
        mesh = FaultMesh.curved(_trace(x + 4e3 * astray, y + 7e3 * astray), FRAME, uniform_dip=90.0 if astray else 75.0,
                                max_depth=9e3, edge_length=3e3)
        geometry = SimpleNamespace(mesh=mesh, model=None, beside=None, planar_dip=None, covariance=None)
        return trace, geometry, None, "shear"

    monkeypatch.setattr(joint, "_distributed", reshaped)
    monkeypatch.setattr(joint, "_senses", lambda model, sources: [(0, 0, 0)] * len(sources))
    result = invert(crossing, [FAULT_TRACE, OTHER_TRACE], refine=False, verbose=True, **QUICK)
    said = capsys.readouterr().out
    assert "source-2: left as it was: with the new shape all together leave" in said
    assert "source-1: left as it was" not in said                             # a millimetre more or less is no reason
    top = result.faults[1].mesh.nodes[result.faults[1].mesh.nodes[:, 2] > -1.0]
    assert OTHER_TRACE.distance(top[:, 0], top[:, 1], FRAME).mean() < 1000.0
    assert result.faults[0].moment == pytest.approx(_moment(*FAULT), rel=0.25)
    assert result.faults[1].moment == pytest.approx(_moment(*OTHER), rel=0.35)


def test_a_joint_fit_says_when_it_is_worse_than_its_rectangles_and_which_kinds_are_not_settled():
    result = JointResult([], SimpleNamespace(variance_reduction=80.0, smoothing=1.0), None)
    assert "WARNING" not in result.summary() and "settle" not in result.summary()
    result.rms, result.rectangles_rms = 0.022, 0.02
    assert "WARNING" not in result.summary()
    result.rms, result.alike = 0.04, [("opening", "opening")]
    text = result.summary()
    assert "leaves 40.0 mm rms where the rectangles it started from leave 20.0" in text
    assert "as rectangles, opening and opening on them fit about as well" in text


def test_a_second_fault_is_mentioned_when_one_was_asked_for(crossing):
    result = invert(crossing, trace=FAULT_TRACE, **QUICK)
    assert result.another is not None and _off(result.another.trace, OTHER_TRACE) < 600.0
    assert "there may be another fault" in result.summary()
    alone = invert(_grids([FAULT]), trace=FAULT_TRACE, **QUICK)
    assert alone.another is None and "another fault" not in alone.summary()


# -- an error of the unwrapping --------------------------------------------------------------------------------------
def _with_a_block(grids, name="asc"):
    """`grids` with a block of one product a C-band fringe off."""
    los = grids[name].ds["los"]
    block = (np.abs(los["x"] - 9e3) < 7e3) & (np.abs(los["y"] + 6e3) < 8e3)
    return {**grids, name: LosGrid(grids[name].ds.assign(los=los + 0.0277 * block))}


def test_the_edge_of_a_block_unwrapped_wrongly_is_not_taken_for_a_fault():
    """The block's step is in one product only and the same all along. A fault's is neither."""
    buried = _source([-2e3, 0.0, 1.5e3], [-8e3, 0.0, 8e3], 75.0, 3e3, 9e3, strike_slip=-0.3)
    grids, seams = _with_a_block(_grids([buried])), []
    assert drawn_traces(_stacks(grids), FRAME, 2, seams=seams) == []
    assert seams and {line.seam for line in seams} == {"asc"}
    assert "may be an error of that product" in seams[0].summary()
    beside = _stacks(_with_a_block(_grids([FAULT])))                               # and a fault is still a fault
    assert _off(drawn_traces(beside, FRAME)[0].trace, FAULT_TRACE) < 400.0
    alone = find_traces({"asc": grids["asc"]}, FRAME)                        # one product cannot tell the two apart
    assert alone and alone[0].seam is None
    line = seams[0]
    line.step["asc"] = line.step["asc"] * np.where(line.s < 0.5 * line.s.max(), 1.0, -1.0)
    assert line.seam == "asc"                                       # a line that goes on along the block's other side
    line.step["desc"] = np.where(np.arange(line.s.size) < 0.4 * line.s.size, line.step["desc"], np.nan)
    assert line.seam is None                                        # nor one beside another that hardly covers it


def test_you_are_told_of_a_step_that_is_not_taken_for_a_fault():
    buried = _source([-2e3, 0.0, 1.5e3], [-8e3, 0.0, 8e3], 75.0, 3e3, 9e3, strike_slip=-0.3)
    with pytest.warns(RuntimeWarning, match="asc has a step of 2.[78] cm"):
        result = invert(_with_a_block(_grids([buried])), particles=0, **QUICK)
    assert result.route == "rectangle" and result.seams
    assert "no displacement discontinuity that looks like a fault's" in result.summary()
    assert "WARNING. asc has a step" in result.summary()


# -- a rectangle held on its trace -----------------------------------------------------------------------------------
def test_a_held_rectangle_stays_on_its_trace(crossing):
    obs = Observations.concat([Observations.from_los(g, name=n, frame=FRAME, rms_min=0.01, width_min=1500.0,
                                                     width_max=8e3) for n, g in crossing.items()], normalize="none")
    fit = RectangleInversion(obs, trace=OTHER_TRACE, source="shear", particles=0, hold=True).fit()
    best = fit.best
    assert best["top"] == 0.0 and best["length"] <= 1.01 * OTHER_TRACE.length(FRAME)
    assert abs((best["strike"] - 118.0 + 90.0) % 180.0 - 90.0) < 5.0
    with pytest.raises(ValueError, match="hold"):
        RectangleInversion(obs, hold=True)
