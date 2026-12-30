"""The fault or dike trace at the surface, from the step in the displacement data.

A fault that breaks the surface offsets the displacement field across its trace; a dike that reaches it does the
same in the horizontal components. This module finds that step in the full-resolution rasters (InSAR line of sight,
range and azimuth pixel offsets) and uses it to refine a mapped trace (`refine_trace`) or to draw one
(`find_trace`).

Along the trace, at stations a kilometre or so apart, each raster is profiled across strike. At each candidate
position of the step, every track is fitted with its own straight line on each side, and the positions are weighed
by how well all tracks are fitted together. A station counts only if the data call for a sharp jump: it must be
well above the noise, and fit better than a kink without a jump, than a smooth curve, and than the same step
blurred as a buried source blurs it. A fault or dike whose top is more than a few hundred metres down therefore
leaves the given trace as it is. Where the data are too curved for straight lines, as beside a gently dipping
fault, the step and the blurred step are compared again with a parabola on each side.
The detected positions are then joined by a smooth correction to the given trace (a Gaussian process, so isolated
bad picks are outvoted by their neighbours). Where no step is seen -- a blind section, a data gap -- the given
trace is kept. So is a given trace that the steps agree with to within the accuracy to which the data place them:
it is moved only if the data gain `MOVE_GAIN` in log evidence by a smooth correction, so that the scatter of the
picked positions does not roughen a good trace.

::

    from slipsolve.discontinuity import refine_trace

    found = refine_trace({"asc": asc, "desc": desc, "range": offsets}, mapped_trace)
    print(found.summary())
    trace = found.trace                      # sample the data and build the fault with this one
    obs = Observations.from_los(asc, trace=trace, frame=frame, exclude_within=500.0)
"""

import numpy as np
from scipy.spatial import cKDTree

from ._threads import thread_count
from .sampling import _frame_for, _pixel_metres, _to_frame, stack_epsg
from .trace import FaultTrace, _arc_length

#: A step must be this many standard errors above zero to count.
THRESHOLD = 5.0

#: And fit this much better (chi square) than a kink without a jump, than a smooth curve, and than the same
#: step blurred as a source buried `BURIED` bin widths down (or deeper) would blur it.
KINK_GAIN = 16.0
SMOOTH_GAIN = 9.0
SHARP_GAIN = 4.0
BURIED = (1.0, 2.0, 4.0, 8.0)

#: A trace is moved only if a smooth correction gains this much log evidence (odds of 20 to 1) over leaving it
#: where it is.
MOVE_GAIN = 3.0

_NOISE_FLOOR = 5e-4             # m: no data set is better than this
DRAWN_SMOOTHING = 8000.0        # `find_trace` smooths the line it draws over this distance along strike, m
GAP_PIXELS = 2.5                # `find_trace` bridges data gaps this many search pixels wide (a Gaussian sigma)
_MIN_SIDE = 4                   # bins needed on each side of a step
MIXED = 0.15                    # a bin this far from both sides, as a share of the jump, straddles the step


def _stacks(stacks):
    """`{name: stack}` from one stack, a sequence of them, or a mapping."""
    if isinstance(stacks, dict):
        return dict(stacks)
    if hasattr(stacks, "ds"):
        stacks = [stacks]
    out = {}
    for i, stack in enumerate(stacks):
        name = str(stack.ds.attrs.get("direction", f"track{i}"))
        out[name if name not in out else f"{name}_{i}"] = stack
    return out


class _Cloud:
    """The valid pixels of one raster near a trace, in the local frame, block-reduced to about `target` metres."""

    def __init__(self, stack, frame, pair, bounds, target):
        ds = stack.ds
        epsg = stack_epsg(ds)
        x, y = np.asarray(ds["x"].values, dtype=float), np.asarray(ds["y"].values, dtype=float)
        x0, x1, y0, y1 = bounds                                   # local metres
        edge_x = np.concatenate([np.linspace(x0, x1, 9), np.linspace(x0, x1, 9), np.full(9, x0), np.full(9, x1)])
        edge_y = np.concatenate([np.full(9, y0), np.full(9, y1), np.linspace(y0, y1, 9), np.linspace(y0, y1, 9)])
        if epsg is None:
            nx_, ny_ = edge_x, edge_y
        else:
            from pyproj import Transformer

            lon, lat = frame.to_lonlat(edge_x, edge_y)
            nx_, ny_ = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(lon, lat)
        cols = np.flatnonzero((x >= np.min(nx_)) & (x <= np.max(nx_)))
        rows = np.flatnonzero((y >= np.min(ny_)) & (y <= np.max(ny_)))
        self.x = self.y = self.value = np.zeros(0)
        self.pixel = float(target)
        if cols.size < 2 or rows.size < 2:
            return
        values = np.asarray(ds["los"].isel(pair=pair, y=rows, x=cols).values, dtype=float)
        x, y = x[cols], y[rows]
        dx, dy = _pixel_metres(x, y, frame, epsg)
        fx, fy = max(1, int(target // dx)), max(1, int(target // dy))
        if fx > 1 or fy > 1:
            ny_, nx_ = values.shape[0] // fy, values.shape[1] // fx
            if ny_ < 1 or nx_ < 1:
                return
            blocks = values[:ny_ * fy, :nx_ * fx].reshape(ny_, fy, nx_, fx).swapaxes(1, 2).reshape(ny_, nx_, fx * fy)
            with np.errstate(invalid="ignore"):
                count = np.isfinite(blocks).sum(axis=2)
                ordered = np.sort(blocks, axis=2)                       # NaNs sort last
                middle = np.clip((count - 1) // 2, 0, fx * fy - 1)
                low = np.take_along_axis(ordered, middle[..., None], axis=2)[..., 0]
                high = np.take_along_axis(ordered, np.clip(count // 2, 0, fx * fy - 1)[..., None], axis=2)[..., 0]
                values = np.where(count >= max(1, (fx * fy) // 4), 0.5 * (low + high), np.nan)
            x = x[:nx_ * fx].reshape(nx_, fx).mean(axis=1)
            y = y[:ny_ * fy].reshape(ny_, fy).mean(axis=1)
        self.pixel = float(np.sqrt(dx * fx * dy * fy))
        gx, gy = np.meshgrid(x, y)
        keep = np.isfinite(values)
        self.x, self.y = _to_frame(gx[keep], gy[keep], frame, epsg)
        self.value = values[keep]


def _project(trace, frame, x, y, reach, step):
    """`(along, across, near)` of points about a trace: arc length, signed distance (positive to the left)."""
    dense = trace.resample(step, frame)
    px, py = dense.to_local(frame)
    s = _arc_length(px, py)
    tx, ty = dense.tangents(frame)
    dist, i = cKDTree(np.column_stack([px, py])).query(np.column_stack([x, y]), distance_upper_bound=1.5 * reach)
    near = np.isfinite(dist)
    i = np.where(near, i, 0)
    ox, oy = x - px[i], y - py[i]
    along = s[i] + ox * tx[i] + oy * ty[i]
    across = -ox * ty[i] + oy * tx[i]
    near &= (np.abs(across) <= reach) & (along > -step) & (along < s[-1] + step)
    return along[near], across[near], near


def _bins(across, value, half_width, width):
    """`(position, median)` of the values in across-strike bins."""
    index = np.floor((across + half_width) / width).astype(int)
    order = np.lexsort((value, index))
    index, value, across = index[order], value[order], across[order]
    _, start, count = np.unique(index, return_index=True, return_counts=True)
    median = 0.5 * (value[start + (count - 1) // 2] + value[start + count // 2])
    position = np.add.reduceat(across, start) / count
    return position, median


def _curved_fits(c, y, candidates, end, start, width):
    """A step at each of `candidates` with a parabola on each side, the left one fitted to the bins before `end` and
    the right one to those from `start` on, and the step blurred: `(rss, jump, its variance per unit noise variance,
    [rss of the step blurred by each of BURIED])`."""
    x = c[None, :] - candidates[:, None]                                                    # (candidates, bins)
    u = x / np.ptp(c)
    sides = np.stack([np.ones_like(u), u, u * u], axis=2)

    def fit(share, weight):
        """The parabola of the left side, and what `share` of the right one adds to it."""
        a = np.concatenate([sides, sides * share[:, :, None]], axis=2)
        inverse = np.linalg.inv(np.einsum("uki,uk,ukj->uij", a, weight, a) + 1e-9 * np.eye(6))
        rhs = np.einsum("uki,uk,k->ui", a, weight, y)
        solved = np.einsum("uij,uj->ui", inverse, rhs)
        return np.maximum(weight @ (y * y) - np.einsum("ui,ui->u", solved, rhs), 0.0), solved[:, 3], inverse[:, 3, 3]

    k = np.arange(c.size)[None, :]
    right = (k >= start[:, None]).astype(float)
    rss, jump, variance = fit(right, right + (k < end[:, None]))
    blurred = [fit(0.5 + np.arctan(x / (depth * width)) / np.pi, np.ones_like(x))[0] for depth in BURIED]
    return rss, jump, variance, blurred


def _line_fits(c, y, split):
    """A straight line fitted to the first `split` points (for every split): `(rss, coefficients, stats)`."""
    one = np.ones_like(c)
    sums = np.concatenate([np.zeros((1, 6)), np.cumsum(np.column_stack([one, c, c * c, y, c * y, y * y]), axis=0)])
    n, sc, scc, sy, scy, syy = sums[split].T
    n_ = np.maximum(n, 1.0)
    mean = sc / n_
    sxx = np.maximum(scc - n_ * mean ** 2, 1e-9)
    slope = (scy - mean * sy) / sxx
    level = sy / n_ - slope * mean
    rss = np.maximum(syy - level * sy - slope * scy, 0.0)
    return rss, level, slope, mean, sxx, n


class _Profile:
    """One track's binned cross-strike profile at a station, fitted at every candidate step position, with a straight
    line on each side of the step or, if `curved`, a parabola."""

    def __init__(self, c, y, candidates, half_width, width, curved=False):
        self.n = c.size
        y = y - np.median(y)
        split = np.searchsorted(c, candidates)

        # A pixel astride the step averages the two sides (multilooked data, or a lon/lat grid resampled to metres),
        # which would make a sharp step look blurred. So a bin at the step whose value lies well between the two sides
        # is left out of both lines.
        above = np.clip(split, 1, c.size - 1)
        k = np.where(candidates - c[above - 1] <= c[above] - candidates, above - 1, above)        # the nearest bin
        end = np.where(k < split, k, split)                                   # of the left side, without that bin
        start = np.where(k >= split, k + 1, split)                            # of the right side, without it
        low, high = _line_fits(c, y, end), _line_fits(c[::-1], y[::-1], c.size - start)
        step = high[1] + high[2] * c[k] - low[1] - low[2] * c[k]
        share = (y[k] - low[1] - low[2] * c[k]) / np.where(step == 0.0, 1.0, step)
        astride = ((np.abs(c[k] - candidates) <= 0.5 * width) & (share > MIXED) & (share < 1.0 - MIXED)
                   & (end >= _MIN_SIDE) & (start <= c.size - _MIN_SIDE))
        end, start = np.where(astride, end, split), np.where(astride, start, split)
        self.usable = (end >= _MIN_SIDE) & (start <= c.size - _MIN_SIDE)

        # a line on each side of the step
        left = _line_fits(c, y, end)
        right = _line_fits(c[::-1], y[::-1], c.size - start)
        whole = np.linalg.lstsq(np.column_stack([np.ones_like(c), c]), y, rcond=None)[0]
        whole_rss = float(np.sum((y - whole[0] - whole[1] * c) ** 2))
        self.rss = np.where(self.usable, left[0] + right[0], whole_rss)
        at = lambda f: f[1] + f[2] * candidates
        leverage = lambda f: 1.0 / np.maximum(f[5], 1.0) + (candidates - f[3]) ** 2 / f[4]
        self.jump = np.where(self.usable, at(right) - at(left), 0.0)
        self.jump_variance = leverage(left) + leverage(right)                     # per unit noise variance

        # a kink there instead: continuous, with a change of slope
        k = np.maximum(c[None, :] - candidates[:, None], 0.0)
        a = np.empty((candidates.size, 3, 3))
        a[:, 0, 0], a[:, 0, 1], a[:, 1, 1] = c.size, c.sum(), (c * c).sum()
        a[:, 0, 2], a[:, 1, 2], a[:, 2, 2] = k.sum(axis=1), k @ c, (k * k).sum(axis=1)
        a[:, 1, 0], a[:, 2, 0], a[:, 2, 1] = a[:, 0, 1], a[:, 0, 2], a[:, 1, 2]
        a += 1e-9 * np.diag([1.0, half_width ** 2, half_width ** 2])
        b = np.stack([np.full(candidates.size, y.sum()), np.full(candidates.size, (c * y).sum()), k @ y], axis=1)
        coefficients = np.linalg.solve(a, b[:, :, None])[:, :, 0]
        self.kink_rss = np.maximum((y * y).sum() - np.einsum("ij,ij->i", coefficients, b), 0.0)

        # the step blurred: an arctangent of width `d`, as a source buried `d` down makes, not a jump
        x = c[None, :] - candidates[:, None]                                    # (candidates, bins)
        self.blur_rss = []
        for depth in BURIED:
            ramp = 0.5 + np.arctan(x / (depth * width)) / np.pi
            a = np.stack([np.ones_like(x), x / half_width, ramp, ramp * x / half_width], axis=2)
            normal = np.einsum("uki,ukj->uij", a, a) + 1e-9 * np.eye(4)
            rhs = np.einsum("uki,k->ui", a, y)
            solved = np.linalg.solve(normal, rhs[:, :, None])[:, :, 0]
            self.blur_rss.append(np.maximum((y * y).sum() - np.einsum("ui,ui->u", solved, rhs), 0.0))

        if curved:
            self.usable = (end >= _MIN_SIDE + 2) & (start <= c.size - _MIN_SIDE - 2)
            rss, jump, self.jump_variance, self.blur_rss = _curved_fits(c, y, candidates, end, start, width)
            self.rss, self.jump = np.where(self.usable, rss, whole_rss), np.where(self.usable, jump, 0.0)

        terms = 6 if curved else 4
        basis = np.polynomial.legendre.legvander(c / half_width, terms + 1)
        self.smooth_rss = float(np.sum((y - basis @ np.linalg.lstsq(basis, y, rcond=None)[0]) ** 2))

        # the noise: from bin-to-bin differences, or the misfit of the best step if that is larger
        rough = 1.4826 * float(np.median(np.abs(np.diff(y)))) / np.sqrt(2.0) if y.size > 2 else 0.0
        best = float(self.rss[self.usable].min()) / max(c.size - terms, 1) if self.usable.any() else 0.0
        self.variance = max(rough ** 2, best, _NOISE_FLOOR ** 2)


def _pick(profiles, candidates, width, min_step, threshold):
    """The step position the tracks agree on: `(position, std, {track: (jump, its std)})`, or `None` if no step is
    called for."""
    usable = np.any([p.usable for p in profiles.values()], axis=0)
    if not usable.any():
        return None
    chi2 = sum(p.rss / p.variance for p in profiles.values())
    best = int(np.flatnonzero(usable)[np.argmin(chi2[usable])])
    if best == 0 or best == candidates.size - 1:
        return None
    jumps = {name: (float(p.jump[best]), float(np.sqrt(p.variance * p.jump_variance[best])))
             for name, p in profiles.items() if p.usable[best]}
    significance = sum(p.jump[best] ** 2 / (p.variance * p.jump_variance[best])
                       for p in profiles.values() if p.usable[best])
    kink = min(sum(p.kink_rss[i] / p.variance for p in profiles.values()) for i in np.flatnonzero(usable))
    smooth = sum(p.smooth_rss / p.variance for p in profiles.values())
    blurred = min(np.min(sum(p.blur_rss[k] / p.variance for p in profiles.values())[usable])
                  for k in range(len(BURIED)))
    if (significance < threshold ** 2 or kink - chi2[best] < KINK_GAIN or smooth - chi2[best] < SMOOTH_GAIN
            or blurred - chi2[best] < SHARP_GAIN or max(abs(j) for j, _ in jumps.values()) < min_step):
        return None
    weight = np.where(usable, np.exp(-0.5 * np.clip(chi2 - chi2[best], 0.0, 700.0)), 0.0)
    weight /= weight.sum()
    mean = float(weight @ candidates)
    std = float(np.sqrt(weight @ (candidates - mean) ** 2 + width ** 2 / 12.0))
    return mean, std, jumps


def _corroborated(s, offsets, std, spacing):
    """Which picks a neighbour (within two stations) finds in about the same place: a lone one is not believed."""
    ds = np.abs(s[:, None] - s[None, :])
    agree = np.abs(offsets[:, None] - offsets[None, :]) <= 0.4 * ds + 2.0 * np.hypot(std[:, None], std[None, :])
    near = (ds > 0) & (ds <= 2.5 * spacing)
    return (agree & near).any(axis=1)


def _matern(a, b, sigma, length):
    r = np.sqrt(5.0) * np.abs(a[:, None] - b[None, :]) / length
    return sigma ** 2 * (1.0 + r + r * r / 3.0) * np.exp(-r)


def _moving_gain(s_picks, offsets, std, sigma, length):
    """Natural-log evidence of a smooth correction to a trace over none, for picks `offsets` from it: the best
    over corrections of several sizes and smoothnesses, up to `sigma` and from `length` up."""
    noise = std ** 2
    stay = -0.5 * np.sum(offsets ** 2 / noise + np.log(noise))
    best = -np.inf
    for scale in length * np.array([1.0, 2.0, 4.0, 8.0]):
        for amplitude in sigma * np.geomspace(0.03, 1.0, 10):
            factor = np.linalg.cholesky(_matern(s_picks, s_picks, amplitude, scale) + np.diag(noise))
            z = np.linalg.solve(factor, offsets)
            best = max(best, -0.5 * float(z @ z) - float(np.sum(np.log(np.diag(factor)))))
    return best - stay


def _join(s_picks, offsets, std, s_out, sigma, length, overlap):
    """A smooth offset from the trace through the picks: the mean and std of a Gaussian process at `s_out`, with
    picks that disagree with their neighbours down-weighted."""
    if not s_picks.size:
        return np.zeros(s_out.size), np.full(s_out.size, sigma)
    noise = overlap * std ** 2
    inflate = np.ones_like(std)
    for _ in range(5):
        k = _matern(s_picks, s_picks, sigma, length) + np.diag(noise * inflate ** 2)
        weights = np.linalg.solve(k, offsets)
        fitted = _matern(s_picks, s_picks, sigma, length) @ weights
        r = np.abs(offsets - fitted) / np.sqrt(noise)
        new = np.maximum(1.0, r / 2.0)
        if np.allclose(new, inflate, rtol=0.05):
            break
        inflate = new
    cross = _matern(s_out, s_picks, sigma, length)
    mean = cross @ weights
    variance = sigma ** 2 - np.einsum("ij,ij->i", cross, np.linalg.solve(k, cross.T).T)
    return mean, np.sqrt(np.maximum(variance, 0.0))


class TraceFit:
    """A trace refined against the data.

    Attributes:
        trace: The refined `FaultTrace`.
        initial: The trace it started from.
        s: Station positions along `initial`, metres.
        offset: The refined trace's offset from `initial` at each station, metres, positive to the left.
        offset_std: Its standard deviation: small where steps were found, `position_sigma` far from any.
        detected: Whether a step was found at the station.
        step: `{track: jump}` of the displacement across the trace at each station, the left side minus the right
            (metres along that track's look or offset direction), NaN where none was found.
        step_std: `{track: std}`, the standard deviations of `step` from the noise in the profiles.
        kept: Steps were found, and they agree with the trace given closely enough for it to be left as it is.
    """

    def __init__(self, trace, initial, s, offset, offset_std, detected, step, step_std, kept=False):
        self.trace, self.initial = trace, initial
        self.s, self.offset, self.offset_std = s, offset, offset_std
        self.detected, self.step, self.step_std, self.kept = detected, step, step_std, bool(kept)
        self.why_kept = "It agrees with the trace given to within the accuracy to which the data place it"

    def keep(self, why="A fault along the trace given fits the data better than one along the trace moved"):
        """Take the trace as given after all."""
        self.trace, self.offset, self.kept = self.initial, np.zeros_like(self.offset), True
        self.why_kept = why

    @property
    def fraction_detected(self):
        """The fraction of the trace's length along which a step was found."""
        return float(np.mean(self.detected)) if self.detected.size else 0.0

    @property
    def seam(self):
        """The product whose error this step looks like, or `None` if it looks like a fault's.

        A block of a product that the unwrapping left whole fringes off, or a seam between two of its parts, makes a
        step of the same size all along its edge, and in that product alone. A fault's slip dies out toward its ends,
        and other look directions show it too. Both are judged against the noise of the steps, to `THRESHOLD` times it.
        Where no other product covers half of the line there is no telling, and this is `None`."""
        about_zero, about_mean = {}, {}
        for name, jump in self.step.items():
            seen = self.detected & np.isfinite(jump)
            if seen.any():
                size, std = np.abs(jump[seen]), self.step_std[name][seen]        # a line can pass both sides of a block
                mean = np.sum(size / std ** 2) / np.sum(1.0 / std ** 2)
                about_zero[name] = np.sqrt(np.mean((size / std) ** 2))
                about_mean[name] = np.sqrt(np.mean(((size - mean) / std) ** 2))
        if len(about_zero) < 2:
            return None
        name = max(about_zero, key=about_zero.get)
        seen, others = self.detected & np.isfinite(self.step[name]), [other for other in about_zero if other != name]
        covered = np.any([np.isfinite(self.step[other][seen]) for other in others], axis=0)
        if np.mean(covered) < 0.5:
            return None
        return name if max([about_mean[name]] + [about_zero[other] for other in others]) < THRESHOLD else None

    def summary(self):
        """A short account of what was found."""
        if not self.detected.any():
            return "No step found in the data: the trace is unchanged."
        moved = (f"{self.why_kept}: the trace is unchanged." if self.kept else
                 f"The trace moved by up to {np.abs(self.offset).max():.0f} m (rms "
                 f"{np.sqrt(np.mean(self.offset ** 2)):.0f} m); elsewhere it follows the one given.")
        lines = [f"Step found along {100.0 * self.fraction_detected:.0f}% of the trace.", moved]
        for name, jump in self.step.items():
            if np.isfinite(jump).any():
                lines.append(f"{name}: jump {np.nanmedian(jump) * 100:+.1f} cm (median), "
                             f"{np.nanmin(jump) * 100:+.1f} to {np.nanmax(jump) * 100:+.1f} cm.")
        if self.seam is not None:
            lines.append(f"The step is the same all along, and only {self.seam} shows it: it may be an error of that "
                         "product's unwrapping, and not a fault.")
        return "\n".join(lines)

    def __repr__(self):
        return f"<TraceFit step along {100.0 * self.fraction_detected:.0f}% of {len(self.s)} stations>"


def refine_trace(stacks, trace, frame=None, *, pair=0, half_width=4000.0, station_spacing=1000.0,
                 bin_width=None, min_step=0.0, threshold=THRESHOLD, position_sigma=None, correlation_length=None,
                 iterations=2, min_gain=MOVE_GAIN):
    """Move a mapped fault or dike trace onto the step in the displacement data.

    Args:
        stacks: A raster product (`slipsolve.readers.read_licsar`, `read_offsets`, `los_grid`, or anything with
            such a `.ds`), a list of them, or `{name: product}`. All are used together. Give them at full
            resolution: the step is located to about a bin width.
        trace: The trace to refine, a `FaultTrace`, within about `half_width / 2` of the true one. Its ends are
            kept: the data do not extend the fault.
        frame: A local frame; by default the trace's own.
        pair: Which pair of each product.
        half_width: How far to each side of the trace the profiles reach, metres.
        station_spacing: Distance between profiles along strike, metres. Each uses the data within that distance
            either way.
        bin_width: Width of the across-strike bins, metres. By default a pixel, at least `half_width / 80`.
        min_step: A jump smaller than this (metres) on every track is ignored.
        threshold: How many standard errors a jump must be above zero.
        position_sigma: How far the true trace may be from the given one, metres (a standard deviation); by default
            `half_width / 4`. Far from any detected step the given trace is kept.
        correlation_length: The distance along strike over which the correction varies, metres; by default twice
            `station_spacing`. Longer gives a smoother trace.
        iterations: Times to repeat about the improved trace, with profiles half as wide after the first.
        min_gain: The trace is moved only if the data gain this much log evidence by moving it; 0 moves it onto the
            picked steps whatever they gain.

    Returns:
        A `TraceFit`.
    """
    frame = trace.local_frame() if frame is None else frame
    stacks = _stacks(stacks)
    if not stacks:
        raise ValueError("no data to search")
    position_sigma = half_width / 4.0 if position_sigma is None else float(position_sigma)
    correlation_length = 2.0 * station_spacing if correlation_length is None else float(correlation_length)

    tx, ty = trace.to_local(frame)
    margin = 1.5 * half_width + position_sigma
    bounds = (tx.min() - margin, tx.max() + margin, ty.min() - margin, ty.max() + margin)
    target = half_width / 80.0 if bin_width is None else bin_width
    clouds = {name: _Cloud(stack, frame, pair, bounds, target) for name, stack in stacks.items()}
    if not any(cloud.value.size for cloud in clouds.values()):
        raise ValueError("no valid data near the trace")
    pixel = max(cloud.pixel for cloud in clouds.values() if cloud.value.size)
    width = max(pixel, half_width / 80.0) if bin_width is None else float(bin_width)

    current, reach, sigma = trace, float(half_width), position_sigma
    search = 0.75 * half_width
    for iteration in range(max(1, int(iterations))):
        projected = {}
        for name, cloud in clouds.items():
            along, across, near = _project(current, frame, cloud.x, cloud.y, reach, min(width, 200.0))
            order = np.argsort(along)
            projected[name] = (along[order], across[order], cloud.value[near][order])
        length = current.length(frame)
        stations = np.arange(0.5 * station_spacing, length, station_spacing)
        if not stations.size:
            stations = np.array([0.5 * length])
        candidates = np.arange(-search, search + 0.125 * width, 0.25 * width)
        picks, jumps = [], []
        for k, s in enumerate(stations):
            binned = {}
            for name, (along, across, value) in projected.items():
                i, j = np.searchsorted(along, [s - station_spacing, s + station_spacing])
                if j - i < 3 * _MIN_SIDE:
                    continue
                c, y = _bins(across[i:j], value[i:j], reach, width)
                if c.size >= 3 * _MIN_SIDE:
                    binned[name] = c, y
            if not binned:
                continue
            for curved in (False, True):
                profiles = {name: _Profile(c, y, candidates, reach, width, curved) for name, (c, y) in binned.items()}
                found = _pick(profiles, candidates, width, min_step, threshold)
                if found is not None:
                    break
            if found is not None:
                picks.append((k, found[0], found[1]))
                jumps.append(found[2])

        index = np.array([p[0] for p in picks], dtype=int)
        offsets = np.array([p[1] for p in picks], dtype=float)
        std = np.array([p[2] for p in picks], dtype=float)
        if index.size:
            believed = _corroborated(stations[index], offsets, std, station_spacing)
            index, offsets, std = index[believed], offsets[believed], std[believed]
            jumps = [jump for jump, keep in zip(jumps, believed) if keep]
        x, y = current.to_local(frame)
        s_out, more = _arc_length(x, y), np.arange(0.0, length, 0.25 * station_spacing)
        apart = np.abs(more[:, None] - s_out[None, :]).min(axis=1) > 0.1 * station_spacing     # no points almost alike
        s_out = np.sort(np.concatenate([s_out, more[apart]]))
        mean, _ = _join(stations[index], offsets, std, s_out, sigma, correlation_length, overlap=2.0)
        xn, yn = current.from_curvilinear(s_out, mean, frame)
        lon, lat = frame.to_lonlat(xn, yn)
        previous, current = current, FaultTrace(lon, lat, name=trace.name)

        if iteration == 0:
            first = (previous, stations, index, offsets, std, jumps)
        reach = max(0.5 * reach, 12.0 * width)
        if not index.size:               # beside a gently dipping fault the wide profiles may be too curved to show it
            search = min(0.6 * reach, search)
            continue
        latest = (previous, stations, index, offsets, std, jumps)
        search = min(0.6 * reach, max(0.25 * search, 4.0 * width))
        sigma = max(0.5 * sigma, 2.0 * width)

    # report on stations along the trace that was given
    given = trace.length(frame)
    stations = np.arange(0.5 * station_spacing, given, station_spacing)
    if not stations.size:
        stations = np.array([0.5 * given])

    detected = np.zeros(stations.size, dtype=bool)
    offset_std = np.full(stations.size, position_sigma)
    step = {name: np.full(stations.size, np.nan) for name in clouds}
    step_std = {name: np.full(stations.size, np.nan) for name in clouds}
    chosen = locals().get("latest", first)
    base, at, index, offsets, std, jumps = chosen
    kept = False
    if index.size:
        xp, yp = base.from_curvilinear(at[index], offsets, frame)
        s_pick, cross_pick = trace.to_curvilinear(xp, yp, frame)
        if min_gain > 0 and _moving_gain(s_pick, cross_pick, std, position_sigma, correlation_length) < min_gain:
            current, kept = trace, True
        for s, sd, jump in zip(s_pick, std, jumps):
            k = int(np.argmin(np.abs(stations - s)))
            detected[k] = True
            offset_std[k] = min(offset_std[k], sd * np.sqrt(2.0))
            for name, (value, error) in jump.items():
                step[name][k], step_std[name][k] = value, error
        _, spread = _join(np.asarray(s_pick), np.zeros(index.size), std, stations, position_sigma,
                          correlation_length, overlap=2.0)
        offset_std = np.where(detected, offset_std, np.maximum(spread, std.min()))
    xs, ys = current.to_local(frame)
    s_new, cross_new = trace.to_curvilinear(xs, ys, frame)
    order = np.argsort(s_new)
    offset = np.zeros(stations.size) if kept else np.interp(stations, s_new[order], cross_new[order])
    return TraceFit(current, trace, stations, offset, offset_std, detected, step, step_std, kept)


def find_trace(stacks, frame=None, *, pair=0, pixel=250.0, quantile=0.98, station_spacing=1000.0,
               half_width=4000.0, name="trace", **kwargs):
    """Draw a surface-breaking fault or dike's trace from the data alone, then refine it.

    The strongest displacement gradients mark a first line (their principal axis, followed in kilometre steps), which
    `refine_trace` then moves onto the steps. It suits one through-going trace. `find_traces` draws several; for a step
    weaker than the noise, sketch a trace by hand and give it to `refine_trace`.

    Args:
        stacks: As for `refine_trace`.
        frame: A local frame; by default one centred on the first product.
        pair: Which pair of each product.
        pixel: Resolution in metres at which gradients are searched for.
        quantile: Gradients above this quantile of each product's are taken to mark the trace.
        station_spacing, half_width: As for `refine_trace`, to which other keywords are passed.
        name: The trace's name.

    Returns:
        A `TraceFit`; its `initial` is the line drawn from the gradients, before the last refinement.
    """
    stacks = _stacks(stacks)
    frame = _frame_for(next(iter(stacks.values())).ds) if frame is None else frame
    points, strength = _sharp(stacks, frame, pair, pixel, quantile)
    draft = _draft(points, strength, frame, pixel, station_spacing, half_width, name)
    return _onto_steps(stacks, draft, frame, pair=pair, station_spacing=station_spacing, half_width=half_width,
                       **kwargs)


def find_traces(stacks, frame=None, *, pair=0, pixel=500.0, station_spacing=1000.0, half_width=4000.0, most=6,
                name="trace", **kwargs):
    """Draw every separate trace the data alone show, by the jump in the displacement itself.

    `find_trace` takes the scene's strongest gradients for one line. That fails for a second fault, in what the first
    leaves: the first one's errors have strong gradients too. Here every place is tested, at every strike, for a jump
    between the straight lines fitted to the data on its two sides, which a smooth error does not have. The strongest
    jump is followed along strike for as long as it stands above the rest of the scene, then the strongest elsewhere,
    and each line is moved onto the steps by `refine_trace`.

    Args:
        stacks, frame, pair, station_spacing, half_width, name: As for `find_trace`.
        pixel: Resolution in metres at which the jumps are searched for.
        most: How many lines to draw, the strongest first.

    Returns:
        A list of `TraceFit`, the most motion across it first: the squares of its steps, summed. Whether a line follows
        a fault is for you to judge: see its `detected`, `step` and `seam`.
    """
    stacks = _stacks(stacks)
    frame = _frame_for(next(iter(stacks.values())).ds) if frame is None else frame
    maps = [m for m in (_JumpMap(stack, frame, pair, pixel) for stack in stacks.values()) if m.any]
    found, taken = [], []
    for _ in range(2 * most):
        line = _follow(maps, taken, 2.0 * pixel) if len(found) < most else None
        if line is None:
            break
        taken.append(line)
        if np.hypot(*np.diff(line, axis=0).T).sum() < 4.0 * station_spacing:
            continue
        if (line[-1] - line[0]) @ np.array([1.0, 1e-3]) < 0:              # from west to east, as `find_trace` has it
            line = line[::-1]
        draft = FaultTrace(*frame.to_lonlat(line[:, 0], line[:, 1]), name=name)
        options = dict(pair=pair, station_spacing=station_spacing, half_width=half_width, **kwargs)
        try:
            line = _onto_steps(stacks, draft, frame, **options)
        except ValueError:                                                # no data there at full resolution
            continue
        if line.detected.sum() < 3:
            continue
        # two lines along one fault: the one with more motion across it
        same = [same_fault(line.trace, f.trace, frame) for f in found]
        if all(_motion(line) > _motion(f) for f, along in zip(found, same) if along):
            found = [f for f, along in zip(found, same) if not along] + [line]
        taken.append(np.column_stack(line.trace.resample(500.0, frame).to_local(frame)))         # as refined, too
    return sorted(found, key=lambda f: -_motion(f))


def _motion(found):
    """The squares of the steps along a `TraceFit`, summed over its stations and products."""
    return float(sum(np.nansum(jump[found.detected] ** 2) for jump in found.step.values()))


def _along(trace, other, frame, near=1500.0):
    """The share of `trace` that lies within `near` metres of `other`."""
    x, y = trace.resample(500.0, frame).to_local(frame)
    return float(np.mean(other.distance(x, y, frame) < near))


def same_fault(trace, other, frame):
    """Whether most of one of two traces runs along the other."""
    return max(_along(trace, other, frame), _along(other, trace, frame)) > 0.5


#: Two faults strike at least so many degrees apart, where one line along both is taken for a mistake.
JOINED_TURN = 45.0


def joins_faults(found, lines, frame):
    """Whether the `TraceFit` `found` goes from one fault to another: along two of the separate `lines` (`find_traces`)
    that strike more than `JOINED_TURN` apart. `find_trace` can draw such a line where two faults nearly meet."""
    strikes = []
    for line in lines:
        if _along(line.trace, found.trace, frame) > 0.3:
            x, y = line.trace.to_local(frame)
            strikes.append(np.degrees(np.arctan2(x[-1] - x[0], y[-1] - y[0])))
    apart = [abs((a - b + 90.0) % 180.0 - 90.0) for i, a in enumerate(strikes) for b in strikes[:i]]
    return any(angle > JOINED_TURN for angle in apart)


class _JumpMap:
    """The jump of one product across a line through each pixel at each of `STRIKES`: `t`, in standard errors, over what
    nine tenths of the scene stay below at every strike.

    On each side the data within `ALONG` of the pixel along the line and `ACROSS` of it to the side are fitted by a
    straight line in the distance from it; the jump is the difference of the two where they meet."""

    STRIKES = np.arange(0.0, 180.0, 10.0)
    ALONG, ACROSS = 2000.0, 3000.0

    def __init__(self, stack, frame, pair, pixel):
        from scipy import fft

        ds = stack.ds
        epsg = stack_epsg(ds)
        x, y = np.asarray(ds["x"].values, dtype=float), np.asarray(ds["y"].values, dtype=float)
        dx, dy = _pixel_metres(x, y, frame, epsg)
        values = np.asarray(ds["los"].isel(pair=pair).values, dtype=float)
        fx, fy = max(1, int(round(pixel / dx))), max(1, int(round(pixel / dy)))
        ny, nx = values.shape[0] // fy, values.shape[1] // fx
        self.any = False
        if min(ny, nx) < 3:
            return
        blocks = values[:ny * fy, :nx * fx].reshape(ny, fy, nx, fx).swapaxes(1, 2).reshape(ny, nx, -1)
        count = np.isfinite(blocks).sum(axis=2)
        field = np.where(count > 0, np.nansum(blocks, axis=2) / np.maximum(count, 1), 0.0)
        have = (count > 0).astype(float)
        if not have.any():
            return
        field = np.where(have > 0, field - np.mean(field[have > 0]), 0.0)
        ax, ay = np.meshgrid(x[:nx * fx].reshape(nx, fx).mean(axis=1), y[:ny * fy].reshape(ny, fy).mean(axis=1))
        px, py = _to_frame(ax.ravel(), ay.ravel(), frame, epsg)
        self.points, self.pixel = np.column_stack([px, py]), max(dx * fx, dy * fy)
        east, north = (1.0 if x[-1] > x[0] else -1.0) * dx * fx, (1.0 if y[-1] > y[0] else -1.0) * dy * fy
        reach = np.hypot(self.ALONG, self.ACROSS)
        ku, kv = np.meshgrid(east * np.arange(-int(reach // abs(east)), int(reach // abs(east)) + 1),
                             north * np.arange(-int(reach // abs(north)), int(reach // abs(north)) + 1))
        self.t = np.zeros((self.STRIKES.size, ny * nx))
        size = [fft.next_fast_len(a + b - 1, real=True) for a, b in zip(field.shape, ku.shape)]
        corner = tuple(slice((b - 1) // 2, (b - 1) // 2 + a) for a, b in zip(field.shape, ku.shape))
        many = dict(axes=(-2, -1), workers=thread_count())
        images = fft.rfftn(np.stack([have, field, field ** 2]), s=size, **many)
        for k, strike in enumerate(np.radians(self.STRIKES)):
            along = ku * np.sin(strike) + kv * np.cos(strike)
            across = ku * np.cos(strike) - kv * np.sin(strike)
            jump, variance, enough = 0.0, 0.0, True
            for sign in (1.0, -1.0):
                u = sign * across
                box = ((np.abs(along) <= self.ALONG) & (u > 0.4 * self.pixel) & (u <= self.ACROSS)).astype(float)
                weights = fft.rfftn(np.stack([box, box * u / 1e3, box * (u / 1e3) ** 2])[:, ::-1, ::-1], s=size, **many)
                n, su, suu, s, sv, ss = fft.irfftn(
                    images[[0, 0, 0, 1, 1, 2]] * weights[[0, 1, 2, 0, 1, 0]], s=size, **many)[(slice(None), *corner)]
                known = n > 0.6 * box.sum()
                n = np.maximum(n, 1.0)
                det = np.where(known, n * suu - su ** 2, 1.0)
                level, slope = (suu * s - su * sv) / det, (n * sv - su * s) / det
                left = np.maximum(ss - level * s - slope * sv, 0.0) / np.maximum(n - 2.0, 1.0)
                jump = jump + sign * level
                variance = variance + left * suu / det
                enough = enough & known
            # the noise of a scene's quietest parts is a floor: a fit there is never better than that
            floor = np.quantile(variance[enough], 0.5) if np.any(enough) else 1.0
            self.t[k] = np.where(enough, jump / np.sqrt(np.maximum(variance, floor) + 1e-30), 0.0).ravel()
        strongest = np.abs(self.t).max(axis=0)
        self.any = bool(np.any(strongest))
        if self.any:
            self.t /= np.quantile(strongest[strongest > 0], 0.9)


#: A line is followed while the jump stays so many times above what nine tenths of the scene show and keeps this share
#: of the strongest on it, over gaps of up to so many stations.
FOLLOWED_LEVEL = 2.5
FOLLOWED_SHARE = 0.05
FOLLOWED_GAP = 4


def _follow(maps, taken, apart, step=1000.0, clear=3000.0):
    """The points of the line along the strongest jump of `maps` not within `clear` of a line of `taken`, or `None`."""
    trees = [cKDTree(m.points) for m in maps]
    strikes = _JumpMap.STRIKES

    def at(xy, k):
        """`t` of each map near the points `xy` at strike `k`."""
        out = np.zeros((len(maps), len(xy)))
        for i, (m, tree) in enumerate(zip(maps, trees)):
            far, j = tree.query(xy)
            sense = -1.0 if k // strikes.size % 2 else 1.0                             # turned past 0 or 180 degrees
            out[i] = sense * np.where(far <= 1.5 * m.pixel, m.t[k % strikes.size][j], 0.0)
        return out

    used = cKDTree(np.concatenate(taken)) if taken else None
    best = None
    for i, m in enumerate(maps):
        free = np.ones(len(m.points), dtype=bool) if used is None else used.query(m.points)[0] > clear
        if not free.any():
            continue
        k, j = np.unravel_index(np.argmax(np.where(free, np.abs(m.t), 0.0)), m.t.shape)
        if best is None or abs(m.t[k, j]) > best[0]:
            best = abs(m.t[k, j]), int(k), m.points[j]
    if best is None or best[0] < FOLLOWED_LEVEL:
        return None
    _, k0, start = best
    reference = at(start[None], k0)[:, 0]                              # the jumps the line keeps, on each map
    strength = float(np.linalg.norm(reference))
    least = max(FOLLOWED_SHARE, FOLLOWED_LEVEL / strength)
    ends = []
    for direction in (1.0, -1.0):
        xy, k, kept, gap = start, k0, [], 0
        for _ in range(200):
            trials = []
            for turn in (-2, -1, 0, 1, 2):
                angle = np.radians(strikes[1] * (k + turn))
                ahead = direction * step * np.array([np.sin(angle), np.cos(angle)])
                aside = np.array([np.cos(angle), -np.sin(angle)])
                for shift in (-1.0, 0.0, 1.0):
                    trials.append((xy + ahead + shift * 0.5 * apart * aside, k + turn, abs(turn) + abs(shift)))
            value = [float(at(q[None], kk)[:, 0] @ reference) / strength ** 2 for q, kk, _ in trials]
            i = int(np.argmax([v - 0.01 * cost for v, (_, _, cost) in zip(value, trials)]))
            if value[i] >= least:
                xy, k = trials[i][:2]
                kept.extend([None] * gap + [xy])
                gap = 0
            else:                                                      # straight on, in case it comes back
                gap += 1
                angle = np.radians(strikes[1] * k)
                xy = xy + direction * step * np.array([np.sin(angle), np.cos(angle)])
                if gap > FOLLOWED_GAP:
                    break
        ends.append([q for q in kept if q is not None])
    return np.array(ends[1][::-1] + [start] + ends[0])


def _sharp(stacks, frame, pair, pixel, quantile):
    """`(points, strength)`: where each product's displacement gradient is above its `quantile`, local metres."""
    from scipy.ndimage import binary_erosion, gaussian_filter

    points, strength = [], []
    for stack in stacks.values():
        ds = stack.ds
        epsg = stack_epsg(ds)
        x, y = np.asarray(ds["x"].values, dtype=float), np.asarray(ds["y"].values, dtype=float)
        dx, dy = _pixel_metres(x, y, frame, epsg)
        fx, fy = max(1, int(pixel // dx)), max(1, int(pixel // dy))
        values = np.asarray(ds["los"].isel(pair=pair).values, dtype=float)
        ny_, nx_ = values.shape[0] // fy, values.shape[1] // fx
        blocks = values[:ny_ * fy, :nx_ * fx].reshape(ny_, fy, nx_, fx).swapaxes(1, 2).reshape(ny_, nx_, -1)
        valid = np.isfinite(blocks)
        count = valid.sum(axis=2)
        mean = np.where(count > 0, np.where(valid, blocks, 0.0).sum(axis=2) / np.maximum(count, 1), 0.0)
        have = (count > 0).astype(float)
        # InSAR often decorrelates along a rupture. Narrow gaps are bridged, or the step they hide is never seen.
        near = gaussian_filter(have, GAP_PIXELS)
        bridge = gaussian_filter(mean * have, GAP_PIXELS) / np.maximum(near, 1e-9)
        known = (have > 0) | (near > 0.25)
        field = np.where(have > 0, mean, np.where(known, bridge, 0.0))
        smooth = gaussian_filter(field * known, 0.7) / np.maximum(gaussian_filter(known.astype(float), 0.7), 1e-9)
        gy, gx = np.gradient(smooth, dy * fy, dx * fx)
        gradient = np.hypot(gx, gy)
        # not at a data edge: away from holes too wide to bridge, with data over most of the surroundings
        solid = binary_erosion(known) & (gaussian_filter(have, 4.0) > 0.5)
        if not solid.any():
            continue
        level = max(np.quantile(gradient[solid], quantile), 5.0 * np.median(gradient[solid]))
        rows, cols = np.nonzero(solid & (gradient > level))
        xc = x[:nx_ * fx].reshape(nx_, fx).mean(axis=1)
        yc = y[:ny_ * fy].reshape(ny_, fy).mean(axis=1)
        px, py = _to_frame(xc[cols], yc[rows], frame, epsg)
        points.append(np.column_stack([px, py]))
        strength.append(gradient[rows, cols] / max(np.median(gradient[solid]), 1e-12))
    if not points or sum(map(len, points)) < 8:
        raise ValueError("no sharp displacement gradient found; give a trace to refine_trace instead")
    return np.concatenate(points), np.concatenate(strength)


def _draft(points, strength, frame, pixel, station_spacing, half_width, name):
    """A first line through `points`: their principal axis, followed in steps of `station_spacing`."""
    # the principal axis of the strong pixels, weighted by strength, re-fitted without far outliers
    weight = strength.copy()
    for _ in range(5):
        centre = weight @ points / weight.sum()
        offset = points - centre
        _, vectors = np.linalg.eigh((offset * weight[:, None]).T @ offset)
        axis = vectors[:, -1]
        normal = np.array([-axis[1], axis[0]])
        across = offset @ normal
        spread = max(1.4826 * np.median(np.abs(across - np.median(across))), 2.0 * pixel)
        weight = strength * (np.abs(across - np.median(across)) < 3.0 * spread)

    along = offset @ axis
    keep = weight > 0
    along, across = along[keep], across[keep]
    weight = weight[keep]
    edges = np.arange(along.min(), along.max() + station_spacing, station_spacing)
    index = np.clip(np.searchsorted(edges, along, side="right") - 1, 0, max(edges.size - 2, 0))
    s, c = [], []
    for k in np.unique(index):
        rows = index == k
        order = np.argsort(across[rows])
        cumulative = np.cumsum(weight[rows][order])
        c.append(across[rows][order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])
        s.append(np.average(along[rows], weights=weight[rows]))
    s, c = np.asarray(s), np.asarray(c)
    # the longest run without a gap of more than five stations
    breaks = np.flatnonzero(np.diff(s) > 5.0 * station_spacing) + 1
    pieces = np.split(np.arange(s.size), breaks)
    longest = max(pieces, key=lambda p: s[p[-1]] - s[p[0]])
    s, c = s[longest], c[longest]
    if s.size < 2 or s[-1] - s[0] < 2.0 * station_spacing:
        raise ValueError("the sharp gradients do not line up into a trace; give one to refine_trace instead")

    out = np.linspace(s[0], s[-1], max(int((s[-1] - s[0]) / station_spacing), 2) + 1)
    base = float(np.median(c))
    mean, _ = _join(s, c - base, np.full(s.size, max(pixel, 200.0)), out, sigma=half_width / 2.0,
                    length=4.0 * station_spacing, overlap=1.0)
    xy = centre + out[:, None] * axis[None, :] + (base + mean)[:, None] * normal[None, :]
    # order so that the trace runs from west to east (or south to north), a stable convention
    if (xy[-1] - xy[0]) @ np.array([1.0, 1e-3]) < 0:
        xy = xy[::-1]
    lon, lat = frame.to_lonlat(xy[:, 0], xy[:, 1])
    return FaultTrace(lon, lat, name=name)


def _smoothed(trace, frame, width):
    """`trace` with a point every `width` metres, each on the straight line fitted to those around it (Gaussian weights,
    of that width)."""
    xy = np.column_stack(trace.resample(width, frame).to_local(frame))
    s = _arc_length(xy[:, 0], xy[:, 1])
    out = np.empty_like(xy)
    for k, at in enumerate(s):
        weight = np.exp(-0.25 * ((s - at) / width) ** 2)[:, None]                                # its square root
        line = np.column_stack([np.ones_like(s), s - at])
        out[k] = np.linalg.lstsq(line * weight, xy * weight, rcond=None)[0][0]
    return FaultTrace(*frame.to_lonlat(out[:, 0], out[:, 1]), name=trace.name)


def _onto_steps(stacks, draft, frame, *, pair, station_spacing, half_width, **kwargs):
    """The `TraceFit` of a drawn line: moved onto the steps in the data, twice."""
    # The draft goes from pixel to pixel. What moves it is too smooth to take that zigzag out, so it is taken out first
    draft = _smoothed(draft, frame, station_spacing)
    # the draft is only a first line, not a trace anyone mapped: it is always moved onto the steps
    options = dict(dict(min_gain=0.0), pair=pair, station_spacing=station_spacing, half_width=half_width, **kwargs)
    # Not trimmed to the stretch where single stations see the step: the draft already spans the rupture, and one
    # round of the test misses stretches with no data beside the fault. Smoothed over a longer distance than a mapped
    # trace, or points moved sideways cross over at the bends.
    options.setdefault("correlation_length", DRAWN_SMOOTHING)
    trace = refine_trace(stacks, draft, frame, **options).trace.resample(0.5 * station_spacing, frame)
    return refine_trace(stacks, trace, frame, **options)
