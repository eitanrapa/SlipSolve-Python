"""Bayesian inversion for one rectangular dislocation: where the source is, when no trace says so.

A blind fault or a buried dike leaves no step at the surface, so there is no trace to build a fault from. This module
finds the single rectangle with uniform slip and/or opening that explains the data, with its uncertainty, to start
the distributed inversion from (`slipsolve.auto`).

- **Parameters.** The rectangle's centre (two coordinates and depth), length, width, strike and dip are sampled. Its
  strike slip, dip slip and opening enter the data linearly and are integrated out exactly (a broad Gaussian prior),
  as are the ramps (flat prior).
- **Priors.** Uniform position over the data, uniform depth of the top edge, log-uniform length and width, any strike,
  dip between 5 and 175 degrees (below 90 the fault dips to the left of its strike, above 90 to the right).
- **Sampling.** Tempered sequential Monte Carlo (as in Minson et al., 2013, GJI 194): particles drawn from the prior
  are reweighted, resampled and moved while the data are switched on, so several separate solutions can survive
  together. It also gives the evidence, used to choose between shear, opening and both.
- **Noise.** By default a correlated-noise model per track is estimated from the residuals of the best rectangle
  (`slipsolve.covariance.fit_reml`), so it includes what one rectangle cannot explain.

::

    from slipsolve.rectangle import RectangleInversion

    rect = RectangleInversion(obs, ramp="linear").fit()
    print(rect.summary())
    trace = rect.trace()              # the up-dip projection of the rectangle to the surface
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares

from ._tde import compiled
from ._threads import shared_blas, thread_count
from .covariance import CovarianceModel, observation_covariance, residual_noise
from .inversion import obs_elevation
from .regularize import ramp_columns
from .sampling import cell_points
from .trace import FaultTrace, _arc_length

#: The source types: which dislocation components are solved for.
SOURCES = {"shear": (0, 1), "opening": (2,), "mixed": (0, 1, 2)}

#: Evidence (natural log) both together must gain over shear alone or opening alone to be chosen, and the smallest share
#: of the motion (slip plus opening) each must have: one uniform rectangle's misfit can favour a trace of the other.
MIXED_GAIN = 5.0
MIXED_SHARE = 0.1
WORTHWHILE = 0.5       # what a hunt finds replaces the search's rectangle only if it is better by more than this

#: The dip range, degrees.
DIP_RANGE = (5.0, 175.0)

#: The rigidity used for the moment, Pa.
SHEAR_MODULUS = 30e9

_NAMES = ("x", "y", "depth", "log_length", "log_width", "strike", "dip")


# -- the forward model -----------------------------------------------------------------------------------------------
def okada_surface(x, y, length, width, depth, sin_d, cos_d, nu=0.25):
    """Surface displacement of unit slip on rectangles (Okada, 1985), broadcasting over points and rectangles.

    Coordinates and geometry are as in `slipsolve._okada`: `x` along strike from the start of the lower edge, `y`
    horizontal, `depth` the lower edge's, the plane rising toward `+y`. `dip` is given by its sine and cosine.

    Returns `(3, 3, ...)`: for unit left-lateral strike slip, thrust dip slip and opening, the displacement along
    `x`, `y` and up.
    """
    vertical = np.abs(cos_d) < 1e-6
    cos_d = np.where(vertical, 0.0, cos_d)
    sin_d = np.where(vertical, np.sign(sin_d), sin_d)
    safe_cos = np.where(vertical, 1.0, cos_d)
    f = 1.0 - 2.0 * nu                                          # mu / (lambda + mu)
    kernels = compiled()
    if kernels is not None:
        arrays = np.broadcast_arrays(x, y, length, width, depth, sin_d, cos_d, safe_cos)
        shape = arrays[0].shape
        flat = [np.ascontiguousarray(a, dtype=float).ravel() for a in arrays]
        out = np.empty((3, 3, flat[0].size))
        kernels.okada_corners(*flat, np.broadcast_to(vertical, shape).ravel(), f, out)
        return out.reshape((3, 3) + shape)
    p = y * cos_d + depth * sin_d
    q = y * sin_d - depth * cos_d
    out = 0.0
    for xi, eta, sign in ((x, p, 1.0), (x, p - width, -1.0), (x - length, p, -1.0), (x - length, p - width, 1.0)):
        out = out + sign * _corner(xi, eta, q, sin_d, cos_d, safe_cos, vertical, f)
    return out


def _corner(xi, eta, q, sin_d, cos_d, safe_cos, vertical, f):
    """One corner of Chinnery's sum, `(3 slips, 3 components, ...)`."""
    xi, eta, q, sin_d, cos_d = np.broadcast_arrays(xi, eta, q, sin_d, cos_d)
    tiny = 1e-9
    r = np.sqrt(xi * xi + eta * eta + q * q)
    r = np.where(r < tiny, tiny, r)
    y_t = eta * cos_d + q * sin_d
    d_t = eta * sin_d - q * cos_d
    r_eta = np.where(np.abs(r + eta) < tiny, tiny, r + eta)
    r_xi = np.where(np.abs(r + xi) < tiny, tiny, r + xi)
    r_dt = np.where(np.abs(r + d_t) < tiny, tiny, r + d_t)
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = np.where(np.abs(q) < tiny, 0.0, np.arctan(xi * eta / (q * r)))
        log_r_eta, log_r_dt = np.log(r_eta), np.log(r_dt)
        # general dip
        big = np.sqrt(xi * xi + q * q)
        i5 = np.where(np.abs(xi) < tiny, 0.0, f * 2.0 / safe_cos * np.arctan(
            (eta * (big + q * cos_d) + big * (r + big) * sin_d) / (xi * (r + big) * safe_cos)))
        i4 = f / safe_cos * (log_r_dt - sin_d * log_r_eta)
        i3 = f * (y_t / (safe_cos * r_dt) - log_r_eta) + sin_d / safe_cos * i4
        i1 = f * (-xi / (safe_cos * r_dt)) - sin_d / safe_cos * i5
        if np.any(vertical):
            v = np.broadcast_to(vertical, xi.shape)
            i5 = np.where(v, -f * xi * sin_d / r_dt, i5)
            i4 = np.where(v, -f * q / r_dt, i4)
            i3 = np.where(v, f / 2.0 * (eta / r_dt + y_t * q / (r_dt * r_dt) - log_r_eta), i3)
            i1 = np.where(v, -f / 2.0 * xi * q / (r_dt * r_dt), i1)
        i2 = -f * log_r_eta - i3

        a = q / (r * r_eta)
        b = q / (r * r_xi)
        c = -1.0 / (2.0 * np.pi)
        return np.stack([
            np.stack([c * (xi * a + theta + i1 * sin_d),
                      c * (y_t * a + q * cos_d / r_eta + i2 * sin_d),
                      c * (d_t * a + q * sin_d / r_eta + i4 * sin_d)]),
            np.stack([c * (q / r - i3 * sin_d * cos_d),
                      c * (y_t * b + cos_d * theta - i1 * sin_d * cos_d),
                      c * (d_t * b + sin_d * theta - i5 * sin_d * cos_d)]),
            np.stack([-c * (q * a - i3 * sin_d * sin_d),
                      -c * (-d_t * b - sin_d * (xi * a - theta) - i1 * sin_d * sin_d),
                      -c * (y_t * b + cos_d * (xi * a - theta) - i5 * sin_d * sin_d)]),
        ])


def rectangle_enu(x, y, params, elevation=None, nu=0.25):
    """East, north and up displacement at surface points for unit slip on each of several rectangles.

    Args:
        x, y: `(n,)` local coordinates of the points.
        params: `(p, 7)` or `(7,)`: centre x, y and depth (m), length and width (m), strike (degrees east of north)
            and dip (degrees; below 90 toward the left of the strike direction, above 90 toward the right).
        elevation: `(n,)` height of each point above the model's free surface, m.

    Returns:
        `(p, 3 slips, 3, n)`: per metre of left-lateral strike slip, dip slip (positive moves the block on the left up
        dip, as everywhere in `slipsolve`) and opening.
    """
    params = np.atleast_2d(np.asarray(params, dtype=float))
    xc, yc, zc, length, width, strike, dip = (params[:, i, None] for i in range(7))
    x = np.asarray(x, dtype=float).ravel()[None, :]
    y = np.asarray(y, dtype=float).ravel()[None, :]
    s, c = np.sin(np.radians(strike)), np.cos(np.radians(strike))
    sin_d, cos_d = np.sin(np.radians(dip)), np.cos(np.radians(dip))
    left = np.where(cos_d >= 0.0, 1.0, -1.0)                    # which side it dips toward
    # Okada's x axis is -strike when it dips to the left, +strike when to the right; y is its left
    e1x, e1y = -left * s, -left * c
    e2x, e2y = -e1y, e1x
    # the start of the lower edge: half a width down dip from the centre, half a length back along Okada's x
    ox = xc + 0.5 * width * cos_d * (-c) - 0.5 * length * e1x
    oy = yc + 0.5 * width * cos_d * s - 0.5 * length * e1y
    depth = zc + 0.5 * width * sin_d
    if elevation is not None:
        # a point below the datum brings the rectangle closer, but not above its own ground
        height = np.asarray(elevation, dtype=float).ravel()[None, :]
        depth = depth + np.maximum(height, -np.maximum(zc - 0.5 * width * sin_d, 0.0))
    dx, dy = x - ox, y - oy
    u = okada_surface(dx * e1x + dy * e1y, dx * e2x + dy * e2y, length, width, depth, sin_d, np.abs(cos_d), nu)
    out = np.empty_like(u)
    out[:, 0] = u[:, 0] * e1x + u[:, 1] * e2x
    out[:, 1] = u[:, 0] * e1y + u[:, 1] * e2y
    out[:, 2] = u[:, 2]
    out[1] *= left                                              # dip slip is up for the block on the strike's left
    return np.moveaxis(out, 2, 0)


def rectangle_distance(x, y, params, elevation=None):
    """The distance (m) from each surface point to the rectangle `params` (one row of `rectangle_enu`'s)."""
    xc, yc, depth, length, width, strike, dip = np.asarray(params, dtype=float)
    s, c = np.sin(np.radians(strike)), np.cos(np.radians(strike))
    along = np.array([s, c, 0.0])
    down = np.array([-c * np.cos(np.radians(dip)), s * np.cos(np.radians(dip)), -np.sin(np.radians(dip))])
    x = np.asarray(x, dtype=float).ravel()
    z = np.zeros(x.size) if elevation is None else np.asarray(elevation, dtype=float).ravel()
    r = np.column_stack([x - xc, np.asarray(y, dtype=float).ravel() - yc, z + depth])
    a = np.clip(r @ along, -0.5 * length, 0.5 * length)
    b = np.clip(r @ down, -0.5 * width, 0.5 * width)
    return np.linalg.norm(r - np.outer(a, along) - np.outer(b, down), axis=1)


# -- the data and the likelihood -------------------------------------------------------------------------------------
def _point_tracks(obs):
    """The tracks that are stations (no cell averaged: `cell_size` 0), not sampled rasters."""
    ds = obs.ds
    track = np.asarray(ds["track"].values).astype(str)
    size = np.asarray(ds["cell_size"].values, dtype=float) if "cell_size" in ds else np.zeros(obs.n)
    return [name for name in dict.fromkeys(track) if not np.any(size[track == name] > 0)]


def default_ramp(obs, kind="linear"):
    """`{track: kind}`: a ramp for each raster track, none for stations, which are absolute."""
    points = _point_tracks(obs)
    return {name: ("none" if name in points else kind) for name in obs.tracks}


def _sight(x, y, look, elevation, points, params, nu):
    """`(p, 3, n)`: the displacement along `look` `(3, n)` per metre of strike slip, dip slip and opening, of each of
    the rectangles `params`, at the samples `(x, y)`, or averaged over `points` (`CellPoints`)."""
    if points is None:
        u = rectangle_enu(x, y, params, elevation, nu)
        return np.einsum("pscn,cn->psn", u, look)
    height = None if elevation is None else np.asarray(elevation)[points.rows]
    u = rectangle_enu(points.x, points.y, params, height, nu)
    return points.average(np.einsum("pscn,cn->psn", u, look[:, points.rows]), axis=2)


def _times_transposed_lower(v, w, block=96):
    """`v @ w.T` for lower-triangular `w`, by columns in blocks, each needing only the samples before its end: half
    the arithmetic of the full product, and most of the cost of a rectangle's likelihood."""
    out = np.empty(v.shape)
    for start in range(0, w.shape[0], block):
        end = min(start + block, w.shape[0])
        np.matmul(v[..., :end], w[start:end, :end].T, out=out[..., start:end])
    return out


class _Data:
    """The samples as the sampler sees them: whitened by the noise, with the ramps' column space projected out."""

    def __init__(self, obs, ramp, noise, slip_sigma, nu=0.25, points=None, pool=None, pool_size=1):
        ds = obs.ds
        self.obs, self.ramp, self.nu = obs, ramp, nu
        self.pool, self.pool_size = pool, pool_size       # threads to evaluate and refine rectangles with
        self.x = np.asarray(ds["x"].values, dtype=float)
        self.y = np.asarray(ds["y"].values, dtype=float)
        self.look = np.stack([np.asarray(ds[f"look_{c}"].values, dtype=float) for c in "enu"])
        self.elevation = obs_elevation(obs)
        self.points = points                              # where cell averages are modelled (`cell_points`)
        self.slip_sigma = float(slip_sigma)
        track = np.asarray(ds["track"].values).astype(str)
        self.blocks = []                                   # (rows, whitening matrix or vector)
        for name in dict.fromkeys(track):
            rows = np.flatnonzero(track == name)
            model = noise[name]
            if isinstance(model, CovarianceModel):
                cd = observation_covariance(obs, model, rows=rows)
                cd[np.diag_indices_from(cd)] += 1e-10 * np.mean(np.diag(cd))
                if model.sill > 0:
                    factor = cholesky(cd, lower=True)
                    self.blocks.append((rows, solve_triangular(factor, np.eye(rows.size), lower=True)))
                else:
                    self.blocks.append((rows, 1.0 / np.sqrt(np.diag(cd))))
            else:
                self.blocks.append((rows, 1.0 / np.asarray(model, dtype=float)))
        columns, _ = ramp_columns(obs, ramp)
        self.q = None
        if columns.shape[1]:
            self.q = np.linalg.qr(self.whiten(columns.T).T)[0].T   # orthonormal rows spanning the ramps
        self.d = self.project(self.whiten(np.asarray(ds["los"].values, dtype=float)))

    def whiten(self, v):
        """`v`, samples along its last axis, in units of the noise."""
        out = np.empty(v.shape)
        for rows, w in self.blocks:
            out[..., rows] = v[..., rows] * w if w.ndim == 1 else _times_transposed_lower(v[..., rows], w)
        return out

    def project(self, v):
        return v if self.q is None else v - (v @ self.q.T) @ self.q

    def predict(self, params):
        """`(p, 3, n)`: each sample's displacement per metre of strike slip, dip slip and opening, unwhitened."""
        return _sight(self.x, self.y, self.look, self.elevation, self.points, params, self.nu)

    def design(self, params):
        """`predict`, whitened and cleared of the ramps."""
        return self.project(self.whiten(self.predict(params)))

    def solve(self, g):
        """The slip posterior for designs `g` `(p, k, n)`: `(log_likelihood, mean, precision)`, slip integrated
        out under a zero-mean Gaussian prior of `slip_sigma` metres."""
        k = g.shape[1]
        a = g @ np.swapaxes(g, 1, 2) + np.eye(k) / self.slip_sigma ** 2
        b = g @ self.d
        mean = np.linalg.solve(a, b[:, :, None])[:, :, 0]
        _, logdet = np.linalg.slogdet(a)
        loglike = -0.5 * (self.d @ self.d - np.einsum("pk,pk->p", b, mean)) - 0.5 * (logdet + 2 * k * np.log(self.slip_sigma))
        return loglike, mean, a


class _Box:
    """The prior: uniform in the centre's position, the top edge's depth, ln length, ln width, strike and dip."""

    def __init__(self, obs, max_depth=None, region=None, length=None, width=None):
        x = np.asarray(obs.ds["x"].values, dtype=float)
        y = np.asarray(obs.ds["y"].values, dtype=float)
        extent = max(np.ptp(x), np.ptp(y), 2e3)
        if region is None:
            region = (x.min() - 0.1 * extent, x.max() + 0.1 * extent, y.min() - 0.1 * extent, y.max() + 0.1 * extent)
        self.region = tuple(float(v) for v in region)
        self.max_depth = float(min(max(0.3 * extent, 10e3), 40e3) if max_depth is None else max_depth)
        self.length = tuple(float(v) for v in ((500.0, max(extent, 5e3)) if length is None else length))
        self.width = tuple(float(v) for v in ((500.0, min(max(extent, 5e3), 1.5 * self.max_depth))
                                              if width is None else width))

    def bounds(self):
        """Box bounds in `(x, y, top, ln length, ln width, strike, dip)`."""
        low = [self.region[0], self.region[2], 0.0, np.log(self.length[0]), np.log(self.width[0]), -np.inf,
               DIP_RANGE[0]]
        high = [self.region[1], self.region[3], self.max_depth, np.log(self.length[1]), np.log(self.width[1]), np.inf,
                DIP_RANGE[1]]
        return np.array(low), np.array(high)

    def draw(self, n, rng):
        """`n` rectangles `(x, y, centre depth, ln length, ln width, strike, dip)` from the prior."""
        low, high = self.bounds()
        low[5], high[5] = 0.0, 180.0
        q = rng.uniform(low, high, size=(n, 7))
        return self.from_top(q)

    @staticmethod
    def from_top(q):
        """Top-edge depth to centre depth."""
        q = np.array(q, dtype=float)
        q[..., 2] = q[..., 2] + 0.5 * np.exp(q[..., 4]) * np.sin(np.radians(q[..., 6]))
        return q

    @staticmethod
    def to_top(theta):
        theta = np.array(theta, dtype=float)
        theta[..., 2] = theta[..., 2] - 0.5 * np.exp(theta[..., 4]) * np.sin(np.radians(theta[..., 6]))
        return theta

    def inside(self, theta):
        """Which rectangles `(p, 7)`, with centre depths, have prior density (uniform where they do)."""
        q = self.to_top(theta)
        low, high = self.bounds()
        ok = np.all((q >= low - 1e-9) & (q <= high + 1e-9), axis=1)
        return ok


def _physical(theta):
    """`(x, y, depth, length, width, strike, dip)` from the sampled `(x, y, depth, ln length, ln width, ...)`."""
    out = np.array(theta, dtype=float)
    out[..., 3:5] = np.exp(out[..., 3:5])
    return out


def _evaluate(data, theta, components, chunk=100):
    """`(log_likelihood, slip_mean, slip_precision)` of rectangles `theta` `(p, 7)`."""
    p, k = theta.shape[0], len(components)
    loglike = np.empty(p)
    mean = np.empty((p, k))
    precision = np.empty((p, k, k))
    params = _physical(theta)

    def one(i):
        loglike[i:i + chunk], mean[i:i + chunk], precision[i:i + chunk] = data.solve(
            data.design(params[i:i + chunk])[:, components])

    starts = range(0, p, chunk)
    if data.pool is None or len(starts) == 1:
        for i in starts:
            one(i)
    else:
        with shared_blas(data.pool_size):
            list(data.pool.map(one, starts))              # numpy lets the threads run side by side
    return loglike, mean, precision


def _refine(data, box, q0, components):
    """Least squares (slip solved for, its prior as extra residuals) from `q0` `(x, y, top, ...)`."""
    low, high = box.bounds()
    scale = np.array([2e3, 2e3, 1e3, 0.2, 0.2, 10.0, 8.0])
    steps = np.array([20.0, 20.0, 20.0, 2e-3, 2e-3, 0.1, 0.1])

    def residuals(rows):
        theta = box.from_top(rows)
        params = _physical(theta)
        g = data.design(params)[:, components]                                  # (m, k, n)
        _, mean, _ = data.solve(g)
        r = data.d[None, :] - np.einsum("pk,pkn->pn", mean, g)
        return np.concatenate([r, mean / data.slip_sigma], axis=1)

    def fun(q):
        return residuals(q[None])[0]

    def jac(q):
        step = np.where(q + steps <= high, steps, -steps)
        rows = np.vstack([q, q + np.diag(step)])
        r = residuals(rows)
        return ((r[1:] - r[0]) / step[:, None]).T

    q0 = np.clip(q0, low, high)
    out = least_squares(fun, q0, jac=jac, bounds=(low, high), x_scale=scale, max_nfev=60)
    return out.x


def _polish(data, box, theta, components):
    """Each rectangle of `theta` `(p, 7)` refined by least squares: `(theta, loglike)`, best first."""
    def refine(t):
        return _refine(data, box, box.to_top(t), components)

    if data.pool is None:
        refined = np.array([refine(t) for t in theta])
    else:                                          # the starts are independent and draw no random numbers
        with shared_blas(data.pool_size):
            refined = np.array(list(data.pool.map(refine, theta)))
    refined[:, 5] %= 360.0
    refined = _wrap(box.from_top(refined), 90.0)
    value = _evaluate(data, refined, components)[0]
    order = np.argsort(value)[::-1]
    return refined[order], value[order]


def _hung(box, obs, trace):
    """Rectangles hung from `trace`: the top edge along it, at the surface, at a range of dips and widths."""
    x, y = trace.to_local(obs.frame)
    s = _arc_length(x, y)
    t = np.linspace(0.0, s[-1], 101)
    points = np.column_stack([np.interp(t, s, x), np.interp(t, s, y)])
    middle = points.mean(axis=0)
    axis = np.linalg.svd(points - middle, full_matrices=False)[2][0]      # the straight line closest to the trace
    if axis @ (points[-1] - points[0]) < 0.0:
        axis = -axis
    along = (points - middle) @ axis
    centre = middle + 0.5 * (along.max() + along.min()) * axis
    strike = float(np.degrees(np.arctan2(axis[0], axis[1]))) % 360.0
    left = np.array([-axis[1], axis[0]])
    length = float(np.clip(np.ptp(along), *box.length))
    out = []
    for dip in (20.0, 40.0, 55.0, 70.0, 82.0, 98.0, 110.0, 125.0, 140.0, 160.0):
        for width in np.clip((2e3, 5e3, 10e3, 18e3), *box.width):
            position = centre + 0.5 * width * np.cos(np.radians(dip)) * left
            out.append([position[0], position[1], 0.0, np.log(length), np.log(width), strike, dip])
    return box.from_top(np.array(out))


def _distinct(theta, keep):
    """The first `keep` rectangles of `theta` `(p, 7)` that differ from each other in position, strike or dip."""
    picked = []
    for i, t in enumerate(theta):
        if all(np.hypot(*(t[:2] - theta[j][:2])) > 1500.0 or
               abs((t[5] - theta[j][5] + 90.0) % 180.0 - 90.0) > 25.0 or abs(t[6] - theta[j][6]) > 25.0
               for j in picked):
            picked.append(i)
        if len(picked) == keep:
            break
    return theta[picked]


def _evolve(data, box, theta, components, rng, members=120, rounds=50):
    """The best rectangles of `theta` `(p, 7)` bred into better ones (differential evolution): `(members, 7)`, best
    first.

    Least squares goes up to the nearest maximum, and the likelihood of rectangles has many. Where one reaches the
    surface it is also ragged, stepping each time its trace passes a sample, so that derivatives mislead. Here, round
    after round, each rectangle is moved toward one of the best and along the difference of two others, and the move
    is kept if it fits better: nothing is differentiated."""
    low, high = box.bounds()
    jitter = np.array([8.0, 8.0, 5.0, 2e-3, 3e-3, 0.04, 0.1])          # keeps a crowded population from seizing
    value = _evaluate(data, theta, components, chunk=30)[0]
    order = np.argsort(value)[::-1][:members]
    theta, value = theta[order], value[order]
    # one chart of strikes, that of the best, so that differences between members mean something
    q = box.to_top(_wrap(theta, _circular_centre(theta[:10, 5])))
    n = len(q)
    for _ in range(rounds):
        leader = q[np.argsort(value)[::-1][rng.integers(max(n // 10, 1), size=n)]]
        a, b = rng.integers(n, size=(2, n))
        trial = q + 0.6 * (leader - q) + 0.6 * (q[a] - q[b]) + jitter * rng.standard_normal(q.shape)
        trial = np.clip(np.where(rng.uniform(size=q.shape) < 0.9, trial, q), low, high)
        new = _evaluate(data, box.from_top(trial), components, chunk=30)[0]     # even shares for 2 or 4 threads
        better = new > value
        q[better], value[better] = trial[better], new[better]
    return _wrap(box.from_top(q[np.argsort(value)[::-1]]), 90.0)


def _search(data, box, components, rng, draws=6000, keep=16, hung=None):
    """The best rectangles found from random draws, and from the rectangles `hung` on a trace, refined by least
    squares: `(theta, loglike, pool)`, best first; `pool` is the best draws, unrefined."""
    theta = box.draw(draws, rng)
    # half the positions near the strongest signal, so a small source in a large scene is not missed
    signal = np.abs(data.d)
    weight = signal ** 2 / np.sum(signal ** 2)
    half = draws // 2
    at = rng.choice(data.x.size, size=half, p=weight)
    spread = 0.05 * (box.region[1] - box.region[0])
    theta[:half, 0] = np.clip(data.x[at] + spread * rng.standard_normal(half), *box.region[:2])
    theta[:half, 1] = np.clip(data.y[at] + spread * rng.standard_normal(half), *box.region[2:])
    loglike, _, _ = _evaluate(data, theta, components, chunk=200)

    # refine the best few that differ from each other
    starts = _distinct(theta[np.argsort(loglike)[::-1]], keep)
    if hung is not None:
        # a source that breaks the surface has a narrow peak that random draws can miss
        best = np.argsort(_evaluate(data, hung, components, chunk=200)[0])[::-1][:8]
        starts = np.vstack([starts, hung[best]])
    return (*_polish(data, box, starts, components), theta[np.argsort(loglike)[::-1][:300]])


def _wrap(theta, centre):
    """The same rectangles with strikes within 90 degrees of `centre`: turning a strike round by 180 degrees flips
    the dip to `180 - dip` (and the sign of the dip slip)."""
    theta = np.array(theta, dtype=float)
    turns = np.floor((theta[..., 5] - centre + 90.0) / 180.0)
    theta[..., 5] -= 180.0 * turns
    flip = (turns.astype(int) % 2) != 0
    theta[..., 6] = np.where(flip, 180.0 - theta[..., 6], theta[..., 6])
    return theta


def _canonical(theta):
    """The same rectangle written with its dip at most 90, to the left of a strike in [0, 360)."""
    theta = np.array(theta, dtype=float)
    if theta[6] > 90.0:
        theta[5], theta[6] = theta[5] + 180.0, 180.0 - theta[6]
    theta[5] %= 360.0
    return theta


def _circular_centre(strike, weight=None):
    angle = np.radians(2.0 * strike)
    weight = np.ones_like(angle) if weight is None else weight
    return 0.5 * np.degrees(np.arctan2(np.sum(weight * np.sin(angle)), np.sum(weight * np.cos(angle))))


def _smc(data, box, components, rng, particles=1000, seeds=None, verbose=False, max_moves=20):
    """Tempered sequential Monte Carlo: `(theta, loglike, slip_mean, slip_precision, log_evidence, stages)`."""
    theta = box.draw(particles, rng)
    loglike, mean, precision = _evaluate(data, theta, components)
    beta, log_evidence, scale, stages = 0.0, 0.0, 0.5, 0
    while beta < 1.0:
        # the next temperature: where half the effective sample survives
        def ess(step):
            w = step * (loglike - loglike.max())
            w = np.exp(w)
            return w.sum() ** 2 / np.sum(w * w)

        low, high = 0.0, 1.0 - beta
        if ess(high) < 0.5 * particles:
            for _ in range(60):
                middle = 0.5 * (low + high)
                low, high = (middle, high) if ess(middle) >= 0.5 * particles else (low, middle)
        step = max(high, 1e-12)
        logw = step * loglike
        top = logw.max()
        w = np.exp(logw - top)
        log_evidence += top + np.log(w.mean())
        beta = min(1.0, beta + step)
        stages += 1
        # systematic resampling
        cumulative = np.cumsum(w / w.sum())
        picks = np.searchsorted(cumulative, (rng.uniform() + np.arange(particles)) / particles)
        picks = np.minimum(picks, particles - 1)
        theta, loglike, mean, precision = theta[picks], loglike[picks], mean[picks], precision[picks]

        # move: random walk shaped by the population, and differences of other particles (DE-MC)
        centre = _circular_centre(theta[:, 5])
        theta = _wrap(theta, centre)
        covariance = np.cov(theta, rowvar=False) + np.diag([1e2, 1e2, 1e2, 1e-6, 1e-6, 1e-2, 1e-2])
        root = np.linalg.cholesky(covariance)
        moved = np.zeros(particles, dtype=bool)
        accepted = 0.0
        for move in range(max_moves):
            proposal = theta.copy()
            walk = rng.uniform(size=particles) < 0.5
            proposal[walk] += scale * (rng.standard_normal((walk.sum(), 7)) @ root.T)
            other = np.flatnonzero(~walk)
            a = rng.integers(particles, size=other.size)
            b = rng.integers(particles, size=other.size)
            gamma = np.where(rng.uniform(size=other.size) < 0.1, 1.0, 2.38 / np.sqrt(14.0) * scale / 0.5)
            proposal[other] += gamma[:, None] * (theta[a] - theta[b]) + 0.05 * rng.standard_normal((other.size, 7)) * np.sqrt(np.diag(covariance))
            # a proposal across the seam of the strike's chart is refused, which keeps the moves reversible
            ok = box.inside(proposal) & (np.abs(proposal[:, 5] - centre) < 90.0)
            new_loglike = np.full(particles, -np.inf)
            new_mean, new_precision = mean.copy(), precision.copy()
            if ok.any():
                new_loglike[ok], new_mean[ok], new_precision[ok] = _evaluate(data, proposal[ok], components)
            accept = np.log(rng.uniform(size=particles)) < beta * (new_loglike - loglike)
            theta[accept] = proposal[accept]
            loglike[accept], mean[accept], precision[accept] = new_loglike[accept], new_mean[accept], new_precision[accept]
            rate = accept.mean()
            accepted += rate
            scale = float(np.clip(scale * np.exp(rate - 0.234), 0.05, 2.0))
            moved |= accept
            if move >= 4 and moved.mean() > 0.9:
                break
        if verbose:
            print(f"  stage {stages:2d}: beta {beta:8.5f}, {move + 1:2d} moves, acceptance {accepted / (move + 1):.2f}, "
                  f"best log likelihood {loglike.max():.1f}", flush=True)
    return theta, loglike, mean, precision, float(log_evidence), stages


# -- the inversion ---------------------------------------------------------------------------------------------------
class RectangleInversion:
    """The best rectangular dislocation for a set of observations, with its uncertainty.

    Args:
        obs: The `slipsolve.sampling.Observations` (rasters and stations). Sample them without a trace.
        source: `"shear"` (slip only), `"opening"` (opening only: a dike or sill), `"mixed"` (both), or `"auto"`
            (the default): shear or opening, whichever explains the data better, and both only if that gains
            `MIXED_GAIN` in log likelihood and each is at least `MIXED_SHARE` of the motion.
        ramp: Nuisance terms per track; by default a linear ramp for each raster track and none for stations.
        covariance: `"auto"` (default) estimates a correlated noise model per raster track from the residuals of the
            best rectangle, and takes each station's standard deviation, inflated if the fit is worse than that. A
            `CovarianceModel` or `{track: model}` uses yours.
        max_depth: The deepest the rectangle's top may be, m; by default 0.3 of the data's extent (10 to 40 km).
        region: `(x_min, x_max, y_min, y_max)` for the centre, local metres; by default the data and a tenth more.
        length, width: `(min, max)` in metres.
        slip_sigma: Standard deviation of the prior on each slip component, m; by default ten times the largest
            signal.
        particles: Sequential Monte Carlo particles. 0 stops after the search for the best rectangle, with no
            uncertainties: a quick look.
        nu: Poisson's ratio.
        seed: For the random numbers, so that a run repeats.
        workers: Threads for the refinements and particles; by default the package's thread count (the machine's
            cores, or `SLIPSOLVE_THREADS`), up to 8. The result does not depend on it.
        trace: A `FaultTrace` where the source reaches the surface, if a step in the data shows one. The search
            also starts from rectangles hung from it. It is not a prior: the result may leave it.
    """

    def __init__(self, obs, *, source="auto", ramp=None, covariance="auto", max_depth=None, region=None,
                 length=None, width=None, slip_sigma=None, particles=1000, nu=0.25, seed=0, workers=None,
                 trace=None):
        if source != "auto" and source not in SOURCES:
            raise ValueError(f"source must be 'auto', 'shear', 'opening' or 'mixed', got {source!r}")
        if obs.ds.attrs.get("frame") is None:
            raise ValueError("the observations carry no local frame")
        self.obs, self.source = obs, source
        self.ramp = default_ramp(obs) if ramp is None else ramp
        self.covariance, self.nu = covariance, float(nu)
        self.box = _Box(obs, max_depth, region, length, width)
        self.trace = trace
        if slip_sigma is None:
            los = np.asarray(obs.ds["los"].values, dtype=float)
            track = np.asarray(obs.ds["track"].values).astype(str)
            signal = np.concatenate([los[track == t] - np.median(los[track == t]) for t in dict.fromkeys(track)])
            slip_sigma = max(10.0 * float(np.quantile(np.abs(signal), 0.99)), 0.1)
        self.slip_sigma = float(slip_sigma)
        self.particles, self.seed = int(particles), seed
        self.workers = min(thread_count(), 8) if workers is None else max(int(workers), 1)

    def _first_noise(self):
        """Noise for the first search: stations as given, raster samples 5 mm."""
        ds = self.obs.ds
        track = np.asarray(ds["track"].values).astype(str)
        std = np.asarray(ds["std"].values, dtype=float)
        points = _point_tracks(self.obs)
        return {name: (std[track == name] if name in points else np.full((track == name).sum(), 0.005))
                for name in dict.fromkeys(track)}

    def _noise(self, data, theta, components):
        """The noise from the residuals of the rectangle `theta`, ramps included."""
        params = _physical(theta[None])
        g = data.predict(params)[0, components]                        # (k, n)
        _, mean, _ = data.solve(data.design(params)[:, components])
        model = mean[0] @ g
        residual = np.asarray(self.obs.ds["los"].values, dtype=float) - model
        columns, _ = ramp_columns(self.obs, self.ramp)
        if columns.shape[1]:
            wc = data.whiten(columns.T).T
            coefficient = np.linalg.lstsq(wc, data.whiten(residual), rcond=None)[0]
            residual = residual - columns @ coefficient
        points = _point_tracks(self.obs)
        track = np.asarray(self.obs.ds["track"].values).astype(str)
        noise = {}
        rasters = [name for name in dict.fromkeys(track) if name not in points]
        if rasters:
            estimated = residual_noise(self.obs, residual, self.ramp)
            noise.update({name: estimated[name] for name in rasters})
        std = np.asarray(self.obs.ds["std"].values, dtype=float)
        for name in points:
            rows = track == name
            inflate = max(1.0, float(np.sqrt(np.mean((residual[rows] / std[rows]) ** 2))))
            noise[name] = std[rows] * inflate
        return noise

    def fit(self, verbose=False):
        """Search, estimate the noise, choose the source type, and sample: a `RectangleFit`."""
        if self.workers <= 1:
            return self._fit(None, verbose)
        with ThreadPoolExecutor(self.workers) as pool:
            return self._fit(pool, verbose)

    def _fit(self, pool, verbose):
        rng = np.random.default_rng(self.seed)
        types = ["shear", "opening", "mixed"] if self.source == "auto" else [self.source]
        data = _Data(self.obs, self.ramp, self._first_noise(), self.slip_sigma, self.nu, pool=pool, pool_size=self.workers)
        hung = None if self.trace is None else _hung(self.box, self.obs, self.trace)
        best, draws = {}, {}
        for name in types:
            theta, value, draws[name] = _search(data, self.box, list(SOURCES[name]), rng, hung=hung)
            best[name] = (theta[:4], value[:4])
        if len(types) > 1:
            # a narrow peak that one type's search missed may have been found by another's: each starts from the
            # others' best too
            found = np.vstack([theta[:2] for theta, _ in best.values()])
            for name in types:
                theta, value = _polish(data, self.box, found, list(SOURCES[name]))
                theta, value = np.vstack([best[name][0], theta]), np.concatenate([best[name][1], value])
                order = np.argsort(value)[::-1][:4]
                best[name] = (theta[order], value[order])
        if verbose:
            print("search: log likelihood " + ", ".join(f"{n} {v[1][0]:.1f}" for n, v in best.items()), flush=True)

        # from here on, cells near the sources found are modelled by their averages, not their central values
        ds = self.obs.ds
        distance = np.min([rectangle_distance(data.x, data.y, _physical(theta[0]), data.elevation)
                           for theta, _ in best.values()], axis=0)
        points = cell_points(ds, distance)
        if points is not None:
            data = _Data(self.obs, self.ramp, self._first_noise(), self.slip_sigma, self.nu, points, pool, self.workers)
            for name, (theta, _) in best.items():
                best[name] = _polish(data, self.box, theta, list(SOURCES[name]))

        if isinstance(self.covariance, str):
            if self.covariance != "auto":
                raise ValueError(f"covariance must be 'auto', a CovarianceModel or a mapping, got {self.covariance!r}")
            winner = max(best, key=lambda n: best[n][1][0])
            noise = self._noise(data, best[winner][0][0], list(SOURCES[winner]))
        else:
            stations = _point_tracks(self.obs)
            models = (self.covariance if isinstance(self.covariance, dict)
                      else {name: self.covariance for name in self.obs.tracks})
            first = self._first_noise()
            noise = {name: models.get(name, first[name] if name in stations else None) for name in self.obs.tracks}
            if any(v is None for v in noise.values()):
                raise ValueError(f"no covariance model for track(s) {[k for k, v in noise.items() if v is None]}")
        data = _Data(self.obs, self.ramp, noise, self.slip_sigma, self.nu, points, pool, self.workers)

        # again under that noise, from the solutions found
        scores, found = {}, [] if hung is None else [hung]
        for name, (theta, _) in best.items():
            refined, value = _polish(data, self.box, theta, list(SOURCES[name]))
            scores[name] = (float(value[0]), refined[0])
            found.append(refined)
        # Least squares from a few starts can stop well short of the best rectangle, and where it stops can turn on the
        # last digits of the data. So the rectangles found are bred for better ones: at length for the most general
        # source type, whose population then gives each other type a short hunt of its own. The hunts have their own
        # random numbers: the sampler's do not move
        streams = dict(zip(scores, rng.spawn(len(scores))))
        bred = None
        for name in sorted(scores, key=lambda n: -len(SOURCES[n])):
            components = list(SOURCES[name])
            start = found + [draws[name]] + ([] if bred is None else [bred])
            population = _evolve(data, self.box, np.vstack(start), components, streams[name],
                                 rounds=50 if bred is None else 5)
            bred = population if bred is None else bred
            refined, value = _polish(data, self.box, _distinct(population, 4), components)
            if value[0] > scores[name][0] + WORTHWHILE:
                scores[name] = (float(value[0]), refined[0])
        chosen = types[0]
        if self.source == "auto":
            chosen = max(("shear", "opening"), key=lambda n: scores[n][0])
            if scores["mixed"][0] - scores[chosen][0] > MIXED_GAIN:
                motion = _evaluate(data, scores["mixed"][1][None], list(SOURCES["mixed"]))[1][0]
                shear, opening = np.hypot(motion[0], motion[1]), abs(motion[2])
                if min(shear, opening) >= MIXED_SHARE * (shear + opening):
                    chosen = "mixed"
        if verbose:
            print("noise: " + _noise_text(noise))
            print("log likelihood at the best rectangle: "
                  + ", ".join(f"{n} {v[0]:.1f}" for n, v in scores.items()) + f" -> {chosen}", flush=True)

        components = list(SOURCES[chosen])
        if self.particles:
            theta, loglike, _, _, log_evidence, stages = _smc(
                data, self.box, components, rng, particles=self.particles, verbose=verbose)
        else:
            theta, log_evidence, stages = scores[chosen][1][None], float("nan"), 0
            loglike = np.array([scores[chosen][0]])
        # the most probable rectangle: the best particle, or the search's, polished
        i = int(np.argmax(loglike))
        start = theta[i] if loglike[i] >= scores[chosen][0] else scores[chosen][1]
        polished = self.box.from_top(_refine(data, self.box, self.box.to_top(_wrap(start, 90.0)), components))
        if _evaluate(data, polished[None], components)[0][0] < loglike[i]:
            polished = theta[i]
        data.pool = None                                    # the threads end with this call
        return RectangleFit(self, data, chosen, _canonical(polished), theta, log_evidence, stages, noise,
                            {n: v[0] for n, v in scores.items()}, rng)


def toward(strike):
    """The compass point a fault of this `strike` (degrees) dips toward, when `dip` is below 90: the strike's left."""
    points = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")
    return points[int(round(((strike - 90.0) % 360.0) / 22.5)) % 16]


def _noise_text(noise):
    out = []
    for name, m in noise.items():
        if not isinstance(m, CovarianceModel):
            out.append(f"{name}: {np.median(m) * 1e3:.1f} mm per station")
        elif m.sill > 0:
            out.append(f"{name}: {np.sqrt(m.total_variance) * 1e3:.1f} mm, {m.range_m / 1e3:.1f} km")
        else:
            out.append(f"{name}: {np.sqrt(m.nugget) * 1e3:.1f} mm per pixel, uncorrelated")
    return ", ".join(out)


class RectangleFit:
    """The posterior of one rectangular dislocation.

    Attributes:
        source: `"shear"`, `"opening"` or `"mixed"`.
        best: The most probable rectangle: `x`, `y` (centre, local m), `lon`, `lat`, `depth` (of the centre),
            `top`, `bottom`, `length`, `width` (m), `strike` (0 to 360 degrees), `dip` (at most 90, toward the left of
            the strike direction), `strike_slip` (left-lateral), `dip_slip` (reverse positive), `opening` (m),
            `slip` (shear magnitude, m), `moment` (N m), `Mw`, `volume` (opening volume, m^3).
        samples: The same names, one array of posterior draws each, in the same orientation as `best`: a draw dipping
            the other way past vertical has `dip` above 90.
        log_evidence: The log evidence of this source type, for this noise model and these priors.
        noise: The noise per track: a `CovarianceModel`, or each station's standard deviation.
        variance_reduction: Percent, of the best rectangle with its ramps.
        frame: The local frame.
    """

    def __init__(self, problem, data, source, best, theta, log_evidence, stages, noise, scores, rng):
        self.source, self.log_evidence, self.stages = source, log_evidence, stages
        self.noise, self.scores = noise, scores
        self.sampled = problem.particles > 0                            # else `samples` is the search's best only
        self.frame = problem.obs.frame
        self.box = problem.box
        self.slip_sigma = data.slip_sigma
        components = list(SOURCES[source])
        _, m_best, _ = _evaluate(data, best[None], components)
        theta = _wrap(theta, best[5])                                   # one convention for the dip slip's sign
        _, mean_w, precision_w = _evaluate(data, theta, components)
        cov = np.linalg.inv(precision_w)
        root = np.linalg.cholesky(0.5 * (cov + np.swapaxes(cov, 1, 2)) + 1e-12 * np.eye(len(components)))
        draws = mean_w + np.einsum("pij,pj->pi", root, rng.standard_normal(mean_w.shape))
        self.best = {k: float(v[0]) for k, v in self._derived(best[None], m_best, components).items()}
        self.samples = self._derived(theta, draws, components)
        self._data, self._theta_best, self._slip_best = data, best, m_best[0]
        g = data.predict(_physical(best[None]))[0, components]
        model = m_best[0] @ g
        d = np.asarray(problem.obs.ds["los"].values, dtype=float)
        columns, _ = ramp_columns(problem.obs, problem.ramp)
        residual = d - model
        ramp_only = d
        if columns.shape[1]:
            residual = residual - columns @ np.linalg.lstsq(columns, residual, rcond=None)[0]
            ramp_only = d - columns @ np.linalg.lstsq(columns, d, rcond=None)[0]
        self.variance_reduction = 100.0 * (1.0 - np.sum(residual ** 2) / np.sum(ramp_only ** 2))

    def _derived(self, theta, slip, components):
        p = _physical(theta)
        full = np.zeros((p.shape[0], 3))
        full[:, components] = slip
        lon, lat = self.frame.to_lonlat(p[:, 0], p[:, 1])
        half = 0.5 * p[:, 4] * np.sin(np.radians(p[:, 6]))
        shear = np.hypot(full[:, 0], full[:, 1])
        area = p[:, 3] * p[:, 4]
        moment = SHEAR_MODULUS * area * shear
        with np.errstate(divide="ignore"):
            mw = np.where(moment > 0, (2.0 / 3.0) * (np.log10(np.maximum(moment, 1e-30)) - 9.1), np.nan)
        return {"x": p[:, 0], "y": p[:, 1], "lon": np.asarray(lon), "lat": np.asarray(lat), "depth": p[:, 2],
                "top": p[:, 2] - half, "bottom": p[:, 2] + half, "length": p[:, 3], "width": p[:, 4],
                "strike": p[:, 5] % 360.0, "dip": p[:, 6], "strike_slip": full[:, 0], "dip_slip": full[:, 1],
                "opening": full[:, 2], "slip": shear, "moment": moment, "Mw": mw, "volume": area * full[:, 2]}

    def quantile(self, name, q):
        return np.quantile(self.samples[name], q)

    def _strike_offsets(self):
        return (self.samples["strike"] - self.best["strike"] + 180.0) % 360.0 - 180.0

    def std(self, name):
        if name == "strike":
            return float(np.std(self._strike_offsets()))
        return float(np.std(self.samples[name]))

    def forward(self, x, y):
        """East, north and up displacement `(n, 3)` of the most probable rectangle at local points (no ramps)."""
        u = rectangle_enu(x, y, _physical(self._theta_best[None]), nu=self._data.nu)[0]     # (3 slips, 3, n)
        components = list(SOURCES[self.source])
        return np.einsum("k,kcn->nc", self._slip_best, u[components])

    def predict(self, obs):
        """The line-of-sight (or component) displacement of the most probable rectangle at the samples of `obs`,
        averaged over their cells, without ramps."""
        obs.frame.require_match(self.frame, "Observations")
        ds = obs.ds
        x, y = (np.asarray(ds[name].values, dtype=float) for name in ("x", "y"))
        look = np.stack([np.asarray(ds[f"look_{c}"].values, dtype=float) for c in "enu"])
        elevation = obs_elevation(obs)
        params = _physical(self._theta_best[None])
        points = cell_points(ds, rectangle_distance(x, y, params[0], elevation)) if "quad_w" in ds else None
        components = list(SOURCES[self.source])
        g = _sight(x, y, look, elevation, points, params, self._data.nu)[0, components]
        return self._slip_best @ g

    def trace(self, extend=0.0, name="rectangle"):
        """The up-dip projection of the most probable rectangle to the surface, as a `FaultTrace` along its strike,
        lengthened by `extend` times its length at each end."""
        b = self.best
        t = np.array([np.sin(np.radians(b["strike"])), np.cos(np.radians(b["strike"]))])
        left = np.array([-t[1], t[0]])
        dip = np.radians(b["dip"])
        centre = np.array([b["x"], b["y"]]) - b["depth"] * np.cos(dip) / np.sin(dip) * left
        half = b["length"] * (0.5 + extend)
        n = max(int(np.ceil(2.0 * half / 1000.0)), 2) + 1
        xy = centre + np.linspace(-half, half, n)[:, None] * t
        lon, lat = self.frame.to_lonlat(xy[:, 0], xy[:, 1])
        return FaultTrace(lon, lat, name=name)

    def summary(self):
        """A short account of the posterior."""
        b = self.best

        def number(v, digits):
            text = f"{v:.{digits}f}"
            return text[1:] if text.startswith("-") and float(text) == 0 else text      # no "-0.00"

        def span(name, scale=1.0, digits=1):
            value = number(b[name] * scale, digits)
            if not self.sampled:
                return value
            lo, hi = self.quantile(name, [0.025, 0.975]) * scale
            return f"{value} ({number(lo, digits)} to {number(hi, digits)})"

        what = {"shear": "slip", "opening": "opening (a dike or sill)", "mixed": "slip and opening"}[self.source]
        lo, hi = (b["strike"] + np.quantile(self._strike_offsets(), [0.025, 0.975])) % 360.0
        kind = "most probable value (95% range)" if self.sampled else "best fit (a search only: no uncertainties)"
        strike = f"{b['strike']:.0f}" + (f" ({lo:.0f} to {hi:.0f})" if self.sampled else "")
        lines = [f"One rectangle with uniform {what}; {kind}:",
                 f"  centre          lon {b['lon']:.4f}, lat {b['lat']:.4f}",
                 f"  depth of top    {span('top', 1e-3)} km, of centre {span('depth', 1e-3)} km",
                 f"  length, width   {span('length', 1e-3)} km, {span('width', 1e-3)} km",
                 f"  strike          {strike} deg",
                 f"  dip             {span('dip', 1.0, 0)} deg toward {toward(b['strike'])} (the left of the strike "
                 f"direction)"]
        if 0 in SOURCES[self.source]:
            lines.append(f"  slip            strike {span('strike_slip', 1.0, 2)} m, dip {span('dip_slip', 1.0, 2)} m, "
                         f"Mw {span('Mw', 1.0, 2)}")
        if 2 in SOURCES[self.source]:
            lines.append(f"  opening         {span('opening', 1.0, 2)} m, volume {span('volume', 1e-6, 2)} million m^3")
        lines.append(f"Variance reduction {self.variance_reduction:.1f}%; noise {_noise_text(self.noise)}.")
        return "\n".join(lines)

    def __repr__(self):
        b = self.best
        return (f"<RectangleFit {self.source}, top {b['top'] / 1e3:.1f} km, strike {b['strike']:.0f}, "
                f"dip {b['dip']:.0f}, {b['length'] / 1e3:.1f} x {b['width'] / 1e3:.1f} km>")
