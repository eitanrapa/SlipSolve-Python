"""What the data can actually resolve, and the mesh and sampling that follow.

Variance reduction measures *fit*, and a slip model can fit beautifully on a
discretisation the data never constrained -- the extra freedom is simply spent
on whatever the noise asks for. Model resolution measures the other thing: how
much of each parameter's estimate comes from the data rather than from the
regulariser. Two long-standing recipes fall straight out of it, and this module
is both, sharing one matrix:

* **Mesh from resolution** (Barnhart & Lohman 2010): make the elements large
  where resolution is poor and small where it is good, so no parameter is
  either starved or free. `target_element_size` and `adapt_layout`.
* **Sampling from resolution** (after Lohman & Simons 2005): put the
  observations where they most improve resolution. `resolution_gain`
  returns a field that `slipsolve.sampling.Observations.from_los` already
  accepts as its `field=` argument, so no new sampler is needed -- only a
  different thing to quadtree. *After*, not *theirs*: they threshold
  `diag(N)`, this weights by unresolved model parameters. See
  `resolution_gain`.

Using one quantity for both is the point. Alternating a resolution-sized mesh
against a Wang & Fialko predicted-field sampling is two heuristics in different
currencies; driving both from `R` is one objective.

Two caveats:

1. `slipsolve.inversion.SlipInversion.solve` is bound
   constrained, so `R` describes the *unbounded* damped problem, which is a
   different problem. Treat these numbers as a discretisation heuristic, never
   as a statement about uncertainty in the model that was actually solved. How
   far apart the two problems are is a property of the run -- see
   `MAX_BOUND_FRACTION`.
2. `R` depends on the smoothing weight, so it must be evaluated at the weight
   the run uses; a resolution computed at the wrong lambda sizes the mesh for a
   different inversion.

There is deliberately no cheap column-norm stand-in for `R`. `||G[:, k]||` --
how strongly the data sees element `k` -- is the obvious way to avoid a
factorisation, and it does not work: it stays roughly flat with depth while
resolution falls by orders of magnitude. A deeper element radiates a broader but
weaker pattern whose norm is roughly conserved; resolution decays because deep
elements *trade off with each other*, and a column norm structurally cannot see a
trade-off.

The data covariance runs through all of it. Lohman & Simons' other contribution
is a full `Cd` estimated from the residual variogram: `slipsolve.covariance`
fits an exponential, Gaussian or Matern-3/2 model per track and
`weighted_design` returns `Cd^-1/2 [G | ramp]`, so every quantity in this
module is whitened. `trace(R) == trace(N)` holds only if all three call sites
whiten the same `A`, which is why the whitening lives in one function.

Whether you actually get it is a property of the *inversion*, not of this
module: with no covariance model attached, `whiten` applies the per-track
diagonal weights `slipsolve.sampling.Observations` already carries, which
is `sigma**2 I` modulated per track. That is the default. A whitened problem is
damped differently, so a smoothing weight is not comparable across the two.
"""

import warnings

import numpy as np
import scipy.sparse as sp
import xarray as xr
from scipy.linalg import cho_factor, cho_solve

from .layout import (
    MAX_COUNT_RATIO,
    MeshLayout,
    lloyd_layout,
    require_boundaries,
    triangulate,
)

#: Ridge added to the normal equations before factorising, relative to the mean
#: diagonal of the data block. Only to keep the Cholesky well posed when a parameter
#: is completely unconstrained -- far below the smoothing term for anything the data
#: sees. Relative to the data, not to the whole matrix: pinned edges and priors can
#: put diagonals six orders of magnitude above it there, and the ridge would then
#: damp the weakly resolved parameters.
JITTER = 1e-10

#: Grid the resolution-gain field is evaluated on, in metres. Deliberately much
#: coarser than `slipsolve.predict.DEFAULT_SPACING`: the gain is a
#: smooth sum of squared Green's functions, and it is only ever used to *rank*
#: locations, while the cost is a full design matrix at every probe point, which
#: grows as the inverse square of the spacing.
GAIN_SPACING = 5000.0


def _smoothing_label(smoothing):
    """`smoothing` for an attrs dict: a float when it is one, else the array.

    Per-row weights (`epic_prior`) are as much "the smoothing this was
    evaluated at" as a scalar is, and `float` would raise on them.
    """
    return (float(smoothing) if np.ndim(smoothing) == 0
            else np.asarray(smoothing, dtype=float))

def weighted_design(inversion):
    """`Cd^-1/2 [G | ramp]` -- the design matrix the solver actually sees.

    Shared by `_normal_equations`, `data_importance` and `resolution_report`,
    because `trace(R) == trace(N)` holds only if all three whiten the same `A`.
    """
    design = (np.hstack([inversion.g, inversion.ramp]) if inversion.n_ramp
              else inversion.g)
    return inversion.whiten(design)


def _component_fields(inversion):
    """The names of the slip components, in the order their columns come in the design matrix."""
    from .inversion import _components

    return ("strike_slip", "dip_slip", "opening")[:_components(inversion.basis)]


def _normal_equations(inversion, smoothing, ss_ratio=1.0, ds_ratio=3.0,
                      boundary_ratio=None, sides=("bottom", "left", "right"),
                      smooth_weighting="uniform"):
    """`(data, damping)` normal-equation blocks for the solve's own operator.

    Assembled from exactly what `SlipInversion.solve` stacks -- weighted
    design, scaled smoothing, boundary rows -- so the resolution describes the
    inversion being run rather than a tidier relative of it.
    """
    from .inversion import regularization_blocks, shear_rows
    from .regularize import scale_smoothing

    smooth, boundary = regularization_blocks(inversion, ss_ratio, ds_ratio, boundary_ratio,
                                             sides, smooth_weighting)
    smooth = scale_smoothing(smooth, smoothing, shear_rows(inversion, smooth))

    weighted = weighted_design(inversion)

    data = weighted.T @ weighted
    damping = (smooth.T @ smooth + boundary.T @ boundary).toarray()
    return data, damping


def _factorized(inversion, smoothing, ss_ratio, ds_ratio, boundary_ratio, sides,
                smooth_weighting):
    """`(data, cholesky)` of the damped normal equations, ready to solve against.

    Factored out because the model resolution matrix, its diagonal and the data
    importance are three readings of the *same* factorization, and at realistic
    size that factorization is the whole cost.
    """
    data, damping = _normal_equations(inversion, smoothing, ss_ratio, ds_ratio,
                                      boundary_ratio, sides, smooth_weighting)
    total = data + damping
    total.flat[:: total.shape[0] + 1] += JITTER * (np.trace(data) or np.trace(total)) / total.shape[0]
    return data, cho_factor(total, lower=True)


def resolution_matrix(inversion, smoothing, ss_ratio=1.0, ds_ratio=3.0,
                      boundary_ratio=None, sides=("bottom", "left", "right"),
                      smooth_weighting="uniform"):
    """The full model resolution matrix `R`, not just its diagonal.

    Row `k` is the averaging kernel of parameter `k`: the weights with which
    the *true* model contributes to its estimate. The diagonal says how much of
    the estimate is the parameter's own value;
    `resolution_kernels` reads the off-diagonal structure, which is where
    the actual spatial resolution lives -- a parameter can have a respectable
    diagonal and still be an average over 40 km of fault.

    `(n_param, n_param)` float64, about 35 MB for a 1000-node mesh;
    `resolution_diagonal` forms it anyway, so this costs nothing extra.
    """
    data, chol = _factorized(inversion, smoothing, ss_ratio, ds_ratio,
                             boundary_ratio, sides, smooth_weighting)
    return cho_solve(chol, data)


def resolution_diagonal(inversion, smoothing, ss_ratio=1.0, ds_ratio=3.0,
                        boundary_ratio=None, sides=("bottom", "left", "right"),
                        smooth_weighting="uniform"):
    """Per-parameter model resolution, the diagonal of `R`.

    `R = (A'A + S'S + B'B)^-1 A'A` with `A` the weighted design matrix and
    `S`/`B` the smoothing and boundary blocks -- i.e. the resolution of the
    damped problem `SlipInversion.solve` sets up, minus its bounds (see
    this module's caveats). `1` means the estimate came entirely from the data,
    `0` entirely from the regulariser.

    Returns an `xarray.Dataset` on the `basis` dimension with
    `strike_slip`, `dip_slip` (and `opening`, when the inversion is tensile) and
    their pointwise maximum `resolution`, plus the ramp columns' diagonal in
    `attrs` where there are any.

    One dense Cholesky of a `(2 n_basis + n_ramp)` square matrix: seconds and a
    few hundred megabytes at a thousand nodes, which is why it is affordable once
    per round of an adaptive loop but not per candidate cell.
    """
    resolved = resolution_matrix(inversion, smoothing, ss_ratio, ds_ratio,
                                 boundary_ratio, sides, smooth_weighting)
    diagonal = np.diag(resolved).copy()

    n = inversion.basis.n_basis
    fields = _component_fields(inversion)
    parts = [diagonal[k * n:(k + 1) * n] for k in range(len(fields))]
    out = xr.Dataset(
        {
            **{name: ("basis", part) for name, part in zip(fields, parts)},
            "resolution": ("basis", np.maximum.reduce(parts)),
        },
        coords={"basis": np.arange(n)},
    )
    out.attrs.update(
        smoothing=_smoothing_label(smoothing), basis=inversion.basis.name,
        n_ramp=int(inversion.n_ramp),
        # The effective number of parameters the data pays for. Falls with the
        # smoothing weight, which is the sanity check that this is a resolution
        # and not just a scaled column norm.
        effective_rank=float(np.sum(diagonal[:len(fields) * n])),
        ramp_resolution=[float(v) for v in diagonal[len(fields) * n:]],
    )
    return out


def parameter_params(inversion):
    """Each parameter's `(s, z)` position on the fault, in metres.

    The parameter plane, not 3-D space, because that is where "along strike" and
    "down dip" mean something -- and they are the two directions whose resolution
    differs most.
    """
    mesh = inversion.mesh
    return (mesh.params if inversion.basis.name != "element"
            else mesh.element_params)


def parameter_positions(inversion):
    """Each parameter's `(x, y, z)` position in the local frame, metres.

    The 3-D counterpart of `parameter_params`, and the distance Barnhart &
    Lohman's Gaussian width is fitted against. On a steeply dipping fault it is
    close to the parameter-plane distance, but only because the surface happens
    to be nearly developable there -- the two separate on a shallow or strongly
    curved one, and it is the 3-D chord the published metric uses.
    """
    mesh = inversion.mesh
    return (mesh.nodes if inversion.basis.name != "element" else mesh.centroids)


#: Rows whose weight falls below this fraction of the row's own peak are dropped
#: from the Gaussian fit. Not a tuning knob so much as a floor: entries at or
#: below rounding noise carry no information about a width and, in the log-space
#: seed, contribute arbitrarily large negative values.
GAUSSIAN_FIT_FLOOR = 1e-4

#: Damped Gauss-Newton steps for `gaussian_kernel_width`. Each is a handful
#: of array reductions over the whole block at once, so this is cheap; 40 is well
#: past convergence in practice, and the step is rejected once it stops improving.
GAUSSIAN_FIT_STEPS = 40


def gaussian_kernel_width(weights, distance, floor=GAUSSIAN_FIT_FLOOR,
                          steps=GAUSSIAN_FIT_STEPS):
    """One isotropic 1-sigma width per row, by least-squares Gaussian fit.

    Barnhart & Lohman's own metric, which `resolution_kernels`'
    second moments are not: model row `k` of `R` as
    `|R[k, j]| ~ A exp(-d_kj^2 / 2 sigma^2)` against 3-D distance and report
    `sigma`. One scalar per parameter, isotropic by construction -- the
    anisotropy the second moments report is genuinely there, but it is not what
    the published criterion measures.

    Why it differs from the second moment: second moments weight by `d^2` and
    so are dominated by the far field, and averaging kernels have heavy tails,
    with far more of a row's `|R|` mass beyond 3 sigma than a Gaussian puts there.
    The moment can come out several times the fitted sigma, and trimming the
    weakest tenth of each row closes most of the gap. A least-squares fit weights
    by residual in linear space instead, so it follows the core.

    Fitted properly, not linearised. Taking logs makes the problem linear in
    `d^2`, and that is used as a starting point, but a log-space fit is biased
    by exactly the tails this metric exists to look past: on a 15 km Gaussian
    over a 2% flat floor, weighted log fits return 28-35 km where the
    least-squares answer is 15.4 km. The damped Gauss-Newton below matches
    `scipy.optimize.curve_fit` on clean, noisy, heavy-tailed and floored kernels
    while staying vectorised over every row at once.

    Returns `nan` for a row no Gaussian describes: fewer than three usable
    entries, or a fit that does not decay.
    """
    weights = np.abs(np.asarray(weights, dtype=float))
    distance = np.asarray(distance, dtype=float)
    if weights.ndim != 2 or distance.shape != weights.shape:
        raise ValueError(
            f"weights {weights.shape} and distance {distance.shape} must be the "
            "same 2-D shape -- one row of R against the distances from that "
            "parameter to every other")
    x = distance ** 2
    peak = np.maximum(weights.max(axis=1, keepdims=True), 1e-300)
    keep = weights >= peak * float(floor)
    kept = np.where(keep, weights, 0.0)

    amplitude, decay = _log_space_seed(weights, x, keep)
    # `decay` is 1 / (2 sigma^2), so a positive value is a kernel that falls off.
    amplitude = np.where(np.isfinite(amplitude), amplitude,
                         np.log(peak[:, 0]))
    decay = np.where(np.isfinite(decay) & (decay > 0), decay,
                     1.0 / np.maximum(x.max(axis=1), 1e-9))

    def residual_cost(a, b):
        return (np.where(keep, kept - _gaussian(a, b, x), 0.0) ** 2).sum(axis=1)

    damping = np.full(amplitude.shape, 1e-3)
    cost = residual_cost(amplitude, decay)
    for _ in range(int(steps)):
        model = np.where(keep, _gaussian(amplitude, decay, x), 0.0)
        residual = kept - model
        squared = model * model
        # Normal equations for the Jacobian of exp(a - b x) in (a, b), damped
        # Levenberg-style so a bad step is rejected rather than diverging.
        h11 = squared.sum(axis=1)
        h12 = -(x * squared).sum(axis=1)
        h22 = (x * x * squared).sum(axis=1)
        g1 = (model * residual).sum(axis=1)
        g2 = -(x * model * residual).sum(axis=1)
        det = h11 * (1 + damping) * h22 * (1 + damping) - h12 ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            step_a = (h22 * (1 + damping) * g1 - h12 * g2) / det
            step_b = (h11 * (1 + damping) * g2 - h12 * g1) / det
        trial_a = amplitude + np.nan_to_num(step_a)
        trial_b = decay + np.nan_to_num(step_b)
        trial = residual_cost(trial_a, trial_b)

        better = np.isfinite(trial) & (trial < cost) & (trial_b > 0)
        amplitude = np.where(better, trial_a, amplitude)
        decay = np.where(better, trial_b, decay)
        cost = np.where(better, trial, cost)
        damping = np.where(better, np.maximum(damping * 0.3, 1e-9),
                           np.minimum(damping * 3.0, 1e6))

    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = 1.0 / np.sqrt(2.0 * decay)
    # A row that does not decay still fits: the least-squares answer for a flat
    # row is a Gaussian so wide it is locally constant. Nothing beyond the largest
    # distance in the row is evidence, so a width past it is reported as no width
    # at all -- a hole a caller can see, rather than a number that silently swamps
    # a size field.
    reach = distance.max(axis=1)
    return np.where((keep.sum(axis=1) >= 3) & (decay > 0) & np.isfinite(sigma)
                    & (sigma <= reach), sigma, np.nan)


def _gaussian(amplitude, decay, x):
    """`exp(a - b x)` per row, clipped where it would overflow rather than warn."""
    return np.exp(np.clip(amplitude[:, None] - decay[:, None] * x, -700.0, 700.0))


def _log_space_seed(weights, x, keep):
    """`(a, b)` from a weighted straight-line fit of `log|R|` against `d^2`.

    Only a starting point. Weights are `|R|^2`, which is the first-order
    correction for the log's variance distortion and the least-bad linearisation
    -- but it is still biased by heavy tails, which is why it is followed by the
    real fit rather than returned.
    """
    weight = np.where(keep, weights, 0.0) ** 2
    y = np.log(np.where(keep, weights, 1.0))
    sw = weight.sum(axis=1)
    sx = (weight * x).sum(axis=1)
    sy = (weight * y).sum(axis=1)
    sxx = (weight * x * x).sum(axis=1)
    sxy = (weight * x * y).sum(axis=1)
    det = sw * sxx - sx ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(det > 0, (sw * sxy - sx * sy) / det, np.nan)
        intercept = (sy - slope * sx) / np.where(sw > 0, sw, 1.0)
    return intercept, -slope


def resolution_kernels(inversion, matrix):
    """Averaging-kernel width and offset per parameter, from the full `R`.

    This is the number the diagonal cannot give you. Row `k` of `R` is the
    weighted average of the true model that the estimate of parameter `k`
    actually represents; its *width* is the shortest wavelength that estimate can
    distinguish. A parameter can sit at resolution 0.05 and still be an average
    over tens of kilometres, in which case the elements around it are several
    names for one number and the mesh is finer than the data can support.

    Widths are second moments of `|R[k, :]|` about parameter `k`'s own
    position, taken within each slip component (the strike-strike and dip-dip
    diagonal blocks): a cross-component weight is not a spatial spread. On a
    joined mesh they are taken over parameter `k`'s own fault, since arc length
    and depth are coordinates of one fault only. Returned
    per component and combined as the pointwise maximum, matching how
    `resolution_diagonal` reports its diagonal.

    `offset_along` / `offset_down` are the signed centroids of the same
    weights, along strike and down dip (positive deeper). A large offset says the
    estimate is not even centred on its own parameter -- classically the case for
    deep parameters, whose kernels are pulled toward the surface where the data is,
    so their `offset_down` is negative.

    `self_weight` is `|R[k, k]|` over the row's total absolute weight: the
    fraction of the kernel that is the parameter itself.

    `width_gaussian` is the other convention: one isotropic 1-sigma from a
    least-squares Gaussian fit against 3-D distance, which is what Barnhart &
    Lohman report. It is not a smoothed version of the moments and does not
    bracket them -- on a kernel with heavy tails it is several times smaller. See
    `gaussian_kernel_width` for which to believe when they disagree.
    """
    matrix = np.asarray(matrix, dtype=float)
    n = inversion.basis.n_basis
    fields = _component_fields(inversion)
    expected = len(fields) * n + inversion.n_ramp
    if matrix.shape != (expected, expected):
        raise ValueError(
            f"the matrix is {matrix.shape} but this inversion has {expected} "
            f"parameters ({n} basis functions x {len(fields)} components + "
            f"{inversion.n_ramp} ramp). Kernel positions come from the basis, so "
            "the matrix has to be the one this inversion produced."
        )
    params = np.asarray(parameter_params(inversion), dtype=float)
    if params.shape[0] != n:
        raise ValueError(
            f"the basis has {n} parameters but the mesh offers {params.shape[0]} "
            "positions; resolution_kernels needs the basis the matrix was built in"
        )
    s, z = params[:, 0], params[:, 1]
    # Barnhart & Lohman fit against 3-D distance, so the Gaussian width needs
    # positions in space rather than in the parameter plane.
    xyz = np.asarray(parameter_positions(inversion), dtype=float)
    distance = np.linalg.norm(xyz[None, :, :] - xyz[:, None, :], axis=-1)

    labels = inversion.fault_labels()
    same = labels[None, :] == labels[:, None]

    blocks = {}
    for k, name in enumerate(fields):
        start = k * n
        block = np.abs(matrix[start:start + n, start:start + n])
        mass = block.sum(axis=1)
        safe = np.maximum(mass, 1e-300)
        own = np.where(same, block, 0.0)                       # the moments' weights: the parameter's own fault
        own_mass = np.maximum(own.sum(axis=1), 1e-300)
        ds = s[None, :] - s[:, None]
        dz = z[None, :] - z[:, None]
        blocks[name] = dict(
            width_along=np.sqrt((own * ds ** 2).sum(axis=1) / own_mass),
            width_down=np.sqrt((own * dz ** 2).sum(axis=1) / own_mass),
            offset_along=(own * ds).sum(axis=1) / own_mass,
            offset_down=-(own * dz).sum(axis=1) / own_mass,          # z is up; down is deeper
            self_weight=np.abs(np.diag(block)) / safe,
            width_gaussian=gaussian_kernel_width(block, distance),
        )

    data = {}
    for field in ("width_along", "width_down", "width_gaussian",
                  "offset_along", "offset_down", "self_weight"):
        for name in blocks:
            data[f"{name}_{field}"] = ("basis", blocks[name][field])
    # The worse-resolved component is the one that bounds what the mesh may
    # claim, so the summary fields take the wider kernel and the smaller share.
    data["width_along"] = ("basis", np.maximum.reduce([blocks[c]["width_along"] for c in fields]))
    data["width_down"] = ("basis", np.maximum.reduce([blocks[c]["width_down"] for c in fields]))
    # `fmax`, not `maximum`: a row that does not decay fits no width at all, and
    # one component failing must not erase the component that succeeded.
    data["width_gaussian"] = ("basis", np.fmax.reduce([blocks[c]["width_gaussian"] for c in fields]))
    data["self_weight"] = ("basis", np.minimum.reduce([blocks[c]["self_weight"] for c in fields]))
    # Offsets are signed, so "worse" is the larger magnitude, not the larger value.
    for field in ("offset_along", "offset_down"):
        worst = blocks[fields[0]][field]
        for c in fields[1:]:
            worst = np.where(np.abs(worst) >= np.abs(blocks[c][field]), worst, blocks[c][field])
        data[field] = ("basis", worst)
    data["s"] = ("basis", s)
    data["depth"] = ("basis", -z)

    out = xr.Dataset(data, coords={"basis": np.arange(n)})
    out.attrs.update(basis=inversion.basis.name, n_ramp=int(inversion.n_ramp))
    return out


def data_importance(inversion, smoothing, ss_ratio=1.0, ds_ratio=3.0,
                    boundary_ratio=None, sides=("bottom", "left", "right"),
                    smooth_weighting="uniform"):
    """The data resolution matrix's diagonal, per observation.

    `N = A (A'A + S'S + B'B)^-1 A'` -- how much each observation's own value
    determines its own prediction. Near 1 means the datum is doing work no other
    datum can do; near 0 means the model would predict it just as well if it were
    deleted, because its neighbours already say the same thing. The other half of
    the pair `resolution_matrix` gives: *model* resolution asks what the
    parameters mean, *data* resolution asks which observations paid for them.

    `trace(N) == trace(R)`, both being the effective number of parameters the
    data supports, which is the arithmetic check that the two are consistent --
    `resolution_report` records the difference as `trace_identity_error`.

    Only the diagonal: the full `N` is `n_obs` square (780 MB at 9900
    observations) and nothing here needs its off-diagonal structure.
    """
    from scipy.linalg import solve_triangular

    _, chol = _factorized(inversion, smoothing, ss_ratio, ds_ratio,
                          boundary_ratio, sides, smooth_weighting)
    weighted = weighted_design(inversion)
    # diag(N)_i = ||L^-1 a_i||^2, so one triangular solve against A' rather than
    # forming N. Costs one (n_param, n_obs) array.
    factor, lower = chol
    projected = solve_triangular(factor, weighted.T, lower=lower)
    return np.einsum("ij,ij->j", projected, projected)


#: Fraction by which achieved posterior standard deviations may spread around
#: the target before `epic_prior` warns. EPIC's whole claim is uniformity,
#: so a prior that did not reach it is not the thing the name promises -- and the
#: failure is silent otherwise, since the weights come back looking fine.
EPIC_UNIFORMITY_TOLERANCE = 0.05

#: How far, in natural logs, a per-parameter prior weight may travel from the
#: uniform starting point. Wide enough for the 1e5-fold spread a real geometry
#: can ask for and narrow enough to keep the search out of the region where every
#: posterior variance has hit its floor and the Jacobian is uninformative.
_EPIC_LOG_RANGE = 40.0


def epic_prior(inversion, sigma_target, ss_ratio=1.0, ds_ratio=3.0,
               boundary_ratio=None, sides=("bottom", "left", "right"),
               max_iter=80, verbose=False):
    """Ortega-Culaciati et al. (2021)'s EPIC prior, as per-row smoothing weights.

    Equal Posterior Information Condition: choose a diagonal prior covariance
    `Ch` on the regularized quantity `h = H m` so that every free slip
    parameter comes out with the *same* posterior variance,

        diag[(G' Cd^-1 G + H' Ch^-1 H)^-1]_ii = sigma_target^2

    or, with `sigma_target` a `(strike, dip)` pair, the same within each slip
    component: strike-slip at the first, dip-slip at the second. A tensile
    inversion has three components and takes `(strike, dip, opening)`.

    -- a square nonlinear system in `diag(Ch)`, solved here by trust-region
    least squares (their Coleman & Li choice). The result is returned as weights
    for `SlipInversion.solve`'s `smoothing`, so

        model = inversion.solve(smoothing=epic_prior(inversion, 0.3), ...)

    is the whole usage. With `H` the Laplace-Beltrami operator this is their
    ET2; `sigma_target` is in metres of slip -- which is only true
    when the inversion carries a real `Cd`, so this refuses without one.
    Whitening by `1/sqrt(n)` per track has no units, and the "variance" it
    equalised would be a number in arbitrary units dressed as metres squared.

    Why this rather than a scalar lambda: Tikhonov imposes one prior variance
    on every patch regardless of how well the data sees it, so the posterior
    variance -- and with it the bias -- is whatever the observation geometry
    leaves. Where coverage is one-sided (a coastal fault seen only from land,
    say), that is exactly where the model is least constrained and most free to
    absorb noise. EPIC counterbalances it by construction.

    It does not remove the choice, it renames it. `sigma_target` is a
    regularization parameter like lambda, and the paper picks it with GCV. What
    changes is that it is a slip standard deviation in metres -- a quantity with
    a physical scale, unlike lambda, whose meaning depends on how the smoothing
    operator and the data are normalised.

    Formally invalid under bound constraints, and knowingly so. The
    posterior covariance above is the linear one, and `solve` is
    bound-constrained; the paper (section 5.2) says the same of its own use and
    proceeds "for expediency", justified when slip is far from its bounds.
    Check the fraction of parameters on a bound (`MAX_BOUND_FRACTION`) on an EPIC
    solution, since equalising variance into the low-sensitivity regions is
    exactly what might drive more parameters onto their bounds.

    `sigma_target` is bounded from both sides, and both bounds are
    structural. Above, by the best-resolved free parameter's data-only
    standard deviation: `H' diag(a) H` is positive semidefinite, so a prior can only
    tighten a posterior variance and never loosen one. Below, by the
    least-held parameter's standard deviation at overwhelming prior weight:
    the smoothing ties each parameter to its neighbours, and so in the end to
    what the operator does not see. That is its null space (a curvature
    operator does not see a slip field varying linearly across the fault), or,
    with zero-slip edges, the edge values, held only as tightly as
    `boundary_ratio` holds them. Both raise with the reachable number rather
    than returning weights that quietly missed. The window is a property of the
    geometry and the coverage, so measure it rather than assuming a range
    transfers.

    The parameters the zero-slip rows hold (the `sides`, and
    `SlipInversion.pinned`) are left out of the condition and of the
    ceiling. They are edge values rather than unknowns: their variance is
    whatever `boundary_ratio` makes it, and asking it to equal the target would
    tie the prior everywhere to how hard the edges are held. Their own
    smoothing rows get weight zero, so the Laplacian is imposed at the free
    nodes only, with the edge values in their stencils, which is a zero-slip
    (Dirichlet) edge. With the edge rows the prior is then proper, and the
    floor is set by how tightly the edges are held rather than by the
    operator's null space.

    `ss_ratio` and `ds_ratio` do not change the prior. A row's weight absorbs
    any scaling of that row, so one target asks both slip components for the
    same variance, and the preference the ratios express is gone. With
    dip-slip meant to be smoothed harder on a strike-slip fault, the dip-slip
    is freed instead, and at a given rank the strike-slip is smoothed harder
    to pay for it. A `(strike, dip)` pair keeps a preference: each component
    is equalised to its own target. A neutral split is plain smoothing's own
    at the rank wanted, the ratio of the two components' median posterior
    standard deviations there (`posterior_covariance` with
    `kind="posterior"`).

    Node basis only. `H` must be square for the condition to be a square
    system with one prior variance per slip parameter, which is what makes
    `diag(Ch)` a field on the fault. `neighbor_smoothing` emits one row per
    undirected *edge*, so on the element basis this would solve for something
    else and mean something else; it raises rather than guess.
    """
    from scipy.optimize import least_squares

    if inversion.basis.name == "element":
        raise ValueError(
            "epic_prior needs basis='node': the EPIC condition is one prior "
            "variance per regularized quantity, and neighbor_smoothing emits one "
            "row per undirected edge rather than one per parameter, so diag(Ch) "
            "would be a field on the edges and not on the fault."
        )
    if getattr(inversion, "covariance", None) is None:
        raise ValueError(
            "epic_prior needs a noise model: sigma_target is a posterior "
            "standard deviation in metres of slip, and without a covariance "
            "`whiten` multiplies by 1/sqrt(n) per track -- which is not "
            "Cd^-1/2 and carries no units, so the variance it equalises would "
            "be a number in arbitrary units. Build the inversion with "
            "SlipInversion(..., covariance={track: CovarianceModel}). Same rule "
            "as posterior_covariance and SlipModel.chi_square."
        )
    targets = np.atleast_1d(np.asarray(sigma_target, dtype=float))
    n_components = len(_component_fields(inversion))
    if targets.shape not in ((1,), (n_components,)):
        raise ValueError(
            "sigma_target is one standard deviation or a "
            f"{'(strike, dip, opening) triple' if n_components == 3 else '(strike, dip) pair'}, "
            f"got {sigma_target!r}"
        )
    if not np.all(targets > 0):
        raise ValueError(f"sigma_target must be positive, got {sigma_target!r}")
    asked = (f"{targets[0]:.4g} m" if targets.size == 1 else
             "(" + ", ".join(f"{name} {value:.4g}" for name, value in zip(("strike", "dip", "opening"), targets)) + ") m")

    smooth, fixed = _epic_blocks(inversion, ss_ratio, ds_ratio, boundary_ratio,
                                 sides)
    operator = smooth.toarray() if sp.issparse(smooth) else np.asarray(smooth)
    n_rows = operator.shape[0]
    # On the node basis row i of the operator is the Laplacian at parameter i, so
    # one index set picks both the parameters the condition is on and the rows
    # whose weights are solved for.
    free = np.flatnonzero(~_epic_held(inversion, boundary_ratio, sides))
    if free.size == 0:
        raise ValueError(
            "every slip parameter is held at zero by a zero-slip row, so there "
            "is no posterior variance left for epic_prior to equalise."
        )
    operator = operator[free]
    which = free // inversion.basis.n_basis
    component = np.array(["strike-slip", "dip-slip", "opening"])[which]
    target = targets[which] if targets.size > 1 else np.full(free.size, targets[0])
    wanted = np.log(target ** 2)

    # There is a ceiling on what can be asked for. `H' diag(a) H` is positive
    # semidefinite for `a >= 0`, so adding it can only *shrink* the diagonal of
    # the inverse: the prior can tighten a parameter and never loosen one. The
    # largest posterior variance reachable is therefore the data's own, and the
    # binding one is the best-resolved free parameter's, in each component.
    alone = np.sqrt(np.diag(np.linalg.inv(fixed))[free])
    worst = int(np.argmin(alone / target))
    if target[worst] > alone[worst]:
        raise ValueError(
            f"sigma_target={asked} is above what a positive prior can "
            f"reach: the best-resolved free {component[worst]} parameter already "
            f"has a posterior standard deviation of {alone[worst]:.4g} m from the "
            "data alone, and regularization only tightens. Ask for less than "
            "that. (There is a floor as well as this ceiling -- see the "
            "null-space message.)"
        )

    # Variances more than ten orders below the target carry no information about
    # the residual, and their reciprocal overflows.
    floor = 1e-10 * target ** 2

    def variances(scale):
        """Posterior variance of each free slip parameter at prior weights `scale`."""
        total = fixed + operator.T @ (scale[:, None] * operator)
        inverse = np.linalg.inv(total)
        return np.maximum(np.diag(inverse)[free], floor), inverse

    def residual(log_scale):
        return np.log(variances(np.exp(log_scale))[0]) - wanted

    def jacobian(log_scale):
        scale = np.exp(log_scale)
        v, inverse = variances(scale)
        # d[M^-1]_ii / d scale_j = -([M^-1 H']_ij)^2 -- the whole Jacobian from
        # the inverse the residual already formed. Without it this needs one
        # factorization per unknown and EPIC would not be affordable.
        projected = inverse @ operator.T
        derivative = -(projected[free] ** 2)
        return derivative * (scale / v[:, None])

    start = np.log(_epic_start(operator, fixed, free, target, component, asked))
    # Bounded around the scalar start, which is already the right decade. Left
    # unbounded the search walks into a region where every variance has hit the
    # floor and the Jacobian says nothing.
    fit = least_squares(residual, start, jac=jacobian, method="trf",
                        bounds=(start - _EPIC_LOG_RANGE, start + _EPIC_LOG_RANGE),
                        max_nfev=int(max_iter), verbose=2 if verbose else 0)

    scale = np.exp(fit.x)
    ratio = np.sqrt(np.maximum(variances(scale)[0], 0.0)) / target
    spread = float(np.abs(ratio - 1.0).max())
    if spread > EPIC_UNIFORMITY_TOLERANCE:
        warnings.warn(
            f"EPIC did not reach a uniform posterior: achieved standard "
            f"deviations span {ratio.min():.4g} to {ratio.max():.4g} times the "
            f"target of {asked} ({spread:.1%} worst deviation, {fit.nfev} "
            "evaluations). The weights are still usable but they are "
            "not the equal-information prior the name promises -- raise "
            "max_iter, or ask for a sigma_target the data can support.",
            RuntimeWarning, stacklevel=2,
        )
    # `solve` divides the operator by its row count (its shear rows, when there
    # is opening), so undo that here and the caller passes these straight through
    # as `smoothing=`. The held rows stay at zero.
    from .inversion import shear_rows

    weights = np.zeros(n_rows)
    weights[free] = shear_rows(inversion, smooth) * np.sqrt(scale)
    return weights


def _epic_blocks(inversion, ss_ratio, ds_ratio, boundary_ratio, sides):
    """`(H, P + B'B)` -- the operator EPIC weights, and everything it does not."""
    from .inversion import regularization_blocks

    # Nuisance columns are unregularized, so EPIC has no handle on them and
    # the condition is imposed on the slip parameters alone.
    smooth, boundary = regularization_blocks(inversion, ss_ratio, ds_ratio, boundary_ratio, sides)
    design = weighted_design(inversion)
    data = design.T @ design
    fixed = data + (boundary.T @ boundary).toarray()
    fixed.flat[:: fixed.shape[0] + 1] += JITTER * (np.trace(data) or np.trace(fixed)) / fixed.shape[0]
    return smooth, fixed


def _epic_held(inversion, boundary_ratio, sides):
    """Mask over the slip parameters of those the zero-slip rows hold, every component."""
    from .inversion import _held_mask, resolve_boundary_ratio

    components = len(_component_fields(inversion))
    if not resolve_boundary_ratio(inversion, boundary_ratio) * inversion.boundary_scale > 0:
        return np.zeros(components * inversion.basis.n_basis, dtype=bool)
    mask = _held_mask(inversion.basis, sides, getattr(inversion, "pinned", None))
    return np.tile(mask, components)


def _epic_variances(operator, fixed, free, scale):
    """The `free` slip parameters' posterior variances at a uniform prior weight `scale` (NaN if singular)."""
    total = fixed + operator.T @ (scale * operator)
    try:
        return np.diag(np.linalg.inv(total))[free]
    except np.linalg.LinAlgError:
        return np.full(len(free), np.nan)


def _epic_start(operator, fixed, free, target, component, asked):
    """A uniform prior weight at which the *median* variance-to-target ratio is already one.

    Starting from an arbitrary scale costs iterations and can leave the solver
    where variances have underflowed; bisecting one scalar first is a few dense
    inverses and lands the whole vector in the right decade.

    Bracketed relative to the problem's own scale rather than in absolute
    values: an absolute bracket can put `a` where the normal matrix is singular
    to working precision and the variances come back `nan`.

    Raises when the target is below the least-held parameter's variance at
    overwhelming weight, which is not a solver failure but a statement about
    the operator -- see `epic_prior`. The largest of those variances is the
    floor: more weight on any row only lowers a variance, so none of them can be
    pushed below its own value there, and the condition needs every one at the
    target.
    """
    base = np.trace(fixed) / max(float((operator ** 2).sum()), 1e-300)
    lo, hi = 1e-12 * base, 1e12 * base
    stalled = _epic_variances(operator, fixed, free, hi) / target ** 2
    if not np.all(np.isfinite(stalled)) or stalled.max() > 1.0:
        worst = int(np.nanargmax(stalled)) if np.isfinite(stalled).any() else 0
        raise ValueError(
            f"sigma_target={asked} is below what this smoothing operator "
            f"can reach: even at overwhelming prior weight the least-held "
            f"{component[worst]} parameter's posterior standard deviation stalls "
            f"at {np.sqrt(stalled[worst]) * target[worst]:.4g} m. The smoothing "
            "ties each parameter to its neighbours, and so in the end to what "
            "the operator does not see: its null space (a curvature operator "
            "does not see a slip field varying linearly across the fault), or, "
            "with zero-slip edges, the edge values, held only as tightly as "
            "boundary_ratio holds them. Ask for more than that."
        )
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        # More prior weight means less posterior variance, so the bracket flips.
        if np.median(_epic_variances(operator, fixed, free, mid) / target ** 2) > 1.0:
            lo = mid
        else:
            hi = mid
    return np.full(operator.shape[0], np.sqrt(lo * hi))



def generalized_cross_validation(inversion, smoothing, ss_ratio=1.0, ds_ratio=3.0,
                                 boundary_ratio=None,
                                 sides=("bottom", "left", "right"),
                                 smooth_weighting="uniform"):
    """Craven & Wahba's GCV score at one smoothing weight, and what it is made of.

    `GCV = n * ||(I - N) d||^2 / trace(I - N)^2` in the whitened space, with
    `N` the data resolution matrix `data_importance` takes the diagonal
    of. It estimates the prediction error at a datum that was left out, without
    leaving any out -- the numerator is the residual and the denominator charges
    for every effective parameter spent reaching it, so the score turns up at
    both ends and its minimum is a choice of `smoothing`.

    Returned as a dict: `gcv`, `jri`, `smoothing`, `effective_rank`,
    `effective_parameters`, `n_ramp`, `rss`, `whitened_rms` and
    `n_obs`. `whitened_rms` is not metres of line of sight: it is the
    residual in the space the solver works in, which is per-track rescaled by
    `Observations.concat(normalize=)` when there is no covariance model and
    divided by sigma when there is. Use `SlipModel.rms_misfit` for a
    misfit in metres.
    Minimise `gcv` over a sweep; `gcv_curve` does that and is usually
    what you want.

    `effective_rank` and `effective_parameters` are not the same number. GCV's
    own denominator uses `effective_parameters` -- the whole `trace(N)`, ramp
    columns included, since an unregularised nuisance column costs very nearly a
    full degree of freedom. `effective_rank` is the slip-only trace, which is
    what every other rank in this package means, and so the one to compare
    against an L-curve corner or a calibration rung.

    Why have it when there is already an L-curve: criteria for the weight can
    disagree by several times in effective rank, and GCV is the one most of the
    literature standardises on (Ortega-Culaciati et al. 2021 use it for every
    scheme they compare), so it is worth knowing where it lands rather than
    inferring it.

    This describes the unbounded damped problem, like everything else built on
    `R`: `N` is a linear operator and `SlipInversion.solve` is
    bound-constrained. The residual here is therefore the *linear* damped
    solution's, not the solve's -- deliberately, since mixing a bounded residual
    with a linear trace would score neither problem. With a modest fraction of
    parameters on a bound (see `MAX_BOUND_FRACTION`) the two problems are close
    but not the same.

    `jri` is Barnhart & Lohman's criterion (their Appendix A: the regularisation
    error plus the perturbation error, minimised as a sum). In the whitened space
    `Cd = I`, so their `Cr = I + N^2` and `C2 = (I - N)^2`, the `tr(N^2)` terms
    cancel, and it reduces to

        jRi = (||r||^2 + 2 trace(N)) / n

    which is Mallows' Cp (equivalently UPRE at unit variance), one extra add on
    what GCV already has. The reduction is ours, not theirs -- they present the
    general form -- and it holds only because the problem is whitened.

    GCV is not an oracle, and its own users say so. Ortega-Culaciati et al.
    (2021, section 4) report that GCV "or any other model class selection method"
    tends to return solutions that are slightly over- or under-regularised, and
    their response is not a better criterion but an estimator less sensitive to
    the one they have. Read a GCV minimum as one opinion, not a verdict -- and if
    it disagrees with a recovery optimum, the recovery test is the one that
    scored against a known answer.
    """
    from scipy.linalg import cho_solve

    from .inversion import prior_target, regularization_blocks

    data, chol = _factorized(inversion, smoothing, ss_ratio, ds_ratio,
                             boundary_ratio, sides, smooth_weighting)
    design = weighted_design(inversion)
    # `whiten` already applies the diagonal weights when there is no covariance
    # model, so `whiten(d * w)` would square them -- and leave the data in a
    # different space from `weighted_design`, which whitens once. This is
    # exactly what `solve` passes.
    observed = inversion.whiten(inversion.d)
    # A prior with a mean adds its target to the right-hand side, as `solve` does.
    _, boundary = regularization_blocks(inversion, ss_ratio, ds_ratio, boundary_ratio, sides, smooth_weighting)
    target = prior_target(inversion, boundary)

    # The linear damped solution and its residual, from the factorization that
    # is already paid for.
    estimate = cho_solve(chol, design.T @ observed + boundary.T @ target)
    residual = observed - design @ estimate
    rss = float(residual @ residual)

    # trace(N) == trace(R) (see `resolution_report`'s `trace_identity_error`), and R
    # is the cheaper of the two here: one (n_param, n_param) solve against an
    # (n_param, n_obs) one.
    resolved = np.diag(cho_solve(chol, data))
    n_slip = inversion.n_slip
    # Two different traces, and confusing them shifts every rank comparison.
    # GCV's denominator must charge for *every* fitted parameter, ramp columns
    # included -- they are unregularised, so each costs very nearly a whole
    # degree of freedom. `effective_rank` everywhere else (`resolution_diagonal`,
    # the L-curve, the calibration ladder) counts slip parameters only. The gap
    # is the number of ramp columns: 42 for seven tracks with a quadratic ramp.
    parameters = float(resolved.sum())
    rank = float(resolved[:n_slip].sum())
    n = int(observed.size)
    slack = n - parameters
    if slack <= 0:
        raise ValueError(
            f"trace(N) = {parameters:.1f} against {n} observations, so GCV's "
            "denominator is not positive -- the model has at least as many "
            "effective parameters as there are data and the score is undefined. "
            "Raise smoothing, or use fewer parameters."
        )
    return {"smoothing": _smoothing_label(smoothing),
            "gcv": n * rss / slack ** 2,
            # Barnhart & Lohman's jRi, which costs nothing extra here -- see
            # the note in this function's docstring for the reduction.
            "jri": (rss + 2.0 * parameters) / n,
            "effective_rank": rank, "effective_parameters": parameters,
            "n_ramp": int(inversion.n_ramp), "rss": rss,
            "whitened_rms": float(np.sqrt(rss / n)), "n_obs": n}


def gcv_curve(inversion, weights, **kwargs):
    """`generalized_cross_validation` over a sweep, plus where it minimises.

    Returns an `xarray.Dataset` on `smoothing` carrying `gcv`, `jri`,
    `effective_rank`, `effective_parameters`, `rss` and
    `whitened_rms`, with the
    minimising weight and rank in `attrs` as `best_smoothing` /
    `best_rank` (and `jri_smoothing` / `jri_rank` for `jri`). `best_rank` is the
    slip-only rank, comparable with every
    other rank here; see `generalized_cross_validation` on why that is not
    the number GCV divides by.

    Check that the minimum is interior before believing it. A GCV
    curve that falls monotonically to the end of the sweep has not chosen
    anything, it has run out of weights -- `attrs["interior"]` says which
    happened. GCV is also known to be flat near its minimum, which is the
    mechanism behind the over- and under-regularisation its users report, so read
    the neighbouring rungs rather than the argmin alone.

    One factorization per weight, so this costs a resolution sweep -- seconds per
    rung at a few hundred parameters, minutes at a couple of thousand.
    """
    weights = [float(w) for w in np.atleast_1d(weights)]
    if len(weights) < 2:
        raise ValueError("a GCV curve needs at least two weights to compare")
    rows = [generalized_cross_validation(inversion, w, **kwargs) for w in weights]

    order = np.argsort(weights)
    weights = np.asarray(weights)[order]
    fields = {name: ("smoothing", np.array([rows[i][name] for i in order]))
              for name in ("gcv", "jri", "effective_rank",
                           "effective_parameters", "rss", "whitened_rms")}
    out = xr.Dataset(fields, coords={"smoothing": weights})
    best = int(np.argmin(out["gcv"].values))
    # jRi is a different criterion on the same sweep, so it gets its own
    # minimum rather than being read off GCV's.
    best_jri = int(np.argmin(out["jri"].values))
    out.attrs.update(
        best_smoothing=float(weights[best]),
        best_rank=float(out["effective_rank"].values[best]),
        best_gcv=float(out["gcv"].values[best]),
        interior=bool(0 < best < len(weights) - 1),
        jri_smoothing=float(weights[best_jri]),
        jri_rank=float(out["effective_rank"].values[best_jri]),
        jri_interior=bool(0 < best_jri < len(weights) - 1),
    )
    return out


def blocked_folds(obs, n_folds=8, direction="auto"):
    """Contiguous spatial blocks along one direction: the fold map for `blocked_cross_validation`.

    Returns an `xarray.DataArray` of fold index on the `obs`
    dimension, carrying the projection direction, the block width and the
    per-fold counts in `attrs`.

    Why blocks rather than single points: leave-one-out cross-validation --
    which is what `generalized_cross_validation` estimates in closed form
    -- assumes the held-out datum is independent of the ones kept. InSAR noise
    is spatially correlated over kilometres, so a held-out *point* is predicted
    by its own correlated neighbours; the criterion reads that correlation as
    signal and rewards a model rough enough to follow it. That is the standard
    account of GCV under-smoothing on correlated data.

    Holding out a *block* wider than the correlation length restores the
    independence the criterion assumes, and restores it geometrically,
    without needing `Cd` to be right. That is the reason to prefer it: GCV and
    the discrepancy principle `chi2/n == 1` both take the fitted covariance as
    truth, and a fitted covariance is often a lower bound -- a variogram still
    rising at its largest lag, which `slipsolve.covariance` warns about,
    understates the long-wavelength noise.

    `direction="auto"` projects onto the principal axis of the sample
    coordinates, which is the axis to block along: an across-strike block
    would hold out one side of the fault, making it a coverage experiment rather
    than a noise one -- and, where coverage is one-sided, one with a foregone
    conclusion.

    The principal axis is the long axis of the samples, not of the fault, and
    the two can differ because the samples fill the scene footprints rather than
    following the trace. A small difference is harmless (the blocks are
    full-width slabs either way), but pass an explicit `(dx, dy)` -- the trace
    tangent -- wherever the two diverge.

    Equal width, not equal count. The validity condition is a width --
    the block has to outrun the correlation -- so the blocks are cut at equal
    intervals along the projection and the counts come out however the sampling
    density says. Where scenes overlap across the middle of the cloud and not at
    its ends, the end blocks can hold a tenth of what the middle ones do;
    `attrs["counts"]` makes that visible. The pooled score is unaffected (it is
    an rms over observations, not a mean over folds), but `cv_rms_spread` is
    dominated by the thin end blocks and should be read as a spread over unequal
    samples.
    """
    x = np.asarray(obs.ds["x"].values, dtype=float)
    y = np.asarray(obs.ds["y"].values, dtype=float)
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError(f"blocked CV needs at least two folds, got {n_folds}")
    if x.size < n_folds:
        raise ValueError(
            f"{x.size} observations cannot be cut into {n_folds} folds")

    if isinstance(direction, str):
        if direction != "auto":
            raise ValueError(
                f"Unknown direction {direction!r}; expected 'auto' or a (dx, dy)")
        points = np.column_stack([x - x.mean(), y - y.mean()])
        # Principal axis: the right singular vector of the largest value. For a
        # sample set that follows a long fault this is along strike.
        axis = np.linalg.svd(points, full_matrices=False)[2][0]
    else:
        axis = np.asarray(direction, dtype=float).ravel()
        if axis.shape != (2,) or not np.any(axis):
            raise ValueError(
                f"direction must be 'auto' or a non-zero (dx, dy), got {direction!r}")
    axis = axis / np.linalg.norm(axis)

    t = x * axis[0] + y * axis[1]
    lo, hi = float(t.min()), float(t.max())
    width = (hi - lo) / n_folds
    edges = np.linspace(lo, hi, n_folds + 1)
    fold = np.clip(np.digitize(t, edges[1:-1]), 0, n_folds - 1)
    counts = np.bincount(fold, minlength=n_folds)

    if np.any(counts == 0):
        raise ValueError(
            f"fold(s) {list(np.flatnonzero(counts == 0))} are empty at "
            f"n_folds={n_folds}; the samples do not fill the projection evenly. "
            "Use fewer folds, or pass an explicit direction.")

    out = xr.DataArray(fold, dims="obs", name="fold")
    out.attrs.update(direction=[float(axis[0]), float(axis[1])],
                     block_width=float(width), n_folds=n_folds,
                     counts=[int(c) for c in counts])
    return out


def cell_folds(obs, cell=50e3, n_folds=8, seed=0, groups=None):
    """Square cells `cell` metres wide dealt at random to folds: another fold map for cross-validation.

    `blocked_folds`' slabs take a whole stretch of the data away, which is what they
    are for on one fault. On a network of blocks they can take away a whole block, and then
    its rotation is predicted from nothing and that alone can decide the score. Cells leave
    blocks stations around those held out, so they test the prediction between stations and not
    the extrapolation of a rotation. Rows in one cell stay together, so a station's components
    do. A cell must be wider than the noise's correlation, as a slab must.

    `groups` (one label per row, such as the blocks) deals each group's cells separately and
    keeps a cell's groups apart, so no fold takes the whole of a group that spans more than one
    cell. Without it, a block about a cell wide can still go in one fold.
    """
    ds = obs.ds
    x, y = ds["x"].values.astype(float), ds["y"].values.astype(float)
    labels = np.zeros(x.size, dtype=np.int64) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1].ravel()
    if labels.size != x.size:
        raise ValueError(f"groups has {labels.size} labels for {x.size} rows")
    corner = np.column_stack([labels, np.floor(x / float(cell)), np.floor(y / float(cell))]).astype(np.int64)
    cells, index = np.unique(corner, axis=0, return_inverse=True)
    index = np.ravel(index)
    if cells.shape[0] < int(n_folds):
        raise ValueError(f"{cells.shape[0]} cells cannot fill {int(n_folds)} folds; use smaller cells or fewer folds")
    rng = np.random.default_rng(seed)
    dealt = np.zeros(cells.shape[0], dtype=np.int64)
    for label in np.unique(cells[:, 0]):
        members = np.flatnonzero(cells[:, 0] == label)
        # A random start, so that small groups' first cells do not all land in fold 0.
        dealt[members] = (rng.permutation(members.size) + rng.integers(int(n_folds))) % int(n_folds)
    fold = dealt[index]
    out = xr.DataArray(fold, dims="obs", name="fold")
    out.attrs.update(direction="cells", block_width=float(cell), n_folds=int(n_folds),
                     counts=[int(c) for c in np.bincount(fold, minlength=int(n_folds))])
    return out


def _fnmatch_literal(label):
    """`label` as an `fnmatch` pattern that matches it alone."""
    return "".join(f"[{c}]" if c in "*?[" else c for c in label)


def _held_in(inversion, keep):
    """The same inversion restricted to rows `keep`, sharing nothing writable.

    The ramp block is row-sliced, never rebuilt.
    `slipsolve.regularize.ramp_columns` builds monomials in
    *centred, span-scaled* coordinates, so rebuilding it on a subset would
    recentre and rescale against that subset's extent -- giving the training fit
    a different set of nuisance columns from the ones the held-out rows are then
    predicted with. Slicing the matrix the parent already built keeps the column
    space identical on both sides, which is the only way the prediction means
    anything.

    `G` is sliced for the same reason and for one more: it costs tens of
    seconds to assemble and nothing to index.
    """
    import copy

    from .covariance import covariance_blocks, whitening_factors
    from .sampling import Observations

    keep = np.asarray(keep)
    out = copy.copy(inversion)
    out.obs = Observations(inversion.obs.ds.isel(obs=keep))
    out.d = inversion.d[keep]
    out.w = inversion.w[keep]
    out.g = inversion.g[keep]
    out.ramp = inversion.ramp[keep]
    # What else runs per row: an interseismic solve re-fits its blocks on the rows it holds.
    if getattr(inversion, "extra_columns", None) is not None:
        out.extra_columns = (inversion.extra_columns[0][keep], inversion.extra_columns[1])
    if getattr(inversion, "blocks", None) is not None:
        out.blocks = inversion.blocks[keep]

    if inversion.covariance is not None:
        # Refactorised on the retained rows: chol(Cd)[keep, keep] is not
        # chol(Cd[keep, keep]), so the parent's factors cannot be sliced. Built
        # here rather than through `_build_whitening` deliberately -- that path
        # re-runs the `normalize` check and `cell_ratio_warning`, both of which
        # the parent has already answered, and would raise the same warning once
        # per fold per weight.
        out._chol = whitening_factors(out.obs, inversion.covariance)
        out._track_rows = {key: rows for key, (_, rows) in covariance_blocks(out.obs).items()}
    return out


def _fold_problems(inversion, folds):
    """`[(held_in_inversion, test_rows, scored_rows), ...]`, built once for a whole sweep.

    The per-fold whitening is a Cholesky per track and the subset is a copy of
    two matrices; doing that once and reusing it across every smoothing weight
    is what keeps a sweep to about the cost of a rank ladder.

    A nuisance column with no training row in a fold (a region wholly inside it)
    and no prior is pinned at zero there, and the held-out rows that load it are not
    scored: their constant was never fitted. A track left with no more training rows
    than its other nuisance columns is refused.
    """
    fold = np.asarray(getattr(folds, "values", folds)).ravel()
    if fold.size != inversion.obs.n:
        raise ValueError(
            f"fold map has {fold.size} entries against {inversion.obs.n} "
            "observations")

    labels = np.unique(fold)
    track = np.asarray(inversion.obs.ds["track"].values, dtype=object)
    ramp = np.asarray(inversion.ramp, dtype=float) if inversion.n_ramp else np.zeros((inversion.obs.n, 0))
    loads = ramp != 0
    with_prior = [i for i, _ in inversion._matched_priors()] if hasattr(inversion, "_matched_priors") else []

    problems = []
    for label in labels:
        test = np.flatnonzero(fold == label)
        keep = np.flatnonzero(fold != label)
        starved_cols = np.flatnonzero(~loads[keep].any(axis=0))
        starved_cols = starved_cols[~np.isin(starved_cols, with_prior)]
        # A track whose training rows cannot fix its own nuisance columns has an
        # arbitrary constant (or plane) in the fit, and its held-out rows would be
        # scored against it. This is the reason the folds are cut along strike
        # rather than by track: an along-strike block leaves every track most of
        # its own samples. Only a column of a region the fold holds out whole, on a
        # track that keeps training rows, is pinned instead.
        for name in np.unique(track):
            own = np.flatnonzero(loads[track == name].any(axis=0))
            left = int(np.sum(track[keep] == name))
            live = own[~np.isin(own, starved_cols)]
            if own.size and left <= live.size:
                raise ValueError(
                    f"fold {int(label)} leaves track {name!r} with {left} "
                    f"training rows against {live.size} ramp columns "
                    "of its own, so its nuisance columns are unconstrained and "
                    "its held-out rows are unpredictable. Use fewer folds, or "
                    "a lower ramp degree.")
        # The same for a rigid block, except that a prior can keep the solve alive, and then
        # the score is decided by rows predicted from nothing.
        blocks = getattr(inversion, "blocks", None)
        if blocks is not None:
            starved = [str(name) for name in np.unique(blocks) if np.sum(blocks[keep] == name) < 3]
            if starved:
                warnings.warn(
                    f"fold {int(label)} leaves block(s) {starved} too few rows to fix a rotation, so their "
                    "held-out rows are predicted from nothing and can decide the score. Hold out "
                    "cells (cell_folds) rather than slabs.", RuntimeWarning, stacklevel=3)
        held = _held_in(inversion, keep)
        if starved_cols.size:
            # pinned as `slipsolve.selection` pins them: a unit prior on a column nothing else touches
            pins = {_fnmatch_literal(inversion.ramp_labels[i]): (0.0, 1.0) for i in starved_cols}
            for pattern, value in (held.nuisance_prior or {}).items():
                pins.setdefault(pattern, value)
            held.nuisance_prior = pins
        problems.append((held, test, test[~loads[np.ix_(test, starved_cols)].any(axis=1)]))
    return problems


def _score_folds(inversion, problems, smoothing, **solve_kwargs):
    """Pooled held-out prediction error at one smoothing weight."""
    n = inversion.obs.n
    predicted = np.full(n, np.nan)
    profiled = np.full(n, np.nan)
    converged = True
    # The postseismic and interseismic modes score in units of each row's noise: their rows
    # mix data of very different noise, and a virtual pair's size is not a displacement
    # (it grows with the number of dates). So there `cv_rms` reads 1 at the noise level.
    noise_units = bool(getattr(inversion, "cv_in_noise_units", False))
    scale = inversion.w if noise_units else 1.0
    scored = np.zeros(n, bool)
    for held_in, test, rows in problems:
        scored[rows] = True
        model = held_in.solve(smoothing=smoothing, **solve_kwargs)
        converged &= bool(model.converged)
        slip, ramp = model.x[:inversion.n_slip], model.x[inversion.n_slip:]
        fault = inversion.g[test] @ slip
        predicted[test] = fault
        profiled[test] = fault
        if inversion.n_ramp:
            predicted[test] = fault + inversion.ramp[test] @ ramp
            # Least squares against the held-out block's own ramp columns, whose
            # residual is the projection onto the orthogonal complement of the
            # ramp subspace. See `cv_rms_profiled` below for why that is the
            # score to read on this data.
            design = inversion.ramp[test]
            row = scale[test, None] if noise_units else 1.0
            coef, *_ = np.linalg.lstsq(design * row, (inversion.d[test] - fault) * np.ravel(row),
                                       rcond=None)
            profiled[test] = fault + design @ coef

    residual = np.where(scored, (inversion.d - predicted) * scale, 0.0)
    per_fold = np.array([
        float(np.sqrt(np.mean(residual[rows] ** 2))) if rows.size else np.nan for _, _, rows in problems])
    out = {"smoothing": _smoothing_label(smoothing),
           # Every observation is held out exactly once, so the pooled figure is
           # an rms over the whole data set -- directly comparable with
           # `SlipModel.rms_misfit`, which is the *fitted* residual on the same
           # rows. Prediction error above fit is the gap regularisation is for.
           "cv_rms": float(np.sqrt(np.mean(residual[scored] ** 2))),
           "cv_rms_spread": float(np.nanstd(per_fold)),
           "cv_rms_worst": float(np.nanmax(per_fold)),
           "converged": converged, "n_folds": len(problems), "n_obs": int(scored.sum())}

    # Secondary, and deliberately not the criterion. Whitening the held-out
    # residual by `Cd` would put the fitted covariance back into the score and
    # give up the one property this criterion has that GCV does not. It is
    # reported because a reader who trusts `Cd` will want it, and because the
    # two disagreeing is itself informative about the noise model.
    if inversion.covariance is not None:
        whitened = inversion.whiten(residual)
        out["cv_whitened_rms"] = float(np.sqrt(np.mean(whitened[scored] ** 2)))

    # What the profiled score removes is exact: by construction the two scores
    # differ by the held-out residual's component in the block's ramp subspace,
    # i.e. the error of extrapolating the training ramp across the gap. Where the
    # ramp carries physical signal (an ionospheric screen, say) that term can be
    # most of the `cv_rms` error. Which score is sharper varies between problems;
    # read both.
    #
    # The projector does not depend on `smoothing`, so it biases every rung
    # identically and leaves the ranking intact -- which is what makes this a
    # criterion rather than a rescaling.
    #
    # But it is not a prediction error, and must not be quoted as one: it fits
    # `n_ramp` coefficients per fold to the test block, so it can come out below
    # the in-sample fit. Read it for where it minimises, never for its level.
    if inversion.n_ramp:
        out["cv_rms_profiled"] = float(
            np.sqrt(np.mean((((inversion.d - profiled) * scale)[scored]) ** 2)))
    return out


def blocked_cross_validation(inversion, smoothing, folds=None, n_folds=8,
                             direction="auto", **solve_kwargs):
    """Held-out prediction error on contiguous spatial blocks, at one weight.

    Fits on everything outside each block in turn and predicts the block,
    pooling the residuals over all folds -- so every observation is predicted
    exactly once by a model that never saw it, nor saw anything within a block
    width of it. Returns a dict: `cv_rms` (metres of line of sight),
    `cv_rms_spread` and `cv_rms_worst` across folds, `converged`,
    `n_folds`, `n_obs`, `cv_whitened_rms` when a covariance model is
    present, and `cv_rms_profiled` when there are ramp columns.

    `cv_rms_profiled` is the one to read where the nuisance columns carry
    physical signal (an ionospheric ramp, say); see `_score_folds` for why its
    *level* must not be quoted.

    `smoothing` and `solve_kwargs` go straight to
    `slipsolve.inversion.SlipInversion.solve`, which means this
    scores the bound-constrained problem. That is the substantive difference
    from `generalized_cross_validation`, and it is not a detail: GCV, the
    resolution matrix, EPIC and the posterior covariance are all built on the
    *linear* damped solution, while real runs often have a sizeable fraction of
    parameters on a bound and the polarity bound is doing much of the work of
    removing the null space. This criterion sees the problem that is actually
    solved, so `polarity=` and the slip bounds belong in `solve_kwargs`.

    Cost is `n_folds` solves per weight, against one for GCV. The Green's
    matrix is assembled once by the caller and only row-sliced here, so a sweep
    is bounded by the solves -- the order of a rank ladder, and far under a
    calibration suite.

    Whether it over-smooths relative to a recovery test depends on the setup.
    Each fold trains on `(n_folds - 1) / n_folds` of the data and the held-out
    block sits at the *edge* of what is left, so both the ramp and the slip are
    extrapolated into it; both effects push the score smooth. On some problems
    that lands it below the rank a recovery test prefers, on others the two
    agree. Neither displaces a recovery test on the problem actually being
    solved, which asks the question one cares about -- can this geometry and
    this sampling recover a field like this. Where the two agree, this criterion
    is a defensible choice that needs no planted truth and no trusted `Cd`.

    Sweep finely before comparing the two scorings: on a coarse grid of weights,
    two scorings with one shared minimum between rungs can appear to pick
    different ranks.
    """
    if folds is None:
        folds = blocked_folds(inversion.obs, n_folds=n_folds, direction=direction)
    _warn_narrow_blocks(inversion, folds)
    problems = _fold_problems(inversion, folds)
    return _score_folds(inversion, problems, smoothing, **solve_kwargs)


def _warn_narrow_blocks(inversion, folds):
    """Warn when a block is not wider than the correlation it has to outrun."""
    width = float(getattr(folds, "attrs", {}).get("block_width", 0.0))
    covariance = getattr(inversion, "covariance", None)
    if width <= 0 or covariance is None:
        return
    models = (covariance.values() if isinstance(covariance, dict)
              else [covariance])
    # white noise (no sill) has no correlation to outrun, whatever range the fit left it with
    longest = max((float(m.range_m) for m in models if getattr(m, "sill", 1.0) > 0), default=0.0)
    if width < longest:
        warnings.warn(
            f"block width {width / 1e3:.0f} km is below the longest fitted "
            f"correlation range {longest / 1e3:.0f} km, so a held-out block is "
            "still correlated with the data that predicted it -- which is the "
            "leave-one-out failure this is meant to avoid. Use fewer folds. "
            "Note the fitted range is itself a lower bound where the variogram "
            "never plateaued, so clearing it is necessary and not sufficient.",
            RuntimeWarning, stacklevel=3)


def blocked_cv_curve(inversion, weights, n_folds=8, direction="auto",
                     rank=True, folds=None, stop_above=None, **solve_kwargs):
    """`blocked_cross_validation` over a sweep, plus where it minimises.

    `folds` is a fold map to use instead of `blocked_folds`' slabs, such as
    `cell_folds`' on a network of blocks. With `stop_above`, the sweep from the
    largest weight down ends once the score has been more than that many times
    the best for two weights running; the weights left get an infinite score. The
    weakest are ill conditioned, and can take longer than all the others.

    Returns an `xarray.Dataset` on `smoothing` carrying `cv_rms`,
    `cv_rms_spread`, `cv_rms_worst`, `converged`, (with a covariance
    model) `cv_whitened_rms` and (with ramp columns) `cv_rms_profiled`, with
    `best_smoothing`, `best_rank` and `interior` in `attrs`, and the profiled
    score's own minimum as `profiled_smoothing` / `profiled_rank`.

    `rank=True` also evaluates the slip-only effective rank of the full
    data set at each weight -- one factorization per rung on top of the folds --
    because rank, not lambda, is the unit every other criterion here is quoted
    in. A bare weight depends on how the smoothing operator and the data are
    normalised, so it cannot be compared across problems; a rank can.

    Check `interior` before believing the minimum, exactly as with
    `gcv_curve`: a curve that falls to the end of the sweep has run out of
    weights rather than chosen one.

    A fold that failed to converge poisons its weight. `converged` is
    the AND over the folds at that weight; a False there means the rung's score
    is a solver artefact, not a prediction error, and it should be dropped
    rather than read -- the same rule `slipsolve.inversion.SlipInversion.l_curve`
    documents for its own roughest end.
    """
    weights = [float(w) for w in np.atleast_1d(weights)]
    if len(weights) < 2:
        raise ValueError("a cross-validation curve needs at least two weights")

    if folds is None:
        folds = blocked_folds(inversion.obs, n_folds=n_folds, direction=direction)
    _warn_narrow_blocks(inversion, folds)
    problems = _fold_problems(inversion, folds)

    order = np.argsort(weights)
    weights = np.asarray(weights)[order]
    # Swept large to small for the reason `l_curve` gives: a smoother problem is
    # better conditioned and converges in fewer iterations, and the sweep's cost
    # is dominated by its roughest end.
    rows, best, above = [], np.inf, 0
    for w in weights[::-1]:
        if stop_above is not None and above >= 2:
            rows.append({**dict.fromkeys(rows[-1], np.inf), "converged": False})
            continue
        rows.append(_score_folds(inversion, problems, w, **solve_kwargs))
        score = float(rows[-1].get("cv_rms_profiled", rows[-1]["cv_rms"]))
        best = min(best, score)
        above = above + 1 if stop_above is not None and score > stop_above * best else 0
    rows = rows[::-1]

    names = ["cv_rms", "cv_rms_spread", "cv_rms_worst"]
    if "cv_whitened_rms" in rows[0]:
        names.append("cv_whitened_rms")
    if "cv_rms_profiled" in rows[0]:
        names.append("cv_rms_profiled")
    fields = {name: ("smoothing", np.array([r[name] for r in rows]))
              for name in names}
    fields["converged"] = ("smoothing",
                           np.array([r["converged"] for r in rows], dtype=bool))
    if rank:
        resolution_kwargs = {k: v for k, v in solve_kwargs.items()
                             if k in ("ss_ratio", "ds_ratio", "boundary_ratio",
                                      "sides", "smooth_weighting")}
        # `resolution_diagonal`'s own attr, which is the slip-only trace -- the
        # unit the L-curve corner and the calibration ladder are quoted in, and
        # deliberately not GCV's denominator, which charges for the ramp too.
        fields["effective_rank"] = ("smoothing", np.array([
            float(resolution_diagonal(inversion, w,
                                      **resolution_kwargs).attrs["effective_rank"])
            for w in weights]))

    out = xr.Dataset(fields, coords={"smoothing": weights})
    out.attrs.update(
        n_folds=int(folds.attrs["n_folds"]),
        block_width=float(folds.attrs["block_width"]),
        direction=folds.attrs["direction"],
        counts=folds.attrs["counts"],
        n_obs=int(inversion.obs.n),
    )
    # The ramp-profiled score is a different criterion on the same sweep, so it
    # gets its own minimum rather than being read off `cv_rms`'s -- the same
    # arrangement `gcv_curve` uses for jRi. The two can disagree (by the ramp
    # extrapolation term; see `_score_folds`) or agree.
    if "cv_rms_profiled" in out:
        prof = int(np.argmin(out["cv_rms_profiled"].values))
        out.attrs.update(
            profiled_smoothing=float(weights[prof]),
            profiled_cv_rms=float(out["cv_rms_profiled"].values[prof]),
            profiled_interior=bool(0 < prof < len(weights) - 1),
        )
        if rank:
            out.attrs["profiled_rank"] = float(
                out["effective_rank"].values[prof])

    best = int(np.argmin(out["cv_rms"].values))
    out.attrs.update(
        best_smoothing=float(weights[best]),
        best_cv_rms=float(out["cv_rms"].values[best]),
        interior=bool(0 < best < len(weights) - 1),
        all_converged=bool(np.all(fields["converged"][1])),
    )
    if rank:
        out.attrs["best_rank"] = float(out["effective_rank"].values[best])
    return out


def resolution_report(inversion, smoothing, ss_ratio=1.0, ds_ratio=3.0,
                      boundary_ratio=None, sides=("bottom", "left", "right"),
                      smooth_weighting="uniform"):
    """Model and data resolution together, with the discretisation verdict.

    One factorization, three readings: the diagonal of `R` (how much of each
    estimate is data), the averaging kernels (what spatial scale each estimate
    actually represents) and `diag(N)` (which observations paid for it).

    `over_discretisation` is the median kernel width divided by the median
    element size.

    Do not read it as "the mesh is this many times too fine". The kernel width
    is not a property of the data alone: it falls with the effective rank on
    every mesh, so the ratio moves when you change lambda without changing the
    mesh at all. Compared at matched effective rank, meshes of very different
    resolution give nearly the same fit and moment. The mesh sets the ceiling on
    reachable rank (140 parameters cannot reach rank 100); within that ceiling it
    barely changes the answer.

    So use this number as a description, not a verdict: a large value says the
    estimates overlap heavily, which is expected and not by itself a fault.

    The diagonal and the kernel width answer different questions, and only
    the kernel width is a length. Across a wide sweep of lambda the median
    diagonal can fall tenfold while the kernel width moves by about a tenth --
    the diagonal is largely a statement about how hard the problem is damped,
    the kernel width about what the data geometry can separate. This does not
    mean a diagonal-driven size field drifts with lambda:
    `target_element_size` normalises by the median resolution, which
    divides most of that out. Its actual failure is saturation -- see
    `kernel_element_size`.

    Returns an `xarray.Dataset` merging the diagonal and kernel fields on
    `basis`, with `importance` on `obs`.
    """
    data, chol = _factorized(inversion, smoothing, ss_ratio, ds_ratio,
                             boundary_ratio, sides, smooth_weighting)
    matrix = cho_solve(chol, data)
    diagonal = np.diag(matrix).copy()
    kernels = resolution_kernels(inversion, matrix)

    from scipy.linalg import solve_triangular
    weighted = weighted_design(inversion)
    factor, lower = chol
    projected = solve_triangular(factor, weighted.T, lower=lower)
    importance = np.einsum("ij,ij->j", projected, projected)

    n = inversion.basis.n_basis
    fields = _component_fields(inversion)
    parts = [diagonal[k * n:(k + 1) * n] for k in range(len(fields))]
    out = kernels.copy()
    for name, part in zip(fields, parts):
        out[name] = ("basis", part)
    out["resolution"] = ("basis", np.maximum.reduce(parts))
    out["importance"] = ("obs", importance)

    element = element_size(inversion.mesh)
    width = np.maximum(kernels["width_along"].values, kernels["width_down"].values)
    trace_model = float(np.trace(matrix))
    trace_data = float(importance.sum())
    out.attrs.update(
        smoothing=_smoothing_label(smoothing), basis=inversion.basis.name,
        n_ramp=int(inversion.n_ramp),
        effective_rank=float(np.sum(diagonal[:len(fields) * n])),
        trace_model_resolution=trace_model,
        trace_data_resolution=trace_data,
        # trace(A M^-1 A') == trace(M^-1 A'A) identically, so a mismatch means
        # the two halves were not built from the same factorization.
        trace_identity_error=float(abs(trace_model - trace_data)),
        median_kernel_width_m=float(np.median(width)),
        median_element_size_m=float(np.median(element)),
        over_discretisation=float(np.median(width) / max(np.median(element), 1e-9)),
        median_self_weight=float(np.median(kernels["self_weight"].values)),
        median_importance=float(np.median(importance)),
    )
    return out


#: Fraction of parameters allowed on a bound before
#: `posterior_covariance` refuses. The linear covariance describes the
#: *unbounded* damped problem; a solution pressed against its bounds is a
#: different problem and the number would be a plausible-looking lie.
#:
#: The fraction is a property of the model, not of the code: it rises with rank
#: (a looser model has more parameters free to reach a bound) and with mesh
#: coarseness, from a few percent to about a fifth on typical runs. So this
#: threshold can sit inside the operating range: a rank sweep may start refusing
#: covariances part way up, and the refusal is about the model, not a bug.
MAX_BOUND_FRACTION = 0.10

#: Which covariance `posterior_covariance` returns. Named apart from
#: `slipsolve.covariance.COVARIANCE_KINDS`, which is the *noise*
#: model's shape and a different thing entirely.
POSTERIOR_KINDS = ("propagated", "posterior")


def bound_fraction(model, tolerance=1e-3):
    """Fraction of the free slip parameters sitting on one of their bounds.

    The bounds are the solve's own (`slipsolve.regularize.slip_bounds` of its
    `strike`, `dip` and `polarity`, scalars or one per parameter); a parameter
    whose two limits are equal is fixed, not free, and is not counted. The gate on
    every linear uncertainty statement here -- see `MAX_BOUND_FRACTION`.
    """
    from .regularize import slip_bounds

    options = getattr(model, "options", None) or {}
    tensile = getattr(model, "tensile", False)
    x = np.concatenate([np.ravel(np.asarray(getattr(model, name), dtype=float))
                        for name in ("strike_slip", "dip_slip") + (("opening",) if tensile else ())])
    n = x.size // (3 if tensile else 2)

    def limits(pair):
        # one value, one per parameter, or one per parameter of one field of several
        return tuple(np.tile(v, n // v.size) if v.size > 1 and n % v.size == 0 else v
                     for v in (np.ravel(np.asarray(edge, dtype=float)) for edge in pair))

    lo, hi = slip_bounds(n, limits(options.get("strike", (-10.0, 10.0))), limits(options.get("dip", (-10.0, 10.0))),
                         options.get("polarity"),
                         opening=limits(options.get("opening", (-10.0, 10.0))) if tensile else None)
    free = lo < hi
    on = free & ((np.isfinite(lo) & np.isclose(x, lo, atol=tolerance))
                 | (np.isfinite(hi) & np.isclose(x, hi, atol=tolerance)))
    return float(on.sum()) / max(int(free.sum()), 1)


def posterior_covariance(inversion, smoothing, kind="propagated", full=False,
                         model=None, noise=None, ss_ratio=1.0, ds_ratio=3.0,
                         boundary_ratio=None, sides=("bottom", "left", "right"),
                         smooth_weighting="uniform"):
    """Parameter covariance of the damped solve. Returns sigma, or the full matrix.

    Two readings, which can differ by an order of magnitude, so the choice is not
    a detail:

    * `"propagated"` (default) -- `M^-1 (A' Cd^-1 A) M^-1`: the estimator's
      variance under data noise. This is the one that matches repeated bounded
      solves on noise drawn from the same `Cd`.
    * `"posterior"` -- `M^-1` with `M = A' Cd^-1 A + lam^2 L'L + W'W`. The
      Bayesian posterior *if the smoothing is taken as a prior distribution you
      believe*; against repeated solves it is far too wide.

    They differ by exactly `M^-1 (lam^2 L'L + W'W) M^-1`, the prior's own
    contribution, so `posterior = propagated + prior term` identically. The
    gap is not an error in either: repeated observation varies only
    the data, which is what `"propagated"` predicts, while `M^-1` also carries
    a spread that no amount of re-observing samples. Ask for `"posterior"` only
    if you mean the Bayesian question.

    Summarise with the mean or the max, never the median. At light damping
    the per-parameter sigma spans orders of magnitude -- the unresolved
    parameters carry enormous variance while the bulk stays small -- so the median
    describes the bulk and hides the tail. Across a lambda sweep the mean falls
    monotonically as it should, while the median can *rise* before falling,
    because the damping pulls the tail in faster than it lifts the bulk. Reading
    the median as "the uncertainty" would say more smoothing makes the model less
    certain.

    When the prior term dominates, that is itself the result: it is the same fact
    as a low effective rank (most of a typical parameter is regulariser), seen
    from the covariance side. Quote it alongside `resolution_diagonal`, which says
    how much of each estimate the data actually paid for.

    `noise` gives the sandwich for an estimator whose weighting is not
    `Cd^-1/2` -- the usual case, since solving with the diagonal weights tends to
    give the better point estimate (see `slipsolve.covariance`). The formula above
    does not describe that estimator: the solver's weighting `w` and the true
    noise `Cd` disagree. With `noise` set,

        C = M^-1 (A' w^2 Cd w^2 A) M^-1,    M = (wA)'(wA) + lam^2 L'L + B'B

    i.e. the solver's own normal matrix outside and the *true* noise in the
    middle (see `_noise_normal_matrix` for why `w` is squared). Pass
    `noise={track: CovarianceModel}` on a plain inversion and this is a
    seconds-long stand-in for an hours-long Monte Carlo. When the two weightings
    agree it reduces to `"propagated"` exactly.

    One or the other is required. Without `noise`, and without a
    covariance on the inversion,
    `slipsolve.inversion.SlipInversion.whiten` multiplies by
    `1/sqrt(n)` per track, which is not `Cd^-1/2` and carries no units -- the
    resulting "covariance" would be a number in arbitrary units that looks like
    a variance. Same rule as
    `slipsolve.inversion.SlipModel.chi_square`.

    Describes the unbounded problem. Pass `model=` and it checks the
    fraction of parameters on a bound against `MAX_BOUND_FRACTION` and
    raises rather than returning a number for a problem that was not solved.
    """
    if kind not in POSTERIOR_KINDS:
        raise ValueError(f"kind must be one of {POSTERIOR_KINDS}, got {kind!r}")
    if noise is None and getattr(inversion, "covariance", None) is None:
        raise ValueError(
            "posterior_covariance needs a noise model: without one the weights "
            "are 1/sqrt(n) per track, which is not Cd^-1/2, and the result would "
            "be in arbitrary units rather than metres squared. Either build the "
            "inversion with SlipInversion(..., covariance=...), or -- for a "
            "plainly-weighted solve, which is what this package ships -- pass "
            "noise={track: CovarianceModel} for the sandwich form."
        )
    if noise is not None and kind != "propagated":
        raise ValueError(
            "noise= gives the propagated sandwich; there is no Bayesian posterior "
            "for an estimator whose weighting is not the noise model's own"
        )
    if model is not None:
        fraction = bound_fraction(model)
        if fraction > MAX_BOUND_FRACTION:
            raise ValueError(
                f"{fraction:.1%} of parameters sit on a bound, above "
                f"MAX_BOUND_FRACTION={MAX_BOUND_FRACTION:.0%}. This covariance "
                "describes the unbounded damped problem, so on a solution pressed "
                "against its bounds it would be a plausible-looking lie. Loosen "
                "the bounds, or use a Monte Carlo through the bounded solve."
            )

    data, chol = _factorized(inversion, smoothing, ss_ratio, ds_ratio,
                             boundary_ratio, sides, smooth_weighting)
    inverse = cho_solve(chol, np.eye(data.shape[0]))
    if noise is not None:
        middle = _noise_normal_matrix(inversion, noise)
    elif kind == "posterior":
        middle = None
    else:
        middle = data
    covariance = inverse if middle is None else inverse @ middle @ inverse
    if full:
        return covariance
    return np.sqrt(np.maximum(np.diag(covariance), 0.0))


def _noise_normal_matrix(inversion, noise):
    """`D' W Cd W' D` -- the sandwich's middle, with `D = W A` the solver's whitened design.

    The solver's normal equations are `D'D m = D'(W d)`, so the right-hand side's
    variance under noise `Cd` is `D' W Cd W' D`. With per-row weights `W = diag(w)`
    that is `A' w^2 Cd w^2 A`: `w` twice on each side, not once, which would leave the
    covariance too large by `1/w^2` -- with `w = 1/sqrt(n)` and tracks of ~1000
    samples, a factor of a thousand in variance. An inversion that whitens by its
    own covariance has `W = L^-1` there, so the same noise model gives back exactly
    the propagated covariance.

    Formed block by block (`slipsolve.covariance.covariance_blocks`), so the dense `Cd`
    is only ever built one track at a time.
    """
    from scipy.linalg import solve_triangular

    from .covariance import covariance_blocks, whitening_factors

    design = weighted_design(inversion)
    weights = np.asarray(inversion.w, dtype=float)
    own = getattr(inversion, "_chol", None)
    blocks = covariance_blocks(inversion.obs)
    middle = np.zeros((design.shape[1], design.shape[1]))
    for name, factor in whitening_factors(inversion.obs, noise).items():
        at = blocks[name][1]
        back = (weights[at, None] * design[at] if own is None
                else solve_triangular(own[name], design[at], lower=True, trans="T"))      # W' D
        projected = factor.T @ back
        middle += projected.T @ projected
    return middle


def resolution_bias(matrix, model):
    """`(R - I) @ m` -- the smoothing's pull on *this* model, in metres.

    The other half of the error. A regularised estimate carries variance from the
    data noise (`posterior_covariance`) and bias from the regulariser,
    and they trade off along the L-curve: more damping buys variance down and
    bias up. This is the bias term evaluated at the recovered model, which is the
    best stand-in available for the true one.

    Returns the pull per parameter and `relative`, its norm over the model's
    own norm.

    Across a lambda sweep, pass the same model every time. Two traps sit here:

    1. The *absolute* pull is taken at the recovered model, which shrinks as the
       damping rises -- so it shrinks too, and appears to say that more smoothing
       biases the answer *less*, exactly backwards. Use `relative`.
    2. `relative` is not monotone either when the model moves with lambda,
       because `m` rotates toward the smooth directions `R` preserves
       best. The recovered model is already the smoothed one, so `(R - I) m`
       understates the pull away from the *truth*.

    So a lambda sweep must hold the reference model fixed -- the model at the
    corner, or the truth on a synthetic -- and vary only `matrix`. Then
    `relative` rises monotonically toward 1, which is the statement that at
    heavy damping the estimate is entirely the regulariser's.

    Do not add this in quadrature with the posterior sigma and call the
    result an error bar. Both move when `lambda` moves, so they are not
    independent contributions to one total; the honest presentation is the
    trade-off across a `lambda` ladder, not a single number.
    """
    matrix = np.asarray(matrix, dtype=float)
    n = np.size(model.strike_slip)
    fields = ("strike_slip", "dip_slip") + (("opening",) if getattr(model, "tensile", False) else ())
    slip = np.concatenate([np.asarray(getattr(model, name), dtype=float) for name in fields])
    total = len(fields) * n
    if matrix.shape[0] < total:
        raise ValueError(
            f"the matrix is {matrix.shape} but the model has {total} slip "
            "parameters; pass the resolution matrix this inversion produced")
    block = matrix[:total, :total]
    pulled = block @ slip - slip
    norm = float(np.linalg.norm(slip))
    return {
        **{name: pulled[k * n:(k + 1) * n] for k, name in enumerate(fields)},
        "relative": float(np.linalg.norm(pulled) / norm) if norm > 0 else 0.0,
    }


def element_resolution(inversion, resolution):
    """Resolution per element, whatever basis it was computed in."""
    values = np.asarray(resolution["resolution"].values, dtype=float)
    if inversion.basis.name == "element":
        return values
    return inversion.basis.element_values(values)


def element_size(mesh):
    """The equivalent square edge of each element, `sqrt(2 * area)`.

    The same length the point-source quadrature (`slipsolve.layered_tde`) uses to
    price a triangle against its distance to an observation, so "element size"
    means one thing in the package.
    """
    return np.sqrt(2.0 * np.asarray(mesh.areas, dtype=float))


def smooth_over_mesh(mesh, values, rounds=3):
    """Average a per-element field with its neighbours, `rounds` times.

    A target size field has to be Lipschitz or it asks for a jump no
    triangulation can honour without slivers; a few Jacobi sweeps over the
    element adjacency is the cheapest way to get there and needs no geometry
    beyond `mesh.neighbors`.
    """
    values = np.asarray(values, dtype=float).copy()
    neighbors = mesh.neighbors
    for _ in range(int(rounds)):
        total = values.copy()
        count = np.ones(values.size)
        for k in range(neighbors.shape[1]):
            other = neighbors[:, k]
            has = other >= 0
            total[has] += values[other[has]]
            count[has] += 1.0
        values = total / count
    return values


def target_element_size(mesh, resolution, target=None, gain=0.5, max_ratio=3.0,
                        size_min=None, size_max=None, rounds=3):
    """Element sizes that would even out `resolution` across the mesh.

    `h_new = h * (target / r) ** gain`. An element resolved better than
    `target` can afford to be smaller; one resolved worse is carrying
    parameters the data does not pay for and is grown. `target` defaults to the
    median, so the node budget is roughly conserved and the *distribution* is
    what moves -- pass a higher value to buy a coarser mesh outright.

    `gain` below 1 under-relaxes deliberately. Resolution is itself a function
    of the discretisation, so a full step chases its own tail; half a step
    converges in a few rounds instead of oscillating.

    `max_ratio` is not a nicety. At depth, resolution does not merely get
    small, it can underflow to *exactly* zero. `target / r` is then whatever the
    floor makes it, `gain` cannot temper an infinity, and one step asks for
    elements several times the mesh's own extent; an unbounded first pass can
    collapse a fault to a few depth levels of slivers. Bounding the *ratio* per
    step, and iterating, is what keeps a converging loop from taking one
    meaningless leap. `size_min`/`size_max` remain as absolute clamps on top.

    This sets the size field's *shape*, not the mesh's size. Targeting the
    median looks self-normalising and is not: the resolution distribution is
    heavily skewed -- most elements near zero, a few near one -- so most of them
    hit the growth cap while few can shrink, and the mean element size climbs
    every round. Without an element budget a loop can coarsen the mesh until the
    model fits nothing, and still converge. The count is held by `adapt_layout`'s
    `budget`, which is the right division of labour anyway -- the caller says
    how many parameters they can afford, the resolution says where to put them.
    """
    resolution = np.asarray(resolution, dtype=float)
    if resolution.shape != (mesh.n_elements,):
        raise ValueError(
            f"resolution has {resolution.shape} entries for {mesh.n_elements} elements; "
            "pass element_resolution(inversion, ...) rather than the basis diagonal"
        )
    current = element_size(mesh)
    target = float(np.median(resolution)) if target is None else float(target)
    if target <= 0:
        raise ValueError("target resolution must be positive")
    max_ratio = float(max_ratio)
    if max_ratio < 1.0:
        raise ValueError("max_ratio is a growth factor and must be at least 1")

    floor = np.maximum(resolution, 1e-12)
    ratio = np.clip((target / floor) ** float(gain), 1.0 / max_ratio, max_ratio)
    # The *correction* is smoothed, not the absolute size, so a resolution field
    # asking for no change gets none: smoothing `current * ratio` would blur the
    # mesh's own slightly uneven element sizes into each other and drift.
    size = current * smooth_over_mesh(mesh, ratio, rounds=rounds)

    lo = current.min() / max_ratio if size_min is None else float(size_min)
    hi = current.max() * max_ratio if size_max is None else float(size_max)
    if lo > hi:
        raise ValueError(f"size_min={lo} is above size_max={hi}")
    return np.clip(size, lo, hi)


def size_field(mesh, size):
    """A per-element target size, read back as a continuous `h(s, depth)`.

    The seam between "what resolution says each element should be" and "what a
    mesh generator needs", which is a function of position rather than a value
    per element. Scattered from element centroids in `(s, z)` and read back by
    nearest neighbour: this is a target for a mesh generator, not a function
    being integrated accurately, so a smooth interpolant would be false
    precision. Distances are in metres on both axes, so nearest is well posed
    without a scaling choice -- the parameter plane is already metric.

    Both `adapt_layout` structures consume this: the row builder samples it
    along one vertical and then along each level, the unstructured builder hands
    it straight to `slipsolve.layout.lloyd_layout` as its density.
    """
    size = np.asarray(size, dtype=float)
    if size.shape != (mesh.n_elements,):
        raise ValueError(f"size has {size.shape} entries for {mesh.n_elements} elements")
    centre = mesh.element_params

    def at(s, depth):
        # Shape-agnostic: the row builder asks along a line, the unstructured one
        # asks on a 2-D probe grid, and both get their own shape back.
        s = np.atleast_1d(np.asarray(s, dtype=float))
        depth = np.broadcast_to(np.asarray(depth, dtype=float), s.shape)
        flat_s, flat_d = s.ravel(), depth.ravel()
        d2 = ((flat_s[:, None] - centre[None, :, 0]) ** 2
              + (-flat_d[:, None] - centre[None, :, 1]) ** 2)
        return size[np.argmin(d2, axis=1)].reshape(s.shape)

    return at


#: How `kernel_element_size` reads one element size off an anisotropic
#: averaging kernel. Kernels are typically far wider along strike than down dip,
#: and an element carries one size, so the two directions have to be reconciled.
#:
#: `"gaussian"` is the odd one out and the default: it is Barnhart & Lohman's
#: own metric, already a single isotropic width, so nothing is reduced and it is
#: the only option that does not lean on an axis. The moment reductions all do:
#: `"min"` keeps the better-resolved direction (in practice down dip), which
#: costs redundancy along strike but never discards structure the data can see;
#: `"max"` does the opposite and is the one that loses information. See
#: `kernel_element_size` for why the default is `"gaussian"`.
KERNEL_REDUCTIONS = ("gaussian", "min", "geometric", "max")


def kernel_element_size(inversion, smoothing, fraction=0.5, reduce="gaussian",
                        size_min=None, size_max=None, rounds=3, report=None,
                        **kwargs):
    """Target element size from the averaging-kernel width, not the diagonal.

    `h = fraction * kernel_width`. Two elements per resolvable feature at the
    default `fraction=0.5`, which is the sampling analogue of Nyquist: finer
    than that and neighbouring elements are several names for one number.

    Why this rather than `target_element_size`: that one forms
    `(target / r) ** gain` on the *diagonal* of `R`, and on real data `r`
    has underflowed over most of the fault -- so it is a ratio of two nearly-zero
    numbers and simply runs to its `max_ratio` bound, leaving much of the size
    field pinned at the clamp rather than set by the data. The kernel width stays
    a real length everywhere and varies smoothly with lambda. The diagonal
    criterion does not chase lambda (`target` defaults to the median resolution,
    which divides most of that out); its defect is degeneracy, not drift.

    `reduce` picks how the anisotropic kernel becomes one number; see
    `KERNEL_REDUCTIONS`. `report` reuses a
    `resolution_report` you already have, which is the expensive part.

    The moment reductions (`"min"`, `"geometric"`, `"max"`) are not Barnhart &
    Lohman's metric, despite being kernel widths. They fit a *Gaussian* to row
    `k` of `R` against 3-D distance and take its 1-sigma; `resolution_kernels`'
    widths are *second moments*, which weight by distance squared. Averaging
    kernels are strongly non-Gaussian, so the second moment reads the tails and
    can come out several times their sigma along strike (see
    `gaussian_kernel_width`). And `reduce="min"` picks the down-dip width almost
    everywhere, so the along-strike number never reaches the size field: the
    anisotropy is not reconciled, one direction is simply always chosen.

    `reduce="gaussian"` is their method -- `gaussian_kernel_width`, fitted
    rather than linearised -- and the default. It falls back to `"min"` on any
    parameter whose row fits no width. It is the only reduction that reconciles
    the two directions rather than picking one. That is the reason for the
    default, not a claim that it recovers better: sizing from the diagonal does
    about as well in recovery tests, and follows the observation density more
    closely, so it is the field to reach for if the goal is small elements where
    the data is dense. Its largest elements do stay smaller than the diagonal
    field's, which makes it less prone to collapsing a mesh.

    `size_max` behaves completely differently here than it does in
    `target_element_size`. That one is *relative* -- `size = current *
    smooth(ratio)` -- so its field sits wherever the current mesh sits and a cap
    trims a real tail. This one is *absolute*: `size = fraction * width`, and
    kernel width scales with the damping, so the whole field slides with
    `smoothing`.

    The failure that follows is silent. A cap below the field's own minimum makes
    `numpy.clip` return a constant, `adapt_layout` then rescales a
    constant to hit its budget, and the result is a perfectly uniform mesh from a
    loop that reports healthy variance reduction. Set `size_max` from the
    *field* at the operating damping, never from the element budget.
    """
    if reduce not in KERNEL_REDUCTIONS:
        raise ValueError(
            f"reduce must be one of {KERNEL_REDUCTIONS}, got {reduce!r}")
    if report is None:
        report = resolution_report(inversion, smoothing, **kwargs)

    along = np.asarray(report["width_along"].values, dtype=float)
    down = np.asarray(report["width_down"].values, dtype=float)
    if reduce == "gaussian":
        # Already isotropic -- B&L fit one sigma against 3-D distance -- so there
        # is nothing to reconcile. A row that fitted no width falls back to the
        # moment reduction the other options use, rather than to a hole in the
        # size field.
        width = np.asarray(report["width_gaussian"].values, dtype=float)
        width = np.where(np.isfinite(width), width, np.minimum(along, down))
    elif reduce == "min":
        width = np.minimum(along, down)
    elif reduce == "max":
        width = np.maximum(along, down)
    else:
        width = np.sqrt(along * down)

    if inversion.basis.name != "element":
        width = inversion.basis.element_values(width)
    size = float(fraction) * width
    size = smooth_over_mesh(inversion.mesh, size, rounds=rounds)

    current = element_size(inversion.mesh)
    lo = current.min() / 3.0 if size_min is None else float(size_min)
    hi = current.max() * 3.0 if size_max is None else float(size_max)
    if lo > hi:
        raise ValueError(f"size_min={lo} is above size_max={hi}")
    return np.clip(size, lo, hi)


def _stations_for_density(extent, density, samples=1024):
    """Positions across `[0, extent]` at a varying target spacing.

    Integrating `1/h` and then splitting the total into a whole number of
    equal steps is what lands on both ends *exactly*, which is what
    `slipsolve.layout.boundary_node_mask` needs; marching by the
    local spacing would leave the far end a ragged fraction short.
    """
    grid = np.linspace(0.0, float(extent), int(samples))
    inverse = 1.0 / np.maximum(density(grid), 1e-9)
    cumulative = np.concatenate([[0.0], np.cumsum(
        0.5 * (inverse[1:] + inverse[:-1]) * np.diff(grid))])
    n = max(1, int(round(cumulative[-1])))
    out = np.interp(np.linspace(0.0, cumulative[-1], n + 1), cumulative, grid)
    out[0], out[-1] = 0.0, float(extent)
    return out


def adapt_layout(mesh, size, budget="conserve", top_depth=None, max_depth=None,
                 length=None, balance=MAX_COUNT_RATIO, samples=1024, tolerance=0.05,
                 structure="rows", iterations=25, seed=0):
    """A new layout honouring a per-element target size.

    `structure` decides how much freedom the node set has:

    * `"rows"` (default) -- depth levels, each with its own node count and its
      own along-strike positions.
    * `"unstructured"` -- no levels at all: the size field is handed to
      `slipsolve.layout.lloyd_layout` as a density and the nodes
      relax to it in two dimensions.

    The row builder reads the depth levels off one vertical, at the fault's
    midpoint (`s = length/2`), because a level is a single depth for the
    whole fault and so cannot be in two places at once. Along-strike node
    *density* does vary per level, but the layering does not: a resolution field
    wanting fine levels at one end and coarse ones at the other has no way to say
    so. `"unstructured"` is that constraint removed, and it is the reason it
    exists. The *outline* is a rectangle in `(s, z)` either way -- freeform
    means the discretisation, not the fault's extent.

    `iterations` and `seed` reach the relaxation and matter only for
    `"unstructured"`. Both are fixed by default, so a layout is reproducible
    and `FaultMesh.digest()` is stable across runs.

    `budget` is the element count to land on: `"conserve"` keeps the mesh's
    own, an integer asks for that many, `None` takes whatever `size` implies.
    It is found by scaling the whole size field and rebuilding -- a handful of
    bisection steps -- rather than from a tiling formula, because neither
    builder's count follows one: the row builder integrates `1/h` along each
    axis *separately*, so a closed form is wrong by a factor that depends on how
    anisotropic the size field is, and the unstructured builder's count comes out
    of a relaxation. Each rebuild is cheap either way.

    Without a budget an adaptive loop does not converge, it drifts; see
    `target_element_size`.

    Under `"rows"`, depth levels come from integrating `1/h` down dip and
    each level's nodes from integrating `1/h` along strike *at that depth* --
    so both the count and the positions vary per level, which is what
    "vary the number of nodes at the depth levels" costs once the size field is
    not separable.

    The size field is read back through `size_field`. Note `h` is
    honoured as a node *spacing* while `element_size` measures
    `sqrt(2 * area)`, about 7% smaller for a well-shaped triangle; the budget
    absorbs that constant, and it is the same on both paths, so nothing between
    them is compared unfairly.
    """
    size = np.asarray(size, dtype=float)
    if size.shape != (mesh.n_elements,):
        raise ValueError(f"size has {size.shape} entries for {mesh.n_elements} elements")
    if structure not in ("rows", "unstructured"):
        raise ValueError(
            f"structure must be 'rows' or 'unstructured', got {structure!r}"
        )
    if budget is not None:
        wanted = mesh.n_elements if budget == "conserve" else int(budget)
        if wanted < 1:
            raise ValueError("budget must be at least one element")
        return _fit_budget(
            lambda scale: adapt_layout(mesh, size * scale, budget=None,
                                       top_depth=top_depth, max_depth=max_depth,
                                       length=length, balance=balance, samples=samples,
                                       structure=structure, iterations=iterations,
                                       seed=seed),
            wanted, float(tolerance))

    params = mesh.params
    length = float(params[:, 0].max()) if length is None else float(length)
    top_depth = float(-params[:, 1].max()) if top_depth is None else float(top_depth)
    max_depth = float(-params[:, 1].min()) if max_depth is None else float(max_depth)
    at = size_field(mesh, size)

    if structure == "unstructured":
        layout = lloyd_layout(length, max_depth, at, top_depth=top_depth,
                              iterations=iterations, seed=seed)
        layout.attrs["layout"] = "adapted_unstructured"
        layout.attrs["quality"] = layout.quality()
        _warn_if_slivered(layout)
        return layout

    middle = 0.5 * length
    depths = top_depth + _stations_for_density(
        max_depth - top_depth,
        lambda d: at(np.full_like(d, middle), top_depth + d),
        samples=samples,
    )
    depths = _balance_levels(depths, balance)

    rows, counts = [], []
    for depth in depths:
        stations = _stations_for_density(
            length, lambda s, d=depth: at(s, np.full_like(s, d)), samples=samples)
        rows.append(stations)
        counts.append(stations.size)

    counts = _rebalance(np.asarray(counts, dtype=int), balance)
    params = np.vstack([
        np.column_stack([_resample_stations(row, int(n)),
                         np.full(int(n), -float(depth))])
        for row, n, depth in zip(rows, counts, depths)
    ])

    layout = MeshLayout(params, triangulate(params),
                        levels=depths, counts=counts,
                        attrs={"layout": "adapted"})
    require_boundaries(layout.params)
    return layout


#: Minimum triangle angle, in degrees, below which an unstructured layout is
#: flagged. The density-weighted relaxation typically produces over 20 degrees,
#: and a uniform row mesh with thin top levels (5 km along strike against ~1 km
#: down dip) already sits near 11, so this is below both and fires only on
#: something genuinely degenerate. Relaxation is what buys the quality: the
#: unrelaxed point cloud is far worse.
MIN_ANGLE_WARN_DEG = 10.0


def _warn_if_slivered(layout):
    """Flag an unstructured layout whose triangulation has gone degenerate.

    Worth a warning rather than silence because the adaptive loop runs
    unattended for several rounds: a sliver degrades the TDE Green's functions
    and `basis._barycentric_weight` divides by a quantity that vanishes on one.
    A warning rather than a raise because the mesh is still usable and the caller
    may have asked for something extreme on purpose.
    """
    angle = float(layout.attrs["quality"]["min_angle_deg"])
    if angle < MIN_ANGLE_WARN_DEG:
        warnings.warn(
            f"The adapted unstructured layout has a minimum triangle angle of "
            f"{angle:.1f} degrees, below {MIN_ANGLE_WARN_DEG:.0f}. Raise "
            "iterations=, or bound the size field harder with max_ratio= / "
            "size_min= / size_max= on target_element_size.",
            RuntimeWarning,
            stacklevel=3,
        )


def _fit_budget(build, wanted, tolerance):
    """Scale the size field until the built layout holds about `wanted` elements.

    Monotone in the scale -- bigger elements, fewer of them -- so a geometric
    bracket followed by bisection in log-scale converges in a handful of builds,
    and each build is cheap enough to do this properly rather than estimate it.
    """
    layout = build(1.0)
    if abs(layout.n_elements - wanted) <= tolerance * wanted:
        return layout

    lo = hi = 1.0
    if layout.n_elements > wanted:
        for _ in range(12):                     # too many elements -> coarsen
            lo, hi = hi, hi * 1.5
            layout = build(hi)
            if layout.n_elements <= wanted:
                break
    else:
        for _ in range(12):                     # too few -> refine
            lo, hi = lo / 1.5, lo
            layout = build(lo)
            if layout.n_elements >= wanted:
                break

    best = layout
    for _ in range(20):
        mid = float(np.sqrt(lo * hi))
        layout = build(mid)
        if abs(layout.n_elements - wanted) < abs(best.n_elements - wanted):
            best = layout
        if abs(layout.n_elements - wanted) <= tolerance * wanted:
            return layout
        if layout.n_elements > wanted:
            lo = mid
        else:
            hi = mid
    return best


def _balance_levels(depths, balance):
    """Limit how fast the level thickness may change from one level to the next.

    The counts are balanced across strike by
    `slipsolve.layout._balance_counts`; this is the same rule down
    dip, and it is needed for the same reason. A size field that saturates at
    depth otherwise puts one 17 km-tall element under a 2.5 km one, which is a
    7-to-1 aspect ratio however many nodes the row has.
    """
    thickness = np.diff(np.asarray(depths, dtype=float))
    if thickness.size < 2:
        return np.asarray(depths, dtype=float)
    for _ in range(thickness.size):
        before = thickness.copy()
        thickness[1:] = np.minimum(thickness[1:], thickness[:-1] * balance)
        thickness[:-1] = np.minimum(thickness[:-1], thickness[1:] * balance)
        if np.allclose(thickness, before):
            break
    # Renormalise so the levels still span exactly the same depth range; the
    # bottom must stay at max_depth or the mesh quietly changes extent.
    thickness *= (depths[-1] - depths[0]) / thickness.sum()
    return depths[0] + np.concatenate([[0.0], np.cumsum(thickness)])


def _resample_stations(stations, n):
    """Change a row's node count while keeping the shape of its spacing.

    Resampled uniformly *in index*, so a row that was dense at one end stays
    dense there, and both ends land on their exact original values -- which is
    what keeps the boundary test exact after `_balance_counts` has raised a
    count.
    """
    if stations.size == n:
        return stations
    return np.interp(np.linspace(0.0, 1.0, n),
                     np.linspace(0.0, 1.0, stations.size), stations)


def _rebalance(counts, balance):
    from .layout import _balance_counts

    # Quiet: these counts came from integrating a size field, not from a caller
    # asking for them, so refining one is the algorithm rather than an override
    # -- and the budget search rebuilds a dozen times.
    return _balance_counts(counts, balance, warn=False)


def resolution_gain(model, los_stack, resolution, frame=None, spacing=GAIN_SPACING,
                    exponent=1.0):
    """Where another observation would most improve model resolution.

    A sample at `(x, y)` helps in proportion to how strongly it sees the
    parameters that are *currently unresolved*,

    `w(x, y) = sum_k G(x, y; k)**2 * (1 - r_k)`.

    This is in the spirit of Lohman & Simons 2005, not their criterion. Their
    algorithm computes the *data* resolution matrix `N = G G^-g` and
    subdivides any cell whose `diag(N)` exceeds a threshold, i.e. wherever a
    datum is doing work no neighbour can do. What is computed here is a *model*
    resolution gain projected through `G**2`. The two are different quantities
    that happen to want the same thing. Their statistic is one call away:
    `data_importance` returns `diag(N)` off the same factorization.

    Returns an `(ny, nx)` array on `los_stack`'s own grid, normalised to unit
    standard deviation over its finite samples, ready to hand to
    `slipsolve.sampling.Observations.from_los` as `field=`.

    Evaluated on a coarse grid (`GAIN_SPACING`, coarser than the predicted
    field's) and interpolated up, because the cost is a full Green's-function
    assembly at every probe point. Recursing instead -- testing
    each candidate cell against `R` as the paper describes -- needs a
    Green's-function row per candidate, thousands of them, against a quadtree
    that costs a fraction of a second on a whole scene.
    """
    from scipy.interpolate import RegularGridInterpolator

    from .sampling import _to_frame, stack_epsg

    spacing = GAIN_SPACING if spacing is None else float(spacing)
    frame = frame or model.mesh.frame
    if frame is None:
        raise ValueError("resolution_gain needs a LocalFrame; the mesh carries none")

    mesh = model.mesh
    unresolved = 1.0 - np.clip(
        np.asarray(resolution["resolution"].values, dtype=float), 0.0, 1.0)

    ds = los_stack.ds
    epsg = stack_epsg(ds)
    x_native = np.asarray(ds["x"].values, dtype=float)
    y_native = np.asarray(ds["y"].values, dtype=float)
    gx, gy = np.meshgrid(x_native, y_native)
    fx, fy = _to_frame(gx.ravel(), gy.ravel(), frame, epsg)

    cx = np.arange(fx.min(), fx.max() + spacing, spacing)
    cy = np.arange(fy.min(), fy.max() + spacing, spacing)
    px, py = np.meshgrid(cx, cy)

    # The scene's own mean look vector, renormalised. One direction for the whole
    # coarse grid is an approximation -- a wide swath runs 25 to 49 degrees of
    # incidence -- but the gain only has to *rank* candidate locations, and using
    # the mean beats a nominal vertical, which would misweight the east-west
    # sensitivity that a strike-slip fault's signal mostly lives in.
    look = np.array([np.nanmean(np.asarray(ds[f"los_{c}"].values, dtype=float))
                     for c in ("east", "north", "up")])
    norm = np.linalg.norm(look)
    look = look / norm if norm > 0 else np.array([0.0, 0.0, 1.0])
    ones = np.ones(px.size)
    engine = model.inversion.engine if model.inversion is not None else None
    if engine is None:
        raise ValueError(
            "resolution_gain needs the model's engine, which SlipModel.load "
            "deliberately does not restore; rebuild the SlipInversion first"
        )
    components = 3 if getattr(model, "tensile", False) else 2
    green = engine.los_matrix(mesh, px.ravel(), py.ravel(),
                              look[0] * ones, look[1] * ones, look[2] * ones,
                              **({"tensile": True} if components == 3 else {}))

    n = model.basis.n_basis
    if green.shape[1] != components * n:
        projection = model.basis.projection()
        ne = mesh.n_elements
        green = np.hstack([green[:, k * ne:(k + 1) * ne] @ projection for k in range(components)])
    weight = np.tile(unresolved, components) ** float(exponent)
    gain = (green ** 2) @ weight

    interp = RegularGridInterpolator(
        (cy, cx), gain.reshape(px.shape), bounds_error=False, fill_value=np.nan)
    out = interp(np.column_stack([fy, fx])).reshape(gx.shape)

    finite = np.isfinite(out)
    if not finite.any():
        raise ValueError("the resolution-gain field is empty over this scene")
    scale = out[finite].std()
    if scale == 0:
        warnings.warn(
            "the resolution-gain field is constant, so it cannot steer a "
            "quadtree; every parameter is equally (un)resolved from this scene.",
            RuntimeWarning, stacklevel=2,
        )
        return out
    return (out - out[finite].mean()) / scale
