"""Regularization: what makes an under-determined slip inversion have an answer.

Surface displacement constrains slip on a fault about as well as a shadow
constrains a shape. Deep elements barely register at the surface, adjacent ones
produce nearly the same signal, and there are typically more parameters than
independent observations -- so the least-squares problem is rank-deficient and
its unregularized solution is a wild oscillation that fits the noise.

Three additions make it well posed, and each is appended as extra rows to the
system rather than solved separately:

* **Smoothing** penalises the difference in slip between neighbouring elements.
* **Zero-slip boundaries** stop slip running off the edges of a mesh that is only
  a piece of a longer fault.
* **Bounds** cap the magnitude and, usefully, fix the *sense* of slip -- pinning
  a known right-lateral fault to non-positive strike-slip removes a large part of
  the null space for free.

Parameters are ordered as `slipsolve.greens` builds them: strike-slip
for every element, then dip-slip for every element.
"""

import numpy as np
import scipy.sparse as sp


#: Puts Floater's mean-value fallback on the cotangent weight's scale; exactly
#: one half for an equilateral pair. See `_edge_weight` for why the two must
#: not be mixed unscaled.
MEAN_VALUE_SCALE = 0.5

#: An opposite angle within this of 90 degrees (radians) counts as right, not acute. Structured fault meshes are
#: full of exact right angles, and without a margin roundoff decides which weight such an edge gets -- a
#: cotangent of zero or a mean-value weight of about 0.4 -- so the same mesh in other units gets another operator.
ACUTE_MARGIN = 1e-8


def neighbor_smoothing(neighbors, ss_ratio=1.0, ds_ratio=1.0, weighting="uniform",
                       mesh=None, ts_ratio=None, parts=None):
    """Rows penalising the slip difference across each shared element edge.

    `neighbors` is the `(m, 3)` adjacency from
    `slipsolve.mesh.FaultMesh.neighbors`, with `-1` for a
    boundary edge. Returns a sparse `(2 * n_edges, 2 * m)` matrix: one row per
    undirected edge in each of the strike and dip blocks.

    `ts_ratio`, when given, adds a third block for opening (tensile dislocation),
    scaled by it, and the matrix is `(3 * n_edges, 3 * m)`.

    `ss_ratio` and `ds_ratio` scale the two blocks independently. A larger
    `ds_ratio` smooths dip-slip harder than strike-slip, which is the usual
    choice on a strike-slip fault where dip-slip is small and poorly resolved --
    the reference implementation defaults it to 3.

    **One row per edge, not two.** The reference emits a row for each ordered
    `(element, neighbour)` pair, so every interior edge appears twice; that is
    harmless algebraically but doubles the row count and rescales the effective
    smoothing weight by `sqrt(2)`. Worth knowing when comparing a weight
    against a run of the MATLAB code.

    `weighting="uniform"`, the default, gives each edge a bare
    `[+ratio, -ratio]`, which penalises a *difference* rather than a *gradient*.
    That is fine while the elements are all much the same size and wrong once
    they are not: on a mesh whose areas span two orders of magnitude it smooths
    the coarse deep patches as hard as the fine shallow ones, in metres of slip
    rather than metres of slip per kilometre. `weighting="length"` divides each
    row by the distance between the two centroids, which is a first-difference
    approximation to the gradient, and needs `mesh=`. The node basis's
    `laplace_beltrami` is already shape- and area-weighted and needs
    none of this.

    `parts`, one label per element, empties the second block's rows between elements of
    different parts: where one's second component is dip-slip and the other's opening
    (`slipsolve.interseismic`), they are not one field to smooth.
    """
    neighbors = np.asarray(neighbors)
    n_elements = neighbors.shape[0]
    if weighting not in ("uniform", "length"):
        raise ValueError(
            f"Unknown weighting {weighting!r}; expected 'uniform' or 'length'")
    if weighting == "length" and mesh is None:
        raise ValueError("weighting='length' needs mesh= to measure centroid spacing")

    edges = set()
    for i in range(n_elements):
        for j in neighbors[i]:
            if j >= 0:
                edges.add((min(i, int(j)), max(i, int(j))))
    edges = sorted(edges)
    ratios = [ss_ratio, ds_ratio] + ([] if ts_ratio is None else [ts_ratio])
    modes = len(ratios)
    if not edges:
        return sp.csr_matrix((0, modes * n_elements))

    scale = np.ones(len(edges))
    if weighting == "length":
        centroids = mesh.centroids
        pairs = np.asarray(edges)
        gap = np.linalg.norm(centroids[pairs[:, 0]] - centroids[pairs[:, 1]], axis=1)
        # Normalised by the median so one lambda still means roughly what it did
        # under uniform weighting; only the *relative* treatment of a coarse and
        # a fine edge changes.
        scale = np.median(gap) / np.maximum(gap, 1e-9)

    rows, cols, vals = [], [], []
    for r, (i, j) in enumerate(edges):
        for block, ratio in enumerate(ratios):
            row = r + block * len(edges)
            offset = block * n_elements
            weight = ratio * scale[r]
            if block and parts is not None and parts[i] != parts[j]:
                weight = 0.0
            rows += [row, row]
            cols += [i + offset, j + offset]
            vals += [weight, -weight]

    return sp.csr_matrix(
        (vals, (rows, cols)), shape=(modes * len(edges), modes * n_elements)
    )


def laplace_beltrami(mesh, ss_ratio=1.0, ds_ratio=1.0, form="curvature",
                     mass="voronoi", ts_ratio=None, parts=None):
    """Smoothing for a **nodal** slip field: a Laplacian on the fault surface.

    `neighbor_smoothing` differences neighbouring *elements*, which is the
    right operator when slip is constant on each. A tent-function field lives on
    the nodes, and the natural penalty there is the surface Laplacian -- the
    discrete Laplace-Beltrami operator, which is what the reference's
    `smoothingMatrix_laplace2.m` builds.

    The edge weights are **hybrid**, and deliberately so. The cotangent weight is
    the standard finite-element one and is exact for a well-shaped triangle, but
    it goes *negative* on an obtuse one, which turns the smoother into an
    anti-smoother on part of the mesh. So a cotangent weight is used only when
    both triangles across an edge exist and both opposite angles are acute;
    otherwise the symmetric mean-value (Floater) weight, which is positive by
    construction, takes over.

    With `W` the edge weights, `D` their row sums and `M` the nodal mass,
    `form="curvature"` gives `M**(-1/2) (D - W)`, penalising curvature, and
    `form="dirichlet"` gives `D**(-1/2) (D - W)`, penalising neighbour
    differences. Either is rescaled so its largest absolute row sum is 2, as for
    `neighbor_smoothing`, so one smoothing weight means the same on a coarse mesh
    as a fine one and in both parameterizations. The reference's spectral
    normalisation is left out, as it is there too (commented out).

    `parts`, one label per node, cuts the second block between nodes of different parts,
    as in `neighbor_smoothing`.

    The mesh keeps the operator: a cross-validation asks for it once a solve.
    """
    kept = mesh.__dict__.setdefault("_laplacians", {})
    parts = None if parts is None else np.asarray(parts)
    cut = (form, mass) if parts is None or np.all(parts == parts[0]) else (form, mass, parts.tobytes())
    for key, labels in (((form, mass), None), (cut, parts)):
        if key not in kept:
            kept[key] = _unit_laplacian(mesh, form, mass, labels)
    blocks = [ss_ratio * kept[form, mass], ds_ratio * kept[cut]]
    if ts_ratio is not None:
        blocks.append(ts_ratio * kept[form, mass])
    return sp.block_diag(blocks, format="csr")


def _unit_laplacian(mesh, form, mass, parts=None):
    """`laplace_beltrami`'s operator for one component of the slip, on the uncut operator's scale."""
    nodes = mesh.nodes
    n = mesh.n_nodes
    rings = _one_rings(mesh.triangles, n)

    rows, cols, vals = [], [], []
    for i, neighbours in enumerate(rings):
        for j, opposite in neighbours.items():
            if j < i:
                continue
            weight = _edge_weight(nodes, i, j, opposite, rings)
            for a, b in ((i, j), (j, i)):
                rows.append(a)
                cols.append(b)
                vals.append(weight)
    weights = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))

    if form not in ("curvature", "dirichlet"):
        raise ValueError(f"Unknown form {form!r}; expected curvature or dirichlet")
    nodal_mass = _mixed_mass(mesh, mass) if form == "curvature" else None

    def assemble(weights):
        degree = np.asarray(weights.sum(axis=1)).ravel()
        share = degree if nodal_mass is None else nodal_mass
        return sp.diags(1.0 / np.sqrt(np.maximum(share, 1e-15))) @ (sp.diags(degree) - weights)

    operator = assemble(weights)

    # Normalise to the same scale as `neighbor_smoothing`, whose rows are a plain
    # `[+1, -1]` difference and so have an absolute row sum of 2.
    #
    # The reference instead multiplies by the median edge length `ell0` to the
    # power one or two. In metre units `ell0**2 * M**(-1/2)` is of order the edge
    # length, so on a kilometre-scale mesh that operator is thousands of times
    # stronger than the element smoother and a typical weight drives every
    # parameter to zero. Normalising by the operator's own norm gives the
    # intended mesh invariance directly.
    row_sum = np.abs(operator).sum(axis=1).max()
    if parts is not None:
        edges = weights.tocoo()
        edges.data = np.where(parts[edges.row] == parts[edges.col], edges.data, 0.0)
        operator = assemble(edges.tocsr())
    return operator * (2.0 / float(row_sum)) if row_sum > 0 else operator


def scale_smoothing(smooth, smoothing, n_rows=None):
    """Apply `smoothing` to a smoothing operator, scalar or per row.

    `solve` divides by the row count, as the reference implementation does; that
    normalisation is here so the solver and `slipsolve.resolution._normal_equations`
    cannot drift apart. It does not make one weight mean the same on a coarser or a
    finer mesh: the penalty a given slip field pays falls with the element size, so a
    weight carried to another mesh should be chosen again, at the same rank.

    `n_rows` is the row count to divide by, when it is not the operator's own: an
    inversion with opening passes the rows of its two shear blocks, so that a
    weight means for strike and dip slip what it means without opening.

    A **scalar** multiplies the whole operator, which is Tikhonov: one prior
    variance for every regularized quantity, wherever it sits on the fault.

    An **array** gives one weight per row, which is what a spatially variable
    prior needs -- the damping block becomes `H' diag(w/n)^2 H` rather than
    `(lambda/n)^2 H'H`. See `slipsolve.resolution.epic_prior` for the
    one way of choosing those weights that is not arbitrary.
    """
    n = max(1, smooth.shape[0] if n_rows is None else int(n_rows))
    weights = np.asarray(smoothing, dtype=float)
    if weights.ndim == 0:
        return smooth * (float(weights) / n)
    if weights.shape != (smooth.shape[0],):
        raise ValueError(
            f"per-row smoothing needs one weight per row of the operator: got "
            f"{weights.shape} against {smooth.shape[0]} rows. A scalar applies "
            "one weight to all of them."
        )
    if np.any(weights < 0):
        raise ValueError("smoothing weights must be non-negative")
    return sp.diags(weights / n) @ smooth


def _one_rings(triangles, n_nodes):
    """For each node, its neighbours mapped to the third vertices across each edge."""
    rings = [{} for _ in range(n_nodes)]
    for tri in triangles:
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            i, j, k = int(tri[a]), int(tri[b]), int(tri[c])
            rings[i].setdefault(j, []).append(k)
            rings[j].setdefault(i, []).append(k)
    return rings


def _edge_weight(nodes, i, j, opposite, rings):
    """Cotangent where it is safe, mean-value where it is not."""
    third = sorted(set(opposite))
    if len(third) == 2:
        angles = [_angle_at(nodes, i, j, k) for k in third]
        if all(0.0 < a < np.pi / 2 - ACUTE_MARGIN for a in angles):
            weight = 0.5 * sum(1.0 / np.tan(a) for a in angles)
            if np.isfinite(weight) and weight > 0:
                return weight
    # The two weights have different units, so the fallback must be rescaled.
    # The cotangent weight is dimensionless; Floater's is `.../|ij|`, one over a
    # length. Unscaled, on a metre-unit mesh with kilometre edges the fallback is
    # thousands of times weaker, and a node whose edges all fall back is left
    # effectively unregularised: it soaks up slip, and grows with the smoothing
    # weight while every other parameter is damped.
    #
    # `|ij| / 2` puts it on the cotangent's scale: for an equilateral pair
    # `cot(60) = 1/sqrt(3)` against `|e| * mv = 2 tan(30) = 2/sqrt(3)`, exactly
    # one half.
    edge = max(float(np.linalg.norm(nodes[j] - nodes[i])), 1e-15)
    fallback = 0.5 * (_mean_value_weight(nodes, i, j, rings)
                      + _mean_value_weight(nodes, j, i, rings))
    return max(0.0, MEAN_VALUE_SCALE * edge * fallback)


def _angle_at(nodes, i, j, k):
    """The angle at `k` in the triangle `(i, j, k)`."""
    u, v = nodes[i] - nodes[k], nodes[j] - nodes[k]
    norms = np.linalg.norm(u) * np.linalg.norm(v)
    if norms == 0:
        return np.nan
    return float(np.arccos(np.clip(u @ v / norms, -1.0, 1.0)))


def _mean_value_weight(nodes, i, j, rings):
    """Floater's one-sided weight: `(tan(a/2) + tan(b/2)) / |ij|`.

    Positive for any triangle, which is exactly why it is the fallback -- the
    cotangent weight is negative on an obtuse pair and would smooth the wrong way.
    """
    neighbours = rings[i].get(j, [])
    if not neighbours:
        return 0.0
    distance = max(float(np.linalg.norm(nodes[j] - nodes[i])), 1e-15)
    half = sum(np.tan(min(_angle_at(nodes, j, k, i), np.pi - 1e-9) / 2.0)
               for k in sorted(set(neighbours)))
    return float(half / distance) if np.isfinite(half) else 0.0


def _mixed_mass(mesh, kind="voronoi"):
    """Area attributed to each node: mixed Voronoi, or barycentric.

    Meyer et al.'s (2003) mixed area -- the Voronoi cell where the triangle is acute, and
    a half or a quarter of it where it is obtuse, because a Voronoi cell of an
    obtuse triangle falls outside the triangle.
    """
    mass = np.zeros(mesh.n_nodes)
    nodes = mesh.nodes
    for tri, area in zip(mesh.triangles, mesh.areas):
        if kind == "barycentric":
            np.add.at(mass, tri, area / 3.0)
            continue
        angles = [_angle_at(nodes, tri[(a + 1) % 3], tri[(a + 2) % 3], tri[a])
                  for a in range(3)]
        obtuse = max(angles) > np.pi / 2 + 1e-14
        for a in range(3):
            i = tri[a]
            if obtuse:
                mass[i] += 0.5 * area if angles[a] > np.pi / 2 else 0.25 * area
            else:
                b = np.linalg.norm(nodes[tri[(a + 2) % 3]] - nodes[i])
                c = np.linalg.norm(nodes[tri[(a + 1) % 3]] - nodes[i])
                mass[i] += 0.125 * (b ** 2 / np.tan(angles[(a + 1) % 3])
                                    + c ** 2 / np.tan(angles[(a + 2) % 3]))
    return np.maximum(mass, 1e-15)


def zero_slip_boundary(mesh, sides=("bottom", "left", "right"), ratio=1.0, components=2):
    """Rows pulling slip toward zero on the named edges of the mesh.

    A mesh is a finite piece of a fault that continues past it, so without this
    the inversion happily puts large slip on the bottom and end elements, where
    the data constrain it least. `sides` names any of `"bottom"`, `"top"`,
    `"left"`, `"right"`; the free surface (`"top"`) is normally left
    unconstrained, since surface rupture is a real and interesting outcome.

    Returns a sparse `(k, 2 * m)` selection matrix with `ratio` on the
    flagged elements' strike and dip parameters -- only the non-zero rows
    (`components=3` holds opening too, and the matrix has `3 * m` columns). The
    reference builds a dense `2m x 2m` diagonal for each enabled side and stacks
    them, appending `2m` rows per side of which almost all are zero.
    """
    flagged = np.zeros(mesh.n_elements, dtype=bool)
    for side in sides:
        flagged |= mesh.boundary_elements(side)

    idx = np.nonzero(flagged)[0]
    if idx.size == 0:
        return sp.csr_matrix((0, components * mesh.n_elements))

    cols = np.concatenate([idx + k * mesh.n_elements for k in range(components)])
    rows = np.arange(cols.size)
    return sp.csr_matrix(
        (np.full(cols.size, float(ratio)), (rows, cols)),
        shape=(cols.size, components * mesh.n_elements),
    )


def slip_bounds(n_elements, strike=(-10.0, 10.0), dip=(-10.0, 10.0), polarity=None, opening=None):
    """Lower and upper bounds on the parameter vector, in metres.

    `opening` adds a third block, the limits on opening (positive when the faces
    move apart). `None`, the default, is a shear-only parameter vector.

    `polarity` optionally forces the *sense* of slip as
    `(strike, dip)` flags: `+1` restricts that component to be
    non-negative, `-1` to be non-positive, `0` or `None` leaves it free.
    A third element is the sense of opening (`+1`: no closing), so the
    reference's `(strike, dip, tensile)` triples can be passed unchanged;
    without `opening` it is ignored.

    Because positive strike-slip is left-lateral (see `slipsolve`), a
    known **right-lateral** fault wants `polarity=(-1, 0)`. This is the
    cheapest real constraint available: it halves the search space and removes
    the physically absurd alternating-sense solutions that smoothing alone still
    permits.

    Each limit is a scalar or one value per parameter, as a coupling bound needs (the
    long-term slip rate differs from node to node; see `slipsolve.interseismic`).
    """
    def limit(value):
        return np.broadcast_to(np.asarray(value, dtype=float), (n_elements,))

    blocks = [strike, dip] + ([] if opening is None else [opening])
    lo = np.concatenate([limit(b[0]) for b in blocks])
    hi = np.concatenate([limit(b[1]) for b in blocks])

    if polarity is not None:
        for block, flag in enumerate(list(polarity)[:len(blocks)]):
            if not flag:
                continue
            sl = slice(block * n_elements, (block + 1) * n_elements)
            if flag > 0:
                lo[sl] = np.maximum(lo[sl], 0.0)
            else:
                hi[sl] = np.minimum(hi[sl], 0.0)

    if np.any(lo > hi):
        raise ValueError(
            "Bounds are empty: a polarity flag contradicts the strike/dip/opening range."
        )
    return lo, hi


#: Total polynomial degree of each `ramp_columns` mode. The column count per
#: track is the usual `(d + 1) * (d + 2) / 2`: 1, 3, 6, 10.
RAMP_DEGREE = {"offset": 0, "linear": 1, "quadratic": 2, "cubic": 3}


def _ramp_term_label(degree, i):
    """Suffix for the `x**(degree - i) * y**i` term: `dx`, `dxy`, `dxxy`."""
    return "d" + "x" * (degree - i) + "y" * i


def _track_regions(ds, sel, name):
    """`(mask, label)` per offset column of one track: one, or one per region.

    The region with the most samples keeps the plain `"{name}:offset"` label
    (ties go to the lower label), so a track sampled without regions, or whose
    samples all share one, gets the single plain offset column.
    """
    if "region" not in ds:
        return [(sel, f"{name}:offset")]
    region = np.asarray(ds["region"].values, dtype=np.int64)
    values, counts = np.unique(region[sel], return_counts=True)
    if values.size <= 1:
        return [(sel, f"{name}:offset")]
    order = np.lexsort((values, -counts))
    return [(region == values[k], f"{name}:offset" if j == 0 else f"{name}:offset@{values[k]}")
            for j, k in enumerate(order)]


def ramp_kind_for(n_columns, n_tracks):
    """Which `ramp_columns` kind produced `n_columns` over `n_tracks`.

    The inverse of the column count, for reading a saved model whose options
    lack the `ramp` key. The map is one-to-one -- 1, 3, 6, 10 columns per
    track -- so nothing is guessed; a count that matches no degree raises rather
    than silently rebuilding the wrong design.
    """
    if n_columns == 0:
        return "none"
    if n_tracks <= 0 or n_columns % n_tracks:
        raise ValueError(
            f"{n_columns} ramp coefficients do not divide evenly among "
            f"{n_tracks} tracks, so the ramp degree cannot be recovered."
        )
    per_track = n_columns // n_tracks
    for kind, degree in RAMP_DEGREE.items():
        if (degree + 1) * (degree + 2) // 2 == per_track:
            return kind
    raise ValueError(
        f"{per_track} ramp coefficients per track match no ramp degree "
        f"(expected one of 1, 3, 6, 10)."
    )


def ramp_columns(obs, kind="linear"):
    """Extra unbounded columns absorbing a per-track offset or ramp.

    An unwrapped interferogram has an arbitrary additive constant, and usually a
    long-wavelength orbital or ionospheric ramp on top. Without somewhere to put
    them, the inversion absorbs them into slip -- typically as broad, deep,
    entirely fictitious slip, because that is what produces a smooth far-field
    signal.

    `kind` is `"none"` or one of `RAMP_DEGREE` -- `"offset"` (one
    column per track), `"linear"` (plus the two gradients: three), `"quadratic"`
    (plus the three second-order terms: six) or `"cubic"` (plus the four
    third-order terms: ten). Columns are non-zero only on their own track's rows.
    Returns `(matrix, labels)`; the matrix has `obs.n` rows.

    Solving a ramp **jointly** is not the same as pre-removing one from the
    interferogram, and it is the reason the higher degrees exist here at all. A
    pre-removal fits the polynomial to the data alone, so where a signal mask
    spans the raster it has to *extrapolate* into a region no pixel constrains --
    which is what makes degree >= 3 unusable there. Here the ramp and the slip
    are estimated together against one design matrix, so the fault model
    competes for the near-field structure and the ramp is constrained everywhere
    at once.

    That competition is not free, and it is worst at cubic. The far-field
    coseismic pattern of a long strike-slip fault is an arctangent step across
    the trace, and over a finite aperture an odd cubic approximates an
    arctangent well -- so `"cubic"` is the degree whose columns most resemble
    the signal they sit beside. Nothing here detects that: the columns are
    unbounded while slip is not, so a ramp that has absorbed part of the
    earthquake still reports an excellent variance reduction. Solve at two
    adjacent degrees and compare peak slip and moment;
    `slipsolve.diagnostics.ramp_content` cannot settle it, having no fault
    model of its own.

    Columns are raw total-degree monomials in the centred, span-scaled
    coordinates. They are not orthogonalised against each other, so an
    individual `:dxx` coefficient does not read as cleanly as `:dx` does, and
    is not comparable between fits of different degree; the column *space* is
    what the fit sees. The centred coordinates are bounded by about a half, so a
    cubic column's entries are at most about an eighth of an offset column's,
    which adds to a joint system whose column norms already span orders of
    magnitude.

    The reference implementation reserves space for this and never uses it -- its
    `bounds_new` takes an `add_col` argument that every caller passes as zero.

    **One offset per region.** A track sampled with `regions=`
    (`slipsolve.sampling.Observations.from_los`) gets an offset for each
    region it has samples in, because each region an unwrapper sees on its own
    carries its own constant: `"{track}:offset"` for the region with the most
    samples, `"{track}:offset@{label}"` for the others. The ramp's gradient and
    higher terms stay one per track, shared by all its regions -- an orbit or
    ionosphere ramp does not stop at a coastline. With `kind="none"` there are
    no columns, so regions have no effect.

    **A kind per track.** `kind` may be a `{track: kind}` mapping, `"*"`
    standing for the tracks it does not name (`ramp_spec`): pixel offsets
    beside InSAR want an offset, or a plane, where the interferograms want a cubic,
    and a track given `"none"` gets no columns.
    """
    spec = ramp_spec(kind)
    if spec == "none":
        return np.zeros((obs.n, 0)), []

    ds = obs.ds
    track = ds["track"].values
    x = np.asarray(ds["x"].values, dtype=float)
    y = np.asarray(ds["y"].values, dtype=float)

    columns, labels = [], []
    for name in [str(t) for t in np.unique(track)]:
        own = spec if isinstance(spec, str) else spec.get(name, spec.get("*"))
        if own is None:
            raise ValueError(f"ramp gives no kind for track {name!r}; name it or add a '*' default")
        if own == "none":
            continue
        degree = RAMP_DEGREE[own]
        sel = track.astype(str) == name
        # Centre and scale each track's coordinates so the ramp columns are O(1)
        # and do not dominate the conditioning of the joint system.
        cx = np.zeros(obs.n)
        cy = np.zeros(obs.n)
        span = max(np.ptp(x[sel]), np.ptp(y[sel]), 1.0)
        cx[sel] = (x[sel] - x[sel].mean()) / span
        cy[sel] = (y[sel] - y[sel].mean()) / span

        for region, label in _track_regions(ds, sel, name):
            columns.append((sel & region).astype(float))
            labels.append(label)
        # Total-degree monomials, cx**(d-i) * cy**i. Both factors are zero off
        # this track, so every product is -- but only because the loop starts at
        # d=1: at d=0 both exponents are zero and `cx**0` is *one everywhere*,
        # which would silently give every track a second, shared offset column.
        for d in range(1, degree + 1):
            for i in range(d + 1):
                columns.append(cx ** (d - i) * cy ** i)
                labels.append(f"{name}:{_ramp_term_label(d, i)}")

    if not columns:
        return np.zeros((obs.n, 0)), []
    return np.column_stack(columns), labels


def ramp_spec(ramp):
    """`ramp` as stored: one kind for every track, or a `{track: kind}` dict.

    `"*"` in a mapping stands for the tracks it does not name. Each kind is
    `"none"` or one of `RAMP_DEGREE`, checked here. A mapping is kept as a
    plain dict of strings, so it travels in a saved model's options as JSON.
    """
    def check(kind):
        if kind != "none" and kind not in RAMP_DEGREE:
            raise ValueError("kind must be 'none' or one of "
                             + ", ".join(repr(k) for k in RAMP_DEGREE) + f", got {kind!r}")
        return kind

    if isinstance(ramp, dict):
        return {str(name): check(str(kind)) for name, kind in ramp.items()}
    return check(str(ramp))


def check_ramp_tracks(spec, tracks):
    """Refuse a `{track: kind}` ramp naming a track the observations lack, or missing one."""
    if not isinstance(spec, dict):
        return
    unknown = sorted(set(spec) - set(tracks) - {"*"})
    if unknown:
        raise ValueError(f"ramp names tracks the observations do not have: {unknown}")
    missing = [t for t in tracks if t not in spec and "*" not in spec]
    if missing:
        raise ValueError(f"ramp gives no kind for {missing}; name them or add a '*' default")
