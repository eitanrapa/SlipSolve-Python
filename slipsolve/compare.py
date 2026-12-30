"""A model against the one its synthetic data were made from: inverted minus true.

The two faults seldom share a mesh, and need not share a dip or an extent. Both are laid out in the input fault's
own coordinates, distance along its strike and depth (down-dip distance if it dips less than 30 degrees), and the
difference is taken at the same place in those. Where one fault has no surface its slip is zero. The one exception:
an inverted fault that stops short of the input's edge by less than a quarter of an element is taken to reach it,
since a gap that small is beyond what the data can tell and would show as a stripe of the whole input slip.

Strike slip and opening mean the same whichever way a fault was wound. Dip slip changes sign between two windings,
so the inverted model's is turned to the input fault's sense before it is subtracted.
"""

from dataclasses import dataclass

import numpy as np

__all__ = ["Comparison", "compare_with_truth", "split_triangle"]


def split_triangle(k):
    """Barycentric corners, `(k * k, 3, 3)`, of the `k * k` triangles that a triangle splits into."""
    corners = []
    for i in range(k):
        for j in range(k - i):
            corners.append([(i, j), (i + 1, j), (i, j + 1)])
            if i + j < k - 1:
                corners.append([(i + 1, j), (i + 1, j + 1), (i, j + 1)])
    uv = np.array(corners, dtype=float) / k
    return np.stack([1.0 - uv[..., 0] - uv[..., 1], uv[..., 0], uv[..., 1]], axis=-1)


@dataclass
class Comparison:
    """One input fault against what was inverted for it.

    Values are `(strike slip, dip slip, opening)` in metres, in the input fault's sense. Positions are in metres:
    `s` along the input fault's strike from its start, and `d` down: the depth, or for a fault dipping less than 30
    degrees the down-dip distance from the input fault's top edge.

    Attributes:
        name: Of the input fault.
        axis_label: What the second coordinate is.
        input_triangles, input_values, input_areas: The input model on its own elements.
        parameters: The inverted model at its nodes, or elements: its peaks are these.
        element_values, areas: The inverted model on its elements, and their areas in square metres.
        s, d: Cell centres of a regular grid over both faults.
        inverted, true: The two models on that grid, `(len(d), len(s), 3)`; zero where a fault has no surface.
        on_inverted, on_input: Which cells each fault covers.
        outside: Fraction of the input's potency that lies beyond the inverted fault.
    """

    name: str
    axis_label: str
    input_triangles: np.ndarray
    input_values: np.ndarray
    input_areas: np.ndarray
    parameters: np.ndarray
    element_values: np.ndarray
    areas: np.ndarray
    s: np.ndarray
    d: np.ndarray
    inverted: np.ndarray
    true: np.ndarray
    on_inverted: np.ndarray
    on_input: np.ndarray
    outside: float

    @property
    def difference(self):
        """Inverted minus true on the grid, `(len(d), len(s), 3)`."""
        return self.inverted - self.true

    @property
    def moment_ratio(self):
        """Shear moment of the inverted model over the input's, at one rigidity; None for an input without shear.

        The magnitude of a slip that varies across an element is integrated as `SlipModel.moment` integrates it.
        """
        true = np.sum(self.input_areas * np.hypot(*self.input_values[:, :2].T))
        if true == 0:
            return None
        if len(self.areas) == 0:
            return 0.0
        inside = split_triangle(8).mean(axis=1)                             # the centres of 64 sub-triangles
        slip = np.einsum("kc,ecm->ekm", inside, self.parameters.reshape(-1, 3, 3)[..., :2])
        return float(np.sum(self.areas * np.linalg.norm(slip, axis=2).mean(axis=1)) / true)

    @property
    def volume_ratio(self):
        """Opening volume of the inverted model over the input's; None for an input without opening."""
        true = np.sum(self.input_areas * self.input_values[:, 2])
        return None if true == 0 else float(np.sum(self.areas * self.element_values[:, 2]) / true)

    @property
    def quantities(self):
        """What there is to compare: "slip", the magnitude of the shear slip ("strike slip" and "dip slip" instead
        for an oblique input), and "opening"."""
        size = np.concatenate([self.input_values, self.parameters])
        top = np.abs(size).max() or 1.0
        out = []
        if np.hypot(*size[:, :2].T).max() > 0.1 * top:
            strike, dip = (np.sum(self.input_areas * np.abs(self.input_values[:, i])) for i in (0, 1))
            out += ["strike slip", "dip slip"] if min(strike, dip) > 0.25 * max(strike, dip) > 0 else ["slip"]
        if np.abs(size[:, 2]).max() > 0.1 * top:
            out += ["opening"]
        return out or ["slip"]

    @staticmethod
    def value(values, quantity):
        """One of `quantities` from `(strike slip, dip slip, opening)` values, the last axis."""
        if quantity == "slip":
            return np.hypot(values[..., 0], values[..., 1])
        return values[..., {"strike slip": 0, "dip slip": 1, "opening": 2}[quantity]]

    def _rms(self, true, inverted):
        """Over where either of the two grid fields, `(..., quantities)`, reaches a tenth of the input's largest."""
        size, other = np.linalg.norm(true, axis=-1), np.linalg.norm(inverted, axis=-1)
        where = np.maximum(size, other) > 0.1 * size.max()
        return float(np.sqrt(np.mean(np.sum((inverted - true)[where] ** 2, axis=-1)))) if where.any() else 0.0

    def error(self, quantity):
        """`(rms, largest)` of inverted minus true in one of the `quantities`, m."""
        true, inverted = self.value(self.true, quantity), self.value(self.inverted, quantity)
        anywhere = self.on_inverted | self.on_input
        largest = float(np.abs(inverted - true)[anywhere].max()) if anywhere.any() else 0.0
        return self._rms(true[..., None], inverted[..., None]), largest

    @property
    def rms(self):
        """Root mean square of inverted minus true in all the `quantities` together, m, over where either model has a
        tenth of the input's peak. With one quantity, this is what `error` gives for it."""
        return self._rms(*(np.stack([self.value(field, name) for name in self.quantities], axis=-1)
                           for field in (self.true, self.inverted)))


def _modes(mesh, slip):
    """`(n_elements, 3)` from the stacked vector, or the columns, that an engine's `forward` takes."""
    slip = np.asarray(slip, dtype=float)
    n = mesh.n_elements
    if slip.ndim == 1 and slip.size in (2 * n, 3 * n):
        slip = slip.reshape(-1, n).T
    if slip.ndim != 2 or slip.shape[0] != n or slip.shape[1] not in (2, 3):
        raise ValueError(f"slip must have 2 or 3 values for each of the mesh's {n} elements, not shape {slip.shape}")
    return np.column_stack([slip, np.zeros((n, 3 - slip.shape[1]))])


def _same_frame(mesh, other):
    """`mesh` in the map frame of `other`, where both have one: an input fault need not have been built in the data's."""
    return mesh if mesh.frame is None or other.frame is None else mesh.in_frame(other.frame)


def _mean_normal(mesh):
    total = mesh.areas @ mesh.normals
    return total / np.linalg.norm(total)


def _coordinates(mesh):
    """The map from local `(x, y, z)` to the input fault's two coordinates, and the name of the second."""
    nodes, s = mesh.nodes, mesh.params[:, 0]
    along = np.array([np.polyfit(s, nodes[:, 0], 1)[0], np.polyfit(s, nodes[:, 1], 1)[0]])
    along /= np.linalg.norm(along)
    centre = nodes.mean(axis=0)
    normal = _mean_normal(mesh)
    start = ((nodes[:, :2] - centre[:2]) @ along).min()
    if abs(normal[2]) < np.cos(np.radians(30.0)):
        label = "Depth (km)"

        def second(p):
            return -p[..., 2]
    else:                                                       # a sill or a shallow thrust: depth says little
        label = "Down-dip distance (km)"
        down = np.cross(normal, [along[0], along[1], 0.0])
        down /= np.linalg.norm(down) * (-1.0 if down[2] > 0 else 1.0)
        top = ((nodes - centre) @ down).min()

        def second(p):
            return (p - centre) @ down - top

    def coordinates(p):
        return np.stack([(p[..., :2] - centre[:2]) @ along - start, second(p)], axis=-1)

    return coordinates, label


def _containing(points, triangles, chunk=2000):
    """Which of the plane `triangles` `(t, 3, 2)` holds each of `points` `(p, 2)`, -1 for none, and the point's
    barycentric coordinates in it."""
    found, weights = np.full(len(points), -1), np.zeros((len(points), 3))
    if len(triangles) == 0:
        return found, weights
    a, e1, e2 = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    a, e1, e2, det, index = (v[np.abs(det) > 1e-6] for v in (a, e1, e2, det, np.arange(len(det))))
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk, None, :] - a[None]
        u = (p[..., 0] * e2[:, 1] - p[..., 1] * e2[:, 0]) / det
        v = (e1[:, 0] * p[..., 1] - e1[:, 1] * p[..., 0]) / det
        inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
        hit = np.flatnonzero(inside.any(axis=1))
        first = inside[hit].argmax(axis=1)
        found[start + hit] = index[first]
        weights[start + hit] = np.stack([1.0 - u[hit, first] - v[hit, first], u[hit, first], v[hit, first]], axis=1)
    return found, weights


def _nearest(points, triangles, chunk=500):
    """For each of `points` `(p, 2)`: which of the plane `triangles` `(t, 3, 2)` has the closest edge, the closest
    point of that edge in barycentric coordinates, and its distance."""
    starts = triangles.reshape(-1, 2)                                       # edge 3t + k: from corner k of t to k + 1
    along = np.roll(triangles, -1, axis=1).reshape(-1, 2) - starts
    length2 = np.maximum(np.einsum("ex,ex->e", along, along), 1e-12)
    found, weights, distance = np.zeros(len(points), dtype=int), np.zeros((len(points), 3)), np.zeros(len(points))
    for first in range(0, len(points), chunk):
        away = points[first:first + chunk, None, :] - starts[None]
        u = np.clip(np.einsum("pex,ex->pe", away, along) / length2, 0.0, 1.0)
        gap = np.linalg.norm(away - u[..., None] * along[None], axis=2)
        rows = np.arange(len(u))
        edge = gap.argmin(axis=1)
        here, corner = first + rows, edge % 3
        found[here] = edge // 3
        weights[here, corner] = 1.0 - u[rows, edge]
        weights[here, (corner + 1) % 3] = u[rows, edge]
        distance[here] = gap[rows, edge]
    return found, weights, distance


def compare_with_truth(model, truth, names=None, cells=500):
    """The inverted `model` against the input of its synthetic data.

    Args:
        model: A `SlipModel`, of one fault or of several.
        truth: For each input fault, `(mesh, slip)`: a `FaultMesh`, and the slip on its elements as `forward` takes
            it (strike slip, then dip slip, then opening if any, stacked or in columns).
        names: Of the input faults.
        cells: Cells of the comparison grid along the longer side of a fault.

    Returns:
        A `Comparison` for each input fault. Each inverted fault goes with the input fault nearest to its slip.
    """
    truth = [truth] if hasattr(truth[0], "triangles") else list(truth)
    names = list(names) if names is not None else [f"fault {k + 1}" if len(truth) > 1 else "fault"
                                                   for k in range(len(truth))]
    truth = [(_same_frame(mesh, model.mesh), _modes(mesh, slip)) for mesh, slip in truth]

    def centre(mesh, size):
        weight = mesh.areas * (size + 1e-12 * size.max() + 1e-12)
        return weight @ mesh.centroids[:, :2] / weight.sum()

    nodal = getattr(getattr(model, "basis", None), "name", None) == "node"
    opening = np.zeros_like(model.strike_slip) if model.opening is None else model.opening
    if nodal:
        values = np.column_stack([model.strike_slip, model.dip_slip, opening])
    else:
        values = np.column_stack([model.element_slip, model.element_opening])
    elemental = np.column_stack([model.element_slip, model.element_opening])

    sheets = model.mesh.sheets()
    nodes = np.cumsum([0] + [sheet.n_nodes for sheet in sheets])
    elements = np.cumsum([0] + [sheet.n_elements for sheet in sheets])
    centres = np.array([centre(mesh, np.linalg.norm(modes, axis=1)) for mesh, modes in truth])
    owner = [int(np.argmin(np.linalg.norm(centres - centre(sheet, np.linalg.norm(elemental[a:b], axis=1)), axis=1)))
             for sheet, a, b in zip(sheets, elements[:-1], elements[1:])]

    out = []
    for k, ((mesh, modes), name) in enumerate(zip(truth, names)):
        coordinates, label = _coordinates(mesh)
        normal = _mean_normal(mesh)
        input_triangles = coordinates(mesh.vertices)
        triangles, corners, parameters, element_values, areas = [], [], [], [], []
        for i, sheet in enumerate(sheets):
            if owner[i] != k:
                continue
            if nodal:
                own = values[nodes[i]:nodes[i + 1]][sheet.triangles]                   # (e, 3 corners, 3 modes)
            else:
                own = np.repeat(values[elements[i]:elements[i + 1], None, :], 3, axis=1)
            sense = np.where(sheet.normals @ normal < 0, -1.0, 1.0)
            turn = np.stack([np.ones_like(sense), sense, np.ones_like(sense)], axis=1)
            own = own * turn[:, None, :]
            triangles.append(coordinates(sheet.vertices))
            corners.append(own)
            parameters.append(own.reshape(-1, 3))
            element_values.append(elemental[elements[i]:elements[i + 1]] * turn)
            areas.append(sheet.areas)
        triangles = np.concatenate(triangles) if triangles else np.zeros((0, 3, 2))
        corners = np.concatenate(corners) if corners else np.zeros((0, 3, 3))

        every = np.concatenate([input_triangles, triangles]).reshape(-1, 2)
        low, high = every.min(axis=0), every.max(axis=0)
        step = max(high - low) / cells
        s, d = (np.arange(a + 0.5 * step, b, step) for a, b in zip(low, high))
        points = np.stack(np.meshgrid(s, d), axis=-1).reshape(-1, 2)
        inverted, true = np.zeros((len(points), 3)), np.zeros((len(points), 3))
        at, weights = _containing(points, triangles)
        inside, _ = _containing(points, input_triangles)
        short = np.flatnonzero((inside >= 0) & (at < 0))            # on the input fault and off the inverted one
        if short.size and len(triangles):
            reach = 0.25 * np.median(np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2))
            near, on_edge, distance = _nearest(points[short], triangles)
            close = distance <= reach
            at[short[close]], weights[short[close]] = near[close], on_edge[close]
        inverted[at >= 0] = np.einsum("pc,pcm->pm", weights[at >= 0], corners[at[at >= 0]])
        true[inside >= 0] = modes[inside[inside >= 0]]

        potency = mesh.areas * np.linalg.norm(modes, axis=1)
        missed = _containing(input_triangles.mean(axis=1), triangles)[0] < 0
        shape = (len(d), len(s))
        out.append(Comparison(
            name, label, input_triangles, modes, mesh.areas,
            np.concatenate(parameters) if parameters else np.zeros((1, 3)),
            np.concatenate(element_values) if element_values else np.zeros((0, 3)),
            np.concatenate(areas) if areas else np.zeros(0),
            s, d, inverted.reshape(*shape, 3), true.reshape(*shape, 3), (at >= 0).reshape(shape),
            (inside >= 0).reshape(shape), float(potency[missed].sum() / potency.sum()) if potency.sum() > 0 else 0.0))
    return out
