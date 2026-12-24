"""Alignment decisions from spatial validation of coupled QC-only fields.

No production Solver, detector, matcher, XML writer, or alignment-store writer
is called. All trial fields start in the same original PRE coordinate frame.
The saved POST placement is a reference, not a held-out refit. QC penalties
are explicitly not claimed to equal the production solver's parameters.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import time

import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import lsmr
from scipy.spatial import cKDTree, ConvexHull, Delaunay, QhullError
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from Rhapso.evaluation.detection_qc import DetectionQC, Tile, _join_uri, _open_image_level


def _apply(p, m):
    return np.asarray(p) @ m[:3, :3].T + m[:3, 3]


def _p90(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.percentile(values, 90)) if len(values) else None


def _midpoints(edges):
    return np.sort(np.r_[edges, (edges[:-1] + edges[1:]) / 2])


@dataclass
class _Geometry:
    sizes: dict
    pre: dict
    edges: dict
    children: dict
    physical: object
    split: bool


def _geometry(qc, data, physical, grid_override=None):
    sizes = {int(t.setup): np.asarray(t.size_xyz, dtype=float) for t in data.tiles}
    pre = data.transforms["pre"]
    children, edges, diagnostics = defaultdict(list), {}, {}
    if qc.split:
        for child in physical.tiles:
            old, _, low, high = qc._split_sources[child.setup]
            children[int(old)].append((int(child.setup), np.asarray(low, float), np.asarray(high, float) + 1))
    for setup, size in sizes.items():
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError(f"Setup {setup}: invalid original tile size")
        intervals_by_axis = []
        observed_cells = set()
        bounds_low, bounds_high = np.zeros(3), size.copy()
        if qc.split:
            if not children[setup]:
                raise ValueError(f"Setup {setup}: no active split crop definitions")
            for child, low, high in children[setup]:
                if low.shape != (3,) or high.shape != (3,) or not np.isfinite(np.r_[low, high]).all() or np.any(high <= low):
                    raise ValueError(f"Setup {setup}, child {child}: invalid crop bounds")
            for d in range(3):
                # The shared loader stores inclusive XML max coordinates;
                # children above have converted these to exclusive stops.
                # Restrict to visible parent coordinates without changing the
                # raw child offsets used by the saved transforms.
                intervals = sorted({(max(0., float(lo[d])), min(float(size[d]), float(hi[d])))
                                    for _, lo, hi in children[setup]})
                if any(hi <= lo for lo, hi in intervals):
                    raise ValueError(f"Setup {setup}: a child crop lies outside the original tile on axis {d}")
                if len({lo for lo, _ in intervals}) != len(intervals):
                    raise ValueError(f"Setup {setup}: different crop lengths share an axis origin; use base_grid_xyz for this irregular layout")
                intervals_by_axis.append(intervals)
                bounds_low[d] = min(lo for lo, _ in intervals)
                bounds_high[d] = max(hi for _, hi in intervals)
            maps = [{interval: i for i, interval in enumerate(axis)} for axis in intervals_by_axis]
            for _, lo, hi in children[setup]:
                observed_cells.add(tuple(maps[d][(max(0.,float(lo[d])), min(float(size[d]),float(hi[d])))] for d in range(3)))
            possible_cells = int(np.prod([len(axis) for axis in intervals_by_axis]))
            diagnostics[setup] = dict(
                minimum_xyz=bounds_low.tolist(), maximum_xyz_exclusive=bounds_high.tolist(),
                original_size_xyz=size.tolist(), observed_cells=len(observed_cells),
                missing_lattice_cells=possible_cells-len(observed_cells),
                interval_gaps_xyz=[sum(axis[i][1] < axis[i+1][0] for i in range(len(axis)-1)) for axis in intervals_by_axis],
                coverage_mask="union_of_visible_XML_child_crops",
            )
        if grid_override is not None:
            grid = grid_override.get(setup, grid_override.get(str(setup))) if isinstance(grid_override, dict) else grid_override
            if grid is None:
                raise ValueError(f"Missing base_grid_xyz override for original setup {setup}")
            grid = np.asarray(grid)
            if grid.shape != (3,) or not np.issubdtype(grid.dtype, np.integer) or np.any(grid < 1):
                raise ValueError("base_grid_xyz must contain three positive integers")
            edges[setup] = tuple(np.linspace(bounds_low[d], bounds_high[d], int(grid[d]) + 1) for d in range(3))
            continue
        if not qc.split:
            edges[setup] = tuple(np.array([0., n]) for n in size)
            continue
        axes = []
        for d, intervals in enumerate(intervals_by_axis):
            axis = np.r_[bounds_low[d], [(intervals[i][1] + intervals[i + 1][0]) / 2
                                        for i in range(len(intervals) - 1)], bounds_high[d]]
            if np.any(np.diff(axis) <= 0):
                raise ValueError(f"Setup {setup}: nonmonotonic split grid")
            axes.append(axis)
        edges[setup] = tuple(axes)
        info=diagnostics[setup]
        if np.any(bounds_low > 0) or np.any(bounds_high < size) or info["missing_lattice_cells"] or any(info["interval_gaps_xyz"]):
            print(f"Decision QC setup {setup}: covered bounds {bounds_low.tolist()} to {bounds_high.tolist()} "
                  f"(exclusive), parent size {size.tolist()}; missing lattice cells={info['missing_lattice_cells']}. "
                  "Uncovered coordinates remain unsupported.",flush=True)
    geometry = _Geometry(sizes, pre, edges, dict(children), physical, bool(qc.split))
    geometry.coverage_diagnostics = diagnostics
    return geometry


def _covered(geometry, setup, p):
    """Visible original coordinates supported by actual XML child volumes."""
    p=np.asarray(p,float).reshape(-1,3)
    parent=np.isfinite(p).all(axis=1) & np.all((p>=0) & (p<geometry.sizes[setup]),axis=1)
    if not geometry.split:
        return parent
    visible=np.zeros(len(p),bool)
    for _,lo,hi in geometry.children.get(setup,()):
        visible |= np.all((p>=lo) & (p<hi),axis=1)
    return parent & visible


class _Basis:
    def __init__(self, geometry, family, smooth_nodes=(5, 5, 5)):
        self.geometry, self.family = geometry, family
        self.edges, self.offset, self.count = {}, {}, {}
        self.nodes = tuple(smooth_nodes)
        self.n_parameters = 0
        for setup in sorted(geometry.sizes):
            axes = geometry.edges[setup]
            if family == "coarser":
                axes = tuple(np.r_[a[:-1:2], a[-1]] for a in axes)
            elif family == "finer_xy":
                axes = tuple(_midpoints(a) if d < 2 else a for d, a in enumerate(axes))
            elif family == "finer_z":
                axes = tuple(_midpoints(a) if d == 2 else a for d, a in enumerate(axes))
            self.edges[setup] = axes
            self.offset[setup] = self.n_parameters
            count = int(np.prod(self.nodes)) if family == "nonlinear" else 4 * int(np.prod([len(a) - 1 for a in axes]))
            self.count[setup] = count
            self.n_parameters += count

    def cell(self, setup, p):
        return np.column_stack([np.clip(np.searchsorted(a, p[:, d], side="right") - 1, 0, len(a) - 2)
                                for d, a in enumerate(self.edges[setup])])

    def terms(self, setup, p, derivative=False, force_cell=None):
        p = np.asarray(p, float).reshape(-1, 3)
        offset = self.offset[setup]
        if self.family != "nonlinear":
            cell = self.cell(setup, p) if force_cell is None else np.broadcast_to(force_cell, (len(p), 3))
            shape = tuple(len(a) - 1 for a in self.edges[setup])
            index = np.ravel_multi_index(cell.T, shape)
            lo = np.column_stack([self.edges[setup][d][cell[:, d]] for d in range(3)])
            hi = np.column_stack([self.edges[setup][d][cell[:, d] + 1] for d in range(3)])
            weights = np.c_[np.ones(len(p)), (p - (lo + hi) / 2) / (hi - lo)]
            columns = offset + index[:, None] * 4 + np.arange(4)
            deriv = None
            if derivative:
                deriv = np.zeros((len(p), 4, 3))
                for d in range(3):
                    deriv[:, d + 1, d] = 1 / (hi[:, d] - lo[:, d])
            return columns, weights, deriv
        u = p / self.geometry.sizes[setup] * (np.array(self.nodes) - 3) + 1
        floor = np.floor(u).astype(int)
        t = u - floor
        weights_1d = np.stack(((1 - t)**3, 3*t**3 - 6*t**2 + 4,
                               -3*t**3 + 3*t**2 + 3*t + 1, t**3), axis=-1) / 6
        derivatives = np.stack((-.5*(1-t)**2, 1.5*t**2 - 2*t,
                                -1.5*t**2 + t + .5, .5*t**2), axis=-1)
        derivatives *= ((np.array(self.nodes) - 3) / self.geometry.sizes[setup])[None, :, None]
        columns, weights, ds = [], [], []
        for ix, iy, iz in product(range(4), repeat=3):
            indices = np.column_stack([np.clip(floor[:, d] - 1 + v, 0, self.nodes[d] - 1)
                                       for d, v in enumerate((ix, iy, iz))])
            columns.append(offset + np.ravel_multi_index(indices.T, self.nodes))
            choices = (ix, iy, iz)
            w = [weights_1d[:, d, choices[d]] for d in range(3)]
            weights.append(w[0] * w[1] * w[2])
            if derivative:
                ds.append(np.column_stack([derivatives[:, d, choices[d]] * w[(d+1) % 3] * w[(d+2) % 3]
                                           for d in range(3)]))
        return np.column_stack(columns), np.column_stack(weights), np.stack(ds, axis=1) if derivative else None

    def matrix(self, setups, points):
        row, col, value = [], [], []
        for setup in sorted(self.offset):
            ids = np.flatnonzero(setups == setup)
            c, w, _ = self.terms(setup, points[ids])
            row.append(np.repeat(ids, c.shape[1])); col.append(c.ravel()); value.append(w.ravel())
        return sparse.csr_matrix((np.concatenate(value), (np.concatenate(row), np.concatenate(col))),
                                 shape=(len(points), self.n_parameters))

    def face_samples(self, setup):
        shape = tuple(len(a) - 1 for a in self.edges[setup])
        for cell in product(*(range(n) for n in shape)):
            for axis in range(3):
                if cell[axis] + 1 == shape[axis]:
                    continue
                other = list(cell); other[axis] += 1
                values = []
                for d in range(3):
                    a = self.edges[setup][d]
                    values.append([a[cell[d] + 1]] if d == axis else [a[cell[d]], a[cell[d] + 1]])
                samples=np.asarray(list(product(*values)))
                minimum=np.array([a[0] for a in self.edges[setup]])
                maximum=np.array([a[-1] for a in self.edges[setup]])
                epsilon=max(1e-9,float(np.min(maximum-minimum))*1e-8)
                probe=np.clip(samples,minimum+epsilon,maximum-epsilon)
                shift=np.zeros(3);shift[axis]=epsilon
                visible=_covered(self.geometry,setup,probe-shift)&_covered(self.geometry,setup,probe+shift)
                if visible.any():
                    yield cell, tuple(other), samples[visible]

    def penalty(self):
        if hasattr(self, "_penalty_cache"):
            return self._penalty_cache
        rows, cols, vals, row_id = [], [], [], 0
        for setup in self.offset:
            if self.family == "nonlinear":
                shape = self.nodes
                for index in product(*(range(n) for n in shape)):
                    for axis in range(3):
                        if index[axis] + 2 >= shape[axis]:
                            continue
                        for step, value in enumerate((1., -2., 1.)):
                            node = list(index); node[axis] += step
                            rows.append(row_id); cols.append(self.offset[setup] + np.ravel_multi_index(tuple(node), shape)); vals.append(value)
                        row_id += 1
            else:
                for left, right, p in self.face_samples(setup):
                    ca, wa, _ = self.terms(setup, p, force_cell=left)
                    cb, wb, _ = self.terms(setup, p, force_cell=right)
                    for k in range(len(p)):
                        rows.extend([row_id] * 8); cols.extend(np.r_[ca[k], cb[k]]); vals.extend(np.r_[wa[k], -wb[k]])
                        row_id += 1
        self._penalty_cache = sparse.csr_matrix((vals, (rows, cols)), shape=(row_id, self.n_parameters))
        return self._penalty_cache


@dataclass
class _Trial:
    basis: _Basis
    coefficients: object
    support: dict
    components: dict
    converged: bool
    quality: dict

    def forward(self, setup, p, derivative=False, force_cell=None):
        p = np.asarray(p, float).reshape(-1, 3)
        columns, w, deriv = self.basis.terms(setup, p, derivative, force_cell)
        selected = self.coefficients[columns]
        out = _apply(p, self.basis.geometry.pre[setup]) + np.einsum("nk,nkj->nj", w, selected)
        if derivative:
            jac = self.basis.geometry.pre[setup][:3, :3][None] + np.einsum("nki,nkj->nji", deriv, selected)
            return out, jac
        return out

    def supported(self, setup, p):
        record = self.support[setup]
        if record[0] == "anchor":
            return _covered(self.basis.geometry,setup,p)
        if record[0] == "cells":
            cells = self.basis.cell(setup, p)
            shape = tuple(len(a) - 1 for a in self.basis.edges[setup])
            return record[1][np.ravel_multi_index(cells.T, shape)] & _covered(self.basis.geometry,setup,p)
        if record[0] == "hull":
            _, hull, tree, radius = record
            normalized = p / self.basis.geometry.sizes[setup]
            return (hull.find_simplex(normalized) >= 0) & (tree.query(normalized)[0] <= radius) & _covered(self.basis.geometry,setup,p)
        return np.zeros(len(p), dtype=bool)


class _Saved:
    def __init__(self, geometry):
        self.geometry = geometry

    def forward(self, setup, p, derivative=False, force_cell=None):
        p = np.asarray(p, float).reshape(-1, 3)
        if not self.geometry.split:
            m = self.geometry.physical.transforms["post"][setup]
            return (_apply(p, m), np.broadcast_to(m[:3, :3], (len(p), 3, 3))) if derivative else _apply(p, m)
        candidates = sorted(self.geometry.children[setup])
        if force_cell is not None:
            center = np.array([(self.geometry.edges[setup][d][force_cell[d]] + self.geometry.edges[setup][d][force_cell[d] + 1]) / 2 for d in range(3)])
            candidates = [min(candidates, key=lambda item: np.linalg.norm((item[1]+item[2])/2-center))]
        best = np.full(len(p), -np.inf)
        out = np.full_like(p, np.nan)
        jac = np.full((len(p), 3, 3), np.nan)
        for child, lo, hi in candidates:
            margin = np.min(np.minimum(p - lo, hi - p), axis=1)
            valid = np.all((p >= lo) & (p < hi), axis=1)
            if force_cell is not None:
                valid[:] = True
            take = valid & (margin > best)
            m = self.geometry.physical.transforms["post"][child]
            out[take] = _apply(p[take] - lo, m)
            jac[take] = m[:3, :3]
            best[take] = margin[take]
        return (out, jac) if derivative else out


def _components(setups, edges):
    adjacent = {s: set() for s in setups}
    degree = defaultdict(int)
    for a, b in edges:
        adjacent[a].add(b); adjacent[b].add(a); degree[a] += 1; degree[b] += 1
    labels, anchors = {}, set()
    for start in sorted(setups):
        if start in labels: continue
        label = len(anchors)
        stack, members = [start], []
        labels[start] = label
        while stack:
            a = stack.pop(); members.append(a)
            for b in adjacent[a]:
                if b not in labels: labels[b] = label; stack.append(b)
        anchors.add(min(members, key=lambda s: (-degree[s], s)))
    return labels, anchors


def _spatial_folds(keys, local_b, n_folds, bins, seed):
    """Block-held-out matches, with endpoint purging across the whole graph."""
    rng = np.random.default_rng(seed)
    assignment = np.zeros(len(keys), int)
    pairs = sorted({(int(k[0]), int(k[2])) for k in keys})
    for pair in pairs:
        ids = np.flatnonzero((keys[:, 0] == pair[0]) & (keys[:, 2] == pair[1]))
        p = local_b[ids]
        position = (p - p.min(axis=0)) / np.maximum(np.ptp(p, axis=0), 1e-12)
        blocks = np.minimum((position * bins).astype(int), np.array(bins) - 1)
        _, inverse, counts = np.unique(blocks, axis=0, return_inverse=True, return_counts=True)
        order = rng.permutation(len(counts)); order = order[np.argsort(-counts[order], kind="stable")]
        loads = np.zeros(n_folds, int); block_fold = np.empty(len(counts), int)
        for block in order:
            fold = int(loads.argmin()); block_fold[block] = fold; loads[fold] += counts[block]
        assignment[ids] = block_fold[inverse]
    result = []
    for fold in range(n_folds):
        test = np.flatnonzero(assignment == fold)
        test_vertices = {tuple(v) for k in keys[test] for v in (k[:2], k[2:])}
        train = np.asarray([i for i, k in enumerate(keys) if assignment[i] != fold
                            and tuple(k[:2]) not in test_vertices and tuple(k[2:]) not in test_vertices], int)
        result.append((train, test))
    return assignment, result


def _fit_trial(basis, phi, vertex_setups, vertex_points, endpoints, train, regularization,
               min_train, ridge, max_iter, robust_passes, support_hulls):
    a, b = endpoints[train].T
    pairs = list(zip(vertex_setups[a].tolist(), vertex_setups[b].tolist()))
    components, anchors = _components(basis.offset, pairs)
    active = np.ones(basis.n_parameters, bool)
    for setup in anchors:
        active[basis.offset[setup]:basis.offset[setup] + basis.count[setup]] = False
    world = np.empty_like(vertex_points)
    for setup in basis.offset:
        ids = np.flatnonzero(vertex_setups == setup)
        world[ids] = _apply(vertex_points[ids], basis.geometry.pre[setup])
    design = (phi[a] - phi[b])[:, active]
    target = world[b] - world[a]
    penalty = basis.penalty()[:, active]
    prior = sparse.eye(int(active.sum()), format="csr") * np.sqrt(ridge / max(1, int(active.sum())))
    penalties = sparse.vstack((penalty * np.sqrt(regularization / max(1, penalty.shape[0])), prior), format="csr")
    coeff = np.zeros((basis.n_parameters, 3)); converged = bool(len(train))
    weights = np.ones(len(train))
    if active.any() and len(train):
        for iteration in range(robust_passes):
            w = np.sqrt(weights / len(train))
            matrix = sparse.vstack((design.multiply(w[:, None]), penalties), format="csr")
            norms = np.maximum(np.sqrt(np.asarray(matrix.power(2).sum(axis=0)).ravel()), 1e-12)
            scaled = matrix @ sparse.diags(1 / norms)
            for axis in range(3):
                rhs = np.r_[target[:, axis] * w, np.zeros(penalties.shape[0])]
                fitted = lsmr(scaled, rhs, atol=1e-5, btol=1e-5, maxiter=max_iter)
                converged &= fitted[1] in (0, 1, 2, 4, 5)
                coeff[active, axis] = fitted[0] / norms
            if iteration + 1 < robust_passes:
                errors = np.linalg.norm(design @ coeff[active] - target, axis=1)
                cutoff = max(1e-6, 1.5 * float(np.median(errors)))
                weights = np.minimum(1., cutoff / np.maximum(errors, 1e-12))
    support = {}
    vertices = np.unique(endpoints[train])
    for setup in basis.offset:
        if setup in anchors and any(s == setup for edge in pairs for s in edge):
            support[setup] = ("anchor",)
            continue
        ids = vertices[vertex_setups[vertices] == setup]
        p = vertex_points[ids]
        if basis.family == "nonlinear":
            support[setup] = support_hulls.get(setup, ("none",))
        else:
            shape = tuple(len(x) - 1 for x in basis.edges[setup])
            valid = np.zeros(int(np.prod(shape)), bool)
            if len(p):
                cells = np.ravel_multi_index(basis.cell(setup, p).T, shape)
                for cell in np.unique(cells):
                    selected = p[cells == cell] / basis.geometry.sizes[setup]
                    if len(selected) >= min_train and np.linalg.matrix_rank(np.c_[selected - selected.mean(axis=0), np.ones(len(selected))], tol=1e-9) == 4:
                        valid[cell] = True
            support[setup] = ("cells", valid)
    return _Trial(basis, coeff, support, components, converged, {})


def _hulls(setups, points, endpoints, train, sizes, min_train):
    result = {}
    vertices = np.unique(endpoints[train])
    for setup, size in sizes.items():
        p = np.unique(points[vertices[setups[vertices] == setup]] / size, axis=0)
        if len(p) < min_train: continue
        try:
            hull, tree = Delaunay(p), cKDTree(p)
            spacing = tree.query(p, k=2)[0][:, 1]
            positive = spacing[spacing > 0]
            if len(positive): result[setup] = ("hull", hull, tree, 3 * np.median(positive))
        except (QhullError, ValueError):
            continue
    return result


def _quality(model, geometry, seed=0):
    rng = np.random.default_rng(seed)
    jumps, ratios, stretches = [], [], []
    for setup, size in geometry.sizes.items():
        low=np.array([axis[0] for axis in geometry.edges[setup]])
        high=np.array([axis[-1] for axis in geometry.edges[setup]])
        p = rng.uniform(low, high, size=(96, 3))
        p = p[_covered(geometry,setup,p)]
        _, jac = model.forward(setup, p, derivative=True)
        relative = jac @ np.linalg.inv(geometry.pre[setup][:3, :3])
        finite = np.isfinite(relative).all(axis=(1, 2))
        if finite.any():
            ratios.extend(np.linalg.det(relative[finite]))
            singular = np.linalg.svd(relative[finite], compute_uv=False)
            stretches.extend(singular.ravel())
        if isinstance(model, _Trial) and model.basis.family == "nonlinear": continue
        basis = model.basis if isinstance(model, _Trial) else _Basis(geometry, "current_grid")
        for left, right, q in basis.face_samples(setup):
            jumps.extend(np.linalg.norm(model.forward(setup, q, force_cell=left)
                                        - model.forward(setup, q, force_cell=right), axis=1))
    ratios, stretches = np.asarray(ratios), np.asarray(stretches)
    return dict(boundary_jump_p90=_p90(jumps), minimum_relative_jacobian=float(ratios.min()) if len(ratios) else None,
                minimum_relative_stretch=float(stretches.min()) if len(stretches) else None,
                maximum_relative_stretch=float(stretches.max()) if len(stretches) else None,
                folded=bool(np.any(ratios <= 0)), probe_count=len(ratios))


def _invert(model, setup, world, geometry):
    p = _apply(world, np.linalg.inv(geometry.pre[setup]))
    valid = np.ones(len(p), bool)
    for _ in range(10):
        forward, jac = model.forward(setup, p, derivative=True)
        good = np.isfinite(forward).all(axis=1) & np.isfinite(jac).all(axis=(1, 2))
        determinant = np.full(len(p), np.nan)
        determinant[good] = np.linalg.det(jac[good])
        good &= np.abs(determinant) > 1e-10
        valid &= good
        ids = np.flatnonzero(valid)
        if not len(ids): break
        residual = forward[ids] - world[ids]
        if np.max(np.linalg.norm(residual, axis=1)) < 1e-3: break
        step = np.linalg.solve(jac[ids], residual[..., None])[..., 0]
        p[ids] -= step
    forward = model.forward(setup, p)
    valid &= np.isfinite(forward).all(axis=1) & (np.linalg.norm(forward - world, axis=1) < .05)
    valid &= _covered(geometry,setup,p)
    return p, valid


class _Sampler:
    """Read bounded original-image cutouts, sharing them across candidates."""
    def __init__(self, qc, data):
        self.qc = qc
        self.tiles = {int(t.setup): t for t in data.tiles}
        self.sources, self.cache, self.errors = {}, {}, {}

    def sample(self, setup, p, valid):
        if setup in self.errors:
            raise RuntimeError(self.errors[setup])
        if setup not in self.sources:
            tile = self.tiles[setup]
            source = Tile(setup, tile.root, tile.size_xyz, np.zeros(3))
            try:
                DetectionQC._prepare_tile(self.qc, source)
                array = _open_image_level(source.root, source.level, self.qc.s3_anon)
                array = array[::source.stride_zyx[0], ::source.stride_zyx[1], ::source.stride_zyx[2]]
            except Exception as exc:
                self.errors[setup]=f"Setup {setup} image source unavailable: {type(exc).__name__}: {str(exc)[:150]}"
                raise
            self.sources[setup] = source, array
        source, array = self.sources[setup]
        coordinates = ((p - source.local_origin_xyz) / np.asarray(self.qc.downsample_xyz))[:, ::-1]
        valid = valid & np.isfinite(coordinates).all(axis=1)
        valid &= np.all((coordinates >= 0) & (coordinates <= np.array(array.shape) - 1), axis=1)
        ids = np.flatnonzero(valid)
        result = np.full(len(p), np.nan, np.float32)
        if not len(ids): return result
        start = np.maximum(0, (np.floor(coordinates[ids].min(axis=0) / 16) * 16).astype(int))
        stop = np.minimum(array.shape, (np.ceil((coordinates[ids].max(axis=0) + 2) / 16) * 16).astype(int))
        if int(np.prod(stop-start)) > 8_000_000:
            raise ValueError("QC image cutout exceeds 8 million voxels; inspect trial-field inversion/discontinuity")
        key = (setup, *start.tolist(), *stop.tolist())
        if key not in self.cache:
            crop = array[tuple(slice(int(a), int(b)) for a, b in zip(start, stop))]
            if hasattr(crop, "compute"): crop = crop.compute(scheduler="synchronous")
            crop = np.asarray(crop, np.float32)
            if len(self.cache) >= 12: self.cache.pop(next(iter(self.cache)))
            self.cache[key] = crop
        result[ids] = map_coordinates(self.cache[key], (coordinates[ids] - start).T,
                                      order=1, mode="constant", cval=np.nan, prefilter=False)
        return result


def _ncc(a, b, mask):
    a, b = a[mask].astype(float), b[mask].astype(float)
    if len(a) < 64: return None
    a -= a.mean(); b -= b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 1e-12 else None


def _triptych(a, b):
    finite = np.r_[a[np.isfinite(a)], b[np.isfinite(b)]]
    if not len(finite): return np.zeros((24, 72, 3))
    lo, hi = np.percentile(finite, (1, 99))
    hi = max(hi, lo + 1e-8)
    a = np.nan_to_num(np.clip((a - lo) / (hi - lo), 0, 1))
    b = np.nan_to_num(np.clip((b - lo) / (hi - lo), 0, 1))
    planes = []
    for x, y in ((a[a.shape[0]//2], b[b.shape[0]//2]),
                 (a[:, a.shape[1]//2], b[:, b.shape[1]//2]),
                 (a[:, :, a.shape[2]//2], b[:, :, b.shape[2]//2])):
        planes.append(np.stack((y, x, np.maximum(x, y)), axis=-1))
    height = max(p.shape[0] for p in planes)
    return np.concatenate([np.pad(p, ((0, height-p.shape[0]), (0, 2), (0, 0))) for p in planes], axis=1)


def _boundary_triptych(labels, valid, size):
    labels=labels.reshape((size,)*3);valid=valid.reshape((size,)*3)
    pieces=[]
    for plane,mask in ((labels[size//2],valid[size//2]),(labels[:,size//2],valid[:,size//2]),
                       (labels[:,:,size//2],valid[:,:,size//2])):
        boundary=np.zeros_like(mask)
        boundary[1:] |= (plane[1:]!=plane[:-1]) & mask[1:] & mask[:-1]
        boundary[:,1:] |= (plane[:,1:]!=plane[:,:-1]) & mask[:,1:] & mask[:,:-1]
        pieces.append(np.pad(boundary,((0,0),(0,2))))
    return np.concatenate(pieces,axis=1)


def _image_validation(qc, data, geometry, keys, endpoints, points, setups, current_world,
                      assignment, trials, selected_names, focus_pairs, patch_size, min_coverage):
    sampler = _Sampler(qc, data)
    saved = _Saved(geometry)
    rows, displays, failures = [], {}, []
    coordinates = np.stack(np.meshgrid(*[np.arange(patch_size) - (patch_size-1)/2] * 3, indexing="ij"), axis=-1)
    offsets = coordinates.reshape(-1, 3)[:, ::-1] * np.asarray(qc.downsample_xyz)
    for pair in focus_pairs:
        ids = np.flatnonzero((keys[:, 0] == pair[0]) & (keys[:, 2] == pair[1]))
        origin = "held_out_real_match_neighborhood"
        if not len(ids):
            # Empty overlaps still get image evidence. Find points inside the
            # common saved-placement volume, without inventing landmarks.
            bounds=[]
            for setup in pair:
                size=geometry.sizes[setup]
                corners=np.asarray(list(product(*[(float(axis[0])+1e-6,float(axis[-1])-1e-6)
                                                  for axis in geometry.edges[setup]])))
                world_corners=saved.forward(setup,corners)
                finite=np.isfinite(world_corners).all(axis=1)
                if not finite.any(): break
                bounds.append((world_corners[finite].min(axis=0),world_corners[finite].max(axis=0)))
            if len(bounds)!=2:
                failures.append(dict(pair=list(pair),reason="saved_geometry_unavailable"));continue
            low=np.maximum(bounds[0][0],bounds[1][0]);high=np.minimum(bounds[0][1],bounds[1][1])
            if np.any(high<=low):
                failures.append(dict(pair=list(pair),reason="no_saved_image_overlap"));continue
            candidates=np.asarray(list(product(*[np.linspace(low[d]+.1*(high[d]-low[d]),high[d]-.1*(high[d]-low[d]),5) for d in range(3)])))
            valid=np.ones(len(candidates),bool)
            margin=np.full(len(candidates),np.inf)
            for setup in pair:
                local,mask=_invert(saved,setup,candidates,geometry)
                valid &= mask
                margin=np.minimum(margin,np.min(np.minimum(local,geometry.sizes[setup]-local)/geometry.sizes[setup],axis=1))
            candidates=candidates[valid]
            if not len(candidates):
                failures.append(dict(pair=list(pair),reason="no_invertible_common_image_region"));continue
            # Prefer interior samples, then retain three separated Z positions.
            middle=candidates
            origin="geometric_overlap_without_real_matches"
        else:
            middle = (current_world[endpoints[ids, 0]] + current_world[endpoints[ids, 1]]) / 2
        order = np.argsort(middle[:, 2])
        chosen = np.unique(order[np.linspace(0, len(order)-1, 3).astype(int)])
        for patch_index, chosen_index in enumerate(chosen):
            fold = int(assignment[int(ids[chosen_index])]) if len(ids) else patch_index % max(1,max((max(v.keys(),default=0) for v in trials.values()),default=0)+1)
            world = middle[chosen_index] + offsets
            rendered = {}
            boundary_panels={}
            for name in ["saved_current"] + selected_names:
                model = saved if name == "saved_current" else trials.get(name, {}).get(fold)
                if model is None or (isinstance(model, _Trial) and not model.converged): continue
                try:
                    volumes = []
                    for setup in pair:
                        local, valid = _invert(model, setup, world, geometry)
                        volumes.append(sampler.sample(setup, local, valid).reshape((patch_size,) * 3))
                        if patch_index==len(chosen)//2 and not (isinstance(model,_Trial) and model.basis.family=="nonlinear"):
                            basis=model.basis if isinstance(model,_Trial) else _Basis(geometry,"current_grid")
                            cell=basis.cell(setup,local)
                            shape=tuple(len(a)-1 for a in basis.edges[setup])
                            labels=np.ravel_multi_index(cell.T,shape)
                            boundary=_boundary_triptych(labels,valid,patch_size)
                            boundary_panels[name]=boundary_panels.get(name,np.zeros_like(boundary))|boundary
                    rendered[name] = volumes
                except Exception as exc:
                    failures.append(dict(pair=list(pair), model=name, patch=patch_index,
                                         reason=f"{type(exc).__name__}: {str(exc)[:200]}"))
            baseline = rendered.get("saved_current")
            masks={name:np.isfinite(a)&np.isfinite(b) for name,(a,b) in rendered.items()}
            if baseline is not None:
                for name in masks: masks[name] &= masks["saved_current"]
            active=[name for name in rendered if masks[name].mean()>=min_coverage]
            common=np.zeros((patch_size,)*3,bool)
            while active:
                common=np.logical_and.reduce([masks[name] for name in active])
                if common.mean()>=min_coverage: break
                removable=[name for name in active if name!="saved_current"]
                if not removable: active=[];break
                active.remove(min(removable,key=lambda name:masks[name].sum()))
            for name, (a, b) in rendered.items():
                # All supported candidates use the identical valid voxels.
                # A low-coverage candidate is reported rather than rewarded
                # for removing difficult voxels from the comparison.
                coverage = float(masks[name].mean())
                candidate = _ncc(a, b, common) if name in active else None
                reference = _ncc(*baseline, common) if baseline is not None and name in active else None
                rows.append(dict(setup_a=pair[0], setup_b=pair[1], model=name, patch=patch_index,
                                 fold=fold, patch_source=origin, voxel_coverage=coverage, ncc=candidate,
                                 shared_voxel_coverage=float(common.mean()),
                                 image_support="ok" if name in active else "insufficient_common_voxel_coverage",
                                 reference_ncc_same_voxels=reference,
                                 ncc_gain=None if candidate is None or reference is None else candidate-reference))
                if patch_index == len(chosen)//2:
                    arrows=[]
                    if len(ids):
                        model=saved if name=="saved_current" else trials[name][fold]
                        positions=[]
                        for side,setup in enumerate(pair):
                            local=points[endpoints[int(ids[chosen_index]),side:side+1]]
                            positions.append((model.forward(setup,local)[0]-middle[chosen_index])/np.asarray(qc.downsample_xyz)+(patch_size-1)/2)
                        for panel,(horizontal,vertical) in enumerate(((0,1),(0,2),(1,2))):
                            arrows.append((positions[0][[horizontal,vertical]]+[panel*(patch_size+2),0],
                                           positions[1][[horizontal,vertical]]+[panel*(patch_size+2),0]))
                    displays[(pair, name)] = dict(image=_triptych(a,b),boundary=boundary_panels.get(name),arrows=arrows)
            print(f"Decision image QC {pair[0]}–{pair[1]}: patch {patch_index+1}/{len(chosen)}", flush=True)
    return rows, displays, failures


def _recommend(pair_rows, scores, min_gain, min_fold_fraction, min_image_gain, image_rows,
               error_tolerance, boundary_tolerance, coarser_equivalence):
    result = []
    by_pair = defaultdict(list)
    for row in pair_rows: by_pair[(row["setup_a"], row["setup_b"])].append(row)
    for pair, rows in sorted(by_pair.items()):
        lookup = {r["model"]: r for r in rows}
        base = lookup["saved_current"]
        eligible = [r for r in rows if r["model"] != "saved_current" and r["eligible"]]
        current_grid = [r for r in eligible if r["family"] == "current_grid"]
        tuned = min(current_grid, key=lambda r: r["p90"]) if current_grid else None
        chosen = min(eligible, key=lambda r: r["p90"]) if eligible else None
        split_candidates=[r for r in eligible if r["family"]!="nonlinear"]
        if chosen is not None and chosen["family"]=="nonlinear" and split_candidates:
            best_split=min(split_candidates,key=lambda r:r["p90"])
            if (best_split["p90"]-chosen["p90"])/max(best_split["p90"],1e-12)<min_gain:
                chosen=best_split
        # A complexity change must improve on the best supported tuned-grid
        # candidate, not merely beat the saved in-sample reference.
        if chosen is not None and tuned is not None and chosen["family"] != "current_grid":
            if (tuned["p90"] - chosen["p90"]) / max(tuned["p90"], 1e-12) < min_gain:
                chosen = tuned
        equivalent_coarser=False
        coarse=[r for r in eligible if r["family"]=="coarser"]
        if chosen is not None and coarse:
            simpler=min(coarse,key=lambda r:r["p90"])
            # Equivalent accuracy can justify testing fewer splits even when
            # no candidate has a large gain over an already-good placement.
            if simpler["p90"] <= chosen["p90"] + coarser_equivalence*max(chosen["p90"],1e-6):
                ids=scores[simpler["model"]]["pair_ids"][pair]
                folds=scores[simpler["model"]]["assignment"]
                checks=[]
                for fold in np.unique(folds[ids]):
                    held=ids[folds[ids]==fold]
                    if len(held)>=8:
                        a=_p90(scores[simpler["model"]]["errors"][held])
                        b=_p90(scores[chosen["model"]]["errors"][held])
                        checks.append(a is not None and b is not None and a<=b+coarser_equivalence*max(b,1e-6))
                if len(checks)>=2 and np.mean(checks)>=min_fold_fraction:
                    chosen=simpler;equivalent_coarser=True
        reason, direction = "no_supported_candidate", "insufficient_evidence"
        improvement = None
        if chosen is not None and base["p90"] is not None:
            improvement = (base["p90"] - chosen["p90"]) / max(base["p90"], 1e-12)
            baseline_errors = scores["saved_current"]["errors"]
            candidate_errors = scores[chosen["model"]]["errors"]
            ids = scores[chosen["model"]]["pair_ids"][pair]
            assignment = scores[chosen["model"]]["assignment"]
            wins = []
            for fold in np.unique(assignment[ids]):
                held = ids[assignment[ids] == fold]
                if len(held) >= 8:
                    wins.append(np.percentile(candidate_errors[held], 90) < np.percentile(baseline_errors[held], 90))
            stable = len(wins) >= 2 and np.mean(wins) >= min_fold_fraction
            if equivalent_coarser:
                direction,reason="test_fewer_splits","coarser_accuracy_equivalent_across_spatial_folds"
            elif improvement >= min_gain and stable:
                direction = {"current_grid":"tune_current_grid", "coarser":"test_fewer_splits",
                             "finer_xy":"test_more_xy_splits", "finer_z":"test_more_z_splits",
                             "nonlinear":"test_nonlinear"}[chosen["family"]]
                reason = "held_out_gain_stable_across_spatial_folds"
            else:
                direction, reason = "no_clear_change", "gain_small_or_not_stable_across_folds"
            if chosen["family"] in ("finer_xy","finer_z","nonlinear") and tuned is None:
                direction,reason="insufficient_evidence","no_supported_tuned_current_grid_comparison"
        validated = False
        image_count, image_gain = 0, None
        if chosen is not None:
            image = [r["ncc_gain"] for r in image_rows if (r["setup_a"], r["setup_b"]) == pair
                     and r["model"] == chosen["model"] and r["ncc_gain"] is not None]
            image_count = len(image)
            if image:
                image_gain = float(np.median(image))
                image_threshold = -min_image_gain if equivalent_coarser else min_image_gain
                validated = len(image) >= 2 and image_gain >= image_threshold
                if direction not in ("insufficient_evidence", "no_clear_change") and not validated:
                    direction, reason = "review_image_disagreement", "held_out_match_gain_not_confirmed_by_image_patches"
        adequacy = "not_assessed_without_error_and_boundary_tolerances"
        if error_tolerance is not None and boundary_tolerance is not None:
            jump = base.get("boundary_jump_p90")
            if base["p90"] is None: adequacy = "insufficient_evidence"
            elif base["p90"] > error_tolerance or (jump is not None and jump > boundary_tolerance): adequacy = "outside_configured_tolerance"
            else: adequacy = "match_metrics_within_tolerance_image_review_still_required"
        result.append(dict(setup_a=pair[0], setup_b=pair[1], recommendation=direction,
                           evidence="image_supported_qc_trial" if validated else "provisional_qc_trial",
                           reason=reason, best_candidate=chosen["model"] if chosen else "",
                           current_p90=base["p90"], candidate_p90=chosen["p90"] if chosen else None,
                           relative_gain=improvement, shared_validation_matches=base["shared_matches"],
                           image_patch_count=image_count, median_image_ncc_gain=image_gain,
                           current_adequacy=adequacy))
    return result


def _plot_report(qc, path, models, rows, recommendations, focus_pairs, min_coverage):
    """P90 and grid comparison above full-width, pair-labelled coverage.

    focus_pairs controls image selection only. Every supported overlap uses
    the same gray curve style here, without selected curves or error bars.
    Recommendations are rendered on their own full-list page.
    """
    names = ["saved_current"] + list(models)
    by_pair = defaultdict(dict)
    for row in rows:
        by_pair[(int(row["setup_a"]), int(row["setup_b"]))][row["model"]] = row
    pairs = sorted(by_pair)
    width = max(20., .30 * len(pairs))
    figure = Figure(figsize=(width, 14), dpi=150)
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(
        2, 2, height_ratios=(1., .85),
        left=.065, right=.965, bottom=.19, top=.91,
        hspace=.60, wspace=.26,
    )
    try:
        comparison = figure.add_subplot(grid[0, 0])
        for pair in pairs:
            values = by_pair[pair]
            y = [values[n]["p90"] if n in values and values[n]["eligible"] else np.nan for n in names]
            comparison.plot(range(len(names)), y, "o-", color=".65", alpha=.35, lw=.7, ms=2)
        comparison.set(
            title="Held-out P90 | one gray curve per supported original overlap",
            ylabel="P90 3D error (XML units)",
        )
        comparison.set_xticks(range(len(names)), names, rotation=65, ha="right", fontsize=7)
        comparison.grid(alpha=.2)
        families = ["coarser", "current_grid", "finer_xy", "finer_z", "nonlinear"]
        lambdas = sorted({m["regularization"] for m in models.values()}) or [float("nan")]
        complete = [pair for pair, values in by_pair.items() if all(
            n in values and values[n]["eligible"] for n in names
        )]
        heat = np.full((len(families), len(lambdas)), np.nan)
        for i, family in enumerate(families):
            for j, value in enumerate(lambdas):
                matching = [name for name, m in models.items() if m["family"] == family and m["regularization"] == value]
                if matching and complete:
                    heat[i, j] = np.median([by_pair[p][matching[0]]["p90"] for p in complete])
        axis = figure.add_subplot(grid[0, 1])
        cmap = __import__("matplotlib").colormaps["magma"].copy(); cmap.set_bad("lightgray")
        im = axis.imshow(np.ma.masked_invalid(heat), cmap=cmap, aspect="auto")
        axis.set_yticks(range(len(families)), families)
        axis.set_xticks(range(len(lambdas)), [str(v) for v in lambdas])
        axis.set(xlabel="QC continuity/smoothing penalty (not production lambda)",
                 title=f"Grid × penalty | {len(complete)} overlaps supporting EVERY candidate")
        figure.colorbar(im, ax=axis, label="Median overlap P90 (XML units)")
        if not complete:
            axis.text(.5, .5, "No common all-model cohort.\nUse the per-overlap curves and support CSV.",
                      transform=axis.transAxes, ha="center", va="center", bbox=dict(facecolor="white", alpha=.85))
        axis = figure.add_subplot(grid[1, :])
        x = np.arange(len(pairs))
        for name in names:
            coverage = [by_pair[pair].get(name, {}).get("model_support_fraction", np.nan) for pair in pairs]
            axis.plot(x, coverage, ".-", ms=3, lw=.7, label=name)
        axis.axhline(min_coverage, ls="--", color="black", lw=1, label=f"Minimum support ({min_coverage:.0%})")
        axis.set(
            title="Validation coverage | original overlap pairs",
            xlabel="Original overlap pair (setup A–setup B)",
            ylabel="Supported validation fraction", ylim=(-.02, 1.02),
        )
        axis.set_xticks(x, [f"{a}–{b}" for a, b in pairs], rotation=60, ha="right", fontsize=8)
        axis.set_xlim(-.5, max(.5, len(pairs)-.5))
        axis.grid(axis="y", alpha=.2)
        axis.legend(loc="upper center", bbox_to_anchor=(.5, -.27), fontsize=7, ncol=4, frameon=False)
        figure.suptitle("Alignment decision QC | graph-coupled trial fields; production alignment unchanged", fontsize=15)
        figure.text(.03, .015,
                    "Saved current is an in-sample reference. Trial fields use spatial CV with global endpoint purging. "
                    "Grids start from original PRE transforms.\n"
                    "Gray heatmap cells / missing values = unsupported. Inadequate shared coverage receives no recommendation. "
                    "See alignment_decision_recommendations.png for every pair and alignment_decision_tile_map.png for tile locations.", fontsize=9)
        with qc._open(path, "wb") as stream: figure.savefig(stream, format="png")
    finally:
        figure.clear()


def _plot_recommendations(qc, path, recommendations):
    """One separate page containing every original overlap recommendation."""
    rows = sorted(recommendations, key=lambda r: (int(r["setup_a"]), int(r["setup_b"])))

    def number(value, spec=".2f"):
        if value is None:
            return "—"
        try:
            value = float(value)
        except (TypeError, ValueError):
            return "—"
        return format(value, spec) if np.isfinite(value) else "—"

    def text(value):
        if value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
            return "—"
        return str(value)

    directions = {
        "test_more_xy_splits": "Test more XY splits",
        "test_more_z_splits": "Test more Z splits",
        "test_fewer_splits": "Test fewer splits",
        "tune_current_grid": "Tune current grid",
        "test_nonlinear": "Test nonlinear",
        "no_clear_change": "No clear change",
        "insufficient_evidence": "Insufficient evidence",
        "review_image_disagreement": "Review image disagreement",
    }
    cells = []
    for row in rows:
        gain = row.get("relative_gain")
        gain_text = number(None if gain is None else 100*float(gain), "+.1f")
        if gain_text != "—":
            gain_text += "%"
        candidate = text(row.get("best_candidate"))
        if not candidate:
            candidate = "—"
        evidence = row.get("evidence", "provisional_qc_trial")
        evidence = {"image_supported_qc_trial": "Image-supported", "provisional_qc_trial": "Provisional"}.get(evidence, text(evidence))
        cells.append([
            f"{row['setup_a']}–{row['setup_b']}",
            directions.get(row.get("recommendation"), text(row.get("recommendation"))),
            candidate,
            number(row.get("current_p90")),
            number(row.get("candidate_p90")),
            gain_text,
            number(row.get("shared_validation_matches", 0), ",.0f"),
            number(row.get("image_patch_count", 0), ".0f"),
            evidence,
        ])
    height = max(6., 2.4 + .29*(len(rows)+1))
    figure = Figure(figsize=(22, height), dpi=150)
    FigureCanvasAgg(figure)
    try:
        axis = figure.add_axes([.025, .09, .95, .80])
        axis.set_axis_off()
        if cells:
            table = axis.table(
                cellText=cells,
                colLabels=["Pair", "Recommendation", "Best QC candidate", "Current\nP90", "Candidate\nP90", "P90 gain", "Validation\nn", "Image\npatches", "Evidence"],
                colWidths=[.055,.18,.235,.075,.075,.065,.065,.065,.185],
                cellLoc="left", bbox=[0,0,1,1],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8.8)
            for (row_index, column), cell in table.get_celld().items():
                cell.set_edgecolor("#d8dfe5")
                cell.set_linewidth(.4)
                cell.PAD=.06
                if row_index == 0:
                    cell.set_facecolor("#263e52")
                    cell.set_text_props(color="white", weight="bold", fontsize=9)
                else:
                    cell.set_facecolor("#f2f5f7" if row_index % 2 else "white")
                    cell.set_text_props(color="#293b49")
                if column in (0,7):
                    cell.get_text().set_ha("center")
                elif column in (3,4,5,6):
                    cell.get_text().set_ha("right")
        else:
            axis.text(.5,.5,"No overlap recommendations available",ha="center",va="center",transform=axis.transAxes)
        figure.text(.025,.965,"Alignment decision QC | full recommendation list",fontsize=19,weight="bold",color="#20384c")
        figure.text(.025,.935,f"All {len(rows)} original overlap pairs | setup-ID order | no row selection or pagination",fontsize=11,color="#536879")
        figure.text(.025,.055,"P90 distances use XML coordinate units. Positive gain means lower error. Validation n is the shared held-out match count.",fontsize=9)
        figure.text(.025,.035,"Image patches counts scored patches for the selected candidate. Provisional means image confirmation is absent or incomplete.",fontsize=9)
        figure.text(.025,.015,"Directions are QC hypotheses. Find the numbered tiles in alignment_decision_tile_map.png. Missing values mean unavailable evidence.",fontsize=9,color="#536879")
        with qc._open(path,"wb") as stream:
            figure.savefig(stream,format="png")
    finally:
        figure.clear()


def _plot_tile_map(qc, path, data):
    """Locate original setup IDs using the original PRE XML geometry.

    Project all eight transformed volume corners to XY, so affine rotation,
    shear, and Z-dependent extent are included in each tile footprint.
    Split child IDs and fabricated row/column indices are never used.
    """
    tiles = sorted(data.tiles, key=lambda tile: int(tile.setup))
    figure = Figure(figsize=(13, 10), dpi=160)
    FigureCanvasAgg(figure)
    try:
        axis = figure.add_axes([.10, .13, .85, .75])
        for tile in tiles:
            setup = int(tile.setup)
            size = np.asarray(tile.size_xyz, dtype=float)
            matrix = np.asarray(data.transforms["pre"][setup], dtype=float)
            corners = np.asarray(list(product(*[(0., value) for value in size])))
            projected = np.unique(_apply(corners, matrix)[:, :2], axis=0)
            try:
                footprint = projected[ConvexHull(projected).vertices]
            except QhullError:
                # An edge-on projection still gets its setup label.
                footprint = projected
            axis.fill(footprint[:, 0], footprint[:, 1], facecolor="#c6d8e8",
                      edgecolor="#516b82", alpha=.45, linewidth=1.3)
            center = _apply(size[None, :] / 2, matrix)[0]
            axis.text(center[0], center[1], str(setup), ha="center", va="center",
                      fontsize=16, weight="bold", color="#20384c", zorder=5,
                      bbox=dict(boxstyle="round,pad=.25", facecolor="white",
                                edgecolor="#8da3b6", alpha=.95))
        axis.set_aspect("equal", adjustable="box")
        axis.margins(.05)
        axis.invert_yaxis()
        axis.set(xlabel="PRE-XML X (XML coordinate units)",
                 ylabel="PRE-XML Y (XML coordinate units)")
        axis.ticklabel_format(style="plain", useOffset=False)
        axis.grid(alpha=.15)
        if not tiles:
            axis.text(.5, .5, "No original tiles available", ha="center", va="center", transform=axis.transAxes)
        figure.suptitle("Alignment decision QC | original tile map", fontsize=18, weight="bold", y=.97)
        figure.text(.5, .92, f"{len(tiles)} original tiles | XY projection of PRE XML placement | labels = original setup IDs",
                    ha="center", fontsize=11)
        figure.text(.10, .055, "Read a pair A–B in the report or recommendations, then find tiles A and B here.", fontsize=11)
        figure.text(.10, .025, "Footprints show geometry, not alignment error. Y increases downward. Split children are grouped into their original tile.",
                    fontsize=9, color="#536879")
        with qc._open(path, "wb") as stream:
            figure.savefig(stream, format="png")
    finally:
        figure.clear()


class AlignmentDecisionQCMixin:
    """Shared-data check called by MatchingQC with checks=('decision',)."""

    def _run_alignment_decision_qc(
        self, data, statistics, *, physical,
        regularization=(.05, .5), cv_folds=4, holdout_bins=(8, 8, 8),
        smooth_nodes=(5, 5, 5), base_grid_xyz=None,
        min_train=8, min_validation=16, min_coverage=.5,
        ridge=1e-3, max_iter=500, robust_passes=2,
        max_parameters=60_000, min_relative_gain=.1, min_fold_fraction=.75,
        coarser_equivalence=.03,
        max_relative_stretch=2., boundary_tolerance=None, error_tolerance=None,
        image_validation=True, focus_pairs=None, max_image_pairs=3,
        image_patch_size=24, min_image_coverage=.5, min_image_ncc_gain=.01,
        seed=0,
    ):
        """Fit coupled trial fields and report directions, never production settings.

        The XML defines current/coarser/finer grids. Affine-cell trials are
        continuous only to the extent enforced by their QC penalty; the
        nonlinear trial is a cubic tensor B-spline displacement field.
        Every trial starts from original PRE, including coarsening trials.
        """
        started = time.perf_counter()
        regularization = tuple(float(v) for v in regularization)
        if not regularization or any(not np.isfinite(v) or v <= 0 for v in regularization):
            raise ValueError("regularization must contain positive finite QC penalties")
        for name, value, minimum in (("cv_folds",cv_folds,2),("min_train",min_train,4),
                                      ("min_validation",min_validation,8),("max_iter",max_iter,1),
                                      ("robust_passes",robust_passes,1),("max_parameters",max_parameters,16),
                                      ("image_patch_size",image_patch_size,8),("max_image_pairs",max_image_pairs,1)):
            if not isinstance(value,(int,np.integer)) or isinstance(value,bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if np.asarray(holdout_bins).shape != (3,) or any(int(v) != v or v < 2 for v in holdout_bins):
            raise ValueError("holdout_bins must contain three integers >= 2")
        if np.asarray(smooth_nodes).shape != (3,) or any(int(v) != v or v < 4 for v in smooth_nodes):
            raise ValueError("smooth_nodes must contain three integers >= 4")
        for name, value in (("min_coverage",min_coverage),("min_fold_fraction",min_fold_fraction),
                            ("min_image_coverage",min_image_coverage)):
            if not 0 < value <= 1: raise ValueError(f"{name} must be in (0,1]")
        if not np.isfinite(ridge) or ridge <= 0: raise ValueError("ridge must be positive")
        if max_relative_stretch <= 1 or not np.isfinite(max_relative_stretch):
            raise ValueError("max_relative_stretch must be finite and > 1")
        if not 0 <= min_relative_gain < 1 or not 0 <= min_image_ncc_gain <= 2:
            raise ValueError("Invalid relative gain or NCC gain threshold")
        if not 0<=coarser_equivalence<1: raise ValueError("coarser_equivalence must be in [0,1)")
        for value in (boundary_tolerance, error_tolerance):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError("Error/boundary tolerances must be positive XML-coordinate distances")
        geometry = _geometry(self, data, physical, base_grid_xyz)
        keys = np.asarray(statistics.valid_keys, int).reshape(-1,4)
        pairs = set(getattr(data, "original_overlap_pairs", ()))
        if not pairs:
            pairs = self._original_geometry_overlaps({int(t.setup):t for t in data.tiles}, data.transforms["pre"])
        pairs |= {(int(k[0]),int(k[2])) for k in keys}
        pairs = sorted(pairs)
        if not len(keys):
            rows = [dict(setup_a=a,setup_b=b,recommendation="insufficient_evidence",reason="no_real_matches") for a,b in pairs]
            paths = self._decision_paths()
            pair_rows = [dict(setup_a=a,setup_b=b,model="saved_current",p90=None,
                              eligible=False,model_support_fraction=0.) for a,b in pairs]
            _plot_report(self,paths["report"],{},pair_rows,rows,[],min_coverage)
            _plot_tile_map(self,paths["tile_map"],data)
            _plot_recommendations(self,paths["recommendations_page"],rows)
            return dict(status="insufficient_evidence",reason="no_real_matches",paths=paths,
                        scores=pair_rows,folds=[],image_scores=[],recommendations=rows,
                        counts=dict(original_overlaps=len(pairs),real_matches=0,candidate_models=0))
        vertex_keys = sorted({tuple(v) for k in keys for v in (k[:2],k[2:])})
        vertex_index = {key:i for i,key in enumerate(vertex_keys)}
        setups = np.asarray([key[0] for key in vertex_keys])
        points = np.asarray([data.points[s][i] for s,i in vertex_keys])
        current_world = np.asarray([statistics.global_points["post"][s][i] for s,i in vertex_keys])
        endpoints = np.asarray([(vertex_index[tuple(k[:2])],vertex_index[tuple(k[2:])]) for k in keys])
        baseline_errors = np.linalg.norm(current_world[endpoints[:,0]]-current_world[endpoints[:,1]],axis=1)
        assignment, folds = _spatial_folds(keys,points[endpoints[:,1]],cv_folds,holdout_bins,seed)
        pair_ids = {pair:np.flatnonzero((keys[:,0]==pair[0]) & (keys[:,2]==pair[1])) for pair in pairs}
        hulls = [_hulls(setups,points,endpoints,train,geometry.sizes,min_train) for train,_ in folds]
        print(f"\n=== ALIGNMENT DECISION QC: {len(pairs)} original pairs / {len(keys):,} real matches ===",flush=True)
        grid_shapes = {str(s):[len(a)-1 for a in e] for s,e in geometry.edges.items()}
        print(f"Decision QC: {cv_folds} spatial folds; observed XML grids {sorted(set(tuple(v) for v in grid_shapes.values()))}",flush=True)
        scores = {"saved_current":dict(errors=baseline_errors, assignment=assignment, pair_ids=pair_ids)}
        models, trials, failures, fold_rows = {}, {}, [], []
        saved_quality = _quality(_Saved(geometry),geometry,seed)
        families = ("coarser","current_grid","finer_xy","finer_z","nonlinear")
        for family in families:
            basis = _Basis(geometry,family,tuple(int(v) for v in smooth_nodes))
            if basis.n_parameters > max_parameters:
                failures.append(dict(family=family,reason="parameter_budget_exceeded",parameters=basis.n_parameters))
                continue
            # A non-split input has no meaningful coarser candidate.
            if family=="coarser" and all(all(len(a)==len(b) for a,b in zip(basis.edges[s],geometry.edges[s])) for s in geometry.edges):
                continue
            phi = basis.matrix(setups,points)
            for penalty in regularization:
                name = f"{family}_r{penalty:g}"
                models[name] = dict(family=family,regularization=penalty,parameters_per_coordinate=basis.n_parameters,
                                    grids={str(s):[len(a)-1 for a in basis.edges[s]] for s in basis.edges})
                errors = np.full(len(keys),np.nan); trials[name] = {}; quality_records = []
                for fold,(train,test) in enumerate(folds):
                    tick=time.perf_counter()
                    if not len(train) or not len(test):
                        fold_rows.append(dict(model=name,fold=fold,status="empty_train_or_test",train_matches=len(train),test_matches=len(test)))
                        continue
                    trial = _fit_trial(basis,phi,setups,points,endpoints,train,penalty,min_train,
                                       ridge,max_iter,robust_passes,hulls[fold])
                    trial.quality = _quality(trial,geometry,seed)
                    quality_records.append(trial.quality)
                    trials[name][fold] = trial
                    supported = np.ones(len(test),bool)
                    for side in (0,1):
                        vertices = endpoints[test,side]
                        for setup in geometry.sizes:
                            ids = np.flatnonzero(setups[vertices]==setup)
                            supported[ids] &= trial.supported(setup,points[vertices[ids]])
                    supported &= np.asarray([trial.components[int(setups[a])]==trial.components[int(setups[b])]
                                             for a,b in endpoints[test]])
                    valid_deformation = (not trial.quality["folded"]
                        and trial.quality["minimum_relative_stretch"] is not None
                        and trial.quality["minimum_relative_stretch"] >= 1/max_relative_stretch
                        and trial.quality["maximum_relative_stretch"] <= max_relative_stretch)
                    if boundary_tolerance is not None:
                        jump=trial.quality["boundary_jump_p90"]
                        valid_deformation &= jump is None or jump <= boundary_tolerance
                    if not trial.converged or not valid_deformation: supported[:]=False
                    ids=test[supported]
                    predicted=np.empty((len(ids),2,3))
                    for side in (0,1):
                        vertices=endpoints[ids,side]
                        for setup in geometry.sizes:
                            selected=np.flatnonzero(setups[vertices]==setup)
                            predicted[selected,side]=trial.forward(setup,points[vertices[selected]])
                    errors[ids]=np.linalg.norm(predicted[:,0]-predicted[:,1],axis=1)
                    status="ok" if trial.converged and valid_deformation else ("nonconverged" if not trial.converged else "invalid_deformation")
                    fold_rows.append(dict(model=name,fold=fold,status=status,train_matches=len(train),test_matches=len(test),
                                          supported_test_matches=len(ids),p90=_p90(errors[ids]),seconds=time.perf_counter()-tick,**trial.quality))
                    print(f"Decision {name}: fold {fold+1}/{cv_folds} | {len(ids)}/{len(test)} supported | {status} | {time.perf_counter()-tick:.1f}s",flush=True)
                quality = dict(boundary_jump_p90=max((q["boundary_jump_p90"] or 0 for q in quality_records),default=None),
                               minimum_relative_jacobian=min((q["minimum_relative_jacobian"] for q in quality_records if q["minimum_relative_jacobian"] is not None),default=None),
                               folded=any(q["folded"] for q in quality_records))
                models[name]["quality"]=quality
                scores[name]=dict(errors=errors,assignment=assignment,pair_ids=pair_ids)
        pair_rows=[]
        for pair,ids in pair_ids.items():
            active=[name for name in models if np.isfinite(scores[name]["errors"][ids]).sum() >= max(min_validation,int(np.ceil(min_coverage*len(ids))))]
            common=ids.copy()
            while active:
                common=ids[np.logical_and.reduce([np.isfinite(scores[name]["errors"][ids]) for name in active])]
                if len(common)>=max(min_validation,int(np.ceil(min_coverage*len(ids)))): break
                active.remove(min(active,key=lambda name:int(np.isfinite(scores[name]["errors"][ids]).sum())))
            if not active: common=ids
            for name in ["saved_current"]+list(models):
                reference=name=="saved_current"
                supported=int(np.isfinite(scores[name]["errors"][ids]).sum())
                eligible=(len(common)>=min_validation and (reference or name in active))
                quality=saved_quality if reference else models[name]["quality"]
                fold_values=[]
                if eligible:
                    for fold in range(cv_folds):
                        held=common[assignment[common]==fold]
                        if len(held)>=8:
                            value=_p90(scores[name]["errors"][held])
                            if value is not None: fold_values.append(value)
                pair_rows.append(dict(setup_a=pair[0],setup_b=pair[1],model=name,
                                      family="reference" if reference else models[name]["family"],
                                      regularization=None if reference else models[name]["regularization"],
                                      p90=_p90(scores[name]["errors"][common]) if eligible else None,
                                      total_real_matches=len(ids),supported_matches=supported,
                                      usable_spatial_folds=len(fold_values),
                                      fold_p90_min=min(fold_values) if fold_values else None,
                                      fold_p90_max=max(fold_values) if fold_values else None,
                                      fold_p90_std=float(np.std(fold_values)) if fold_values else None,
                                      model_support_fraction=supported/max(1,len(ids)),shared_matches=len(common),eligible=eligible,
                                      reason="ok" if eligible else ("no_real_matches" if not len(ids) else "insufficient_shared_validation"),
                                      **quality))
            for name in scores:
                scores[name]["pair_ids"][pair]=common
        selected_names=[]
        for family in families:
            names=[name for name,m in models.items() if m["family"]==family]
            cohort=[pair for pair in pairs if all(any(r["model"]==name and r["eligible"] and (r["setup_a"],r["setup_b"])==pair for r in pair_rows) for name in names)] if names else []
            if not cohort: continue
            selected_names.append(min(names,key=lambda name:np.median([r["p90"] for r in pair_rows if r["model"]==name and (r["setup_a"],r["setup_b"]) in cohort])))
        if focus_pairs is None:
            valid=[pair for pair in pairs if len(pair_ids[pair])]
            ordered=sorted(valid,key=lambda pair:_p90(baseline_errors[pair_ids[pair]]) or 0,reverse=True)
            focus=list(dict.fromkeys((ordered[:1]+ordered[len(ordered)//2:len(ordered)//2+1]+[p for p in pairs if not len(pair_ids[p])][:1])))[:max_image_pairs]
        else:
            focus=list(dict.fromkeys(tuple(sorted(map(int,p))) for p in focus_pairs))[:max_image_pairs]
            if any(p not in pair_ids for p in focus): raise ValueError(f"focus_pairs must be original overlap pairs; available: {pairs}")
        preliminary=_recommend(pair_rows,scores,min_relative_gain,min_fold_fraction,min_image_ncc_gain,[],
                               error_tolerance,boundary_tolerance,coarser_equivalence)
        selected_names=list(dict.fromkeys(selected_names+[r["best_candidate"] for r in preliminary
                            if (r["setup_a"],r["setup_b"]) in focus and r["best_candidate"]]))
        image_rows,displays,image_failures=[],{},[]
        if image_validation:
            image_rows,displays,image_failures=_image_validation(self,data,geometry,keys,endpoints,points,setups,current_world,
                assignment,trials,selected_names,focus,image_patch_size,min_image_coverage)
        recommendations=_recommend(pair_rows,scores,min_relative_gain,min_fold_fraction,min_image_ncc_gain,image_rows,
                                    error_tolerance,boundary_tolerance,coarser_equivalence)
        paths=self._decision_paths()
        _plot_report(self,paths["report"],models,pair_rows,recommendations,focus,min_coverage)
        _plot_tile_map(self,paths["tile_map"],data)
        _plot_recommendations(self,paths["recommendations_page"],recommendations)
        supported_candidates=any(r["eligible"] and r["model"]!="saved_current" for r in pair_rows)
        summary=dict(status="complete" if supported_candidates else "insufficient_evidence",
                     evidence_scope="QC-only graph-coupled candidate fits; no production Solver calls",
                     paths=paths,original_grids_xyz=grid_shapes,models=models,focus_pairs=focus,
                     scores=pair_rows,folds=fold_rows,image_scores=image_rows,recommendations=recommendations,
                     crop_coverage=getattr(geometry,"coverage_diagnostics",{}),
                     candidate_selection="same-cohort median validation P90 within each family",
                     counts=dict(original_overlaps=len(pairs),real_matches=len(keys),candidate_models=len(models)),
                     options=dict(cv_folds=cv_folds,regularization=regularization,min_coverage=min_coverage,min_validation=min_validation,
                                  min_relative_gain=min_relative_gain,min_fold_fraction=min_fold_fraction,
                                  coarser_equivalence=coarser_equivalence,
                                  image_validation=image_validation,error_tolerance=error_tolerance,boundary_tolerance=boundary_tolerance,
                                  seed=seed,ridge=ridge,max_iter=max_iter,robust_passes=robust_passes,
                                  smooth_nodes=smooth_nodes,holdout_bins=holdout_bins,max_relative_stretch=max_relative_stretch,
                                  min_image_ncc_gain=min_image_ncc_gain,min_image_coverage=min_image_coverage),
                     failures=failures,image_failures=image_failures,seconds=time.perf_counter()-started,
                     limitations=["QC penalties are not production solver parameter values.",
                                  "Saved current and upstream PRE transforms may already have used the real matches.",
                                  "Model selection uses CV; this is exploratory QC, not an untouched final test set.",
                                  "Unmatched regions and unprobed deformation locations remain unvalidated.",
                                  "Image sampling failure or disabled image checks leaves recommendations provisional."])
        print(f"Decision QC saved: {paths['report']} | {summary['seconds']:.1f}s",flush=True)
        return summary

    def _decision_paths(self):
        return {key:_join_uri(self.output_path,f"alignment_decision_{suffix}") for key,suffix in
                dict(report="report.png",tile_map="tile_map.png",recommendations_page="recommendations.png").items()}
