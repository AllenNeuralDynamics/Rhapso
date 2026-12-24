"""Original-tile overlap QC with Mean, P90, Max, and Matches kept bands.

Place beside matching_qc.py and call:

    from Rhapso.evaluation.overlap_error_grid_qc import run_overlap_error_grid
    result = run_overlap_error_grid(qc)

Import this function at the top of matching_qc.py and call it inside run().
This module does not import the coordinator. No images are loaded or warped.

PRE/POST share a fixed schematic tile grid and one distance color bar. Mean,
P90, and Max use that scale. The Matches kept band shows the number of unique,
finite correspondences used in both panels, with black text on white. Text
follows the strip direction and stays inside its band. Tile centers show only
original setup IDs. Shared junctions stay blank unless a saved pair covers them.

Pairs come from saved matching data, never from geometry alone. Consequently,
disabled diagonal pairs are not invented. An optional expected_pairs argument
can supply an explicit original-setup pair list, including attempted pairs
with no saved matches. Only that list is used when supplied.

Split QC reuses real-match regrouping/deduplication and the actual solved child
positions. Full 3-D individual match distances are pooled per original pair;
child means or percentiles are never averaged. Distances remain in XML units.
Only the PNG is written, using the existing local/S3 output handling. The
schematic layout never uses solved POST positions; equal-size cells preserve
readability. Matching links and approximate PRE ordering establish the grid.
Supply grid_positions={setup: (column, row)} to fix it explicitly across runs.
"""

import itertools
import math
from collections import deque

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.path import Path
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

from .detection_qc import _join_uri
from .matching_qc_common import _apply_transform


METRICS = (("mean", "Mean"), ("p90", "P90"), ("max", "Max"))


def _canonical_pairs(pairs):
    result = set()
    for pair in pairs:
        a, b = map(int, pair)
        if a != b:
            result.add(tuple(sorted((a, b))))
    return result


def _saved_pairs(data, statistics):
    """Retain saved/attempted links, including those with no valid points."""
    pairs = _canonical_pairs(getattr(data, "raw_pairs", {}))
    for a, _, b, _ in itertools.chain(getattr(data, "keys", ()), statistics.valid_keys):
        if int(a) != int(b):
            pairs.add(tuple(sorted((int(a), int(b)))))
    return pairs


def _pair_rows(statistics, selected_pairs):
    """Deduplicate real correspondences; use the same finite set at both stages."""
    pooled = {pair: {"pre": [], "post": []}
              for pair in _canonical_pairs(selected_pairs)}
    seen, invalid = set(), 0
    for key in statistics.valid_keys:
        a, ia, b, ib = map(int, key)
        if a > b:
            a, ia, b, ib = b, ib, a, ia
        if (a, b) not in pooled or (a, ia, b, ib) in seen:
            continue
        seen.add((a, ia, b, ib))
        distances = {}
        for stage in ("pre", "post"):
            points = statistics.global_points[stage]
            distances[stage] = float(np.linalg.norm(
                np.asarray(points[a][ia]) - np.asarray(points[b][ib])
            ))
        if not all(np.isfinite(value) for value in distances.values()):
            invalid += 1
            continue
        for stage, distance in distances.items():
            pooled[(a, b)][stage].append(distance)
    rows = []
    for (a, b), stages in sorted(pooled.items()):
        row = {"setup_a": a, "setup_b": b, "n_matches": len(stages["pre"])}
        for stage, values in stages.items():
            row[f"{stage}_mean"] = float(np.mean(values)) if values else None
            row[f"{stage}_p90"] = float(np.percentile(values, 90)) if values else None
            row[f"{stage}_max"] = float(np.max(values)) if values else None
        rows.append(row)
    return rows, invalid


def _footprints(data, plane):
    dims = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[plane]
    footprints = {}
    for tile in data.tiles:
        size = np.asarray(tile.size_xyz, dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError(f"Invalid size for setup {tile.setup}: {size}")
        corners = np.asarray(list(itertools.product(*[(0., n) for n in size])))
        projected = _apply_transform(corners, data.transforms["pre"][tile.setup])[:, dims]
        if not np.isfinite(projected).all():
            raise ValueError(f"Nonfinite PRE geometry for setup {tile.setup}")
        footprints[int(tile.setup)] = projected[ConvexHull(projected).vertices]
    return footprints


def _schematic_footprints(data, plane, pairs, grid_positions=None):
    """Keep measurements physical, but draw fixed equal-size grid cells."""
    setups = sorted(int(tile.setup) for tile in data.tiles)
    if grid_positions is not None:
        positions = {}
        for setup in setups:
            value = grid_positions.get(setup, grid_positions.get(str(setup)))
            point = np.asarray(value)
            if point.shape != (2,) or point.dtype.kind not in "iu":
                raise ValueError(f"grid_positions needs integer (column, row) for setup {setup}")
            positions[setup] = tuple(map(int, point))
        if len(set(positions.values())) != len(positions):
            raise ValueError("grid_positions must assign each original tile a distinct cell")
    else:
        dims = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[plane]
        tiles = {int(tile.setup): tile for tile in data.tiles}
        # Undo the common PRE orientation/calibration when estimating ordering.
        matrices = [np.asarray(data.transforms["pre"][setup], float) for setup in setups]
        basis = np.median([matrix[:3, :3] for matrix in matrices], axis=0)
        if np.linalg.matrix_rank(basis) < 3:
            basis = matrices[0][:3, :3]
        centers = np.asarray([_apply_transform(
            np.asarray(tiles[setup].size_xyz, float)[None, :] / 2, matrix
        )[0] for setup, matrix in zip(setups, matrices)])
        centers = np.linalg.solve(basis, (centers - centers[0]).T).T
        size = np.median([tiles[setup].size_xyz for setup in setups], axis=0)
        coordinates = {setup: centers[index, list(dims)] / size[list(dims)]
                       for index, setup in enumerate(setups)}

        def levels(axis):
            groups = []
            mapping = {}
            for setup in sorted(setups, key=lambda item: coordinates[item][axis]):
                value = coordinates[setup][axis]
                if not groups or value - groups[-1][0] > .35:
                    groups.append([value])
                mapping[setup] = len(groups) - 1
            return mapping

        columns, rows = levels(0), levels(1)
        rough = {setup: (columns[setup], rows[setup]) for setup in setups}
        adjacency = {setup: [] for setup in setups}
        for a, b in sorted(pairs):
            delta = coordinates[b] - coordinates[a]
            dx, dy = np.abs(delta)
            if max(dx, dy) < 1e-8:
                continue
            step = np.sign(delta).astype(int)
            if dx > 1.5 * dy:
                step[1] = 0
            elif dy > 1.5 * dx:
                step[0] = 0
            adjacency[a].append((b, step))
            adjacency[b].append((a, -step))
        positions, occupied, visited = {}, set(), set()
        for root in sorted(setups, key=lambda setup: (rough[setup][1], rough[setup][0], setup)):
            if root in visited:
                continue
            local, queue, consistent = {root: np.zeros(2, dtype=int)}, deque([root]), True
            while queue:
                setup = queue.popleft()
                for neighbor, step in adjacency[setup]:
                    proposed = local[setup] + step
                    if neighbor in local:
                        consistent &= bool(np.array_equal(local[neighbor], proposed))
                    else:
                        local[neighbor] = proposed
                        queue.append(neighbor)
            visited.update(local)
            if not consistent or len({tuple(point) for point in local.values()}) != len(local):
                local = {setup: np.asarray(rough[setup]) - rough[root] for setup in local}
            component, used = {}, set()
            for setup, point in sorted(local.items()):
                cell = tuple(map(int, point))
                while cell in used:
                    cell = (cell[0] + 1, cell[1])
                used.add(cell)
                component[setup] = cell
            offset = np.asarray(rough[root], dtype=int)
            while any(tuple(np.asarray(cell) + offset) in occupied for cell in component.values()):
                offset[0] += 1
            for setup, cell in component.items():
                positions[setup] = tuple(map(int, np.asarray(cell) + offset))
                occupied.add(positions[setup])
    origin = np.min(list(positions.values()), axis=0)
    positions = {setup: tuple(map(int, np.asarray(cell) - origin))
                 for setup, cell in positions.items()}
    square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    footprints = {setup: square + .8 * np.asarray(cell) for setup, cell in positions.items()}
    return footprints, positions


def _area(polygon):
    if len(polygon) < 3:
        return 0.
    # Translate before the shoelace sum to avoid cancellation at large offsets.
    points = np.asarray(polygon) - polygon[0]
    return .5 * abs(np.sum(points[:, 0] * np.roll(points[:, 1], -1)
                           - points[:, 1] * np.roll(points[:, 0], -1)))


def _clip_halfplane(polygon, normal, offset):
    """Keep points with dot(point, normal) >= offset."""
    if not len(polygon):
        return np.empty((0, 2))
    clipped = []
    previous = polygon[-1]
    previous_side = float(previous @ normal - offset)
    for current in polygon:
        current_side = float(current @ normal - offset)
        if (current_side >= 0) != (previous_side >= 0):
            ratio = previous_side / (previous_side - current_side)
            clipped.append(previous + ratio * (current - previous))
        if current_side >= 0:
            clipped.append(current)
        previous, previous_side = current, current_side
    return np.asarray(clipped, dtype=float).reshape(-1, 2)


def _overlap_polygon(left, right):
    """Intersection of counterclockwise convex projected footprints."""
    polygon = np.asarray(left, dtype=float)
    for start, stop in zip(right, np.roll(right, -1, axis=0)):
        edge = stop - start
        normal = np.array([-edge[1], edge[0]])
        polygon = _clip_halfplane(polygon, normal, float(start @ normal))
        if not len(polygon):
            break
    return polygon


def _strip_geometry(polygon):
    """Long direction, cross-strip direction, readable text angle, corner flag."""
    centered = polygon - polygon.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered)
    corner = values[-1] <= 1.5 * max(values[0], np.finfo(float).eps)
    long = np.array([1., 0.]) if corner else vectors[:, -1]
    if long[0] < -1e-10 or (abs(long[0]) <= 1e-10 and long[1] < 0):
        long = -long
    across = np.array([-long[1], long[0]])
    principal = 0 if abs(across[0]) >= abs(across[1]) else 1
    if across[principal] < 0:
        across = -across
    angle = math.degrees(math.atan2(-long[1], long[0]))
    if angle <= -90 + 1e-8:
        angle += 180
    return long, across, angle, corner


def _metric_bands(polygon, across, *, has_matches):
    coordinates = polygon @ across
    edges = np.linspace(coordinates.min(), coordinates.max(), len(METRICS) + 2)
    if not has_matches:
        edges = edges[[0, -2, -1]]  # Merge the empty distance bands.
    result = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        band = _clip_halfplane(polygon, across, lower)
        result.append(_clip_halfplane(band, -across, -upper))
    return result


def _regions(footprints, rows):
    regions, undrawn = {}, []
    for row in rows:
        pair = row["setup_a"], row["setup_b"]
        polygon = _overlap_polygon(footprints[pair[0]], footprints[pair[1]])
        if _area(polygon) <= 0:
            undrawn.append(pair)
            continue
        long, across, angle, corner = _strip_geometry(polygon)
        regions[pair] = {"polygon": polygon, "long": long, "across": across,
                         "angle": angle, "corner": corner,
                         "bands": _metric_bands(polygon, across, has_matches=row["n_matches"] > 0)}
    return regions, undrawn


def _junctions(regions):
    """Blank shared strip junctions without creating additional pair links."""
    junctions = []
    strips = [region for region in regions.values() if not region["corner"]]
    for left, right in itertools.combinations(strips, 2):
        if abs(left["long"] @ right["long"]) > .8:
            continue
        overlap = _overlap_polygon(left["polygon"], right["polygon"])
        if 0 < _area(overlap) < .8 * min(_area(left["polygon"]), _area(right["polygon"])):
            junctions.append(overlap)
    return junctions


def _fit_labels(figure, labels):
    """Shrink inside the actual band instead of moving into another tile."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    omitted = []
    for text, band, pair, metric in labels:
        path = Path(np.vstack((band, band[0])))
        angle = text.get_rotation()
        radians = math.radians(angle)
        rotation = np.array([[math.cos(radians), -math.sin(radians)],
                             [math.sin(radians), math.cos(radians)]])
        while True:
            text.set_rotation(0)
            bounds = text.get_window_extent(renderer)
            text.set_rotation(angle)
            half = .53 * np.array([bounds.width, bounds.height])
            corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
            anchor = text.axes.transData.transform(text.get_position())
            points = text.axes.transData.inverted().transform(anchor + corners @ rotation.T)
            if path.contains_points(points).all():
                break
            if text.get_fontsize() <= 3.:
                text.set_visible(False)
                omitted.append({"pair": pair, "metric": metric})
                break
            text.set_fontsize(max(3., text.get_fontsize() * .9))
    return omitted


def _draw_grid(footprints, rows, plane, color_max):
    width = max(22., min(42., 16. + 3. * math.sqrt(len(footprints))))
    all_points = np.concatenate(list(footprints.values()))
    span = np.ptp(all_points, axis=0)
    height = max(6., min(32., .5 * width * span[1] / span[0] + 2.5))
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    slots = figure.add_gridspec(1, 3, width_ratios=(1., .025, 1.), wspace=.07)
    left = figure.add_subplot(slots[0, 0])
    right = figure.add_subplot(slots[0, 2], sharex=left, sharey=left)
    color_axis = figure.add_subplot(slots[0, 1])
    cmap, norm = colormaps["turbo"], Normalize(0., color_max)
    regions, undrawn = _regions(footprints, rows)
    junctions = _junctions(regions)
    labels = []
    for column, (axis, stage) in enumerate(zip((left, right), ("pre", "post"))):
        axis.set_title(f"{stage.upper()} SOLVER | 3-D match error", fontsize=13)
        for row in rows:
            pair = row["setup_a"], row["setup_b"]
            if pair not in regions:
                continue
            region = regions[pair]
            distance_metrics = METRICS if row["n_matches"] else (("no_matches", "No matches"),)
            metrics = (*distance_metrics, ("n_matches", "Matches kept"))
            for index, (band, (metric, name)) in enumerate(zip(region["bands"], metrics)):
                if _area(band) <= 0:
                    continue
                if metric == "n_matches":
                    color, ink = "white", "black"
                    label = f"{name} {row['n_matches']:,}"
                elif metric == "no_matches":
                    color, ink = (.87, .87, .87, 1.), "#111111"
                    label = name
                else:
                    value = row[f"{stage}_{metric}"]
                    color = cmap(norm(value))
                    ink = "white" if np.dot(color[:3], [.2126, .7152, .0722]) < .48 else "#111111"
                    label = f"{name} {value:.3g}"
                patch = Polygon(band, closed=True, facecolor=color,
                                edgecolor="white", linewidth=.35,
                                zorder=2.5 if region["corner"] else 1)
                axis.add_patch(patch)
                if region["corner"] and index == 0:
                    label = f"{pair[0]}–{pair[1]} {label}"
                text = axis.text(*band.mean(axis=0), label, ha="center", va="center",
                                 fontsize=6.8, color=ink, rotation=region["angle"],
                                 rotation_mode="anchor", clip_on=True, zorder=4)
                text.set_clip_path(patch)
                labels.append((text, band, pair, metric))
        for junction in junctions:
            axis.add_patch(Polygon(junction, closed=True, facecolor="white",
                                   edgecolor="none", zorder=2))
        for setup, polygon in sorted(footprints.items()):
            closed = np.vstack((polygon, polygon[0]))
            axis.plot(closed[:, 0], closed[:, 1], color="#888888", lw=.65, zorder=3)
            axis.text(*polygon.mean(axis=0), str(setup), ha="center", va="center",
                      fontsize=12, color="#555555", weight="bold", zorder=4)
        padding = .025 * max(span)
        axis.set_xlim(all_points[:, 0].min() - padding, all_points[:, 0].max() + padding)
        axis.set_ylim(all_points[:, 1].max() + padding, all_points[:, 1].min() - padding)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("Column (schematic grid)")
        axis.set_xticks(sorted({float(polygon[:, 0].mean()) for polygon in footprints.values()}))
        axis.set_xticklabels(sorted({int(round((polygon[:, 0].mean() - .5) / .8))
                                     for polygon in footprints.values()}))
        if column == 0:
            axis.set_ylabel("Row (schematic grid)")
            axis.set_yticks(sorted({float(polygon[:, 1].mean()) for polygon in footprints.values()}))
            axis.set_yticklabels(sorted({int(round((polygon[:, 1].mean() - .5) / .8))
                                         for polygon in footprints.values()}))
        else:
            axis.tick_params(labelleft=False)
    figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_axis,
                    label="3-D match distance (XML coordinate units)")
    supported = sum(row["n_matches"] > 0 for row in rows)
    figure.suptitle(
        f"Original-tile overlap errors | {plane.upper()} grid | "
        f"{supported}/{len(rows)} pairs supported\n"
        "Mean, P90 and Max share the distance scale. Matches kept is shown in white.",
        fontsize=13,
    )
    figure.text(.5, .012, "Fixed schematic layout in both panels; values are actual 3-D match errors. "
                "Gray = no valid matches. Pair links come from matching data.",
                ha="center", fontsize=9, color="#666666")
    if not rows:
        left.text(.5, .03, "No saved pair links", transform=left.transAxes, ha="center")
    omitted = _fit_labels(figure, labels)
    figure.set_layout_engine(None)
    grid_box, bar_box = left.get_position(), color_axis.get_position()
    color_axis.set_position([bar_box.x0, grid_box.y0, bar_box.width, grid_box.height])
    figure.overlap_grid_details = {"undrawn_pairs": undrawn, "omitted_labels": omitted,
                                   "regions": regions, "labels": labels}
    return figure


def run_overlap_error_grid(qc, *, plane="xy", color_max=None,
                           output_name="overlap_error_grid", dpi=200,
                           expected_pairs=None, grid_positions=None):
    """Run this report alone; preserve the existing qc constructor and call.

    expected_pairs: optional explicit list of ORIGINAL setup-ID pairs. This
        overrides saved pair selection and can include empty attempted links.
        Without it, raw_pairs/keys supply the links; geometry adds none.
    color_max: positive shared distance limit for the distance metrics in both stages.
        Larger values saturate in color but retain their true numeric labels.
    plane: xy, xz, or yz; numerical errors always use full 3-D coordinates.
    grid_positions: optional {original_setup: (column, row)} for a fixed grid.
        Automatic layout uses matching links and PRE ordering; POST transforms
        change the error values only. Only the PNG is written.
    """
    if plane not in ("xy", "xz", "yz"):
        raise ValueError("plane must be 'xy', 'xz', or 'yz'")
    if not output_name or output_name in (".", "..") or "/" in output_name or "\\" in output_name:
        raise ValueError("output_name must be a nonempty filename stem")
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi must be positive and finite")
    if color_max is not None and (not np.isfinite(color_max) or color_max <= 0):
        raise ValueError("color_max must be positive and finite")
    if str(qc.point_label).startswith("splitPoints"):
        raise ValueError("Use real detections, normally beads or beads_split; not splitPoints")
    physical = qc._load_matching_data()
    data = qc._regroup_split_matching_data(physical) if qc.split else physical
    if not data.tiles:
        raise ValueError("No tiles available for the overlap error grid")
    statistics = qc._calculate_matching_statistics(data)
    selected = (_saved_pairs(data, statistics) if expected_pairs is None
                else _canonical_pairs(expected_pairs))
    setups = {int(tile.setup) for tile in data.tiles}
    unknown = {setup for pair in selected for setup in pair} - setups
    if unknown:
        raise ValueError(f"Pair links refer to unknown original setup IDs: {sorted(unknown)}")
    rows, invalid = _pair_rows(statistics, selected)
    footprints, grid_positions = _schematic_footprints(data, plane, selected, grid_positions)
    geometry = getattr(data, "original_overlap_pairs", None)
    if geometry is None:
        geometry = qc._original_geometry_overlaps(
            {int(tile.setup): tile for tile in data.tiles}, data.transforms["pre"]
        )
    geometry = _canonical_pairs(geometry)
    for row in rows:
        row["geometry_overlap"] = (row["setup_a"], row["setup_b"]) in geometry
    if color_max is None:
        values = [row[f"{stage}_{metric}"] for row in rows
                  for stage in ("pre", "post") for metric, _ in METRICS
                  if row[f"{stage}_{metric}"] is not None]
        color_max = max(values, default=0.) or 1.
    figure = _draw_grid(footprints, rows, plane, float(color_max))
    details = figure.overlap_grid_details
    image_path = _join_uri(qc.output_path, f"{output_name}_{plane}.png")
    try:
        with qc._open(image_path, "wb") as stream:
            figure.savefig(stream, format="png", dpi=dpi)
    finally:
        figure.clear()
    result = {"image_path": image_path, "plane": plane,
              "distance_units": "XML coordinate units", "layout": "fixed schematic",
              "grid_positions": grid_positions,
              "n_pairs": len(rows),
              "n_supported_pairs": sum(row["n_matches"] > 0 for row in rows),
              "n_matches": sum(row["n_matches"] for row in rows),
              "n_nonfinite_matches_excluded": invalid,
              "color_max": float(color_max), "pair_rows": rows,
              "undrawn_pairs": details["undrawn_pairs"],
              "omitted_labels": details["omitted_labels"]}
    print(f"Overlap error grid: {image_path} | "
          f"{result['n_supported_pairs']}/{len(rows)} supported pairs | "
          f"{result['n_matches']:,} real matches", flush=True)
    return result
