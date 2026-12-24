"""Geometry-only deformation grids for rigid, affine, and split alignment QC.

Place beside matching_qc.py:

    from Rhapso.evaluation.deformation_grid_qc import run_deformation_grid
    deformation_result = run_deformation_grid(qc)

Use the same call after every alignment stage. The existing qc.split flag
selects split metadata automatically. Import this function at the top of
matching_qc.py and call it inside run(); this module does not import the coordinator.

Outputs, inside qc.output_path:
    deformation_grid.png              XY/XZ/YZ, PRE and POST

Only the full overview is written by default. No CSV files are written.

Every physical tile/child receives its own regular 3-D lattice and all twelve
box edges. All children are drawn; lines never join or average different child
transforms. PRE is gray. POST overlays the solved, Jacobian-colored lattice on
a faint PRE reference. Thicker black lines mark original outer edges, while
thinner colored lines preserve every child boundary. Projections can overlay
edges at different depths, so use all three views.

The determinant and singular-value stretches describe the incremental world
correction: J = A_post @ inv(A_pre). They exclude initial voxel calibration.
An affine has one constant Jacobian per tile; a split result has one per child.
These quantities do not measure continuity across child boundaries. Existing
crop overlap can already be visible in PRE; compare it with POST.
The shared loader permits an inclusive XML maximum equal to the parent size.
Such edge crops retain their raw offsets and transforms, while their plotted
lattice is clipped to visible parent support [0, original_size].

No image pixels are read or warped, and no fitting/decision QC is called. The
existing MatchingQC metadata loader also loads saved matching data; this module
uses only its physical tiles, split-source bounds, and PRE/POST transforms.
"""

import itertools

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .detection_qc import _join_uri
from .matching_qc_common import _apply_transform


PLANES = (("xy", (0, 1)), ("xz", (0, 2)), ("yz", (1, 2)))


def _positive_integers(values, name):
    array = np.asarray(values)
    if (array.shape != (3,) or array.dtype.kind not in "iu"
            or array.dtype.kind == "b" or np.any(array < 1)):
        raise ValueError(f"{name} must contain three positive integers")
    return array.astype(int)


def _matrix(value, setup, stage):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0., 0., 0., 1.])):
        raise ValueError(f"Invalid {stage.upper()} affine for setup {setup}")
    return matrix


def _box_edges(size):
    """All twelve edges of full voxel support [0, size_xyz]."""
    edges = []
    for varying in range(3):
        fixed = [axis for axis in range(3) if axis != varying]
        for sides in itertools.product((0., 1.), repeat=2):
            edge = np.zeros((2, 3))
            edge[:, fixed] = np.asarray(sides) * size[fixed]
            edge[1, varying] = size[varying]
            edges.append(edge)
    return np.asarray(edges)


def _lattice(size, divisions):
    """Separate straight segments are exact for an affine within each child."""
    levels = [np.linspace(0., size[axis], divisions[axis] + 1) for axis in range(3)]
    lines = []
    for varying in range(3):
        fixed = [axis for axis in range(3) if axis != varying]
        for coordinates in itertools.product(*(levels[axis] for axis in fixed)):
            line = np.zeros((2, 3))
            line[:, fixed] = coordinates
            line[1, varying] = size[varying]
            lines.append(line)
    return np.asarray(lines)


def _transform_lines(lines, matrix):
    return _apply_transform(lines.reshape(-1, 3), matrix).reshape(-1, 2, 3)


def _original_outer_edges(edges, lower, original_size):
    """Keep child edge fragments lying on an original outer BOX edge.

    The two fixed coordinates must both be on original outer faces. POST
    outer fragments stay separate when the solved child placements disagree.
    """
    original = edges + lower
    keep = []
    tolerance = 1e-7 * max(1., float(np.max(original_size)))
    for edge in original:
        constant = np.abs(edge[1] - edge[0]) <= tolerance
        outside = np.isclose(edge[0], 0., atol=tolerance, rtol=0.)
        outside |= np.isclose(edge[0], original_size, atol=tolerance, rtol=0.)
        keep.append(np.count_nonzero(constant & outside) >= 2)
    return np.asarray(keep)


def _prepare(qc, physical, divisions):
    records, originals, rows = [], {}, []
    if not physical.tiles:
        raise ValueError("No physical tiles available for the deformation grid")
    if "pre" not in physical.transforms or "post" not in physical.transforms:
        raise ValueError("Supply physical tile data containing both PRE and POST transforms")
    for tile in physical.tiles:
        setup = int(tile.setup)
        size = np.asarray(tile.size_xyz, dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError(f"Invalid tile size for setup {setup}")
        pre = _matrix(physical.transforms["pre"][setup], setup, "pre")
        post = _matrix(physical.transforms["post"][setup], setup, "post")
        if qc.split:
            if setup not in qc._split_sources:
                raise ValueError(f"Missing original-source metadata for split child {setup}")
            parent, original_size, lower, upper = qc._split_sources[setup]
            parent = int(parent)
            original_size = np.asarray(original_size, dtype=float)
            lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
            if (original_size.shape != (3,) or lower.shape != (3,) or upper.shape != (3,)
                    or not np.isfinite(np.r_[original_size, lower, upper]).all()
                    or np.any(original_size <= 0) or np.any(lower < 0)
                    or np.any(lower >= original_size) or np.any(upper < lower)
                    or np.any(upper > original_size) or not np.allclose(upper - lower + 1, size)):
                raise ValueError(
                    f"Invalid split-source bounds for child {setup}: "
                    f"parent={parent}, original_size={original_size.tolist()}, "
                    f"lower={lower.tolist()}, upper_inclusive={upper.tolist()}, "
                    f"tile_size={size.tolist()}"
                )
            # Keep raw child offsets for transform reconstruction. Only the
            # plotted support is clipped, as in the existing decision QC.
            mesh_size = np.minimum(upper + 1., original_size) - lower
        else:
            parent, original_size, lower = setup, size.copy(), np.zeros(3)
            mesh_size = size.copy()
        to_child = np.eye(4)
        to_child[:3, 3] = -lower
        parent_pre = pre @ to_child
        if parent in originals:
            if (not np.allclose(originals[parent]["pre"], parent_pre, rtol=1e-10, atol=1e-8)
                    or not np.allclose(originals[parent]["size"], original_size)):
                raise ValueError(f"Children of original tile {parent} have inconsistent PRE placement")
        else:
            originals[parent] = {"size": original_size, "pre": parent_pre}
        try:
            jacobian = np.linalg.solve(pre[:3, :3].T, post[:3, :3].T).T
        except np.linalg.LinAlgError as error:
            raise ValueError(f"Singular PRE affine for setup {setup}") from error
        determinant = float(np.linalg.det(jacobian))
        stretch = np.linalg.svd(jacobian, compute_uv=False)
        if not np.isfinite(np.r_[determinant, stretch]).all():
            raise ValueError(f"Nonfinite correction measurements for setup {setup}")
        edges = _box_edges(mesh_size)
        lattice = _lattice(mesh_size, divisions)
        outer = _original_outer_edges(edges, lower, original_size)
        record = {"setup": setup, "original_setup": parent, "jacobian_det": determinant,
                  "pre_mesh": _transform_lines(lattice, pre),
                  "post_mesh": _transform_lines(lattice, post),
                  "pre_edges": _transform_lines(edges, pre),
                  "post_edges": _transform_lines(edges, post), "outer_mask": outer}
        records.append(record)
        row = {"original_setup": parent, "setup": setup, "split": bool(qc.split),
               "jacobian_det": determinant, "orientation_preserved": determinant > 0,
               "stretch_min": float(stretch[-1]), "stretch_mid": float(stretch[1]),
               "stretch_max": float(stretch[0]),
               "stretch_ratio": float(stretch[0] / stretch[-1]) if stretch[-1] > 0 else None,
               "source_bounds_clipped": bool(np.any(mesh_size < size))}
        for axis, name in enumerate("xyz"):
            row[f"source_lower_{name}"] = float(lower[axis])
            row[f"source_upper_exclusive_{name}"] = float(lower[axis] + size[axis])
            row[f"visible_source_upper_exclusive_{name}"] = float(lower[axis] + mesh_size[axis])
        rows.append(row)
    for value in originals.values():
        value["pre_edges"] = _transform_lines(_box_edges(value["size"]), value["pre"])
    return records, originals, rows


def _color_scale(records, jacobian_limits):
    values = np.asarray([record["jacobian_det"] for record in records])
    if jacobian_limits is None:
        difference = max(.05, float(np.max(np.abs(values - 1.))))
        lower, upper = 1. - difference, 1. + difference
    else:
        if len(jacobian_limits) != 2:
            raise ValueError("jacobian_limits must be (lower, upper), with lower < 1 < upper")
        lower, upper = map(float, jacobian_limits)
        if not np.isfinite([lower, upper]).all() or not lower < 1. < upper:
            raise ValueError("jacobian_limits must be finite and satisfy lower < 1 < upper")
    cmap = LinearSegmentedColormap.from_list(
        "relative_jacobian", [(0., "#2563eb"), (.5, "#555555"), (1., "#dc2626")]
    )
    return cmap, TwoSlopeNorm(vmin=lower, vcenter=1., vmax=upper)


def _add_lines(axis, lines, dims, **style):
    if len(lines):
        axis.add_collection(LineCollection(lines[:, :, dims], rasterized=True, **style))


def _draw(records, originals, cmap, norm, title, overlay_pre, label_children):
    figure = Figure(figsize=(20, 15), layout="constrained")
    figure.get_layout_engine().set(rect=(0., .065, 1., .935))
    FigureCanvasAgg(figure)
    slots = figure.add_gridspec(3, 3, width_ratios=(1., .025, 1.), wspace=.07)
    color_axis = figure.add_subplot(slots[:, 1])
    for row_index, (plane, dims) in enumerate(PLANES):
        bounds = np.concatenate([record[stage + "_edges"].reshape(-1, 3)[:, dims]
                                 for record in records for stage in ("pre", "post")])
        lower, upper = bounds.min(axis=0), bounds.max(axis=0)
        padding = .04 * max(1., float(np.max(upper - lower)))
        for column, stage in enumerate(("pre", "post")):
            axis = figure.add_subplot(slots[row_index, 0 if column == 0 else 2])
            for record in records:
                if stage == "post" and overlay_pre:
                    _add_lines(axis, record["pre_mesh"], dims, colors="#bbbbbb",
                               linewidths=.3, alpha=.35, zorder=1)
                color = "#aaaaaa" if stage == "pre" else cmap(norm(record["jacobian_det"]))
                _add_lines(axis, record[stage + "_mesh"], dims, colors=[color],
                           linewidths=.35, alpha=.65, zorder=2)
                _add_lines(axis, record[stage + "_edges"], dims,
                           colors="#666666" if stage == "pre" else [color],
                           linewidths=.75, alpha=.9, zorder=3,
                           linestyles="dashed" if stage == "post" and record["jacobian_det"] <= 0 else "solid")
                if stage == "post":
                    _add_lines(axis, record["post_edges"][record["outer_mask"]], dims,
                               colors="#111111", linewidths=1.25, alpha=.9, zorder=4)
                if label_children:
                    center = record[stage + "_edges"].reshape(-1, 3).mean(axis=0)
                    axis.text(*center[list(dims)], str(record["setup"]), fontsize=5,
                              color="#333333", ha="center", va="center", zorder=5)
            for parent, original in sorted(originals.items()):
                if stage == "pre":
                    _add_lines(axis, original["pre_edges"], dims, colors="#111111",
                               linewidths=1.25, alpha=.9, zorder=4)
                    center = original["pre_edges"].reshape(-1, 3).mean(axis=0)
                else:
                    children = [record for record in records if record["original_setup"] == parent]
                    points = np.concatenate([record["post_edges"].reshape(-1, 3) for record in children])
                    center = (points.min(axis=0) + points.max(axis=0)) / 2
                axis.text(*center[list(dims)], str(parent), fontsize=8, weight="bold",
                          color="#111111", ha="center", va="center", zorder=6,
                          bbox={"facecolor": "white", "edgecolor": "none", "alpha": .65, "pad": 1})
            axis.set_xlim(lower[0] - padding, upper[0] + padding)
            axis.set_ylim(upper[1] + padding, lower[1] - padding)
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(f"{stage.upper()} SOLVER | {plane.upper()}", fontsize=12)
            axis.set_xlabel(f"{plane[0].upper()} (XML coordinate units)")
            axis.set_ylabel(f"{plane[1].upper()} (XML coordinate units)")
    figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_axis,
                    label="PRE-to-POST Jacobian determinant | 1 = volume preserved")
    figure.suptitle(title + f"\n{len(originals)} original tiles | {len(records)} physical tiles/children",
                    fontsize=15)
    handles = [Line2D([], [], color="#aaaaaa", lw=.8, label="PRE reference mesh"),
               Line2D([], [], color="#555555", lw=.9, label="POST mesh / child boundaries (Jacobian color)"),
               Line2D([], [], color="#111111", lw=1.5, label="Original outer edges")]
    figure.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(.5, .022), fontsize=9)
    figure.text(.5, .008, "All child boundaries are drawn separately. PRE/POST share limits in each plane. "
                "Dashed child edges: determinant <= 0. Projected depth layers may overlap.",
                ha="center", fontsize=8, color="#555555")
    return figure


def _save_figure(qc, path, figure, dpi):
    try:
        with qc._open(path, "wb") as stream:
            figure.savefig(stream, format="png", dpi=dpi)
    finally:
        figure.clear()


def run_deformation_grid(qc, *, grid_divisions_xyz=(3, 3, 3),
                         per_original=False, overlay_pre=True, label_children=False,
                         jacobian_limits=None, output_name="deformation_grid", dpi=180,
                         physical=None):
    """Run for ANY alignment stage on an existing MatchingQC instance.

    grid_divisions_xyz: lattice cell counts per physical tile/child.
    per_original: opt-in detailed tile pages; disabled by default.
    overlay_pre: show a faint unchanged PRE mesh behind each POST view.
    label_children: optional physical setup labels; defaults off to avoid clutter.
    jacobian_limits: optional shared (lower, upper), with lower < 1 < upper.
        Out-of-range colors saturate; returned measurement values remain unchanged.
    physical: optional already-loaded PHYSICAL matching data, before split
        regrouping. Otherwise the existing metadata loader is called once.
    """
    divisions = _positive_integers(grid_divisions_xyz, "grid_divisions_xyz")
    if not output_name or output_name in (".", "..") or "/" in output_name or "\\" in output_name:
        raise ValueError("output_name must be a nonempty filename stem")
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi must be positive and finite")
    if physical is None:
        physical = qc._load_matching_data()
    records, originals, rows = _prepare(qc, physical, divisions)
    cmap, norm = _color_scale(records, jacobian_limits)
    stage = "split" if qc.split else str(qc.match_type)
    title = f"{stage.upper()} deformation grid | actual tile transforms"
    overview_path = _join_uri(qc.output_path, output_name + ".png")
    _save_figure(qc, overview_path,
                 _draw(records, originals, cmap, norm, title, overlay_pre, False), dpi)
    tile_paths = {}
    if per_original:
        for parent in sorted(originals):
            selected = [record for record in records if record["original_setup"] == parent]
            path = _join_uri(qc.output_path, f"{output_name}_tile_{parent}.png")
            _save_figure(qc, path,
                         _draw(selected, {parent: originals[parent]}, cmap, norm,
                               title + f" | original tile {parent}", overlay_pre, label_children), dpi)
            tile_paths[parent] = path
    values = [row["jacobian_det"] for row in rows]
    result = {"overview_path": overview_path,
              "tile_paths": tile_paths, "n_original_tiles": len(originals),
              "n_physical_tiles": len(records), "split": bool(qc.split),
              "grid_divisions_xyz": divisions.tolist(),
              "jacobian_limits": [float(norm.vmin), float(norm.vmax)],
              "jacobian_min": min(values), "jacobian_max": max(values),
              "n_nonpositive_jacobians": sum(value <= 0 for value in values),
              "n_clipped_source_bounds": sum(row["source_bounds_clipped"] for row in rows),
              "distance_units": "XML coordinate units", "measurements": rows}
    print(f"Deformation grid: {overview_path} | {len(originals)} original tiles | "
          f"{len(records)} physical tiles/children | "
          f"Jacobian range {min(values):.4g}–{max(values):.4g}", flush=True)
    return result
