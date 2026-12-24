"""PRE/POST mosaics with original-tile outlines and real-match overlays."""

import itertools
from copy import copy
from scipy.spatial import ConvexHull, QhullError
import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from Rhapso.evaluation.detection_qc import _join_uri
from .matching_qc_common import _apply_transform
from .matching_qc_common import MatchingImages

class MatchingMosaicQCMixin:
    """Display solved split images using original tile IDs and outer bounds."""

    def _figure(self, mosaics, clouds, links, match_count, distances, tiles, transforms, origin,
                *, original_footprints=None):
        valid_count = len(links["pre"][0])
        limit = (
            valid_count if self.max_plot_links is None
            else min(valid_count, self.max_plot_links)
        )
        keep = (
            np.linspace(0, valid_count - 1, limit, dtype=np.int64)
            if limit else np.empty(0, dtype=int)
        )

        figure = Figure(figsize=(20, 12))
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2)

        # Saturated setup colors; no gray entries.
        colors = colormaps["hsv"]

        for row, plane in enumerate(("xy", "xz")):
            dims = [0, 1] if plane == "xy" else [0, 2]
            lo, hi = self._display_range(
                [mosaics[stage][plane] for stage in ("pre", "post")]
            )

            for column, stage in enumerate(("pre", "post")):
                axis = axes[row, column]
                raw = mosaics[stage][plane]
                image = np.where(
                    np.isfinite(raw),
                    np.clip((raw - lo) / (hi - lo), 0, 1), 0,
                )

                # Grayscale anatomy background; setup colors are drawn over it.
                axis.imshow(
                    image, cmap="gray", origin="upper",
                    interpolation="nearest", vmin=0, vmax=1,
                )

                label = "PRE SOLVER" if stage == "pre" else "POST SOLVER"
                stats = self._distance_summary(distances[stage])
                median = (
                    "n/a" if stats["median"] is None
                    else f"{stats['median']:.3f}"
                )
                axis.set_title(
                    f"{label} {plane.upper()} | "
                    f"3-D match median={median} XML units"
                )

                if limit:
                    a, b = links[stage]
                    segments = np.stack(
                        [a[keep][:, dims], b[keep][:, dims]], axis=1
                    )
                    axis.add_collection(LineCollection(
                        segments, colors="#ffff00", linewidths=.4,
                        alpha=.3, rasterized=True,
                    ))

                for index, (setup, points) in enumerate(clouds[stage]):
                    if len(points):
                        axis.scatter(
                            points[:, dims[0]], points[:, dims[1]], s=3,
                            facecolors="none",
                            edgecolors=colors((index % 12) / 12),
                            linewidths=.5, alpha=.65, rasterized=True,
                            label=f"setup {setup}",
                        )

                # Draw every view's projected footprint, including unmatched views.
                for index, tile in enumerate(tiles):
                    if original_footprints is None:
                        corners = np.asarray(list(itertools.product(
                            *[(0, float(size - 1)) for size in tile.size_xyz]
                        )))
                        projected = (
                            _apply_transform(corners, transforms[stage][tile.setup])
                            / self.downsample_xyz - origin
                        )[:, dims]
                    else:
                        projected = original_footprints[stage][tile.setup][:, dims]

                    try:
                        vertices = ConvexHull(projected).vertices
                    except QhullError:
                        continue

                    outline = projected[np.r_[vertices, vertices[0]]]
                    axis.plot(
                        outline[:, 0], outline[:, 1],
                        color=colors((index % 12) / 12),
                        linewidth=.55, alpha=.7, rasterized=True,
                    )
                    if original_footprints is not None and plane == "xy":
                        center = (projected.min(axis=0) + projected.max(axis=0)) / 2
                        axis.text(
                            *center, str(tile.setup), color="white", fontsize=8,
                            ha="center", va="center", zorder=6,
                            bbox=dict(facecolor="black", edgecolor="none", alpha=.55, pad=1.5),
                        )

                if (
                    len(clouds[stage]) <= 12
                    and any(len(points) for _, points in clouds[stage])
                ):
                    axis.legend(
                        loc="upper right", fontsize=7, markerscale=3
                    )

                if original_footprints is None:
                    axis.set_xlim(-.5, image.shape[1] - .5)
                    axis.set_ylim(image.shape[0] - .5, -.5)
                else:
                    # Include complete original PRE bounds even when split
                    # crops trim the image canvas at the outer tile edges.
                    all_bounds = np.concatenate([
                        xyz[:, dims] for values in original_footprints.values()
                        for xyz in values.values()
                    ], axis=0)
                    lower, upper = all_bounds.min(axis=0), all_bounds.max(axis=0)
                    axis.set_xlim(min(-.5, lower[0]-.5), max(image.shape[1]-.5, upper[0]+.5))
                    axis.set_ylim(max(image.shape[0]-.5, upper[1]+.5), min(-.5, lower[1]-.5))
                axis.axis("off")

        round_name = self.match_type.upper()
        if self.split and not round_name.startswith("SPLIT"):
            round_name = "SPLIT " + round_name
        figure.suptitle(
            f"{round_name} "
            "PRE / POST SOLVER QC | same matches, extent, colors, and intensity scale | "
            f"saved matches={match_count:,} | "
            f"links shown={limit:,}/{valid_count:,} valid matches"
        )
        if original_footprints is not None:
            figure.text(
                .5, .015,
                "Original setup IDs and outer footprints only; no split grid. "
                "POST footprints envelop the transformed child crops. Real between-original matches only.\n"
                f"Overview image sampling XYZ: {tuple(np.asarray(self.downsample_xyz).tolist())}; match errors remain in XML units.",
                ha="center", fontsize=8,
            )
        figure.tight_layout(rect=(0, .035 if original_footprints is not None else 0, 1, .95))

        path = _join_uri(self.output_path, "matching_mosaic.png")

        with self._open(path, "wb") as file:
            figure.savefig(file, format="png", dpi=200, bbox_inches="tight")

        figure.clear()
        return path, limit

    def _original_mosaic_footprints(self, physical, data, origin):
        """Original PRE bounds and POST envelopes of their solved child crops.

        Coordinates use the same downsampled canvas as the image mosaics.
        A piecewise POST placement is never replaced by one parent affine.
        """
        footprints = {"pre": {}, "post": {}}
        for tile in data.tiles:
            corners = np.asarray(list(itertools.product(
                *[(0., float(size - 1)) for size in tile.size_xyz]
            )))
            footprints["pre"][tile.setup] = (
                _apply_transform(corners, data.transforms["pre"][tile.setup])
                / self.downsample_xyz - origin
            )
        child_corners = {}
        for tile in physical.tiles:
            old = int(self._split_sources[tile.setup][0])
            corners = np.asarray(list(itertools.product(
                *[(0., float(size - 1)) for size in tile.size_xyz]
            )))
            child_corners.setdefault(old, []).append(
                _apply_transform(corners, physical.transforms["post"][tile.setup])
                / self.downsample_xyz - origin
            )
        for setup in footprints["pre"]:
            footprints["post"][setup] = np.concatenate(child_corners[setup], axis=0)
        return footprints

    def _save_original_tile_mosaic(self, data, statistics, images, footprints):
        """Use the ordinary 2×2 overview for a regrouped split alignment."""
        plotter = copy(self)
        plotter.downsample_xyz = getattr(images,"downsample_xyz",self.downsample_xyz)
        return plotter._figure(
            images.mosaics, images.clouds, images.links, len(data.keys),
            statistics.distances, data.tiles, data.transforms, images.origin,
            original_footprints=footprints,
        )

    def _split_match_mosaic(
        self, tiles, transforms, mosaics, origin, links, pair_indices, *,
        pair_rows=None, split_layers=None, quality=False,
    ):
        """Draw all saved split matches, including internal and cross-Z pairs."""
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch, Rectangle
        from matplotlib import patheffects

        if pair_indices is None or links is None:
            raise ValueError(
                "Split mosaics require links and pair_indices from run()"
            )

        by_setup = {tile.setup: tile for tile in tiles}
        original = {
            setup: self._split_sources[setup][0]
            for setup in by_setup
        }

        count = len(links["pre"][0])
        endpoints = np.full((count, 2), -1, dtype=np.int64)
        covered = np.zeros(count, dtype=bool)
        pairs = {}

        for (a, b), indices in pair_indices.items():
            ids = np.asarray(indices, dtype=np.int64)

            if a not in by_setup or b not in by_setup:
                raise ValueError(
                    f"Unknown split setup in pair {a}–{b}"
                )

            if (
                ids.ndim != 1
                or np.any(ids < 0)
                or np.any(ids >= count)
            ):
                raise ValueError(
                    f"Invalid match indices for pair {a}–{b}"
                )

            if (
                len(np.unique(ids)) != len(ids)
                or covered[ids].any()
            ):
                raise ValueError(
                    "Each saved match must belong to exactly one pair"
                )

            covered[ids] = True
            endpoints[ids] = (a, b)
            pairs[tuple(sorted((a, b)))] = ids

        if not covered.all():
            raise ValueError(
                "pair_indices does not cover every valid saved match"
            )

        for stage in ("pre", "post"):
            if any(
                np.asarray(points).shape != (count, 3)
                for points in links[stage]
            ):
                raise ValueError(
                    "PRE/POST links must be matching N×3 endpoint arrays"
                )

            if not all(
                np.isfinite(points).all()
                for points in links[stage]
            ):
                raise ValueError(
                    "Split mosaics require finite saved match coordinates"
                )

        internal = np.zeros(count, dtype=bool)
        cross_z = np.zeros(count, dtype=bool)

        for (a, b), ids in pairs.items():
            internal[ids] = original[a] == original[b]
            cross_z[ids] = (
                self._split_sources[a][2][2]
                != self._split_sources[b][2][2]
            )

        lookup = {
            tuple(sorted((
                int(row["setup_a"]),
                int(row["setup_b"]),
            ))): row
            for row in (pair_rows or [])
        }

        placed = {}

        for stage in ("pre", "post"):
            placed[stage] = {}

            for tile in tiles:
                corners = np.asarray(
                    list(itertools.product(
                        *[
                            (0.0, float(size - 1))
                            for size in tile.size_xyz
                        ]
                    ))
                )

                xyz = _apply_transform(
                    corners,
                    transforms[stage][tile.setup],
                )
                xyz = xyz / self.downsample_xyz - origin

                placed[stage][tile.setup] = (
                    xyz,
                    xyz.min(axis=0),
                    xyz.max(axis=0),
                )

        frames = []

        if quality:
            if not split_layers:
                raise ValueError(
                    "Split quality mosaic requires split_layers from run()"
                )

            for z_start, layer in sorted(split_layers.items()):
                frames.append(dict(
                    plane="xy",
                    setups=tuple(layer["setups"]),
                    images=layer["images"],
                    extent=layer["extent_yx"],
                    title=f"Split crop Z start {z_start} · XY",
                ))

        else:
            frames.append(dict(
                plane="xy",
                setups=tuple(by_setup),
                images={
                    stage: mosaics[stage]["xy"]
                    for stage in ("pre", "post")
                },
                extent=None,
                title="All split layers · XY projection",
            ))

        # Includes every saved pair, including pairs crossing Z-split layers.
        frames.append(dict(
            plane="xz",
            setups=tuple(by_setup),
            images={
                stage: mosaics[stage]["xz"]
                for stage in ("pre", "post")
            },
            extent=None,
            title=(
                "All split layers · XZ projection · stretched display"
            ),
        ))

        width = 24 if quality else 20
        height = (
            min(48.0, 2.0 + 4.8 * len(frames))
            if quality else 12.0
        )
        budget = getattr(
            self, "max_canvas_pixels", 100_000_000
        )
        dpi = max(
            1,
            min(
                200,
                int(np.sqrt(budget / (width * height))),
            ),
        )

        figure = Figure(
            figsize=(width, height),
            dpi=dpi,
        )
        FigureCanvasAgg(figure)

        path = _join_uri(
            self.output_path,
            (
                "matching_overlap_quality_pre_post_xy.png"
                if quality
                else "matching_mosaic.png"
            ),
        )

        colors = ("#00e5ff", "#ff4fe1")
        halo = [
            patheffects.withStroke(
                linewidth=1.5,
                foreground="black",
            )
        ]

        try:
            axes = figure.subplots(
                len(frames),
                2,
                squeeze=False,
            )

            for row_number, frame in enumerate(frames):
                plane = frame["plane"]
                dims = [0, 1] if plane == "xy" else [0, 2]
                setups = frame["setups"]

                eligible = (
                    np.isin(endpoints[:, 0], setups)
                    & np.isin(endpoints[:, 1], setups)
                )

                lo_intensity, hi_intensity = self._display_range(
                    [
                        frame["images"][stage]
                        for stage in ("pre", "post")
                    ]
                )

                for column, stage in enumerate(("pre", "post")):
                    axis = axes[row_number, column]
                    image = frame["images"][stage]

                    image = np.where(
                        np.isfinite(image),
                        np.clip(
                            (image - lo_intensity)
                            / (hi_intensity - lo_intensity),
                            0,
                            1,
                        ),
                        0,
                    )

                    if frame["extent"] is None:
                        y0, y1 = 0, image.shape[0]
                        x0, x1 = 0, image.shape[1]
                    else:
                        y0, y1, x0, x1 = frame["extent"]

                    axis.imshow(
                        image,
                        cmap="gray",
                        origin="upper",
                        interpolation="nearest",
                        extent=(
                            x0 - 0.5,
                            x1 - 0.5,
                            y1 - 0.5,
                            y0 - 0.5,
                        ),
                        vmin=0,
                        vmax=1,
                        zorder=0,
                    )

                    labels = []
                    boxes = {
                        setup: placed[stage][setup][1:]
                        for setup in setups
                    }

                    # Keep quality shading in the per-Z XY views.
                    # Geometry determines regions; saved pairs determine points.
                    if quality and plane == "xy":
                        typical = np.median(
                            [
                                hi - lo
                                for lo, hi in boxes.values()
                            ],
                            axis=0,
                        )
                        gap = 0.015 * max(
                            1.0,
                            min(typical[:2]),
                        )

                        ordered = sorted(
                            boxes,
                            key=lambda setup: boxes[setup][0][0],
                        )

                        for i, a in enumerate(ordered):
                            alo, ahi = boxes[a]

                            for b in ordered[i + 1:]:
                                blo, bhi = boxes[b]

                                if blo[0] >= ahi[0]:
                                    break

                                lower = np.maximum(alo, blo)
                                upper = np.minimum(ahi, bhi)

                                if np.any(upper <= lower):
                                    continue

                                key = tuple(sorted((a, b)))
                                saved = pairs.get(key, ())
                                stats = lookup.get(key, {})

                                mean = stats.get(
                                    f"{stage}_mean_xml_units"
                                )
                                p90 = stats.get(
                                    f"{stage}_p90_xml_units"
                                )

                                color = self._overlap_quality_color(
                                    mean,
                                    p90,
                                    len(saved),
                                )

                                if stage == "post":
                                    before = stats.get(
                                        "pre_mean_xml_units"
                                    )

                                    if (
                                        before is not None
                                        and mean is not None
                                        and mean > before
                                    ):
                                        color = "#ff8888"

                                axis.add_patch(Rectangle(
                                    lower[:2],
                                    upper[0] - lower[0],
                                    upper[1] - lower[1],
                                    facecolor=color,
                                    edgecolor="none",
                                    alpha=0.25,
                                    zorder=1,
                                ))

                                # Keep N visible even for tiny intersections.
                                text = f"N {len(saved):,}"
                                small = np.all(
                                    (upper - lower)[:2]
                                    < 0.25 * typical[:2]
                                )

                                if (
                                    not small
                                    and mean is not None
                                    and p90 is not None
                                ):
                                    text += (
                                        f"\nMean {mean:.2f}"
                                        f" | P90 {p90:.2f}"
                                    )

                                center = (lower + upper) / 2
                                separation = (
                                    blo + bhi - alo - ahi
                                ) / 2
                                vertical = (
                                    abs(separation[0])
                                    > abs(separation[1])
                                )

                                position = (
                                    (lower[0] - gap, center[1])
                                    if vertical
                                    else (center[0], lower[1] - gap)
                                )

                                labels.append(
                                    (position, text, vertical)
                                )

                    # Projected split footprints.
                    for setup in setups:
                        xyz, lower, upper = placed[stage][setup]
                        projected = xyz[:, dims]

                        try:
                            vertices = ConvexHull(projected).vertices
                            outline = projected[
                                np.r_[vertices, vertices[0]]
                            ]

                            axis.plot(
                                outline[:, 0],
                                outline[:, 1],
                                color="white",
                                linewidth=0.45,
                                alpha=0.55,
                                zorder=2,
                            )

                        except QhullError:
                            continue

                        if plane == "xy":
                            center = (lower + upper) / 2

                            axis.text(
                                center[0],
                                center[1],
                                f"S{setup}",
                                color="white",
                                fontsize=(
                                    5 if len(setups) > 100 else 7
                                ),
                                ha="center",
                                va="center",
                                path_effects=halo,
                                zorder=5,
                            )

                    # Draw every eligible saved pair without sampling.
                    # Do not filter endpoints by the geometric overlap box:
                    # misplaced matches must remain visible for QC.
                    a_points, b_points = links[stage]

                    for is_internal, color in (
                        (True, colors[0]),
                        (False, colors[1]),
                    ):
                        ids = np.flatnonzero(
                            eligible & (internal == is_internal)
                        )

                        if not len(ids):
                            continue

                        a_xy = np.asarray(a_points)[ids][:, dims]
                        b_xy = np.asarray(b_points)[ids][:, dims]

                        axis.add_collection(LineCollection(
                            np.stack(
                                [a_xy, b_xy],
                                axis=1,
                            ),
                            colors=color,
                            linewidths=0.45,
                            alpha=0.65,
                            rasterized=True,
                            zorder=3,
                        ))

                        endpoints_xy = np.concatenate(
                            [a_xy, b_xy],
                            axis=0,
                        )

                        axis.scatter(
                            endpoints_xy[:, 0],
                            endpoints_xy[:, 1],
                            s=6,
                            facecolors="none",
                            edgecolors=color,
                            linewidths=0.5,
                            alpha=0.9,
                            rasterized=True,
                            zorder=4,
                        )

                    for position, text, vertical in labels:
                        axis.text(
                            *position,
                            text,
                            rotation=90 if vertical else 0,
                            rotation_mode="anchor",
                            ha="center",
                            va="bottom",
                            fontsize=5,
                            color="white",
                            path_effects=halo,
                            zorder=6,
                        )

                    internal_count = int(
                        (eligible & internal).sum()
                    )
                    external_count = int(
                        (eligible & ~internal).sum()
                    )
                    cross_count = int(
                        (eligible & cross_z).sum()
                    )

                    axis.set_title(
                        f"{frame['title']} | {stage.upper()}\n"
                        f"Within original: {internal_count:,}"
                        f" · Between originals: {external_count:,}"
                        + (
                            f" · Cross-Z: {cross_count:,}"
                            if plane == "xz" else ""
                        ),
                        fontsize=10,
                    )

                    axis.set_xlim(x0 - 0.5, x1 - 0.5)
                    axis.set_ylim(y1 - 0.5, y0 - 0.5)

                    axis.set_aspect(
                        "equal" if plane == "xy" else "auto"
                    )
                    axis.axis("off")

            handles = [
                Line2D(
                    [], [],
                    color=colors[0],
                    marker="o",
                    markerfacecolor="none",
                    label=(
                        "Within original tile: "
                        "new split-overlap matches"
                    ),
                ),
                Line2D(
                    [], [],
                    color=colors[1],
                    marker="o",
                    markerfacecolor="none",
                    label=(
                        "Between original tiles: "
                        "existing-overlap matches"
                    ),
                ),
            ]

            if quality:
                handles += [
                    Patch(facecolor=color, label=label)
                    for color, label in (
                        ("#91dd88", "Good"),
                        ("#ffe080", "Review"),
                        ("#ff8888", "Poor / increased error"),
                        ("#bdbdbd", "No usable matches"),
                    )
                ]

            figure.legend(
                handles=handles,
                loc="lower center",
                ncol=2 if quality else 1,
                bbox_to_anchor=(0.5, 0.38 / height),
                fontsize=8,
            )

            round_name = self.match_type.upper()
            if not round_name.startswith("SPLIT"):
                round_name = "SPLIT " + round_name

            figure.suptitle(
                f"{round_name} · PRE / POST match QC\n"
                f"All {count:,} valid saved matches"
                f" · {len(pairs):,} pairs · no sampling",
                fontsize=14,
                y=1 - 0.12 / height,
            )

            figure.text(
                0.5,
                0.09 / height,
                "Circles: saved match endpoints; lines: corresponding "
                "point pairs. S = split setup ID. "
                "Per-Z XY views show within-layer pairs; "
                "XZ includes every saved pair.\n"
                "XZ display is stretched for visibility; coordinates "
                "and residuals are unchanged. N 0 means no valid saved "
                "correspondences for that geometric overlap.",
                ha="center",
                fontsize=7,
            )

            figure.subplots_adjust(
                left=0.025,
                right=0.975,
                top=1 - 1.0 / height,
                bottom=1.35 / height,
                hspace=0.35,
                wspace=0.035,
            )

            with self._open(path, "wb") as stream:
                figure.savefig(stream, format="png")

        finally:
            figure.clear()

        return path, count

    def _build_matching_images(self, data, statistics):
        """Build images once and reuse them across image-based reports."""
        if self.split:
            original_data = self._regroup_split_matching_data(data)
            original_statistics = self._calculate_matching_statistics(original_data)
            return self._build_original_split_images(data,original_data,original_statistics).images
        tiles, transforms = data.tiles, data.transforms
        global_points = statistics.global_points
        matched_ids, valid = statistics.matched_ids, statistics.valid
        valid_keys = statistics.valid_keys
        for tile in tiles:
            self._prepare_tile(tile)

        origin, shapes, geometry = self._geometry(tiles, transforms)

        mosaics = {
            stage: {
                plane: np.full(shape, -np.inf, dtype=np.float32)
                for plane, shape in shapes.items()
            }
            for stage in ("pre", "post")
        }

        # Split-only XY mosaics: keep original Z split layers separate.
        # The regular merged mosaics are still built for matching_mosaic.png.
        # These views reuse the existing tile warps, avoiding a second pass.
        split_layers = None

        if self.split and "overlaps" in self.checks:
            split_layers = {}

            for tile in tiles:
                _, _, crop_lower, _ = self._split_sources[tile.setup]
                z_start = int(crop_lower[2])

                split_layers.setdefault(
                    z_start, {"setups": []}
                )["setups"].append(tile.setup)

            for layer in split_layers.values():
                setups = layer["setups"]

                ymin = min(
                    int(geometry[stage][setup][1][1])
                    for stage in ("pre", "post")
                    for setup in setups
                )
                ymax = max(
                    int(geometry[stage][setup][2][1])
                    for stage in ("pre", "post")
                    for setup in setups
                )
                xmin = min(
                    int(geometry[stage][setup][1][2])
                    for stage in ("pre", "post")
                    for setup in setups
                )
                xmax = max(
                    int(geometry[stage][setup][2][2])
                    for stage in ("pre", "post")
                    for setup in setups
                )

                layer["extent_yx"] = (ymin, ymax, xmin, xmax)
                layer["images"] = {
                    stage: np.full(
                        (ymax - ymin, xmax - xmin),
                        -np.inf,
                        dtype=np.float32,
                    )
                    for stage in ("pre", "post")
                }

        for index, tile in enumerate(tiles, 1):
            print(f"Warp tile {index}/{len(tiles)} | setup {tile.setup}")

            for stage in ("pre", "post"):
                for plane in ("xy", "xz"):
                    (a0, a1, b0, b1), mip = self._warp_mip(
                        tile, plane, geometry[stage][tile.setup]
                    )

                    # Existing combined mosaics.
                    region = mosaics[stage][plane][a0:a1, b0:b1]
                    np.maximum(region, mip, out=region)

                    # Also build the independent XY mosaic for this Z layer.
                    # Reuse the already-warped tile image.
                    if split_layers is not None and plane == "xy":
                        z_start = int(
                            self._split_sources[tile.setup][2][2]
                        )
                        layer = split_layers[z_start]
                        ymin, _, xmin, _ = layer["extent_yx"]

                        area = layer["images"][stage][
                            a0 - ymin:a1 - ymin,
                            b0 - xmin:b1 - xmin,
                        ]
                        np.maximum(area, mip, out=area)

                    del mip

        clouds, links = {}, {}

        for stage in ("pre", "post"):
            display = {
                setup: p / self.downsample_xyz - origin
                for setup, p in global_points[stage].items()
            }
            clouds[stage] = []

            for tile in tiles:
                ids = np.asarray(
                    sorted(matched_ids[tile.setup]), dtype=np.int64
                )
                ids = ids[valid[tile.setup][ids]]
                clouds[stage].append(
                    (tile.setup, display[tile.setup][ids])
                )

            links[stage] = (
                np.asarray(
                    [display[a][ia] for a, ia, _, _ in valid_keys],
                    dtype=float,
                ).reshape(-1, 3),
                np.asarray(
                    [display[b][ib] for _, _, b, ib in valid_keys],
                    dtype=float,
                ).reshape(-1, 3),
            )

        return MatchingImages(origin, shapes, geometry, mosaics, clouds, links, split_layers)

    def _save_matching_mosaic(self, data, statistics, images):
        tiles, transforms = data.tiles, data.transforms
        mosaics, clouds, links = images.mosaics, images.clouds, images.links
        origin = images.origin
        pair_indices, distances = statistics.pair_indices, statistics.distances
        keys = data.keys
        if self.split:
            if hasattr(images,"original_data"):
                return self._save_original_tile_mosaic(
                    images.original_data,images.original_statistics,images,images.original_footprints,
                )
            if "post" not in transforms:
                # SplitOriginalQCMixin already grouped the real detections.
                footprints = images.original_footprints
                return self._save_original_tile_mosaic(data, statistics, images, footprints)
            original_data = self._regroup_split_matching_data(data)
            original_statistics = self._calculate_matching_statistics(original_data)
            footprints = self._original_mosaic_footprints(data, original_data, origin)
            original_clouds, original_links = {}, {}
            for stage in ("pre", "post"):
                display = {
                    setup: xyz / self.downsample_xyz - origin
                    for setup, xyz in original_statistics.global_points[stage].items()
                }
                original_clouds[stage] = [
                    (tile.setup, display[tile.setup][sorted(original_statistics.matched_ids[tile.setup])])
                    for tile in original_data.tiles
                ]
                original_links[stage] = tuple(np.asarray([
                    display[key[end]][key[end + 1]] for key in original_statistics.valid_keys
                ], dtype=float).reshape(-1, 3) for end in (0, 2))
            original_images = MatchingImages(
                origin, images.shapes, images.geometry, mosaics,
                original_clouds, original_links, None,
            )
            return self._save_original_tile_mosaic(
                original_data, original_statistics, original_images, footprints,
            )

        else:
            mosaic_path, shown = self._figure(
                mosaics,
                clouds,
                links,
                len(keys),
                distances,
                tiles,
                transforms,
                origin,
            )

        return mosaic_path, shown
