"""Match counts, coverage, connectivity, and PRE/POST residual statistics."""

from collections import Counter
import numpy as np
from .matching_qc_common import _apply_transform
from .matching_qc_common import MatchingStatistics

class MatchingStatisticsMixin:
    """Match counts, coverage, connectivity, and PRE/POST residual statistics."""

    def _coverage(self, points, size_xyz):
        if len(points) == 0:
            return 0.0

        hist, _ = np.histogramdd(
            points[:, ::-1], bins=self.grid_bins_zyx,
            range=[(0, float(value)) for value in size_xyz[::-1]],
        )
        return float(np.count_nonzero(hist) / hist.size)

    @staticmethod
    def _components(setups, neighbors):
        remaining = set(setups)
        components = []

        while remaining:
            start = min(remaining)
            stack, component = [start], []
            remaining.remove(start)

            while stack:
                setup = stack.pop()
                component.append(setup)

                for target in sorted(neighbors[setup]):
                    if target in remaining:
                        remaining.remove(target)
                        stack.append(target)

            components.append(sorted(component))

        return components

    def _calculate_matching_statistics(self, data):
        """Measure the same saved correspondences before and after solving."""
        tiles, points = data.tiles, data.points
        keys, raw_pairs, transforms = data.keys, data.raw_pairs, data.transforms
        global_points = getattr(data, "global_points", None)
        if global_points is None:
            global_points = {
                stage: {
                    setup: _apply_transform(p, matrices[setup])
                    for setup, p in points.items()
                }
                for stage, matrices in transforms.items()
            }
        valid = {
            tile.setup: (
                np.isfinite(points[tile.setup]).all(axis=1)
                & np.all(
                    (points[tile.setup] >= 0)
                    & (points[tile.setup] < tile.size_xyz),
                    axis=1,
                )
                & np.isfinite(global_points["pre"][tile.setup]).all(axis=1)
                & np.isfinite(global_points["post"][tile.setup]).all(axis=1)
            )
            for tile in tiles
        }

        matched_ids = {tile.setup: set() for tile in tiles}
        incident_counts, pair_counts = Counter(), Counter()
        neighbors = {tile.setup: set() for tile in tiles}
        valid_keys = []

        for a, ia, b, ib in keys:
            matched_ids[a].add(ia)
            matched_ids[b].add(ib)
            incident_counts[a] += 1
            incident_counts[b] += 1
            pair_counts[(a, b)] += 1
            neighbors[a].add(b)
            neighbors[b].add(a)

            if valid[a][ia] and valid[b][ib]:
                valid_keys.append((a, ia, b, ib))

        distances, scaled_distances = {}, {}

        for stage in ("pre", "post"):
            delta = np.asarray(
                [
                    global_points[stage][a][ia]
                    - global_points[stage][b][ib]
                    for a, ia, b, ib in valid_keys
                ],
                dtype=float,
            ).reshape(-1, 3)

            distances[stage] = np.linalg.norm(delta, axis=1)
            scaled_distances[stage] = np.linalg.norm(
                delta / self.downsample_xyz, axis=1
            )

        pair_indices = {}
        tile_indices = {tile.setup: [] for tile in tiles}

        for index, (a, _, b, _) in enumerate(valid_keys):
            pair_indices.setdefault((a, b), []).append(index)
            tile_indices[a].append(index)
            tile_indices[b].append(index)

        tile_rows = []

        for tile in tiles:
            setup = tile.setup
            ids = np.asarray(sorted(matched_ids[setup]), dtype=np.int64)
            plot_ids = ids[valid[setup][ids]]
            total = len(points[setup])

            row = {
                "setup": setup,
                "detected_point_count": total,
                "unique_matched_point_count": len(ids),
                "matched_point_percent": (
                    100.0 * len(ids) / total if total else None
                ),
                "incident_unique_match_count": int(incident_counts[setup]),
                "matched_neighbor_count": len(neighbors[setup]),
                "valid_matched_point_count": len(plot_ids),
                "invalid_matched_point_count": len(ids) - len(plot_ids),
                "matched_grid_occupancy": self._coverage(
                    points[setup][plot_ids], tile.size_xyz
                ),
            }

            for stage in ("pre", "post"):
                stats = self._distance_summary(
                    distances[stage][tile_indices[setup]]
                )
                row[f"{stage}_median_xml_units"] = stats["median"]
                row[f"{stage}_p90_xml_units"] = stats["p90"]

            tile_rows.append(row)

        pair_rows = []

        for a, b in sorted(pair_counts):
            indices = pair_indices.get((a, b), [])

            row = {
                "setup_a": a,
                "setup_b": b,
                "raw_correspondence_rows": int(raw_pairs[(a, b)]),
                "unique_match_count": int(pair_counts[(a, b)]),
                "duplicate_rows_removed": int(
                    raw_pairs[(a, b)] - pair_counts[(a, b)]
                ),
                "valid_match_count": len(indices),
            }

            for stage in ("pre", "post"):
                stats = self._distance_summary(distances[stage][indices])

                for key, value in stats.items():
                    row[f"{stage}_{key}_xml_units"] = value

            pair_rows.append(row)

        return MatchingStatistics(
            valid, matched_ids, pair_counts, neighbors, valid_keys, global_points,
            distances, scaled_distances, pair_indices, tile_rows, pair_rows,
        )

    def _matching_summary(
        self, data, statistics, images, *, scale_qc_paths,
        quality_grid_paths, outlier_rows, outlier_image_path, mosaic_path, shown,
    ):
        """Collect the original report fields, including optional image results."""
        points, keys, raw_pairs, skipped = data.points, data.keys, data.raw_pairs, data.skipped
        tiles = data.tiles
        matched_ids, neighbors = statistics.matched_ids, statistics.neighbors
        valid_keys, pair_counts = statistics.valid_keys, statistics.pair_counts
        distances, scaled_distances = statistics.distances, statistics.scaled_distances
        tile_rows, pair_rows = statistics.tile_rows, statistics.pair_rows
        origin = images.origin if images is not None else None
        shapes = images.shapes if images is not None else {}
        components = self._components(points, neighbors)
        reduction = distances["pre"] - distances["post"]
        pre_stats, post_stats = (
            self._distance_summary(distances[stage])
            for stage in ("pre", "post")
        )
        before, after = pre_stats["median"], post_stats["median"]
        median_reduction_pct = (
            100.0 * (before - after) / before
            if before is not None and before > 1e-12 else None
        )

        summary = {
            "match_type": self.match_type,
            "split": self.split,
            "timepoint": self.timepoint,
            "point_label": self.point_label,
            "pre_xml_path": self.pre_xml_path,
            "post_xml_path": self.post_xml_path,
            "outlier_closeup_count": len(outlier_rows),
            "outlier_closeups_embedded_in": outlier_image_path,
            "overlap_quality_grid_paths": quality_grid_paths,
            "placement": "full_composed_xml_transforms",
            "split_scale_qc_paths": scale_qc_paths,
            "distance_units": "global XML coordinate units",
            "downsample_xyz": self.downsample_xyz.tolist(),
            "tile_count": len(tiles),
            "total_detected_points": sum(len(p) for p in points.values()),
            "raw_correspondence_rows": sum(raw_pairs.values()),
            "unique_match_count": len(keys),
            "duplicate_rows_removed": sum(raw_pairs.values()) - len(keys),
            "matched_pair_count": len(pair_counts),
            "unique_matched_point_count": sum(
                len(ids) for ids in matched_ids.values()
            ),
            "valid_match_count": len(valid_keys),
            "invalid_match_count": len(keys) - len(valid_keys),
            "plotted_link_count": shown,
            "max_plot_links": self.max_plot_links,
            "pre_distances": pre_stats,
            "post_distances": post_stats,
            "pre_scaled_distances": self._distance_summary(
                scaled_distances["pre"]
            ),
            "post_scaled_distances": self._distance_summary(
                scaled_distances["post"]
            ),
            "median_distance_reduction_percent": median_reduction_pct,
            "improved_match_count": int(
                np.count_nonzero(reduction > 1e-9)
            ),
            "worsened_match_count": int(
                np.count_nonzero(reduction < -1e-9)
            ),
            "unchanged_match_count": int(
                np.count_nonzero(np.abs(reduction) <= 1e-9)
            ),
            "tiles_without_matches": sorted(
                setup for setup in points if not matched_ids[setup]
            ),
            "connected_component_count": len(components),
            "connected_components": components,
            "grid_bins_zyx": list(self.grid_bins_zyx),
            "coverage_note": (
                "Matched-point occupancy measures the full local tile volume; "
                "overlap_only can limit this coverage."
            ),
            "comparison_note": (
                "PRE and POST evaluate the same saved correspondences, "
                "including any edges the solver may have rejected."
            ),
            "mosaic_origin_scaled_xyz": origin.tolist() if origin is not None else None,
            "mosaic_shapes": {
                plane: list(shape) for plane, shape in shapes.items()
            },
            "skipped": skipped,
            "mosaic_path": mosaic_path,
            "tiles": tile_rows,
            "pairs": pair_rows,
        }

        print(
            f"Unique matches: {len(keys):,} | "
            f"tile pairs: {len(pair_counts):,}"
        )
        print(
            f"PRE / POST 3-D median distance: "
            f"{before} / {after} XML units"
        )
        if mosaic_path is not None:
            print(f"Saved comparison: {mosaic_path}")

        return summary
