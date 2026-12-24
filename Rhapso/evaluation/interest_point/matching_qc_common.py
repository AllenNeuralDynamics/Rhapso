"""Shared correspondence loading, XML geometry, and image resampling."""

import csv
import io
import itertools
import os
import xml.etree.ElementTree as ET
from collections import Counter
from urllib.parse import urlparse
import numpy as np
from scipy.ndimage import affine_transform
from .detection_qc import DetectionQC, Tile, _join_uri, _open_image_level
from dataclasses import dataclass

@dataclass
class MatchingData:
    """Saved correspondences and XML geometry shared by every QC check."""
    roots: dict
    transforms: dict
    tiles: list
    points: dict
    keys: list
    raw_pairs: object
    skipped: dict
    # Optional per-point world coordinates for a piecewise split placement.
    global_points: object = None

@dataclass
class MatchingStatistics:
    """Validated matches, global coordinates, distances, and report rows."""
    valid: dict
    matched_ids: dict
    pair_counts: object
    neighbors: dict
    valid_keys: list
    global_points: dict
    distances: dict
    scaled_distances: dict
    pair_indices: dict
    tile_rows: list
    pair_rows: list

@dataclass
class MatchingImages:
    """One shared image-warp pass for mosaics and overlap inspection."""
    origin: object
    shapes: dict
    geometry: dict
    mosaics: dict
    clouds: dict
    links: dict
    split_layers: object

def _apply_transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]

def _warp_projection_patch(root, level, stride, anon, source_shape, inverse_zyx,
                           plane, bounds, project_bounds, slab_depth, sampled_crop_zyx=None):
    """Resample a tile in the shared global grid, then project slab by slab."""
    source_image = _open_image_level(root, level, anon)
    source_image = source_image[::stride[0], ::stride[1], ::stride[2]]

    if sampled_crop_zyx is not None:
        source_image = source_image[
            tuple(slice(start, stop) for start, stop in sampled_crop_zyx)
        ]

    matrix, offset = inverse_zyx[:3, :3], inverse_zyx[:3, 3]
    a0, a1, b0, b1 = bounds
    mip = np.full((a1 - a0, b1 - b0), -np.inf, dtype=np.float32)

    for depth0 in range(project_bounds[0], project_bounds[1], slab_depth):
        depth1 = min(depth0 + slab_depth, project_bounds[1])

        if plane == "xy":
            start = np.asarray([depth0, a0, b0])
            stop = np.asarray([depth1, a1, b1])
            projection_axis = 0
        else:
            start = np.asarray([a0, depth0, b0])
            stop = np.asarray([a1, depth1, b1])
            projection_axis = 1

        corners = np.asarray(list(itertools.product(*zip(start, stop - 1))), dtype=float)
        source_corners = corners @ matrix.T + offset
        source_start = np.maximum(np.floor(source_corners.min(axis=0)).astype(int) - 2, 0)
        source_stop = np.minimum(
            np.ceil(source_corners.max(axis=0)).astype(int) + 3, source_shape
        )

        if np.any(source_stop <= source_start):
            continue

        slices = tuple(slice(int(a), int(b)) for a, b in zip(source_start, source_stop))
        source = source_image[slices].compute(scheduler="synchronous").astype(
            np.float32, copy=False
        )
        source = np.where(np.isfinite(source), source, 0.0)

        warped = affine_transform(
            source, matrix, offset=offset + matrix @ start - source_start,
            output_shape=tuple(int(v) for v in stop - start), order=1,
            mode="constant", cval=-np.inf, prefilter=False,
        )
        np.maximum(mip, warped.max(axis=projection_axis), out=mip)

    return bounds, mip

class MatchingQCCommon(DetectionQC):
    """Shared correspondence loading, XML geometry, and image resampling."""

    def _read_parquet(self, uri):
        import pandas as pd

        with self._open(uri, "rb") as file:
            return pd.read_parquet(file, engine="pyarrow")

    def _points(self, manifest, setup):
        key = f"{self.timepoint}/{setup}/{self.point_label}"

        if key not in manifest:
            if self.split:
                # A child can contain synthetic constraints without any real
                # detections. Synthetic labels must never fill this gap.
                return np.empty((0, 3), dtype=np.float64)
            raise KeyError(f"Missing point-manifest entry: {key}")

        table = self._read_parquet(_join_uri(self.alignment_base, manifest[key]))
        missing = {"x", "y", "z"}.difference(table.columns)

        if missing:
            raise ValueError(f"Setup {setup}: missing point columns {sorted(missing)}")

        return table[["x", "y", "z"]].to_numpy(dtype=np.float64)

    def _load_solver_rejections(self):
        history = self._read_json(self.solver_metrics_path)
        solve_stats = history["solve_metrics_per_tile"]

        rejected_matches = set()
        rejected_links = set()

        for cleanup in solve_stats["cleanup_history"]:
            matches = cleanup.get("rejected_matches", [])
            edges = cleanup.get("rejected_edges", [])

            if cleanup["rejected"] > 0 and not matches and not edges:
                raise ValueError(
                    "Solver rejected matches but did not save their IDs."
                )

            for record in matches:
                view_a, label_a, id_a, view_b, label_b, id_b = (
                    record["match_key"]
                )

                tp_a, setup_a = (
                    int(part.split(": ")[1])
                    for part in view_a.split(", ")
                )
                tp_b, setup_b = (
                    int(part.split(": ")[1])
                    for part in view_b.split(", ")
                )

                if tp_a != self.timepoint or tp_b != self.timepoint:
                    continue

                if label_a != self.point_label or label_b != self.point_label:
                    continue

                if setup_a < setup_b:
                    key = (setup_a, int(id_a), setup_b, int(id_b))
                else:
                    key = (setup_b, int(id_b), setup_a, int(id_a))

                rejected_matches.add(key)

            for edge in edges:
                if (
                    int(edge["tp_a"]) != self.timepoint
                    or int(edge["tp_b"]) != self.timepoint
                ):
                    continue

                a, b = map(int, edge["edge_key"])
                rejected_links.add(tuple(sorted((a, b))))

        return rejected_matches, rejected_links

    def _matches(self, points):
        import pandas as pd

        rejected_matches, rejected_links = self._load_solver_rejections()

        metadata = self._read_json(
            _join_uri(self.alignment_base, "matches/manifest.json")
        )
        stored_type = str(metadata["match_type"]).strip().lower()

        if stored_type != self.match_type:
            raise ValueError(
                f"Requested {self.match_type} QC, but the shared match store contains {stored_type}. "
                "Run this QC after the corresponding matcher and solver, before another matching pass."
            )

        index = self._read_parquet(
            _join_uri(self.alignment_base, "matches/match_index.parquet")
        )
        required = {"timepoint", "setup", "label", "correspondences_path"}

        if not required.issubset(index.columns):
            raise ValueError(
                f"Match index is missing columns {sorted(required - set(index.columns))}"
            )

        rows = index[
            (index["timepoint"].astype(int) == self.timepoint)
            & (index["label"].astype(str) == self.point_label)
        ]

        keys, seen_tables, raw_pairs = set(), set(), Counter()
        skipped = Counter()
        dropped_keys = set()

        if self.split:
            current_time = index["timepoint"].astype(int) == self.timepoint
            synthetic = index["label"].astype(str).str.startswith("splitPoints")
            skipped["synthetic_index_rows_excluded"] = int((current_time & synthetic).sum())
            if rows.empty:
                raise ValueError(
                    f"No real split match-index entries for label {self.point_label!r}. "
                    "Choose the real label written by the split matcher, normally "
                    "'beads_split'. Synthetic splitPoints labels are excluded."
                )

        for row in rows.itertuples(index=False):
            source = int(row.setup)

            if source not in points:
                skipped["index_rows_outside_xml"] += 1
                continue

            if pd.isna(row.correspondences_path):
                continue

            path = _join_uri(self.alignment_base, row.correspondences_path)

            if (source, path) in seen_tables:
                continue

            seen_tables.add((source, path))
            table = self._read_parquet(path)

            if len(table) == 0:
                continue

            columns = {
                "target_timepoint", "target_setup", "target_label",
                "source_point_id", "target_point_id",
            }

            if not columns.issubset(table.columns):
                raise ValueError(
                    f"Correspondence table {path} is missing columns "
                    f"{sorted(columns - set(table.columns))}"
                )

            for match in table.itertuples(index=False):
                if int(match.target_timepoint) != self.timepoint:
                    skipped["correspondences_other_timepoint"] += 1
                    continue

                if str(match.target_label) != self.point_label:
                    skipped["correspondences_other_label"] += 1
                    continue

                target = int(match.target_setup)

                if source == target:
                    skipped["same_setup_correspondences"] += 1
                    continue

                if target not in points:
                    raise ValueError(
                        f"Setup {source} has a correspondence to setup {target}, "
                        "which is absent from the input XML"
                    )

                source_id = int(match.source_point_id)
                target_id = int(match.target_point_id)

                if not 0 <= source_id < len(points[source]):
                    raise IndexError(
                        f"Source point ID {source_id} out of bounds for setup {source}"
                    )

                if not 0 <= target_id < len(points[target]):
                    raise IndexError(
                        f"Target point ID {target_id} out of bounds for setup {target}"
                    )

                if source < target:
                    key = (source, source_id, target, target_id)
                else:
                    key = (target, target_id, source, source_id)

                pair = (key[0], key[2])

                # Exclude solver-rejected matches and links.
                if key in rejected_matches or pair in rejected_links:
                    dropped_keys.add(key)
                    continue

                raw_pairs[pair] += 1
                keys.add(key)

        skipped["solver_rejected_matches"] = len(dropped_keys)

        self.solver_rejected_by_pair = Counter(
            (key[0], key[2]) for key in dropped_keys
        )

        print(f"Solver rejected matches: {len(dropped_keys):,}")
        print(f"Retained unique matches: {len(keys):,}")

        return sorted(keys), raw_pairs, dict(skipped)

    def _write_csv(self, name, rows, columns):
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

        path = _join_uri(self.output_path, name)

        with self._open(path, "wt") as file:
            file.write(buffer.getvalue())

        return path

    def _transforms(self, root):
        transforms = {}

        for registration in root.findall(".//ViewRegistration"):
            if int(registration.get("timepoint", 0)) != self.timepoint:
                continue

            setup = int(registration.get("setup"))
            matrix = np.eye(4, dtype=float)

            for transform in registration.findall("ViewTransform"):
                text = transform.findtext("affine")

                if not text:
                    continue

                values = np.asarray(text.replace(",", " ").split(), dtype=float)

                if values.shape != (12,) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid XML affine transform for setup {setup}")

                next_matrix = np.eye(4)
                next_matrix[:3, :] = values.reshape(3, 4)
                matrix = matrix @ next_matrix

            if abs(np.linalg.det(matrix[:3, :3])) < 1e-12:
                raise ValueError(f"Noninvertible transform for setup {setup}")

            if setup in transforms:
                raise ValueError(f"Duplicate ViewRegistration for setup {setup}")

            transforms[setup] = matrix

        return transforms

    def _ordinary_image_tiles(self, root, transforms):
        loader = root.find(".//ImageLoader")

        if loader is None:
            raise RuntimeError("PRE XML has no ImageLoader")

        sizes = {
            int(view.findtext("id")): np.asarray(view.findtext("size").split(), dtype=int)
            for view in root.findall(".//ViewSetup")
        }
        missing_views = {
            int(view.get("setup")) for view in root.findall(".//MissingView")
            if int(view.get("timepoint", 0)) == self.timepoint
        }

        if self.image_file_prefix:
            base = self.image_file_prefix
        else:
            base = (loader.findtext("zarr") or "").strip()

            if not base:
                raise ValueError("No XML Zarr base; supply image_file_prefix")

            bucket = (loader.findtext("s3bucket") or "").strip()

            if not urlparse(base).scheme and bucket:
                base = f"s3://{bucket}/{base.lstrip('/')}"
            elif not urlparse(base).scheme and not os.path.isabs(base):
                parent = (
                    self.pre_xml_path.rsplit("/", 1)[0]
                    if "/" in self.pre_xml_path else "."
                )
                base = _join_uri(parent, base)

        tiles = []

        for group in loader.findall(".//zgroup"):
            setup = int(group.get("setup"))
            tp = int(group.get("timepoint", group.get("tp", 0)))

            if tp != self.timepoint or setup in missing_views:
                continue

            path = (group.get("path") or group.findtext("path") or "").strip()

            if (
                not path or setup not in sizes
                or sizes[setup].shape != (3,) or np.any(sizes[setup] <= 0)
            ):
                raise ValueError(
                    f"Invalid/missing image path or setup size for setup {setup}"
                )

            if self.image_file_prefix and (
                urlparse(path).scheme or os.path.isabs(path)
            ):
                path = path.rstrip("/").rsplit("/", 1)[-1]

            tiles.append(
                Tile(setup, _join_uri(base, path), sizes[setup], np.zeros(3))
            )

        tiles.sort(key=lambda tile: tile.setup)
        setups = {tile.setup for tile in tiles}

        if not tiles or len(setups) != len(tiles):
            raise ValueError(
                "PRE XML has no usable tiles or has duplicate setup mappings"
            )

        if setups != set(transforms) - missing_views:
            raise ValueError(
                "PRE XML image mappings and active ViewRegistrations disagree"
            )

        return tiles

    def _image_tiles(self, root, transforms):
        if not self.split:
            return self._ordinary_image_tiles(root, transforms)

        sequence = root.find("SequenceDescription")
        wrapper = sequence.find("ImageLoader") if sequence is not None else None

        if wrapper is None or wrapper.get("format") != "split.viewerimgloader":
            raise ValueError("split=True requires a split.viewerimgloader XML")

        loader = wrapper.find("ImageLoader")
        original_sequence = wrapper.find("SequenceDescription")

        if loader is None or original_sequence is None:
            raise ValueError(
                "Split XML is missing its original loader or SequenceDescription"
            )

        def sizes_for(sequence_element):
            sizes = {}

            for view in sequence_element.findall("./ViewSetups/ViewSetup"):
                setup = int(view.findtext("id"))
                size = np.asarray(
                    (view.findtext("size") or "").split(), dtype=int
                )

                if setup in sizes or size.shape != (3,) or np.any(size <= 0):
                    raise ValueError(
                        f"Invalid or duplicate ViewSetup size: {setup}"
                    )

                sizes[setup] = size

            return sizes

        def missing_for(sequence_element):
            return {
                int(view.get("setup"))
                for view in sequence_element.findall("./MissingViews/MissingView")
                if int(view.get("timepoint", 0)) == self.timepoint
            }

        split_sizes = sizes_for(sequence)
        original_sizes = sizes_for(original_sequence)
        missing = missing_for(sequence)
        original_missing = missing_for(original_sequence)

        if self.image_file_prefix:
            base = self.image_file_prefix
        else:
            base = (loader.findtext("zarr") or "").strip()

            if not base:
                raise ValueError(
                    "No original XML Zarr base; supply image_file_prefix"
                )

            bucket = (loader.findtext("s3bucket") or "").strip()

            if not urlparse(base).scheme and bucket:
                base = f"s3://{bucket}/{base.lstrip('/')}"
            elif not urlparse(base).scheme and not os.path.isabs(base):
                parent = (
                    self.pre_xml_path.rsplit("/", 1)[0]
                    if "/" in self.pre_xml_path else "."
                )
                base = _join_uri(parent, base)

        original_paths = {}

        for group in loader.findall(".//zgroup"):
            tp = int(group.get("timepoint", group.get("tp", 0)))

            if tp != self.timepoint:
                continue

            setup = int(group.get("setup"))
            path = (group.get("path") or group.findtext("path") or "").strip()

            if not path or setup in original_paths:
                raise ValueError(
                    f"Invalid or duplicate original Zarr path: setup {setup}"
                )

            if self.image_file_prefix and (
                urlparse(path).scheme or os.path.isabs(path)
            ):
                path = path.rstrip("/").rsplit("/", 1)[-1]

            original_paths[setup] = _join_uri(base, path)

        definitions = {}

        for entry in wrapper.findall(".//SetupIdDefinition"):
            setup = int(entry.findtext("NewId"))
            old_setup = int(entry.findtext("OldId"))
            lower = np.asarray(
                (entry.findtext("min") or "").split(), dtype=int
            )
            upper = np.asarray(
                (entry.findtext("max") or "").split(), dtype=int
            )

            if (
                setup in definitions
                or lower.shape != (3,) or upper.shape != (3,)
            ):
                raise ValueError(
                    f"Invalid or duplicate split definition: setup {setup}"
                )

            definitions[setup] = (old_setup, lower, upper)

        active = set(split_sizes) - missing

        if not active or active != set(transforms) - missing:
            raise ValueError(
                "Split ViewSetups and active ViewRegistrations disagree"
            )

        tiles = []
        self._sampled_crops.clear()
        self._split_sources.clear()
        self._prepared_sources.clear()

        for setup in sorted(active):
            if setup not in definitions:
                raise ValueError(
                    f"No SetupIdDefinition for split setup {setup}"
                )

            old_setup, lower, upper = definitions[setup]

            if old_setup in original_missing:
                raise ValueError(
                    f"Split setup {setup} refers to missing original setup {old_setup}"
                )

            if old_setup not in original_paths or old_setup not in original_sizes:
                raise ValueError(
                    f"Missing original image mapping for split setup {setup}: "
                    f"OldId={old_setup}"
                )

            if (
                np.any(lower < 0)
                or np.any(lower >= original_sizes[old_setup])
                or np.any(upper < lower)
                or np.any(upper > original_sizes[old_setup])
            ):
                raise ValueError(
                    f"Split setup {setup} has crop bounds outside its original image"
                )

            if not np.array_equal(upper - lower + 1, split_sizes[setup]):
                raise ValueError(
                    f"Split setup {setup}: ViewSetup size disagrees with inclusive min/max"
                )

            tiles.append(
                Tile(
                    setup, original_paths[old_setup],
                    split_sizes[setup], np.zeros(3),
                )
            )
            self._split_sources[setup] = (
                old_setup, original_sizes[old_setup], lower, upper
            )

        return tiles

    def _prepare_tile(self, tile):
        if not self.split:
            return super()._prepare_tile(tile)

        old_setup, original_size, lower, upper = self._split_sources[tile.setup]

        if old_setup not in self._prepared_sources:
            source = Tile(old_setup, tile.root, original_size, np.zeros(3))
            super()._prepare_tile(source)
            self._prepared_sources[old_setup] = source

        source = self._prepared_sources[old_setup]
        step = np.asarray(self.downsample_xyz, dtype=float)
        origin = np.asarray(source.local_origin_xyz, dtype=float)

        # Retain sampled voxel centers inside the inclusive full-resolution crop.
        start_xyz = np.ceil((lower - origin) / step - 1e-9).astype(np.int64)
        stop_xyz = np.floor((upper - origin) / step + 1e-9).astype(np.int64) + 1
        shape_xyz = np.asarray(source.shape_zyx, dtype=np.int64)[::-1]

        start_xyz = np.clip(start_xyz, 0, shape_xyz)
        stop_xyz = np.clip(stop_xyz, 0, shape_xyz)

        if np.any(stop_xyz <= start_xyz):
            raise ValueError(
                f"Split setup {tile.setup} contains no image samples at this QC downsample"
            )

        tile.level = source.level
        tile.stride_zyx = source.stride_zyx
        tile.shape_zyx = tuple(
            int(value) for value in (stop_xyz - start_xyz)[::-1]
        )
        tile.local_origin_xyz = origin + start_xyz * step - lower

        self._sampled_crops[tile.setup] = tuple(
            (int(start), int(stop))
            for start, stop in zip(start_xyz[::-1], stop_xyz[::-1])
        )

    def _geometry(self, tiles, transforms):
        bounds = {stage: {} for stage in transforms}

        for stage, matrices in transforms.items():
            for tile in tiles:
                corners = np.asarray(
                    list(itertools.product(*[(0, float(n - 1)) for n in tile.size_xyz]))
                )
                scaled = (
                    _apply_transform(corners, matrices[tile.setup])
                    / self.downsample_xyz
                )
                bounds[stage][tile.setup] = (
                    scaled.min(axis=0), scaled.max(axis=0)
                )

        all_bounds = [
            bound for stage_bounds in bounds.values()
            for bound in stage_bounds.values()
        ]
        origin = np.floor(np.min([bound[0] for bound in all_bounds], axis=0)) - 1
        end = np.ceil(np.max([bound[1] for bound in all_bounds], axis=0)) + 2
        shape_xyz = (end - origin).astype(int)

        shapes = {
            "xy": (int(shape_xyz[1]), int(shape_xyz[0])),
            "xz": (int(shape_xyz[2]), int(shape_xyz[0])),
        }

        if any(
            np.prod(shape, dtype=np.int64) > self.max_canvas_pixels
            for shape in shapes.values()
        ):
            raise ValueError(
                f"Pre/post mosaic too large: {shapes}; "
                "increase matching_qc_downsample_xyz"
            )

        output_from_world = np.diag([*(1 / self.downsample_xyz), 1.0])
        output_from_world[:3, 3] = -origin
        permutation = np.eye(4)[[2, 1, 0, 3]]
        geometry = {stage: {} for stage in transforms}

        for stage, matrices in transforms.items():
            for tile in tiles:
                sampled_to_local = np.diag([*self.downsample_xyz, 1.0])
                sampled_to_local[:3, 3] = tile.local_origin_xyz
                sampled_to_canvas = (
                    output_from_world @ matrices[tile.setup] @ sampled_to_local
                )
                inverse_zyx = (
                    permutation @ np.linalg.inv(sampled_to_canvas) @ permutation
                )

                lo, hi = bounds[stage][tile.setup]
                start = np.maximum(
                    0, (np.floor(lo - origin) - 1).astype(int)
                )
                stop = np.minimum(
                    shape_xyz, (np.ceil(hi - origin) + 2).astype(int)
                )
                geometry[stage][tile.setup] = (
                    inverse_zyx, start[::-1], stop[::-1]
                )

        return origin, shapes, geometry

    def _warp_mip(self, tile, plane, geometry):
        inverse, start, stop = geometry
        axes = [1, 2] if plane == "xy" else [0, 2]
        project_axis = 0 if plane == "xy" else 1

        a0, b0 = (int(start[axis]) for axis in axes)
        a1, b1 = (int(stop[axis]) for axis in axes)
        project_bounds = (
            int(start[project_axis]), int(stop[project_axis])
        )

        bounds = iter(
            (a, min(a + self.tile_size, a1), b, min(b + self.tile_size, b1))
            for a in range(a0, a1, self.tile_size)
            for b in range(b0, b1, self.tile_size)
        )
        canvas = np.full((a1 - a0, b1 - b0), -np.inf, dtype=np.float32)

        args = (
            tile.root, tile.level, tile.stride_zyx, self.s3_anon,
            tile.shape_zyx, inverse, plane,
        )
        sampled_crop = self._sampled_crops.get(tile.setup)

        def store(result):
            (u0, u1, v0, v1), patch = result
            canvas[u0 - a0:u1 - a0, v0 - b0:v1 - b0] = patch

        if not self.use_ray:
            for bound in bounds:
                store(
                    _warp_projection_patch(
                        *args, bound, project_bounds, self.slab_depth, sampled_crop
                    )
                )
        else:
            import ray

            if not ray.is_initialized():
                ray.init()

            if self._remote_warp is None:
                self._remote_warp = ray.remote(_warp_projection_patch)

            pending = [
                self._remote_warp.remote(
                    *args, bound, project_bounds, self.slab_depth, sampled_crop
                )
                for bound in itertools.islice(bounds, self.max_pending_tasks)
            ]

            while pending:
                done, pending = ray.wait(pending, num_returns=1)
                store(ray.get(done[0]))
                bound = next(bounds, None)

                if bound is not None:
                    pending.append(
                        self._remote_warp.remote(
                        *args, bound, project_bounds, self.slab_depth, sampled_crop
                        )
                    )

        return (a0, a1, b0, b1), canvas

    @staticmethod
    def _distance_summary(values):
        if not len(values):
            return {
                key: None for key in ("mean", "median", "p90", "p95", "max")
            }

        return {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }

    @staticmethod
    def _display_range(images):
        samples = []

        for image in images:
            flat = image.ravel()
            sample = flat[
                ::max(1, int(np.ceil(len(flat) / 1_000_000)))
            ]
            samples.append(
                sample[np.isfinite(sample) & (sample > 0)]
            )

        values = np.concatenate(samples)

        if not len(values):
            return 0.0, 1.0

        lo, hi = np.percentile(values, [1, 99])

        if hi <= lo:
            return 0.0, max(float(hi), 1.0)

        return float(lo), float(hi)

    def _overlap_projection(self, tile, plane, geometry, start_xyz, stop_xyz):
        """Warp one view into a bounded 3-D region before projecting."""
        axes = (1, 0) if plane == "xy" else (2, 0)
        shape = tuple(int(stop_xyz[d] - start_xyz[d]) for d in axes)
        image = np.full(shape, -np.inf, dtype=np.float32)

        inverse, tile_start, tile_stop = geometry
        start = np.maximum(tile_start, start_xyz[::-1])
        stop = np.minimum(tile_stop, stop_xyz[::-1])

        if np.any(stop <= start):
            return image

        (a0, a1, b0, b1), patch = self._warp_mip(
            tile, plane, (inverse, start, stop)
        )

        row0 = int(start_xyz[axes[0]])
        col0 = int(start_xyz[axes[1]])
        image[a0 - row0:a1 - row0, b0 - col0:b1 - col0] = patch

        return image

    def _load_matching_data(self):
        """Read metadata and correspondences without opening image arrays."""
        if self.split and str(self.point_label).startswith("splitPoints"):
            raise ValueError("Synthetic splitPoints labels cannot be used for real-match QC")
        roots = {}

        for stage, path in (
            ("pre", self.pre_xml_path), ("post", self.post_xml_path)
        ):
            with self._open(path, "rb") as file:
                roots[stage] = ET.parse(file).getroot()

        transforms = {
            stage: self._transforms(root) for stage, root in roots.items()
        }
        tiles = self._image_tiles(roots["pre"], transforms["pre"])

        for tile in tiles:
            if tile.setup not in transforms["post"]:
                raise ValueError(
                    f"POST XML has no transform for setup {tile.setup}"
                )

        manifest = self._read_json(
            _join_uri(self.alignment_base, "manifest.json")
        )["points"]
        points = {
            tile.setup: self._points(manifest, tile.setup)
            for tile in tiles
        }
        keys, raw_pairs, skipped = self._matches(points)

        return MatchingData(roots, transforms, tiles, points, keys, raw_pairs, skipped)
