import base64
import json
import os
import shlex
import shutil
import subprocess
import textwrap
import xml.etree.ElementTree as ET
import fsspec
import numpy as np
import pandas as pd
import ray
import zarr

from Rhapso.r2r.registration_and_alignment import REMOTE_PYTHON, CLUSTER_DIR, CLUSTER_YML

class CreateDisplacementField:
    def __init__(self, fixed_root, moving_root, match_store_path, split_xml_path, output_path, scale_level,
                 fixed_setup_id, block_shape_zyx, moving_setup_ids=None):
        self.fixed_root = fixed_root
        self.moving_root = moving_root
        self.match_store_path = str(match_store_path).rstrip("/")
        self.split_xml_path = split_xml_path
        self.output_path = output_path
        self.scale_level = int(scale_level)
        self.fixed_setup_id = int(fixed_setup_id)
        self.block_shape_zyx = block_shape_zyx
        self.moving_setup_ids = None if moving_setup_ids is None else {int(x) for x in moving_setup_ids}
        self.tps_neighbors = 50
        self.block_landmark_limit = 1000

    def join_uri(self, *parts):
        return "/".join(
            str(part).rstrip("/") if i == 0 else str(part).strip("/")
            for i, part in enumerate(parts) if part is not None
        )

    def resolve_uri(self, path):
        path = str(path)

        if "://" in path or os.path.isabs(path):
            return path

        return self.join_uri(self.match_store_path, path)

    def exists(self, uri):
        fs, path = fsspec.core.url_to_fs(uri)
        return fs.exists(path)

    def read_json(self, uri):
        fs, path = fsspec.core.url_to_fs(uri)

        with fs.open(path, "r") as file:
            return json.load(file)

    def read_parquet(self, uri):
        fs, path = fsspec.core.url_to_fs(uri)

        with fs.open(path, "rb") as file:
            return pd.read_parquet(file, engine="pyarrow")

    def get_spacing_zyx(self, image_root, level):
        root = zarr.open(fsspec.get_mapper(image_root.rstrip("/")), mode="r")

        metadata = next(
            dataset for dataset in root.attrs["multiscales"][0]["datasets"]
            if str(dataset["path"]).strip("/") == str(level)
        )

        transform = next(
            transform for transform in metadata["coordinateTransformations"]
            if transform["type"] == "scale"
        )

        return tuple(float(value) for value in transform["scale"][-3:])

    def load_split_transforms(self):
        if self.split_xml_path.startswith("s3://"):
            with fsspec.open(self.split_xml_path, "rb") as file:
                root = ET.parse(file).getroot()
        else:
            root = ET.parse(self.split_xml_path).getroot()

        transforms = {}

        for registration in root.findall(".//ViewRegistration"):
            timepoint = int(registration.get("timepoint", 0))
            setup = int(registration.get("setup"))

            for transform in registration.findall("ViewTransform"):
                if transform.findtext("Name") != "Image Splitting":
                    continue

                values = np.fromstring(transform.findtext("affine", ""), sep=" ")

                if len(values) != 12:
                    raise ValueError(f"Invalid Image Splitting transform for setup {setup}: found {len(values)} values")

                matrix = np.eye(4, dtype=np.float64)
                matrix[:3, :] = values.reshape(3, 4)
                transforms[(timepoint, setup)] = matrix
                break

        if not transforms:
            raise RuntimeError(f"No Image Splitting transforms found in {self.split_xml_path}")

        return transforms

    def apply_transform(self, points, matrix):
        if len(points) == 0:
            return points

        homogeneous = np.column_stack((points, np.ones(len(points))))
        return (matrix @ homogeneous.T).T[:, :3]

    def load_manifests(self):
        point_manifest_uri = self.join_uri(self.match_store_path, "manifest.json")
        match_manifest_uri = self.join_uri(self.match_store_path, "matches", "manifest.json")

        point_manifest = self.read_json(point_manifest_uri) if self.exists(point_manifest_uri) else {}
        match_manifest = self.read_json(match_manifest_uri) if self.exists(match_manifest_uri) else {}

        return point_manifest, match_manifest

    def point_uri(self, manifest, timepoint, setup, label):
        key = f"{int(timepoint)}/{int(setup)}/{label}"

        relative_path = manifest.get("points", {}).get(
            key,
            f"points/timepoint={int(timepoint)}/setup={int(setup)}/label={label}/points.parquet",
        )

        return self.resolve_uri(relative_path)

    def load_points(self, manifest, cache, timepoint, setup, label):
        key = (int(timepoint), int(setup), str(label))

        if key in cache:
            return cache[key]

        uri = self.point_uri(manifest, *key)

        if not self.exists(uri):
            raise FileNotFoundError(f"Interest-point table not found: {uri}")

        dataframe = self.read_parquet(uri)
        missing = {"x", "y", "z"}.difference(dataframe.columns)

        if missing:
            raise ValueError(f"Point table {uri} is missing columns {sorted(missing)}")

        points = dataframe[["x", "y", "z"]].to_numpy(dtype=np.float64, copy=False)
        cache[key] = points

        return points

    def remove_duplicate_landmarks(self, fixed_xyz, moving_xyz):
        landmarks = np.unique(np.hstack((fixed_xyz, moving_xyz)), axis=0)
        fixed_xyz = landmarks[:, :3]
        moving_xyz = landmarks[:, 3:6]

        _, fixed_inverse, fixed_counts = np.unique(
            fixed_xyz, axis=0, return_inverse=True, return_counts=True
        )

        _, moving_inverse, moving_counts = np.unique(
            moving_xyz, axis=0, return_inverse=True, return_counts=True
        )

        keep = (fixed_counts[fixed_inverse] == 1) & (moving_counts[moving_inverse] == 1)

        return fixed_xyz[keep], moving_xyz[keep]

    def load_landmarks(self):
        point_manifest, match_manifest = self.load_manifests()
        split_transforms = self.load_split_transforms()

        match_index_path = match_manifest.get("storage", {}).get("match_index", "matches/match_index.parquet")
        match_index_uri = self.resolve_uri(match_index_path)

        if not self.exists(match_index_uri):
            raise FileNotFoundError(f"Match index not found: {match_index_uri}")

        match_index = self.read_parquet(match_index_uri)
        required = {"timepoint", "setup", "label", "correspondences_path"}
        missing = required.difference(match_index.columns)

        if missing:
            raise ValueError(f"Match index is missing columns {sorted(missing)}")

        fixed_rows = match_index[match_index["setup"].astype(int) == self.fixed_setup_id]

        if fixed_rows.empty:
            raise RuntimeError(f"No match rows found for fixed setup {self.fixed_setup_id}")

        point_cache = {}
        fixed_landmarks = []
        moving_landmarks = []

        for row in fixed_rows.itertuples(index=False):
            correspondence_uri = self.resolve_uri(row.correspondences_path)

            if not self.exists(correspondence_uri):
                continue

            correspondences = self.read_parquet(correspondence_uri)

            if correspondences.empty:
                continue

            required = {"source_point_id", "target_point_id", "target_timepoint", "target_setup", "target_label"}
            missing = required.difference(correspondences.columns)

            if missing:
                raise ValueError(f"Correspondence table {correspondence_uri} is missing columns {sorted(missing)}")

            if self.moving_setup_ids is not None:
                correspondences = correspondences[
                    correspondences["target_setup"].astype(int).isin(self.moving_setup_ids)
                ]

            if correspondences.empty:
                continue

            source_points = self.load_points(
                point_manifest, point_cache, row.timepoint, row.setup, row.label
            )

            groups = correspondences.groupby(
                ["target_timepoint", "target_setup", "target_label"], sort=False, dropna=False
            )

            for (target_timepoint, target_setup, target_label), group in groups:
                target_timepoint = int(target_timepoint)
                target_setup = int(target_setup)
                target_label = str(target_label)

                if target_setup == self.fixed_setup_id:
                    continue

                transform_key = (target_timepoint, target_setup)

                if transform_key not in split_transforms:
                    raise RuntimeError(
                        f"No Image Splitting transform found for timepoint={target_timepoint}, setup={target_setup}"
                    )

                target_points = self.load_points(
                    point_manifest, point_cache, target_timepoint, target_setup, target_label
                )

                source_ids = group["source_point_id"].to_numpy(dtype=np.int64)
                target_ids = group["target_point_id"].to_numpy(dtype=np.int64)

                valid = (
                    (source_ids >= 0)
                    & (source_ids < len(source_points))
                    & (target_ids >= 0)
                    & (target_ids < len(target_points))
                )

                if not np.any(valid):
                    continue

                fixed_points = source_points[source_ids[valid]]
                moving_local = target_points[target_ids[valid]]
                moving_points = self.apply_transform(moving_local, split_transforms[transform_key])

                fixed_landmarks.append(fixed_points)
                moving_landmarks.append(moving_points)

        if not fixed_landmarks:
            raise RuntimeError("No fixed-to-moving split correspondences were loaded")

        fixed_xyz = np.vstack(fixed_landmarks)
        moving_xyz = np.vstack(moving_landmarks)

        finite = np.all(np.isfinite(fixed_xyz), axis=1) & np.all(np.isfinite(moving_xyz), axis=1)
        fixed_xyz, moving_xyz = fixed_xyz[finite], moving_xyz[finite]
        fixed_xyz, moving_xyz = self.remove_duplicate_landmarks(fixed_xyz, moving_xyz)

        if len(fixed_xyz) < 4:
            raise RuntimeError(f"TPS requires at least 4 unique landmarks, found {len(fixed_xyz)}")

        return fixed_xyz.astype(np.float32), moving_xyz.astype(np.float32)

    def convert_landmarks_to_isotropic_units(self, fixed_xyz, moving_xyz):
        fixed_spacing_xyz = np.asarray(self.get_spacing_zyx(self.fixed_root, 0))[::-1]
        moving_spacing_xyz = np.asarray(self.get_spacing_zyx(self.moving_root, 0))[::-1]
        isotropic_unit = fixed_spacing_xyz[1]

        fixed_xyz = fixed_xyz * fixed_spacing_xyz / isotropic_unit
        moving_xyz = moving_xyz * moving_spacing_xyz / isotropic_unit

        return fixed_xyz.astype(np.float32), moving_xyz.astype(np.float32)

    def create_output(self, fixed_shape_zyx, chunks_zyx, physical_spacing_zyx):
        output_path = self.output_path.rstrip("/")

        if output_path.startswith("s3://"):
            output_root = zarr.open_group(fsspec.get_mapper(output_path, create=True), mode="w")
        else:
            parent = os.path.dirname(output_path)

            if parent:
                os.makedirs(parent, exist_ok=True)

            if os.path.exists(output_path):
                shutil.rmtree(output_path)

            output_root = zarr.open_group(output_path, mode="w")

        output = output_root.create_dataset(
            "0",
            shape=fixed_shape_zyx + (3,),
            chunks=chunks_zyx + (3,),
            dtype=np.float32,
            fill_value=0,
            overwrite=True,
        )

        metadata = {
            "physical_spacing_zyx": physical_spacing_zyx.tolist(),
            "creation_level": self.scale_level,
            "unit_system": "isotropic-scale-0",
            "vector_axis_order": "zyx",
            "mapping": "fixed-to-moving",
            "interpolation": "thin_plate_spline",
            "tps_neighbors": self.tps_neighbors,
            "match_store_path": self.match_store_path,
            "split_xml_path": self.split_xml_path,
            "fixed_setup_id": self.fixed_setup_id,
            "moving_setup_ids": None if self.moving_setup_ids is None else sorted(self.moving_setup_ids),
        }

        output_root.attrs.update(metadata)
        output.attrs.update(metadata)

        return output_path

    def create_displacement_field(self):
        fixed_root = zarr.open(fsspec.get_mapper(self.fixed_root.rstrip("/")), mode="r")
        fixed_array = fixed_root if hasattr(fixed_root, "shape") else fixed_root[str(self.scale_level)]

        fixed_level0_spacing = np.asarray(self.get_spacing_zyx(self.fixed_root, 0), dtype=np.float64)
        fixed_level_spacing = np.asarray(self.get_spacing_zyx(self.fixed_root, self.scale_level), dtype=np.float64)
        fixed_shape_zyx = tuple(int(value) for value in fixed_array.shape[-3:])
        physical_spacing_zyx = fixed_level_spacing / fixed_level0_spacing[1]
        chunks_zyx = tuple(min(self.block_shape_zyx[axis], fixed_shape_zyx[axis]) for axis in range(3))

        fixed_xyz, moving_xyz = self.load_landmarks()
        fixed_xyz, moving_xyz = self.convert_landmarks_to_isotropic_units(fixed_xyz, moving_xyz)
        output_path = self.create_output(fixed_shape_zyx, chunks_zyx, physical_spacing_zyx)

        fixed_ref = ray.put(fixed_xyz)
        moving_ref = ray.put(moving_xyz)
        tps_neighbors = self.tps_neighbors
        block_landmark_limit = self.block_landmark_limit

        @ray.remote
        def process_field_block(block_index, block_min_zyx, block_max_zyx, fixed, moving):
            try:
                from itertools import product
                from scipy.interpolate import RBFInterpolator
                from scipy.spatial.distance import cdist

                block_shape_zyx = tuple(block_max_zyx[axis] - block_min_zyx[axis] for axis in range(3))
                zs = np.arange(block_min_zyx[0], block_max_zyx[0], dtype=np.float32) * physical_spacing_zyx[0]
                ys = np.arange(block_min_zyx[1], block_max_zyx[1], dtype=np.float32) * physical_spacing_zyx[1]
                xs = np.arange(block_min_zyx[2], block_max_zyx[2], dtype=np.float32) * physical_spacing_zyx[2]

                zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
                coords_zyx = np.stack((zz, yy, xx), axis=-1).reshape(-1, 3)
                coords_xyz = coords_zyx[:, ::-1]
                spacing_xyz = physical_spacing_zyx[::-1]

                coordinate_min = coords_xyz.min(axis=0)
                coordinate_range = coords_xyz.max(axis=0) - coordinate_min + spacing_xyz
                vertices = np.asarray(
                    list(product(*[
                        coordinate_min[axis] + np.arange(7, dtype=np.float32) * coordinate_range[axis] / 6
                        for axis in range(3)
                    ])),
                    dtype=np.float32,
                )

                count = min(block_landmark_limit, len(fixed))
                nearby = np.unique(np.argsort(cdist(vertices, fixed), axis=1)[:, :count])
                block_fixed = fixed[nearby]
                block_moving = moving[nearby]

                if len(block_fixed) < 4:
                    raise RuntimeError(f"Block has only {len(block_fixed)} usable landmarks")

                tps = RBFInterpolator(
                    block_fixed, block_moving, kernel="thin_plate_spline",
                    neighbors=min(tps_neighbors, len(block_fixed)),
                )

                midpoint = len(coords_xyz) // 2

                if midpoint:
                    source_xyz = np.vstack((tps(coords_xyz[:midpoint]), tps(coords_xyz[midpoint:])))
                else:
                    source_xyz = tps(coords_xyz)

                if not np.all(np.isfinite(source_xyz)):
                    raise RuntimeError("TPS produced non-finite coordinates")

                displacement_zyx = (
                    (source_xyz - coords_xyz)[:, ::-1]
                    .reshape(block_shape_zyx + (3,))
                    .astype(np.float32)
                )

                if output_path.startswith("s3://"):
                    worker_root = zarr.open_group(fsspec.get_mapper(output_path), mode="r+")
                else:
                    worker_root = zarr.open_group(output_path, mode="r+")

                spatial_slice = tuple(
                    slice(block_min_zyx[axis], block_max_zyx[axis]) for axis in range(3)
                )
                worker_root["0"][spatial_slice + (slice(None),)] = displacement_zyx

                return None

            except Exception as error:
                return {
                    "block_index": block_index,
                    "block_min_zyx": block_min_zyx,
                    "block_max_zyx": block_max_zyx,
                    "error": str(error),
                }

        futures = []
        block_index = 0

        for z0 in range(0, fixed_shape_zyx[0], chunks_zyx[0]):
            z1 = min(z0 + chunks_zyx[0], fixed_shape_zyx[0])

            for y0 in range(0, fixed_shape_zyx[1], chunks_zyx[1]):
                y1 = min(y0 + chunks_zyx[1], fixed_shape_zyx[1])

                for x0 in range(0, fixed_shape_zyx[2], chunks_zyx[2]):
                    x1 = min(x0 + chunks_zyx[2], fixed_shape_zyx[2])
                    futures.append(
                        process_field_block.remote(
                            block_index, (z0, y0, x0), (z1, y1, x1), fixed_ref, moving_ref
                        )
                    )
                    block_index += 1

        failed = [result for result in ray.get(futures) if result is not None]

        if failed:
            raise RuntimeError(f"{len(failed)} TPS displacement blocks failed: {failed[:3]}")

        return output_path, fixed_xyz, moving_xyz
    
    def run(self, landmark_path, output_level):
        script = textwrap.dedent(f"""
            import ray
            from Rhapso.r2r.create_displacement_field import CreateDisplacementField
            from Rhapso.r2r.generate_landmark_overlay import GenerateLandmarkOverlay

            ray.init(address="auto")

            field = CreateDisplacementField(
                {self.fixed_root!r}, {self.moving_root!r}, {self.match_store_path!r},
                {self.split_xml_path!r}, {self.output_path!r}, {self.scale_level!r},
                {self.fixed_setup_id!r}, {self.block_shape_zyx!r},
                {sorted(self.moving_setup_ids) if self.moving_setup_ids is not None else None!r},
            )

            output_path, fixed_xyz, moving_xyz = field.create_displacement_field()

            GenerateLandmarkOverlay(
                {self.fixed_root!r}, {landmark_path!r}, {output_level!r}, {self.block_shape_zyx!r}
            ).generate_landmark_overlay(fixed_xyz, moving_xyz)
        """).strip()

        encoded = base64.b64encode(script.encode()).decode()
        command = f"printf %s {shlex.quote(encoded)} | base64 -d | {shlex.quote(REMOTE_PYTHON)}"

        subprocess.run(
            ["ray", "exec", CLUSTER_YML, command],
            check=True,
            cwd=CLUSTER_DIR,
        )

        return self.output_path.rstrip("/")
