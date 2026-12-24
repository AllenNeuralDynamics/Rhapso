import os
import shutil
import fsspec
import numpy as np
import ray
import zarr

class GenerateLandmarkOverlay:
    def __init__(self, fixed_root, output_path, output_level, block_shape_zyx):
        self.fixed_root = fixed_root.rstrip("/")
        self.output_path = output_path.rstrip("/")
        self.output_level = int(output_level)
        self.block_shape_zyx = tuple(int(value) for value in block_shape_zyx)

        self.fixed_half_size = 2
        self.moving_half_size = 4
        self.square_thickness = 1

    def get_store(self, path, create=False):
        if path.startswith("s3://"):
            return fsspec.get_mapper(path, create=create)

        return path

    def open_root(self, path, mode="r"):
        return zarr.open(self.get_store(path, create=mode != "r"), mode=mode)

    def remove_existing_output(self):
        if self.output_path.startswith("s3://"):
            fs, path = fsspec.core.url_to_fs(self.output_path)

            if fs.exists(path):
                fs.rm(path, recursive=True)

            return

        if os.path.exists(self.output_path):
            shutil.rmtree(self.output_path)

        parent = os.path.dirname(self.output_path)

        if parent:
            os.makedirs(parent, exist_ok=True)

    def detect_zarr_format(self, path):
        fs, filesystem_path = fsspec.core.url_to_fs(path)
        filesystem_path = filesystem_path.rstrip("/")

        return 3 if fs.exists(f"{filesystem_path}/zarr.json") else 2

    def get_fixed_multiscale(self):
        root = self.open_root(self.fixed_root)

        if "multiscales" not in root.attrs:
            raise RuntimeError(f"Fixed root has no multiscales metadata: {self.fixed_root}")

        multiscale = root.attrs["multiscales"][0]
        level_metadata = next(dataset for dataset in multiscale["datasets"] if str(dataset["path"]).strip("/") == str(self.output_level))

        return root, multiscale, level_metadata

    def get_output_spacing_zyx(self):
        root, _, level_metadata = self.get_fixed_multiscale()

        level0_metadata = next(dataset for dataset in root.attrs["multiscales"][0]["datasets"] if str(dataset["path"]).strip("/") == "0")
        level_scale = next(transform["scale"] for transform in level_metadata["coordinateTransformations"] if transform["type"] == "scale")
        level0_scale = next(transform["scale"] for transform in level0_metadata["coordinateTransformations"] if transform["type"] == "scale")

        level_scale_zyx = np.asarray(level_scale[-3:], dtype=np.float32)
        level0_scale_zyx = np.asarray(level0_scale[-3:], dtype=np.float32)

        return level_scale_zyx / float(level0_scale_zyx[1])

    def create_output(self):
        self.remove_existing_output()

        fixed_root, fixed_multiscale, level_metadata = self.get_fixed_multiscale()
        fixed_array = fixed_root[str(self.output_level)]

        shape = tuple(int(value) for value in fixed_array.shape)
        leading_shape = shape[:-3]
        spatial_shape_zyx = shape[-3:]

        chunks_zyx = tuple(min(self.block_shape_zyx[axis], spatial_shape_zyx[axis]) for axis in range(3))
        chunks = (1,) * len(leading_shape) + chunks_zyx

        output_root = zarr.open_group(store=self.get_store(self.output_path, create=True), mode="w", zarr_format=self.detect_zarr_format(self.fixed_root))
        output_root.create_array("0", shape=shape, chunks=chunks, dtype=np.uint8, fill_value=0, overwrite=True)

        coordinate_transformations = []

        for transform in level_metadata.get("coordinateTransformations", []):
            copied = dict(transform)

            if "scale" in copied:
                copied["scale"] = [float(value) for value in copied["scale"]]

            if "translation" in copied:
                copied["translation"] = [float(value) for value in copied["translation"]]

            coordinate_transformations.append(copied)

        output_root.attrs["multiscales"] = [{
            "version": fixed_multiscale.get("version", "0.4"),
            "name": "landmarks",
            "axes": [dict(axis) for axis in fixed_multiscale["axes"]],
            "datasets": [{"path": "0", "coordinateTransformations": coordinate_transformations}],
        }]

        return shape, chunks

    def add_stamp_to_chunks(self, chunk_stamps, center_zyx, half_size, marker_type, spatial_shape_zyx, chunk_shape_zyx):
        center_zyx = np.asarray(center_zyx, dtype=np.int64)
        start = np.maximum(center_zyx - half_size, 0)
        stop = np.minimum(center_zyx + half_size + 1, spatial_shape_zyx)

        if np.any(stop <= start):
            return

        first_chunk = start // chunk_shape_zyx
        last_chunk = (stop - 1) // chunk_shape_zyx

        for cz in range(int(first_chunk[0]), int(last_chunk[0]) + 1):
            for cy in range(int(first_chunk[1]), int(last_chunk[1]) + 1):
                for cx in range(int(first_chunk[2]), int(last_chunk[2]) + 1):
                    chunk_stamps.setdefault((cz, cy, cx), []).append((center_zyx, half_size, marker_type))

    def build_chunk_stamps(self, fixed_voxels_zyx, moving_voxels_zyx, spatial_shape_zyx, chunk_shape_zyx):
        chunk_stamps = {}

        for center in fixed_voxels_zyx:
            self.add_stamp_to_chunks(chunk_stamps, center, self.fixed_half_size, 1, spatial_shape_zyx, chunk_shape_zyx)

        for center in moving_voxels_zyx:
            self.add_stamp_to_chunks(chunk_stamps, center, self.moving_half_size, 2, spatial_shape_zyx, chunk_shape_zyx)

        return chunk_stamps

    def generate_landmark_overlay(self, fixed_xyz, moving_xyz):
        fixed_xyz = np.asarray(fixed_xyz, dtype=np.float32)
        moving_xyz = np.asarray(moving_xyz, dtype=np.float32)

        if fixed_xyz.shape != moving_xyz.shape:
            raise ValueError(f"Fixed and moving landmark shapes do not match: {fixed_xyz.shape} vs {moving_xyz.shape}")

        if fixed_xyz.ndim != 2 or fixed_xyz.shape[1] != 3:
            raise ValueError(f"Expected landmark arrays with shape (N, 3), got {fixed_xyz.shape}")

        print(f"Matched landmark pairs: {len(fixed_xyz)}")

        output_spacing_zyx = self.get_output_spacing_zyx()

        fixed_voxels_zyx = np.rint(fixed_xyz[:, ::-1] / output_spacing_zyx[None, :]).astype(np.int64)
        moving_voxels_zyx = fixed_voxels_zyx.copy()

        output_shape, output_chunks = self.create_output()

        spatial_shape_zyx = np.asarray(output_shape[-3:], dtype=np.int64)
        chunk_shape_zyx = np.asarray(output_chunks[-3:], dtype=np.int64)

        valid = np.all((fixed_voxels_zyx >= 0) & (fixed_voxels_zyx < spatial_shape_zyx[None, :]), axis=1)

        fixed_voxels_zyx = fixed_voxels_zyx[valid]
        moving_voxels_zyx = moving_voxels_zyx[valid]

        print(f"Landmark pairs inside output: {len(fixed_voxels_zyx)}/{len(fixed_xyz)}")
        print(f"Moving landmarks inside output: {len(moving_voxels_zyx)}/{len(moving_xyz)}")

        chunk_stamps = self.build_chunk_stamps(fixed_voxels_zyx, moving_voxels_zyx, spatial_shape_zyx, chunk_shape_zyx)

        output_path = self.output_path
        square_thickness = self.square_thickness
        leading_dims = len(output_shape) - 3

        @ray.remote
        def write_chunk(chunk_key, stamps):
            if output_path.startswith("s3://"):
                output_root = zarr.open_group(fsspec.get_mapper(output_path), mode="r+")
            else:
                output_root = zarr.open_group(output_path, mode="r+")

            output = output_root["0"]

            chunk_start = np.asarray(chunk_key, dtype=np.int64) * chunk_shape_zyx
            chunk_stop = np.minimum(chunk_start + chunk_shape_zyx, spatial_shape_zyx)
            block_shape = tuple(int(value) for value in chunk_stop - chunk_start)
            block = np.zeros(block_shape, dtype=np.uint8)

            for marker_type in (2, 1):
                for center_zyx, half_size, stamp_type in stamps:
                    if stamp_type != marker_type:
                        continue

                    center = center_zyx - chunk_start
                    start = np.maximum(center - half_size, 0)
                    stop = np.minimum(center + half_size + 1, block_shape)

                    if np.any(stop <= start):
                        continue

                    z = np.arange(start[0], stop[0]) - center[0]
                    y = np.arange(start[1], stop[1]) - center[1]
                    x = np.arange(start[2], stop[2]) - center[2]

                    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
                    distance = np.maximum.reduce([np.abs(zz), np.abs(yy), np.abs(xx)])
                    mask = (distance <= half_size) & (distance > half_size - square_thickness)

                    region = block[start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]]
                    region[mask] = marker_type

            spatial_slices = tuple(slice(int(chunk_start[axis]), int(chunk_stop[axis])) for axis in range(3))
            output[(0,) * leading_dims + spatial_slices] = block

            return None

        print(f"Writing {len(chunk_stamps)} landmark chunks")

        futures = [write_chunk.remote(chunk_key, stamps) for chunk_key, stamps in chunk_stamps.items()]
        ray.get(futures)

        print(f"Landmark overlay written: {self.output_path}")

        return self.output_path
    