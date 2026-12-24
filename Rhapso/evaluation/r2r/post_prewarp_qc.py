import base64
import io
import shlex
import subprocess
import textwrap
import traceback
import boto3
import fsspec
import numpy as np
import ray
import zarr
from PIL import Image
from scipy.ndimage import affine_transform

from Rhapso.r2r.registration_and_alignment import REMOTE_PYTHON, CLUSTER_DIR, CLUSTER_YML


def get_s3_credentials():
    credentials = boto3.Session().get_credentials()
    if credentials is None:
        raise RuntimeError("Unable to load AWS credentials on the Ray head node")
    frozen = credentials.get_frozen_credentials()
    options = {
        "key": frozen.access_key,
        "secret": frozen.secret_key,
    }
    if frozen.token:
        options["token"] = frozen.token
    return options


def storage_options(path, s3_credentials=None):
    if path.startswith("s3://"):
        return s3_credentials or {}
    return {}


def open_root(path, s3_credentials=None):
    mapper = fsspec.get_mapper(
        path.rstrip("/"),
        **storage_options(path, s3_credentials),
    )
    return zarr.open(mapper, mode="r")


def get_array(root_path, level, s3_credentials=None):
    root = open_root(root_path, s3_credentials)
    array = root if hasattr(root, "shape") else root[str(level)]
    if array.ndim not in (3, 5):
        raise RuntimeError(
            f"Expected a 3D or 5D image at {root_path}, found shape {array.shape}"
        )
    return array


def spatial_shape_zyx(array):
    return tuple(int(value) for value in array.shape[-3:])


def spatial_chunks_zyx(array):
    return tuple(int(value) for value in array.chunks[-3:])


def read_spatial_block(array, slices_zyx):
    prefix = (0,) * (array.ndim - 3)
    return np.asarray(array[prefix + slices_zyx])


def level_spacing_zyx(root_path, level, s3_credentials=None):
    return level_geometry_zyx(root_path, level, s3_credentials)[0]


def level_geometry_zyx(root_path, level, s3_credentials=None):
    root = open_root(root_path, s3_credentials)
    if "multiscales" not in root.attrs:
        raise RuntimeError(f"No multiscales metadata found at {root_path}")
    dataset = next(
        dataset for dataset in root.attrs["multiscales"][0]["datasets"]
        if str(dataset["path"]).strip("/") == str(level)
    )
    spacing = np.ones(3, dtype=np.float64)
    origin = np.zeros(3, dtype=np.float64)
    transforms = list(dataset["coordinateTransformations"])
    transforms += root.attrs["multiscales"][0].get("coordinateTransformations", [])
    for transform in transforms:
        if transform["type"] == "scale":
            scale = np.asarray(transform["scale"][-3:], dtype=np.float64)
            spacing *= scale
            origin *= scale
        elif transform["type"] == "translation":
            origin += np.asarray(transform["translation"][-3:], dtype=np.float64)
        elif transform["type"] != "identity":
            raise ValueError(f"Unsupported grid transform at {root_path}: {transform['type']}")
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0) or not np.all(np.isfinite(origin)):
        raise ValueError(f"Invalid image grid at {root_path}")
    return spacing, origin


def sampling_grid(root_path, level, stride_zyx, s3_credentials=None):
    array = get_array(root_path, level, s3_credentials)
    spacing, origin = level_geometry_zyx(root_path, level, s3_credentials)
    shape = np.asarray(spatial_shape_zyx(array), dtype=np.int64)
    stride = np.asarray(stride_zyx, dtype=np.int64)

    return {
        "spacing": spacing * stride,
        "origin": origin,
        "shape": (shape + stride - 1) // stride,
        "stride": tuple(int(value) for value in stride),
        "source_spacing": spacing,
        "source_shape": shape,
    }


def resolve_target_level(root_path, target_spacing_zyx, s3_credentials=None):
    """Choose a pyramid level using the fixed image's physical QC spacing."""
    root = open_root(root_path, s3_credentials)
    target = np.asarray(target_spacing_zyx, dtype=np.float64)
    candidates = []

    for dataset in root.attrs["multiscales"][0]["datasets"]:
        level = str(dataset["path"]).strip("/")
        spacing, _ = level_geometry_zyx(root_path, level, s3_credentials)
        candidates.append((level, spacing))

    usable = [
        item for item in candidates
        if np.all(item[1] <= target * (1 + 1e-6))
    ]

    if usable:
        return max(usable, key=lambda item: float(np.prod(item[1])))[0]

    return min(candidates, key=lambda item: float(np.prod(item[1])))[0]


def shared_crop(grids):
    """Define one fixed-anchored QC grid over the common physical extent."""
    reference = grids[0]
    spacing = np.asarray(reference["spacing"], dtype=np.float64)
    origin = np.asarray(reference["origin"], dtype=np.float64)

    lower = np.max([grid["origin"] for grid in grids], axis=0)
    upper = np.min([
        grid["origin"] + (grid["source_shape"] - 1) * grid["source_spacing"]
        for grid in grids
    ], axis=0)

    if np.any(upper < lower):
        raise ValueError("Fixed, warped moving, and landmark grids have no shared QC extent")

    start = np.ceil((lower - origin) / spacing - 1e-7).astype(np.int64)
    stop = np.floor((upper - origin) / spacing + 1e-7).astype(np.int64) + 1

    if np.any(stop <= start):
        raise ValueError("Shared physical extent contains no samples at the requested QC spacing")

    shape = tuple(int(value) for value in stop - start)

    for grid in grids:
        grid["target_origin"] = origin + start * spacing
        grid["target_spacing"] = spacing.copy()
        grid["target_shape"] = shape
        grid["overlap_lower"] = lower.copy()
        grid["overlap_upper"] = upper.copy()

    return shape


def resample_image_block(array, slices_zyx, grid):
    """Read a bounded source region and interpolate onto a 3D QC block."""
    target_start = np.asarray([part.start for part in slices_zyx], dtype=np.int64)
    target_stop = np.asarray([part.stop for part in slices_zyx], dtype=np.int64)

    ratio = grid["target_spacing"] / grid["source_spacing"]
    offset = (grid["target_origin"] - grid["origin"]) / grid["source_spacing"]

    first = offset + target_start * ratio
    last = offset + (target_stop - 1) * ratio

    source_start = np.maximum(np.floor(first).astype(np.int64), 0)
    source_stop = np.minimum(
        np.ceil(last).astype(np.int64) + 1,
        grid["source_shape"],
    )

    if np.any(source_stop <= source_start):
        raise ValueError("QC block has no source support")

    source_slices = tuple(
        slice(int(start), int(stop))
        for start, stop in zip(source_start, source_stop)
    )
    block = read_spatial_block(array, source_slices)

    return affine_transform(
        block,
        matrix=np.diag(ratio),
        offset=first - source_start,
        output_shape=tuple(int(value) for value in target_stop - target_start),
        output=np.float32,
        order=1,
        mode="nearest",
        prefilter=False,
    )


def cropped_blocks(shape_zyx, chunks_zyx, stride_zyx, crop_start, crop_stop):
    """Clip reads on every axis before MIP calculation, including depth."""
    lower = np.asarray(crop_start) * np.asarray(stride_zyx)
    upper = np.minimum(np.asarray(crop_stop) * np.asarray(stride_zyx), shape_zyx)
    result = []
    for block in build_blocks(shape_zyx, chunks_zyx):
        clipped = tuple(slice(max(part.start, int(lower[axis])), min(part.stop, int(upper[axis])))
                        for axis, part in enumerate(block))
        if all(part.start < part.stop for part in clipped):
            result.append(clipped)
    return result


def resolve_sampling(root_path, downsample_xyz, s3_credentials=None):
    root = open_root(root_path, s3_credentials)
    if "multiscales" not in root.attrs:
        raise RuntimeError(f"No multiscales metadata found at {root_path}")
    target_xyz = np.asarray(downsample_xyz, dtype=np.float64)
    datasets = root.attrs["multiscales"][0]["datasets"]
    base = next(dataset for dataset in datasets if str(dataset["path"]).strip("/") == "0")
    base_spacing_zyx = np.asarray(
        next(
            transform["scale"] for transform in base["coordinateTransformations"]
            if transform["type"] == "scale"
        )[-3:],
        dtype=np.float64,
    )
    candidates = []
    for dataset in datasets:
        level = str(dataset["path"]).strip("/")
        spacing_zyx = np.asarray(
            next(
                transform["scale"] for transform in dataset["coordinateTransformations"]
                if transform["type"] == "scale"
            )[-3:],
            dtype=np.float64,
        )
        level_downsample_xyz = (spacing_zyx / base_spacing_zyx)[::-1]
        residual_xyz = target_xyz / level_downsample_xyz
        rounded = np.rint(residual_xyz)
        if np.all(residual_xyz >= 1.0 - 1e-6) and np.allclose(
            residual_xyz, rounded, rtol=1e-4, atol=1e-4
        ):
            candidates.append(
                (
                    np.prod(level_downsample_xyz),
                    level,
                    tuple(rounded.astype(np.int64)[::-1]),
                )
            )
    if not candidates:
        raise ValueError(
            f"Downsample XYZ {tuple(target_xyz)} cannot be represented by {root_path}"
        )
    _, level, stride_zyx = max(candidates, key=lambda candidate: candidate[0])
    return level, stride_zyx


def build_blocks(shape_zyx, chunks_zyx):
    blocks = []
    for z0 in range(0, shape_zyx[0], chunks_zyx[0]):
        z1 = min(z0 + chunks_zyx[0], shape_zyx[0])
        for y0 in range(0, shape_zyx[1], chunks_zyx[1]):
            y1 = min(y0 + chunks_zyx[1], shape_zyx[1])
            for x0 in range(0, shape_zyx[2], chunks_zyx[2]):
                x1 = min(x0 + chunks_zyx[2], shape_zyx[2])
                blocks.append((slice(z0, z1), slice(y0, y1), slice(x0, x1)))
    return blocks


def sample_block(block, slices_zyx, stride_zyx):
    block_start = np.asarray([value.start for value in slices_zyx], dtype=np.int64)
    stride = np.asarray(stride_zyx, dtype=np.int64)
    offset = (-block_start) % stride
    sampled = block[offset[0]::stride[0], offset[1]::stride[1], offset[2]::stride[2]]
    if 0 in sampled.shape:
        return None
    sample_start = (block_start + offset) // stride
    sample_stop = sample_start + np.asarray(sampled.shape, dtype=np.int64)
    return sample_start, sample_stop, sampled


@ray.remote
def project_image_block(root_path, level, slices_zyx, grid, s3_credentials):
    try:
        array = get_array(root_path, level, s3_credentials)
        sampled = resample_image_block(array, slices_zyx, grid)

        return {
            "projection": {
                "sample_start_zyx": [part.start for part in slices_zyx],
                "sample_stop_zyx": [part.stop for part in slices_zyx],
                "mip_xy": sampled.max(axis=0),
                "mip_xz": sampled.max(axis=1),
            }
        }
    except Exception as error:
        return {
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "block_start_zyx": [part.start for part in slices_zyx],
            "block_stop_zyx": [part.stop for part in slices_zyx],
        }


@ray.remote
def project_landmark_block(root_path, level, slices_zyx, grid, s3_credentials):
    try:
        array = get_array(root_path, level, s3_credentials)
        block = read_spatial_block(array, slices_zyx)
        local = np.column_stack(np.nonzero(block))

        if not len(local):
            return {"landmarks": None}

        start = np.asarray([part.start for part in slices_zyx], dtype=np.int64)
        physical = grid["origin"] + (local + start) * grid["source_spacing"]

        sampled = np.floor(
            (physical - grid["target_origin"]) / grid["target_spacing"] + 0.5
        ).astype(np.int64)

        valid = np.all(
            (sampled >= 0) & (sampled < np.asarray(grid["target_shape"])),
            axis=1,
        )

        return {
            "landmarks": {
                "sampled_zyx": sampled[valid],
                "values": block[tuple(local.T)][valid].astype(np.uint8, copy=False),
            }
        }
    except Exception as error:
        return {
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "block_start_zyx": [part.start for part in slices_zyx],
            "block_stop_zyx": [part.stop for part in slices_zyx],
        }


class PostPrewarpQC:

    def __init__(
        self,
        fixed_root,
        warped_moving_root,
        landmark_path,
        output_dir,
        downsample_xyz=(4, 4, 1),
        batch_size=64,
    ):
        self.fixed_root = fixed_root.rstrip("/")
        self.warped_moving_root = warped_moving_root.rstrip("/")
        self.landmark_path = landmark_path.rstrip("/")
        self.output_dir = output_dir.rstrip("/")
        self.downsample_xyz = tuple(int(value) for value in downsample_xyz)
        self.batch_size = int(batch_size)

    def merge_image_projection(self, mip_xy, mip_xz, projection, crop_start=(0, 0, 0)):
        if projection is None:
            return
        z0, y0, x0 = np.asarray(projection["sample_start_zyx"]) - crop_start
        z1, y1, x1 = np.asarray(projection["sample_stop_zyx"]) - crop_start
        xy = np.asarray(projection["mip_xy"], dtype=mip_xy.dtype)
        xz = np.asarray(projection["mip_xz"], dtype=mip_xz.dtype)
        xy_region = mip_xy[y0:y1, x0:x1]
        xz_region = mip_xz[z0:z1, x0:x1]
        np.maximum(xy_region, xy, out=xy_region)
        np.maximum(xz_region, xz, out=xz_region)

    def project_image(self, root_path, level, label, s3_credentials, grid):
        array = get_array(root_path, level, s3_credentials)
        shape = grid["target_shape"]

        mip_xy = np.zeros(shape[1:], dtype=np.float32)
        mip_xz = np.zeros((shape[0], shape[2]), dtype=np.float32)

        # Keep each source read approximately the size of a native chunk.
        ratio = grid["target_spacing"] / grid["source_spacing"]
        chunks = np.asarray(spatial_chunks_zyx(array))
        qc_chunks = np.maximum(
            1,
            np.minimum(np.floor(chunks / ratio), (64, 256, 256)),
        ).astype(np.int64)

        blocks = build_blocks(shape, tuple(int(value) for value in qc_chunks))
        pending = [
            project_image_block.remote(root_path, level, block, grid, s3_credentials)
            for block in blocks
        ]

        failures = []
        completed = 0

        while pending:
            done, pending = ray.wait(
                pending,
                num_returns=min(self.batch_size, len(pending)),
            )

            for result in ray.get(done):
                if "error" in result:
                    failures.append(result)
                else:
                    self.merge_image_projection(mip_xy, mip_xz, result["projection"])

            completed += len(done)
            if completed == len(blocks) or completed % 500 == 0:
                print(f"{label}: {completed}/{len(blocks)} blocks")

        self.raise_failures(label, failures)
        return mip_xy, mip_xz, shape

    def landmark_grid(self, s3_credentials):
        return sampling_grid(self.landmark_path, "0", (1, 1, 1), s3_credentials)

    def project_landmarks(self, grid, s3_credentials):
        array = get_array(self.landmark_path, "0", s3_credentials)
        shape = grid["target_shape"]

        fixed_xy = np.zeros(shape[1:], dtype=bool)
        moving_xy = np.zeros(shape[1:], dtype=bool)
        fixed_xz = np.zeros((shape[0], shape[2]), dtype=bool)
        moving_xz = np.zeros((shape[0], shape[2]), dtype=bool)

        start = np.maximum(
            0,
            np.ceil(
                (grid["overlap_lower"] - grid["origin"]) / grid["source_spacing"] - 1e-7
            ),
        ).astype(np.int64)

        stop = np.minimum(
            grid["source_shape"],
            np.floor(
                (grid["overlap_upper"] - grid["origin"]) / grid["source_spacing"] + 1e-7
            ) + 1,
        ).astype(np.int64)

        blocks = cropped_blocks(
            spatial_shape_zyx(array), spatial_chunks_zyx(array),
            (1, 1, 1), start, stop,
        )
        pending = [
            project_landmark_block.remote(
                self.landmark_path, "0", block, grid, s3_credentials
            )
            for block in blocks
        ]

        failures = []
        completed = 0

        while pending:
            done, pending = ray.wait(
                pending,
                num_returns=min(self.batch_size, len(pending)),
            )

            for result in ray.get(done):
                if "error" in result:
                    failures.append(result)
                    continue

                landmarks = result["landmarks"]
                if landmarks is None:
                    continue

                points = np.asarray(landmarks["sampled_zyx"], dtype=np.int64)
                values = np.asarray(landmarks["values"], dtype=np.uint8)

                for label, xy, xz in (
                    (1, fixed_xy, fixed_xz),
                    (2, moving_xy, moving_xz),
                ):
                    selected = points[values == label]
                    if len(selected):
                        xy[selected[:, 1], selected[:, 2]] = True
                        xz[selected[:, 0], selected[:, 2]] = True

            completed += len(done)
            if completed == len(blocks) or completed % 500 == 0:
                print(f"Landmark MIPs: {completed}/{len(blocks)} blocks")

        self.raise_failures("Landmark MIPs", failures)

        return (
            self.hollow_mask(fixed_xy) | self.hollow_mask(moving_xy),
            self.hollow_mask(fixed_xz) | self.hollow_mask(moving_xz),
        )

    def run_qc(self):
        print("\n=== POST PREWARP QC ===")
        if not ray.is_initialized():
            ray.init(address="auto")

        s3_credentials = get_s3_credentials()

        fixed_level, fixed_stride = resolve_sampling(
            self.fixed_root, self.downsample_xyz, s3_credentials
        )
        fixed_grid = sampling_grid(
            self.fixed_root, fixed_level, fixed_stride, s3_credentials
        )

        moving_level = resolve_target_level(
            self.warped_moving_root, fixed_grid["spacing"], s3_credentials
        )
        moving_grid = sampling_grid(
            self.warped_moving_root, moving_level, (1, 1, 1), s3_credentials
        )
        landmark_grid = self.landmark_grid(s3_credentials)

        common_shape = shared_crop([fixed_grid, moving_grid, landmark_grid])

        print(f"Requested downsample XYZ: {self.downsample_xyz}")
        print(f"Fixed level={fixed_level}, residual stride ZYX={fixed_stride}")
        print(f"Warped moving level={moving_level}")
        print(f"Shared QC shape ZYX: {common_shape}")
        print(f"QC spacing ZYX: {tuple(fixed_grid['target_spacing'])}")
        print(f"QC origin ZYX: {tuple(fixed_grid['target_origin'])}")

        for label, grid in (
            ("Fixed", fixed_grid),
            ("Warped moving", moving_grid),
            ("Landmarks", landmark_grid),
        ):
            print(
                f"{label} source origin={tuple(grid['origin'])}, "
                f"spacing={tuple(grid['source_spacing'])}, "
                f"shape={tuple(grid['source_shape'])}"
            )

        fixed_xy, fixed_xz, fixed_shape = self.project_image(
            self.fixed_root, fixed_level, "Fixed MIPs", s3_credentials, fixed_grid
        )
        moving_xy, moving_xz, moving_shape = self.project_image(
            self.warped_moving_root, moving_level,
            "Warped moving MIPs", s3_credentials, moving_grid,
        )
        landmark_xy, landmark_xz = self.project_landmarks(
            landmark_grid, s3_credentials
        )

        metrics_dir = f"{self.output_dir}/metrics"
        clean_xy_path = f"{metrics_dir}/post_prewarp.registration_overlay_clean.png"
        overlay_xy_path = f"{metrics_dir}/post_prewarp.registration_overlay.png"
        clean_xz_path = f"{metrics_dir}/post_prewarp.registration_overlay_clean_xz.png"
        overlay_xz_path = f"{metrics_dir}/post_prewarp.registration_overlay_xz.png"

        self.write_png(
            self.composite(fixed_xy, moving_xy),
            clean_xy_path, s3_credentials,
        )
        self.write_png(
            self.composite(fixed_xy, moving_xy, landmark_xy),
            overlay_xy_path, s3_credentials,
        )
        self.write_png(
            self.composite(fixed_xz, moving_xz),
            clean_xz_path, s3_credentials,
        )
        self.write_png(
            self.composite(fixed_xz, moving_xz, landmark_xz),
            overlay_xz_path, s3_credentials,
        )

        print(f"Saved clean XY: {clean_xy_path}")
        print(f"Saved landmarks XY: {overlay_xy_path}")
        print(f"Saved clean XZ: {clean_xz_path}")
        print(f"Saved landmarks XZ: {overlay_xz_path}")

        return {
            "clean_xy": clean_xy_path,
            "overlay_xy": overlay_xy_path,
            "clean_xz": clean_xz_path,
            "overlay_xz": overlay_xz_path,
        }

    def hollow_mask(self, mask):
        mask = np.asarray(mask, dtype=bool)
        if not np.any(mask):
            return mask
        padded = np.pad(mask, 1, mode="constant", constant_values=False)
        interior = np.ones(mask.shape, dtype=bool)
        for y_offset in range(3):
            for x_offset in range(3):
                interior &= padded[
                    y_offset:y_offset + mask.shape[0],
                    x_offset:x_offset + mask.shape[1],
                ]
        return mask & ~interior

    def raise_failures(self, label, failures):
        if not failures:
            return
        for failure in failures[:3]:
            print("\n" + "=" * 100)
            print(f"{label} block: {failure['block_start_zyx']} -> {failure['block_stop_zyx']}")
            print(f"{failure['error_type']}: {failure['error']}")
            print(failure["traceback"])
        raise RuntimeError(f"{len(failures)} {label} blocks failed")

    def normalize(self, image):
        image = np.asarray(image, dtype=np.float32)
        valid = image[np.isfinite(image) & (image > 0)]
        if not len(valid):
            return np.zeros(image.shape, dtype=np.uint8)
        low, high = np.percentile(valid, [1, 99])
        return np.rint(
            np.clip((image - low) / max(high - low, 1), 0, 1) * 255
        ).astype(np.uint8)

    def composite(self, fixed_mip, moving_mip, landmark_mask=None):
        rgb = np.zeros((*fixed_mip.shape, 3), dtype=np.uint8)
        rgb[..., 0] = self.normalize(moving_mip)
        rgb[..., 1] = self.normalize(fixed_mip)
        if landmark_mask is not None:
            rgb[landmark_mask] = (255, 0, 255)
        return rgb

    def write_png(self, image, uri, s3_credentials):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        fs, path = fsspec.core.url_to_fs(
            uri,
            **storage_options(uri, s3_credentials),
        )
        parent = path.rsplit("/", 1)[0] if "/" in path else ""
        if parent:
            fs.makedirs(parent, exist_ok=True)
        with fs.open(path, "wb") as file:
            file.write(buffer.getvalue())

    def run(self):
        script = textwrap.dedent(f"""
            from Rhapso.evaluation.post_prewarp_qc import PostPrewarpQC
            PostPrewarpQC(
                fixed_root={self.fixed_root!r},
                warped_moving_root={self.warped_moving_root!r},
                landmark_path={self.landmark_path!r},
                output_dir={self.output_dir!r},
                downsample_xyz={self.downsample_xyz!r},
                batch_size={self.batch_size!r},
            ).run_qc()
        """).strip()
        encoded = base64.b64encode(script.encode()).decode()
        command = f"printf %s {shlex.quote(encoded)} | base64 -d | {shlex.quote(REMOTE_PYTHON)}"
        subprocess.run(
            ["ray", "exec", CLUSTER_YML, command],
            check=True,
            cwd=CLUSTER_DIR,
        )
