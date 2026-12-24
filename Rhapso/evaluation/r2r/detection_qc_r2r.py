"""R2R detection QC, run after detection and before matching."""

import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

import boto3
import dask.array as da
import fsspec
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ray
import s3fs
import zarr
from scipy.ndimage import affine_transform


def _open_group(root):
    if root.startswith("s3://"):
        try:
            return zarr.open_group(
                fsspec.get_mapper(root, anon=False),
                mode="r",
            )
        except Exception:
            return zarr.open_group(
                fsspec.get_mapper(root, anon=True),
                mode="r",
            )

    return zarr.open_group(
        str(Path(root).expanduser()),
        mode="r",
    )


def _open_image_level(root, level):
    path = f"{root.rstrip('/')}/{level}"

    if root.startswith("s3://"):
        try:
            s3 = s3fs.S3FileSystem(
                anon=False,
                skip_instance_cache=True,
            )
            arr = da.from_zarr(
                s3fs.S3Map(root=path, s3=s3, check=False)
            )
        except Exception:
            s3 = s3fs.S3FileSystem(
                anon=True,
                skip_instance_cache=True,
            )
            arr = da.from_zarr(
                s3fs.S3Map(root=path, s3=s3, check=False)
            )
    else:
        arr = da.from_zarr(str(Path(path).expanduser()))

    if arr.ndim == 5:
        return arr[0, 0]

    if arr.ndim == 3:
        return arr

    raise RuntimeError(f"Unexpected image shape: {arr.shape}")


def _open_sampled_image(root, level, stride_zyx):
    arr = _open_image_level(root, level)
    sz, sy, sx = stride_zyx
    return arr[::sz, ::sy, ::sx]


def _resolve_sampling(root, downsample_xyz):
    target_xyz = np.asarray(downsample_xyz, dtype=np.float64)
    group = _open_group(root)
    datasets = group.attrs["multiscales"][0]["datasets"]

    base = next(
        d
        for d in datasets
        if str(d["path"]).strip("/") == "0"
    )

    base_scale_zyx = np.asarray(
        next(
            t
            for t in base["coordinateTransformations"]
            if t["type"] == "scale"
        )["scale"][-3:],
        dtype=np.float64,
    )

    candidates = []

    for dataset in datasets:
        level = str(dataset["path"]).strip("/")

        scale_zyx = np.asarray(
            next(
                t
                for t in dataset["coordinateTransformations"]
                if t["type"] == "scale"
            )["scale"][-3:],
            dtype=np.float64,
        )

        level_ds_xyz = (scale_zyx / base_scale_zyx)[::-1]
        residual_xyz = target_xyz / level_ds_xyz
        rounded = np.rint(residual_xyz)

        if (
            np.all(residual_xyz >= 1.0 - 1e-6)
            and np.allclose(
                residual_xyz,
                rounded,
                rtol=1e-4,
                atol=1e-4,
            )
        ):
            candidates.append(
                (
                    np.prod(level_ds_xyz),
                    level,
                    tuple(rounded.astype(int)[::-1]),
                    level_ds_xyz,
                )
            )

    if not candidates:
        raise ValueError(
            f"Requested downsample XYZ {tuple(target_xyz)} "
            "cannot be represented by this pyramid"
        )

    _, level, stride_zyx, level_ds_xyz = max(
        candidates,
        key=lambda x: x[0],
    )

    return level, stride_zyx, level_ds_xyz


@ray.remote
def mip_tile_task_xy(root, level, stride_zyx, y0, y1, x0, x1):
    image = _open_sampled_image(root, level, stride_zyx)

    mip = image[:, y0:y1, x0:x1].max(axis=0).compute(
        scheduler="synchronous"
    )

    return y0, y1, x0, x1, mip.astype(np.float32, copy=False)


@ray.remote
def mip_tile_task_xz(root, level, stride_zyx, z0, z1, x0, x1):
    image = _open_sampled_image(root, level, stride_zyx)

    mip = image[z0:z1, :, x0:x1].max(axis=1).compute(
        scheduler="synchronous"
    )

    return z0, z1, x0, x1, mip.astype(np.float32, copy=False)


@ray.remote
def warp_mip_tile_task_xy(
    root,
    level,
    stride_zyx,
    y0,
    y1,
    x0,
    x1,
    fixed_shape,
    moving_shape,
    matrix,
    offset,
    slab_depth,
):
    moving = _open_sampled_image(root, level, stride_zyx)
    fixed_z = fixed_shape[0]
    moving_shape = np.asarray(moving_shape, dtype=int)

    mip = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)

    for z0 in range(0, fixed_z, slab_depth):
        z1 = min(z0 + slab_depth, fixed_z)

        corners = np.asarray(
            [
                [z, y, x]
                for z in (z0, z1 - 1)
                for y in (y0, y1 - 1)
                for x in (x0, x1 - 1)
            ],
            dtype=np.float64,
        )

        source_corners = corners @ matrix.T + offset

        source_start = (
            np.floor(source_corners.min(axis=0)).astype(int) - 2
        )
        source_stop = (
            np.ceil(source_corners.max(axis=0)).astype(int) + 3
        )

        source_start = np.maximum(source_start, 0)
        source_stop = np.minimum(source_stop, moving_shape)

        if np.any(source_stop <= source_start):
            continue

        source_slices = tuple(
            slice(int(source_start[i]), int(source_stop[i]))
            for i in range(3)
        )

        source = moving[source_slices].compute(
            scheduler="synchronous"
        ).astype(np.float32, copy=False)

        origin = np.asarray([z0, y0, x0], dtype=np.float64)
        local_offset = offset + matrix @ origin - source_start

        warped = affine_transform(
            source,
            matrix,
            offset=local_offset,
            output_shape=(z1 - z0, y1 - y0, x1 - x0),
            order=1,
            mode="constant",
            cval=0,
            prefilter=False,
        )

        np.maximum(mip, warped.max(axis=0), out=mip)

    return y0, y1, x0, x1, mip


@ray.remote
def warp_mip_tile_task_xz(
    root,
    level,
    stride_zyx,
    z0,
    z1,
    x0,
    x1,
    fixed_shape,
    moving_shape,
    matrix,
    offset,
    slab_depth,
):
    moving = _open_sampled_image(root, level, stride_zyx)
    fixed_y = fixed_shape[1]
    moving_shape = np.asarray(moving_shape, dtype=int)

    mip = np.zeros((z1 - z0, x1 - x0), dtype=np.float32)

    for y0 in range(0, fixed_y, slab_depth):
        y1 = min(y0 + slab_depth, fixed_y)

        corners = np.asarray(
            [
                [z, y, x]
                for z in (z0, z1 - 1)
                for y in (y0, y1 - 1)
                for x in (x0, x1 - 1)
            ],
            dtype=np.float64,
        )

        source_corners = corners @ matrix.T + offset

        source_start = (
            np.floor(source_corners.min(axis=0)).astype(int) - 2
        )
        source_stop = (
            np.ceil(source_corners.max(axis=0)).astype(int) + 3
        )

        source_start = np.maximum(source_start, 0)
        source_stop = np.minimum(source_stop, moving_shape)

        if np.any(source_stop <= source_start):
            continue

        source_slices = tuple(
            slice(int(source_start[i]), int(source_stop[i]))
            for i in range(3)
        )

        source = moving[source_slices].compute(
            scheduler="synchronous"
        ).astype(np.float32, copy=False)

        origin = np.asarray([z0, y0, x0], dtype=np.float64)
        local_offset = offset + matrix @ origin - source_start

        warped = affine_transform(
            source,
            matrix,
            offset=local_offset,
            output_shape=(z1 - z0, y1 - y0, x1 - x0),
            order=1,
            mode="constant",
            cval=0,
            prefilter=False,
        )

        np.maximum(mip, warped.max(axis=1), out=mip)

    return z0, z1, x0, x1, mip


class DetectionQCR2R:
    """Detection-only XY/XZ overlays using points and XML transforms."""

    def __init__(
        self,
        fixed_root,
        moving_root,
        detected_xml,
        alignment_base,
        downsample_xyz,
        output_path,
        fixed_id=1_000_000,
    ):
        self.fixed_root = fixed_root.rstrip("/")
        self.moving_root = moving_root.rstrip("/")
        self.detected_xml = detected_xml
        self.alignment_base = alignment_base.rstrip("/")
        self.downsample_xyz = tuple(float(v) for v in downsample_xyz)

        if (
            len(self.downsample_xyz) != 3
            or not all(
                np.isfinite(v) and v >= 1
                for v in self.downsample_xyz
            )
        ):
            raise ValueError(
                "downsample_xyz must contain three finite values >= 1"
            )

        self.output_path = output_path
        self.fixed_id = int(fixed_id)
        self.tile_size = 512
        self.slab_depth = 64
        self.xml_root = self._load_xml(detected_xml)

        setup_ids = self._setup_ids(self.xml_root)
        moving_ids = [
            setup
            for setup in setup_ids
            if setup != self.fixed_id
        ]

        if self.fixed_id not in setup_ids or len(moving_ids) != 1:
            raise ValueError(
                "Detection QC expects one fixed and one unsplit "
                f"moving setup; found {setup_ids}, "
                f"fixed_id={self.fixed_id}"
            )

        self.moving_id = moving_ids[0]

    def _join(self, *parts):
        return "/".join(
            str(p).strip("/") if i else str(p).rstrip("/")
            for i, p in enumerate(parts)
        )

    def _read_json(self, uri):
        fs, path = fsspec.core.url_to_fs(uri)

        with fs.open(path, "r") as f:
            return json.load(f)

    def _read_parquet(self, uri):
        fs, path = fsspec.core.url_to_fs(uri)

        with fs.open(path, "rb") as f:
            return pd.read_parquet(f, engine="pyarrow")

    def _load_xml(self, xml_path):
        if xml_path.startswith("s3://"):
            parsed = urlparse(xml_path)

            obj = boto3.client("s3").get_object(
                Bucket=parsed.netloc,
                Key=parsed.path.lstrip("/"),
            )

            return ET.fromstring(obj["Body"].read())

        return ET.parse(xml_path).getroot()

    def _setup_ids(self, root):
        return sorted(
            int(v.findtext("id"))
            for v in root.findall(".//ViewSetup")
            if v.findtext("id") is not None
        )

    def _affine(self, text):
        vals = [
            float(v)
            for v in text.replace(",", " ").split()
        ]

        mat = np.eye(4)
        mat[0, :4] = vals[0:4]
        mat[1, :4] = vals[4:8]
        mat[2, :4] = vals[8:12]

        return mat

    def _transform(self, root, setup_id):
        for vr in root.findall(".//ViewRegistration"):
            if (
                int(vr.get("setup")) != setup_id
                or int(vr.get("timepoint", 0)) != 0
            ):
                continue

            mat = np.eye(4)

            for vt in vr.findall("ViewTransform"):
                text = vt.findtext("affine")

                if text:
                    mat = mat @ self._affine(text)

            return mat

        raise RuntimeError(
            f"Transform not found for setup {setup_id}"
        )

    def _points(self, setup_id):
        manifest = self._read_json(
            self._join(self.alignment_base, "manifest.json")
        )["points"]

        df = self._read_parquet(
            self._join(
                self.alignment_base,
                manifest[f"0/{setup_id}/beads"],
            )
        )

        return df[["x", "y", "z"]].to_numpy(
            dtype=np.float64,
            copy=False,
        )

    def _normalize(self, image):
        valid = image[np.isfinite(image) & (image > 0)]

        if not len(valid):
            return np.zeros_like(image, dtype=np.float32)

        lo, hi = np.percentile(valid, [1, 99])
        return np.clip(
            (image - lo) / max(hi - lo, 1),
            0,
            1,
        )

    def _xyz_to_zyx_affine(self, mat):
        p = np.array(
            [
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1],
            ],
            dtype=float,
        )

        return p @ mat @ p

    def _mapping(self, root, fixed_scale, moving_scale):
        tf = self._transform(root, self.fixed_id)
        tm = self._transform(root, self.moving_id)

        sf = np.diag([*fixed_scale, 1])
        sm = np.diag([*moving_scale, 1])

        return np.linalg.inv(sm) @ np.linalg.inv(tm) @ tf @ sf

    def _moving_points_in_fixed(self, points, root, fixed_scale):
        tf = self._transform(root, self.fixed_id)
        tm = self._transform(root, self.moving_id)

        homo = np.column_stack(
            [points, np.ones(len(points))]
        )

        return (
            homo @ tm.T @ np.linalg.inv(tf).T
        )[:, :3] / fixed_scale

    def _check_consistency(
        self,
        points,
        root,
        fixed_scale,
        moving_scale,
        label,
    ):
        if not len(points):
            return

        points = points[:1000]

        fixed_display = self._moving_points_in_fixed(
            points,
            root,
            fixed_scale,
        )

        recovered = (
            np.column_stack(
                [fixed_display, np.ones(len(points))]
            )
            @ self._mapping(
                root,
                fixed_scale,
                moving_scale,
            ).T
        )[:, :3]

        expected = points / moving_scale
        error = np.linalg.norm(recovered - expected, axis=1)

        print(
            f"{label} point/warp consistency: "
            f"mean={error.mean():.3e}, "
            f"max={error.max():.3e}px"
        )

        if error.max() > 1e-5:
            raise RuntimeError(
                f"{label} point/image transform mismatch: "
                f"{error.max():.6g}px"
            )

    def _tile_bounds_xy(self, shape):
        _, height, width = shape

        return [
            (
                y0,
                min(y0 + self.tile_size, height),
                x0,
                min(x0 + self.tile_size, width),
            )
            for y0 in range(0, height, self.tile_size)
            for x0 in range(0, width, self.tile_size)
        ]

    def _tile_bounds_xz(self, shape):
        depth, _, width = shape

        return [
            (
                z0,
                min(z0 + self.tile_size, depth),
                x0,
                min(x0 + self.tile_size, width),
            )
            for z0 in range(0, depth, self.tile_size)
            for x0 in range(0, width, self.tile_size)
        ]

    def _assemble_tiles(self, futures, canvas_shape, label):
        mip = np.zeros(canvas_shape, dtype=np.float32)
        pending = list(futures)
        del futures

        total = len(pending)
        completed = 0

        while pending:
            done, pending = ray.wait(
                pending,
                num_returns=min(8, len(pending)),
            )

            for a0, a1, b0, b1, tile in ray.get(done):
                mip[a0:a1, b0:b1] = tile

            completed += len(done)

            if completed == total or completed % 16 == 0:
                print(f"{label}: {completed}/{total} tiles")

        return mip

    def _mip_xy(self, root, level, stride_zyx, shape, label):
        futures = [
            mip_tile_task_xy.remote(
                root,
                level,
                stride_zyx,
                y0,
                y1,
                x0,
                x1,
            )
            for y0, y1, x0, x1 in self._tile_bounds_xy(shape)
        ]

        return self._assemble_tiles(
            futures,
            shape[1:],
            label,
        )

    def _mip_xz(self, root, level, stride_zyx, shape, label):
        futures = [
            mip_tile_task_xz.remote(
                root,
                level,
                stride_zyx,
                z0,
                z1,
                x0,
                x1,
            )
            for z0, z1, x0, x1 in self._tile_bounds_xz(shape)
        ]

        return self._assemble_tiles(
            futures,
            (shape[0], shape[2]),
            label,
        )

    def _warp_moving_mip_xy(
        self,
        moving_root,
        moving_level,
        moving_stride,
        moving_shape,
        fixed_shape,
        root,
        fixed_scale,
        moving_scale,
        label,
    ):
        mapping = self._xyz_to_zyx_affine(
            self._mapping(root, fixed_scale, moving_scale)
        )

        matrix = mapping[:3, :3]
        offset = mapping[:3, 3]

        futures = [
            warp_mip_tile_task_xy.remote(
                moving_root,
                moving_level,
                moving_stride,
                y0,
                y1,
                x0,
                x1,
                tuple(fixed_shape),
                tuple(moving_shape),
                matrix,
                offset,
                self.slab_depth,
            )
            for y0, y1, x0, x1 in self._tile_bounds_xy(
                fixed_shape
            )
        ]

        return self._assemble_tiles(
            futures,
            fixed_shape[1:],
            label,
        )

    def _warp_moving_mip_xz(
        self,
        moving_root,
        moving_level,
        moving_stride,
        moving_shape,
        fixed_shape,
        root,
        fixed_scale,
        moving_scale,
        label,
    ):
        mapping = self._xyz_to_zyx_affine(
            self._mapping(root, fixed_scale, moving_scale)
        )

        matrix = mapping[:3, :3]
        offset = mapping[:3, 3]

        futures = [
            warp_mip_tile_task_xz.remote(
                moving_root,
                moving_level,
                moving_stride,
                z0,
                z1,
                x0,
                x1,
                tuple(fixed_shape),
                tuple(moving_shape),
                matrix,
                offset,
                self.slab_depth,
            )
            for z0, z1, x0, x1 in self._tile_bounds_xz(
                fixed_shape
            )
        ]

        return self._assemble_tiles(
            futures,
            (fixed_shape[0], fixed_shape[2]),
            label,
        )

    def _draw_detection_overlay(
        self,
        ax,
        fixed_mip,
        moving_mip,
        fixed_pts,
        moving_pts,
        title,
        plane="xy",
        point_size=2,
        point_alpha=0.35,
    ):
        rgb = np.zeros((*fixed_mip.shape, 3), dtype=np.uint8)

        rgb[..., 0] = np.clip(
            moving_mip * 255,
            0,
            255,
        ).astype(np.uint8)

        rgb[..., 1] = np.clip(
            fixed_mip * 255,
            0,
            255,
        ).astype(np.uint8)

        ax.imshow(rgb, origin="upper")

        dims = {
            "xy": (0, 1),
            "xz": (0, 2),
        }[plane]

        for points, color, label in (
            (fixed_pts, "cyan", "Fixed detections"),
            (moving_pts, "magenta", "Moving detections"),
        ):
            if len(points):
                ax.scatter(
                    points[:, dims[0]],
                    points[:, dims[1]],
                    s=point_size,
                    c=color,
                    alpha=point_alpha,
                    edgecolors="none",
                    rasterized=True,
                    label=label,
                )

        if len(fixed_pts) or len(moving_pts):
            ax.legend(loc="upper right", fontsize=9)

        ax.set_title(title)
        ax.axis("off")

    def _write_figure(self, fig, uri):
        buf = io.BytesIO()

        fig.savefig(
            buf,
            format="png",
            dpi=200,
            bbox_inches="tight",
        )

        buf.seek(0)
        fs, path = fsspec.core.url_to_fs(uri)
        fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)

        with fs.open(path, "wb") as f:
            f.write(buf.read())

    def run(self):
        print("\n=== R2R detection QC before matching ===")

        if not ray.is_initialized():
            ray.init(
                address="auto",
                ignore_reinit_error=True,
            )

        fixed_level, fixed_stride, fixed_level_ds = (
            _resolve_sampling(
                self.fixed_root,
                self.downsample_xyz,
            )
        )

        moving_level, moving_stride, moving_level_ds = (
            _resolve_sampling(
                self.moving_root,
                self.downsample_xyz,
            )
        )

        fixed_shape = tuple(
            int(v)
            for v in _open_sampled_image(
                self.fixed_root,
                fixed_level,
                fixed_stride,
            ).shape
        )

        moving_shape = tuple(
            int(v)
            for v in _open_sampled_image(
                self.moving_root,
                moving_level,
                moving_stride,
            ).shape
        )

        fixed_scale = (
            fixed_level_ds * np.asarray(fixed_stride[::-1])
        )
        moving_scale = (
            moving_level_ds * np.asarray(moving_stride[::-1])
        )

        fixed_points = self._points(self.fixed_id)
        moving_points = self._points(self.moving_id)

        fixed_display = fixed_points / fixed_scale

        moving_display = self._moving_points_in_fixed(
            moving_points,
            self.xml_root,
            fixed_scale,
        )

        self._check_consistency(
            moving_points,
            self.xml_root,
            fixed_scale,
            moving_scale,
            "Detection",
        )

        print(f"Detected XML: {self.detected_xml}")
        print(
            f"Fixed image: {self.fixed_root} "
            f"| level={fixed_level}"
        )
        print(
            f"Moving image: {self.moving_root} "
            f"| level={moving_level}"
        )
        print(f"Fixed interest points: {len(fixed_points):,}")
        print(f"Moving interest points: {len(moving_points):,}")

        fixed_xy = self._normalize(
            self._mip_xy(
                self.fixed_root,
                fixed_level,
                fixed_stride,
                fixed_shape,
                "Detection fixed XY MIP",
            )
        )

        fixed_xz = self._normalize(
            self._mip_xz(
                self.fixed_root,
                fixed_level,
                fixed_stride,
                fixed_shape,
                "Detection fixed XZ MIP",
            )
        )

        moving_xy = self._normalize(
            self._warp_moving_mip_xy(
                self.moving_root,
                moving_level,
                moving_stride,
                moving_shape,
                fixed_shape,
                self.xml_root,
                fixed_scale,
                moving_scale,
                "Detection moving XY warp",
            )
        )

        moving_xz = self._normalize(
            self._warp_moving_mip_xz(
                self.moving_root,
                moving_level,
                moving_stride,
                moving_shape,
                fixed_shape,
                self.xml_root,
                fixed_scale,
                moving_scale,
                "Detection moving XZ warp",
            )
        )

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(20, 16),
        )

        try:
            for ax, plane, fixed_mip, moving_mip in (
                (axes[0], "xy", fixed_xy, moving_xy),
                (axes[1], "xz", fixed_xz, moving_xz),
            ):
                self._draw_detection_overlay(
                    ax,
                    fixed_mip,
                    moving_mip,
                    fixed_display,
                    moving_display,
                    (
                        f"DETECTION {plane.upper()} "
                        f"| fixed={len(fixed_points):,} "
                        f"| moving={len(moving_points):,} "
                        "| green=fixed | red=moving"
                    ),
                    plane=plane,
                    point_size=2,
                    point_alpha=0.35,
                )

            fig.tight_layout()
            self._write_figure(fig, self.output_path)
        finally:
            plt.close(fig)

        print(f"Saved detection QC: {self.output_path}")
        return self.output_path
    