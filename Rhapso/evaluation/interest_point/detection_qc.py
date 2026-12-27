import csv
import io
import itertools
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.ndimage import affine_transform

"""Post-detection QC: one dataset, nominal-grid mosaic MIPs, and saved points.

No matching or solver outputs are read. Requires the existing Rhapso image/point
stack (Dask, Zarr, fsspec/s3fs, pandas/pyarrow) plus Matplotlib and SciPy.
"""

def _join_uri(base, path):
    path = str(path)
    if urlparse(path).scheme:
        return path.rstrip("/")
    if not urlparse(str(base)).scheme and os.path.isabs(path):
        return path.rstrip("/")
    return f"{str(base).rstrip('/')}/{path.lstrip('/')}"


def _is_tiff_image(path):
    return urlparse(str(path)).path.lower().endswith((".tif", ".tiff"))

def _open_image_level(root, level, anon):
    if _is_tiff_image(root):
        from Rhapso.detection.image_reader import ImageReader
        image = ImageReader('tiff').open_tiff_stack(str(root))
        if image.ndim != 6:
            raise ValueError(f"Expected the TIFF reader's STCZYX stack at {root}; got {image.shape}")
        return image[0, 0, 0]
    import dask.array as da
    path = _join_uri(root, level)
    if root.startswith('s3://'):
        import s3fs
        fs = s3fs.S3FileSystem(anon=anon, skip_instance_cache=True)
        arr = da.from_zarr(s3fs.S3Map(root=path, s3=fs, check=False))
    else:
        arr = da.from_zarr(str(Path(path).expanduser()))
    if arr.ndim == 5:
        return arr[0, 0]
    if arr.ndim == 3:
        return arr
    raise RuntimeError(f'Expected ZYX or TCZYX image at {path}; got {arr.shape}')


def _coordinate_map(dataset):
    scale = np.ones(3, dtype=np.float64)
    offset = np.zeros(3, dtype=np.float64)
    for transform in dataset.get("coordinateTransformations", []):
        if transform["type"] == "scale":
            factor = np.asarray(transform["scale"][-3:], dtype=np.float64)
            scale *= factor
            offset *= factor
        elif transform["type"] == "translation":
            offset += np.asarray(transform["translation"][-3:], dtype=np.float64)
        else:
            raise ValueError(f"Unsupported NGFF transform: {transform['type']}")
    if not np.isfinite(scale).all() or np.any(scale <= 0) or not np.isfinite(offset).all():
        raise ValueError("Invalid OME-Zarr scale/translation metadata")
    return scale, offset


def _resolve_sampling(root, target_xyz, anon):
    if _is_tiff_image(root):
        target = np.asarray(target_xyz, dtype=float)
        rounded = np.rint(target)
        if target.shape != (3,) or not np.isfinite(target).all() or np.any(rounded < 1) or (not np.allclose(target, rounded)):
            raise ValueError('TIFF QC downsampling needs positive integer XYZ factors.')
        return ('', tuple((int(v) for v in rounded[::-1])), np.zeros(3))
    import zarr
    if root.startswith('s3://'):
        import fsspec
        group = zarr.open_group(fsspec.get_mapper(root, anon=anon), mode='r')
    else:
        group = zarr.open_group(str(Path(root).expanduser()), mode='r')
    multiscale = group.attrs['multiscales'][0]
    axes = multiscale.get('axes')
    if axes:
        names = [axis if isinstance(axis, str) else axis['name'] for axis in axes]
        if names not in (['z', 'y', 'x'], ['t', 'c', 'z', 'y', 'x']):
            raise ValueError(f'Unsupported OME-Zarr axes at {root}: {names}')
    datasets = multiscale['datasets']
    base = next((d for d in datasets if str(d['path']).strip('/') == '0'), datasets[0])
    base_scale, base_offset = _coordinate_map(base)
    candidates = []
    for dataset in datasets:
        scale, offset = _coordinate_map(dataset)
        native_xyz = (scale / base_scale)[::-1]
        residual = target_xyz / native_xyz
        rounded = np.rint(residual)
        if np.all(rounded >= 1) and np.allclose(residual, rounded, rtol=1e-05, atol=1e-05):
            candidates.append((float(np.prod(native_xyz)), str(dataset['path']).strip('/'), tuple((int(v) for v in rounded[::-1])), ((offset - base_offset) / base_scale)[::-1]))
    if not candidates:
        raise ValueError(f'Downsample XYZ {tuple(target_xyz)} cannot be sampled from {root}')
    _, level, stride, local_origin_xyz = max(candidates, key=lambda item: item[0])
    return (level, stride, local_origin_xyz)


def _projection_patch(root, level, stride, anon, plane, bounds):
    image = _open_image_level(root, level, anon)
    image = image[::stride[0], ::stride[1], ::stride[2]]
    a0, a1, b0, b1 = bounds
    if plane == "xy":
        patch = image[:, a0:a1, b0:b1].max(axis=0)
    else:
        patch = image[a0:a1, :, b0:b1].max(axis=1)
    return bounds, patch.compute(scheduler="synchronous").astype(np.float32, copy=False)


@dataclass
class Tile:
    setup: int
    root: str
    size_xyz: np.ndarray
    translation_xyz: np.ndarray
    level: str = ""
    stride_zyx: tuple = (1, 1, 1)
    local_origin_xyz: object = None
    shape_zyx: tuple = ()
    start_xyz: object = None


class DetectionQC:
    def __init__(
        self, xml_file_path, alignment_base, image_file_prefix=None,
        downsample_xyz=(16.0, 16.0, 16.0), output_path=None,
        timepoint=0, point_label="beads",
        transform_name="Translation to Nominal Grid", s3_anon=False,
        tile_size=512, max_pending_tasks=8, max_canvas_pixels=100_000_000,
        use_ray=True,
    ):
        self.xml_file_path = str(xml_file_path)
        self.alignment_base = str(alignment_base).rstrip("/")
        self.image_file_prefix = None if image_file_prefix is None else str(image_file_prefix)
        self.downsample_xyz = np.asarray(downsample_xyz, dtype=np.float64)
        self.output_path = str(output_path or _join_uri(self.alignment_base, "metrics/detection"))
        self.timepoint = int(timepoint)
        self.point_label = str(point_label)
        self.transform_name = str(transform_name)
        self.s3_anon = bool(s3_anon)
        self.tile_size = int(tile_size)
        self.max_pending_tasks = int(max_pending_tasks)
        self.max_canvas_pixels = int(max_canvas_pixels)
        self.use_ray = bool(use_ray)
        if (self.downsample_xyz.shape != (3,) or not np.isfinite(self.downsample_xyz).all()
                or np.any(self.downsample_xyz <= 0)):
            raise ValueError("downsample_xyz must contain three finite positive values")
        if min(self.tile_size, self.max_pending_tasks, self.max_canvas_pixels) < 1:
            raise ValueError("Tile size, task limit, and canvas limit must be positive")

    def _open(self, uri, mode):
        if urlparse(str(uri)).scheme:
            import fsspec

            options = {"anon": self.s3_anon} if str(uri).startswith("s3://") else {}
            fs, path = fsspec.core.url_to_fs(str(uri), **options)
            if "w" in mode:
                fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
            return fs.open(path, mode)
        path = Path(uri).expanduser()
        if "w" in mode:
            path.parent.mkdir(parents=True, exist_ok=True)
        return path.open(mode)

    def _read_json(self, uri):
        with self._open(uri, "rt") as file:
            return json.load(file)

    def _tiles(self, root):
        loader = root.find('.//ImageLoader')
        if loader is None:
            raise RuntimeError('Detection XML has no ImageLoader')
        sizes = {int(view.findtext('id')): np.asarray(view.findtext('size').split(), dtype=int) for view in root.findall('.//ViewSetup')}
        transforms = {}
        active_setups = set()
        for registration in root.findall('.//ViewRegistration'):
            if int(registration.get('timepoint', 0)) != self.timepoint:
                continue
            setup = int(registration.get('setup'))
            active_setups.add(setup)
            selected = [vt for vt in registration.findall('ViewTransform') if vt.findtext('Name') == self.transform_name]
            if len(selected) > 1:
                raise ValueError(f"Multiple '{self.transform_name}' transforms for setup {setup}")
            if selected:
                values = np.asarray(selected[0].findtext('affine').replace(',', ' ').split(), dtype=float)
                if len(values) != 12 or not np.isfinite(values).all():
                    raise ValueError(f'Invalid nominal transform for setup {setup}')
                matrix = values.reshape(3, 4)
                if not np.allclose(matrix[:, :3], np.eye(3), atol=1e-07, rtol=0):
                    raise ValueError(f"Setup {setup}: '{self.transform_name}' must be translation-only for this nominal-grid mosaic")
                transforms[setup] = matrix[:, 3]
        missing_views = {int(view.get('setup')) for view in root.findall('.//MissingView') if int(view.get('timepoint', 0)) == self.timepoint}
        active_setups -= missing_views
        file_mappings = loader.findall('./files/FileMapping')
        if file_mappings:
            base = self.image_file_prefix or (root.findtext('BasePath') or '.').strip()
            if not urlparse(base).scheme and (not os.path.isabs(base)):
                base = str((Path(self.xml_file_path).expanduser().parent / base).resolve())
            image_groups = []
            for mapping in file_mappings:
                path = (mapping.findtext('file') or '').strip()
                setup = mapping.get('view_setup', mapping.get('setup'))
                if not path or setup is None:
                    raise ValueError('TIFF FileMapping needs a view_setup and file path.')
                image_groups.append(ET.Element('image', setup=setup, timepoint=mapping.get('timepoint', '0'), path=path))
        else:
            zarr_element = loader.find('zarr')
            if self.image_file_prefix:
                base = self.image_file_prefix
            elif zarr_element is None or not (zarr_element.text or '').strip():
                raise RuntimeError('XML has no image base; supply image_file_prefix')
            else:
                base = zarr_element.text.strip()
                bucket = (loader.findtext('s3bucket') or '').strip()
                if not urlparse(base).scheme and bucket:
                    base = f"s3://{bucket}/{base.lstrip('/')}"
                elif not urlparse(base).scheme and (not os.path.isabs(base)):
                    xml_parent = self.xml_file_path.rsplit('/', 1)[0] if '/' in self.xml_file_path else '.'
                    base = _join_uri(xml_parent, base)
            image_groups = loader.findall('.//zgroup')
        tiles = []
        for group in image_groups:
            setup = int(group.get('setup'))
            tp = int(group.get('timepoint', group.get('tp', 0)))
            if tp != self.timepoint or setup in missing_views:
                continue
            path = (group.get('path') or group.findtext('path') or '').strip()
            if not path:
                raise RuntimeError(f'No image path for setup {setup}')
            if setup not in sizes or sizes[setup].shape != (3,) or np.any(sizes[setup] <= 0):
                raise RuntimeError(f'Invalid/missing ViewSetup size for setup {setup}')
            if self.image_file_prefix and (urlparse(path).scheme or os.path.isabs(path)):
                path = path.rstrip('/').rsplit('/', 1)[-1]
            tiles.append(Tile(setup, _join_uri(base, path), sizes[setup], transforms.get(setup)))
        tiles.sort(key=lambda tile: tile.setup)
        if not tiles:
            raise RuntimeError(f'No image tiles found for timepoint {self.timepoint}')
        if len({tile.setup for tile in tiles}) != len(tiles):
            raise RuntimeError('Duplicate image mappings for a setup at the requested timepoint')
        unmapped = active_setups - {tile.setup for tile in tiles}
        if unmapped:
            raise RuntimeError(f'Registered setups missing image mappings: {sorted(unmapped)}')
        for tile in tiles:
            if tile.translation_xyz is None:
                if len(tiles) == 1:
                    tile.translation_xyz = np.zeros(3)
                else:
                    raise RuntimeError(f"Setup {tile.setup} has no '{self.transform_name}' transform; cannot place it in a multi-tile mosaic")
        return tiles

    def _read_points(self, manifest, setup):
        import pandas as pd

        key = f"{self.timepoint}/{setup}/{self.point_label}"
        if key not in manifest:
            raise KeyError(f"Missing detection point-manifest entry: {key}")
        uri = _join_uri(self.alignment_base, manifest[key])
        with self._open(uri, "rb") as file:
            table = pd.read_parquet(file, engine="pyarrow", columns=["x", "y", "z"])
        return table[["x", "y", "z"]].to_numpy(dtype=np.float64)

    def _prepare_tile(self, tile):
        tile.level, tile.stride_zyx, tile.local_origin_xyz = _resolve_sampling(
            tile.root, self.downsample_xyz, self.s3_anon
        )
        image = _open_image_level(tile.root, tile.level, self.s3_anon)
        stride = tile.stride_zyx
        tile.shape_zyx = tuple(int(n) for n in image[::stride[0], ::stride[1], ::stride[2]].shape)
        tile.start_xyz = (tile.translation_xyz + tile.local_origin_xyz) / self.downsample_xyz

    def _mip(self, tile, plane):
        z, y, x = tile.shape_zyx
        shape = (y, x) if plane == "xy" else (z, x)
        bounds = iter((a0, min(a0 + self.tile_size, shape[0]),
                       b0, min(b0 + self.tile_size, shape[1]))
                      for a0 in range(0, shape[0], self.tile_size)
                      for b0 in range(0, shape[1], self.tile_size))
        canvas = np.empty(shape, dtype=np.float32)
        args = (tile.root, tile.level, tile.stride_zyx, self.s3_anon, plane)
        if not self.use_ray:
            for bound in bounds:
                (a0, a1, b0, b1), patch = _projection_patch(*args, bound)
                canvas[a0:a1, b0:b1] = patch
            return canvas
        import ray

        if not ray.is_initialized():
            ray.init()
        remote_task = ray.remote(_projection_patch)
        pending = [remote_task.remote(*args, bound)
                   for bound in itertools.islice(bounds, self.max_pending_tasks)]
        while pending:
            done, pending = ray.wait(pending, num_returns=1)
            (a0, a1, b0, b1), patch = ray.get(done[0])
            canvas[a0:a1, b0:b1] = patch
            bound = next(bounds, None)
            if bound is not None:
                pending.append(remote_task.remote(*args, bound))
        return canvas

    @staticmethod
    def _paste_max(canvas, image, offset_yx):
        offset = np.asarray(offset_yx, dtype=float)
        start = np.maximum(0, np.floor(offset).astype(int))
        stop = np.minimum(canvas.shape, np.ceil(offset + image.shape).astype(int))
        if np.any(stop <= start):
            return
        slices = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
        shifted = affine_transform(
            np.where(np.isfinite(image), image, 0.0), np.eye(2),
            offset=start - offset, output_shape=tuple(int(v) for v in stop - start),
            order=1, mode="constant", cval=-np.inf, prefilter=False,
        )
        np.maximum(canvas[slices], shifted, out=canvas[slices])

    @staticmethod
    def _display_image(image):
        valid = image[np.isfinite(image) & (image > 0)]
        if len(valid):
            lo, hi = np.percentile(valid, [1, 99])
            if hi <= lo:
                lo, hi = 0.0, max(float(hi), 1.0)
        else:
            lo, hi = 0.0, 1.0
        return np.where(np.isfinite(image), np.clip((image - lo) / (hi - lo), 0, 1), 0)

    def _save_figure(self, mosaics, clouds, rows):
        figure = Figure(figsize=(20, 12))
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2)
        colors = colormaps["tab20"]
        total = sum(row["plotted_point_count"] for row in rows)
        for row_index, plane in enumerate(("xy", "xz")):
            dims = (0, 1) if plane == "xy" else (0, 2)
            image = self._display_image(mosaics[plane])
            for col in range(2):
                axis = axes[row_index, col]
                axis.imshow(image, cmap="gray", origin="upper", interpolation="nearest")
                axis.set_title(f"{plane.upper()} mosaic" + (f" | detections={total:,}" if col else ""))
                if col:
                    for index, (setup, points) in enumerate(clouds):
                        if len(points):
                            axis.scatter(points[:, dims[0]], points[:, dims[1]],
                                         s=2, color=colors(index % 20), alpha=0.4,
                                         edgecolors="none", rasterized=True,
                                         label=f"setup {setup}")
                    if len(clouds) <= 12 and any(len(points) for _, points in clouds):
                        axis.legend(loc="upper right", fontsize=7, markerscale=3)
                axis.set_xlim(-0.5, image.shape[1] - 0.5)
                axis.set_ylim(image.shape[0] - 0.5, -0.5)
                axis.axis("off")
        figure.suptitle(
            f"DETECTION QC | {len(rows)} tiles | nominal-grid placement | "
            f"downsample XYZ {tuple(self.downsample_xyz.tolist())}"
        )
        figure.tight_layout()
        uri = _join_uri(self.output_path, "detection_mosaic.png")
        with self._open(uri, "wb") as file:
            figure.savefig(file, format="png", dpi=200, bbox_inches="tight")
        figure.clear()
        return uri

    def run(self):
        print("\n=== DETECTION QC: ALL-TILE MOSAIC ===")
        with self._open(self.xml_file_path, "rb") as file:
            tiles = self._tiles(ET.parse(file).getroot())
        manifest = self._read_json(_join_uri(self.alignment_base, "manifest.json"))["points"]
        for tile in tiles:
            self._prepare_tile(tile)
        origin_xyz = np.floor(np.min([tile.start_xyz for tile in tiles], axis=0))
        end_xyz = np.ceil(np.max([
            tile.start_xyz + np.asarray(tile.shape_zyx[::-1]) for tile in tiles
        ], axis=0))
        shape_xyz = (end_xyz - origin_xyz).astype(int)
        shapes = {"xy": (int(shape_xyz[1]), int(shape_xyz[0])),
                  "xz": (int(shape_xyz[2]), int(shape_xyz[0]))}
        if any(np.prod(shape, dtype=np.int64) > self.max_canvas_pixels for shape in shapes.values()):
            raise ValueError(
                f"Mosaic too large at downsample {tuple(self.downsample_xyz)}: {shapes}. "
                "Increase detection_qc_downsample_xyz in the YAML."
            )
        mosaics = {plane: np.full(shape, -np.inf, dtype=np.float32)
                   for plane, shape in shapes.items()}
        rows, clouds = [], []
        for index, tile in enumerate(tiles, 1):
            print(f"Tile {index}/{len(tiles)} | setup {tile.setup} | {tile.root} | level {tile.level}")
            offset_xyz = tile.start_xyz - origin_xyz
            for plane, dims in (("xy", (1, 0)), ("xz", (2, 0))):
                projection = self._mip(tile, plane)
                self._paste_max(mosaics[plane], projection, offset_xyz[list(dims)])
                del projection
            points = self._read_points(manifest, tile.setup)
            finite = np.isfinite(points).all(axis=1)
            in_bounds = finite & np.all((points >= 0) & (points < tile.size_xyz), axis=1)
            display_points = (
                (points[in_bounds] + tile.translation_xyz) / self.downsample_xyz - origin_xyz
            )
            clouds.append((tile.setup, display_points))
            rows.append({
                "setup": tile.setup, "point_count": len(points),
                "plotted_point_count": int(in_bounds.sum()),
                "nonfinite_point_count": int((~finite).sum()),
                "out_of_bounds_point_count": int((finite & ~in_bounds).sum()),
                "image_path": tile.root, "pyramid_level": tile.level,
            })
        mosaic_path = self._save_figure(mosaics, clouds, rows)
        summary = {
            "tile_count": len(tiles), "timepoint": self.timepoint, "point_label": self.point_label,
            "transform_name": self.transform_name, "downsample_xyz": self.downsample_xyz.tolist(),
            "mosaic_origin_scaled_xyz": origin_xyz.tolist(),
            "mosaic_shapes": {plane: list(shape) for plane, shape in shapes.items()},
            "total_points": sum(row["point_count"] for row in rows),
            "total_plotted_points": sum(row["plotted_point_count"] for row in rows),
            "total_nonfinite_points": sum(row["nonfinite_point_count"] for row in rows),
            "total_out_of_bounds_points": sum(row["out_of_bounds_point_count"] for row in rows),
            "empty_setups": [row["setup"] for row in rows if row["point_count"] == 0],
            "mosaic_path": mosaic_path, "tiles": rows,
        }
        json_path = _join_uri(self.output_path, "detection_metrics.json")
        with self._open(json_path, "wt") as file:
            json.dump(summary, file, indent=2, allow_nan=False)
        csv_path = _join_uri(self.output_path, "detection_tiles.csv")
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        with self._open(csv_path, "wt") as file:
            file.write(buffer.getvalue())
        print(f"Tiles: {len(tiles):,} | detected points: {summary['total_points']:,}")
        print(f"Saved mosaic: {mosaic_path}")
        print(f"Saved metrics: {json_path}")
        print(f"Saved per-tile counts: {csv_path}")
        return summary
