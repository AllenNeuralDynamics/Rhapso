import itertools
import json
import os
import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache
from urllib.parse import urlparse

import fsspec
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from scipy.ndimage import affine_transform

"""
R2R matching statistics and warped XY/XZ image QC.
"""

def _join_uri(base, *parts):
    result = str(base).rstrip("/")

    for part in parts:
        if part is None:
            continue

        part = str(part)

        if urlparse(part).scheme:
            result = part.rstrip("/")
        elif not urlparse(result).scheme and os.path.isabs(part):
            result = part.rstrip("/")
        else:
            result = f"{result.rstrip('/')}/{part.lstrip('/')}"

    return result


def _storage_options(uri, anon):
    if str(uri).startswith("s3://"):
        return {"anon": bool(anon)}

    return {}


def _read_json_uri(uri, anon=False):
    options = _storage_options(uri, anon)

    with fsspec.open(str(uri), "rt", **options) as file:
        return json.load(file)


def _group_attributes(root, anon):
    """Read group attributes from Zarr v2 or v3 metadata."""
    for filename in (".zattrs", "zarr.json"):
        try:
            metadata = _read_json_uri(
                _join_uri(root, filename),
                anon,
            )
        except FileNotFoundError:
            continue

        if filename == "zarr.json":
            return metadata.get("attributes", {})

        return metadata

    return {}


def _xyz_vector(value, name):
    vector = np.asarray(value, dtype=np.float64)

    if (
        vector.shape != (3,)
        or not np.isfinite(vector).all()
        or np.any(vector <= 0)
    ):
        raise ValueError(
            f"{name} must contain three positive finite XYZ values"
        )

    return vector


def _coordinate_mapping(dataset, ndim):
    """Map dataset indices into physical coordinates."""
    scale = np.ones(ndim, dtype=np.float64)
    offset = np.zeros(ndim, dtype=np.float64)
    found_scale = False

    for transform in dataset.get("coordinateTransformations", []):
        kind = transform.get("type")

        if kind == "scale":
            values = np.asarray(
                transform["scale"],
                dtype=np.float64,
            )

            if (
                values.shape != (ndim,)
                or not np.isfinite(values).all()
                or np.any(values <= 0)
            ):
                raise ValueError("Invalid multiscale scale metadata")

            scale *= values
            offset *= values
            found_scale = True

        elif kind == "translation":
            values = np.asarray(
                transform["translation"],
                dtype=np.float64,
            )

            if (
                values.shape != (ndim,)
                or not np.isfinite(values).all()
            ):
                raise ValueError(
                    "Invalid multiscale translation metadata"
                )

            offset += values

        elif kind != "identity":
            raise ValueError(
                f"Unsupported multiscale transform: {kind!r}"
            )

    return scale, offset, found_scale


@lru_cache(maxsize=16)
def _open_zyx(root, array_path, axes, anon):
    """Open one pyramid level lazily and retain it within each worker."""
    import dask.array as da
    import zarr

    uri = _join_uri(root, array_path)
    options = _storage_options(uri, anon)

    kwargs = {
        "store": uri,
        "mode": "r",
    }

    if options:
        kwargs["storage_options"] = options

    array = zarr.open_array(**kwargs)

    if axes:
        names = tuple(axes)
    elif array.ndim == 3:
        names = ("z", "y", "x")
    else:
        raise ValueError(
            f"{uri}: non-3D array needs axes metadata; "
            f"shape={array.shape}"
        )

    if (
        len(names) != array.ndim
        or len(set(names)) != len(names)
        or not {"z", "y", "x"}.issubset(names)
    ):
        raise ValueError(f"{uri}: unsupported axes {names}")

    image = da.from_array(
        array,
        chunks=array.chunks,
        asarray=False,
        fancy=False,
    )

    selectors = []
    spatial_names = []

    for name, length in zip(names, array.shape):
        if name in {"z", "y", "x"}:
            selectors.append(slice(None))
            spatial_names.append(name)
        elif length == 1:
            selectors.append(0)
        else:
            raise ValueError(
                f"{uri}: axis {name!r} has length {length}; "
                "supply a single timepoint/channel image"
            )

    image = image[tuple(selectors)]

    permutation = tuple(
        spatial_names.index(name)
        for name in ("z", "y", "x")
    )

    return image.transpose(permutation)


def _describe_image(root, level, anon, spacing_override=None):
    """Read source shape and map its voxels into level-0 coordinates."""
    attributes = _group_attributes(root, anon)
    ome = attributes.get("ome", attributes)
    multiscales = ome.get("multiscales", [])

    level_path = str(level).strip("/")
    selected = None

    for multiscale in multiscales:
        datasets = multiscale.get("datasets", [])

        by_path = {
            str(dataset["path"]).strip("/"): dataset
            for dataset in datasets
        }

        if level_path in by_path:
            selected = (
                multiscale,
                by_path.get("0", datasets[0]),
                by_path[level_path],
            )
            break

    if selected is None:
        if spacing_override is None:
            raise ValueError(
                f"{root}: no multiscale metadata for "
                f"level {level_path!r}. Supply image_downsample_xyz "
                "explicitly if the pyramid has no scale metadata."
            )

        axes = ()
        base_path = "0"
        image_path = level_path

        scale_xyz = _xyz_vector(
            spacing_override,
            "image_downsample_xyz",
        )
        offset_xyz = np.zeros(3, dtype=np.float64)

    else:
        multiscale, base_dataset, image_dataset = selected

        axes = tuple(
            axis["name"] if isinstance(axis, dict) else str(axis)
            for axis in multiscale.get("axes", [])
        )

        if not axes:
            axes = ("z", "y", "x")

        if (
            len(set(axes)) != len(axes)
            or not {"x", "y", "z"}.issubset(axes)
        ):
            raise ValueError(f"{root}: unsupported axes {axes}")

        base_path = str(base_dataset["path"]).strip("/")
        image_path = str(image_dataset["path"]).strip("/")

        base_scale, base_offset, base_has_scale = (
            _coordinate_mapping(base_dataset, len(axes))
        )

        level_scale, level_offset, level_has_scale = (
            _coordinate_mapping(image_dataset, len(axes))
        )

        xyz_indices = [
            axes.index(name)
            for name in ("x", "y", "z")
        ]

        if base_has_scale and level_has_scale:
            relative_scale = level_scale / base_scale
            relative_offset = (
                level_offset - base_offset
            ) / base_scale

            scale_xyz = relative_scale[xyz_indices]
            offset_xyz = relative_offset[xyz_indices]

            if spacing_override is not None:
                requested = _xyz_vector(
                    spacing_override,
                    "image_downsample_xyz",
                )

                if not np.allclose(requested, scale_xyz):
                    raise ValueError(
                        f"{root}: supplied image spacing "
                        f"{requested.tolist()} differs from metadata "
                        f"{scale_xyz.tolist()}"
                    )

        elif spacing_override is not None:
            scale_xyz = _xyz_vector(
                spacing_override,
                "image_downsample_xyz",
            )
            offset_xyz = np.zeros(3, dtype=np.float64)

        else:
            raise ValueError(
                f"{root}: missing scale metadata. "
                "Supply image_downsample_xyz explicitly."
            )

    # Opening these lazily reads metadata, not the full image volumes.
    base_image = _open_zyx(root, base_path, axes, anon)
    source_image = _open_zyx(root, image_path, axes, anon)

    return {
        "root": root,
        "level": level_path,
        "array_path": image_path,
        "axes": axes,
        "shape_zyx": tuple(
            int(n) for n in source_image.shape
        ),
        "base_size_xyz": tuple(
            int(n) for n in base_image.shape[::-1]
        ),
        "scale_xyz": np.asarray(
            scale_xyz,
            dtype=np.float64,
        ),
        "offset_xyz": np.asarray(
            offset_xyz,
            dtype=np.float64,
        ),
    }


def _corners(start, stop):
    return np.asarray(
        list(itertools.product(*zip(start, stop - 1))),
        dtype=np.float64,
    )


def _apply_affine(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _warp_block(image_info, inverse_zyx, start, stop, anon):
    """Warp one 3-D output block and return both MIPs."""
    start = np.asarray(start, dtype=np.int64)
    stop = np.asarray(stop, dtype=np.int64)

    output_shape = tuple(
        int(n) for n in stop - start
    )

    matrix = inverse_zyx[:3, :3]
    offset = inverse_zyx[:3, 3]

    source_corners = _apply_affine(
        _corners(start, stop),
        inverse_zyx,
    )

    source_start = np.maximum(
        np.floor(
            source_corners.min(axis=0)
        ).astype(np.int64) - 2,
        0,
    )

    source_stop = np.minimum(
        np.ceil(
            source_corners.max(axis=0)
        ).astype(np.int64) + 3,
        np.asarray(
            image_info["shape_zyx"],
            dtype=np.int64,
        ),
    )

    if np.any(source_stop <= source_start):
        xy = np.full(
            output_shape[1:],
            -np.inf,
            dtype=np.float32,
        )
        xz = np.full(
            (output_shape[0], output_shape[2]),
            -np.inf,
            dtype=np.float32,
        )

        return tuple(start), tuple(stop), xy, xz

    image = _open_zyx(
        image_info["root"],
        image_info["array_path"],
        tuple(image_info["axes"]),
        anon,
    )

    slices = tuple(
        slice(int(a), int(b))
        for a, b in zip(source_start, source_stop)
    )

    source = image[slices].compute(
        scheduler="synchronous"
    ).astype(np.float32, copy=False)

    source = np.where(
        np.isfinite(source),
        source,
        0.0,
    )

    warped = affine_transform(
        source,
        matrix,
        offset=offset + matrix @ start - source_start,
        output_shape=output_shape,
        order=1,
        mode="constant",
        cval=-np.inf,
        prefilter=False,
    )

    return (
        tuple(start),
        tuple(stop),
        warped.max(axis=0),
        warped.max(axis=1),
    )


class MatchingQCR2R:
    def __init__(
        self,
        pre_xml_path,
        alignment_base,
        match_type="rigid",
        post_xml_path=None,
        downsample_xyz=(16.0, 16.0, 16.0),
        output_path=None,
        timepoint=0,
        point_label="beads",
        max_plot_links=10000,
        *,
        fixed_root=None,
        moving_root=None,
        fixed_setup_id=1_000_000,
        image_roots_by_setup=None,
        image_level=4,
        image_downsample_xyz=None,
        metric_downsample_xyz=(4.0, 4.0, 1.0),
        s3_anon=False,
        tile_size=256,
        slab_depth=32,
        max_pending_tasks=32,
        max_canvas_pixels=100_000_000,
        use_ray=True,
        show_all_points=False,
    ):
        self.pre_xml_path = str(pre_xml_path)
        self.post_xml_path = (
            None
            if post_xml_path is None
            else str(post_xml_path)
        )

        self.alignment_base = str(alignment_base).rstrip("/")
        self.match_type = str(match_type).strip().lower()

        if self.match_type not in {"rigid", "affine"}:
            raise ValueError(
                "MatchingQCR2R supports rigid or affine matching"
            )

        # Metric reporting and rendering have independent scales.
        self.metric_downsample_xyz = _xyz_vector(
            metric_downsample_xyz,
            "metric_downsample_xyz",
        )
        self.downsample_xyz = _xyz_vector(
            downsample_xyz,
            "downsample_xyz",
        )

        self.image_level = str(image_level)

        self.image_downsample_xyz = (
            None
            if image_downsample_xyz is None
            else _xyz_vector(
                image_downsample_xyz,
                "image_downsample_xyz",
            )
        )

        self.fixed_root = (
            None
            if fixed_root is None
            else str(fixed_root).rstrip("/")
        )
        self.moving_root = (
            None
            if moving_root is None
            else str(moving_root).rstrip("/")
        )
        self.fixed_setup_id = int(fixed_setup_id)

        self.image_roots_by_setup = (
            None
            if image_roots_by_setup is None
            else {
                int(setup): str(root).rstrip("/")
                for setup, root in image_roots_by_setup.items()
            }
        )

        if (self.fixed_root is None) != (self.moving_root is None):
            raise ValueError(
                "Supply both fixed_root and moving_root"
            )

        if (
            self.fixed_root is not None
            and self.image_roots_by_setup is not None
        ):
            raise ValueError(
                "Use fixed_root/moving_root or image_roots_by_setup"
            )

        if (
            self.fixed_root is None
            and self.image_roots_by_setup is None
        ):
            raise ValueError(
                "Supply fixed_root/moving_root or image_roots_by_setup"
            )

        self.timepoint = int(timepoint)
        self.point_label = str(point_label)
        self.s3_anon = bool(s3_anon)
        self.use_ray = bool(use_ray)
        self.show_all_points = bool(show_all_points)

        self.tile_size = int(tile_size)
        self.slab_depth = int(slab_depth)
        self.max_pending_tasks = int(max_pending_tasks)
        self.max_canvas_pixels = int(max_canvas_pixels)

        if min(
            self.tile_size,
            self.slab_depth,
            self.max_pending_tasks,
            self.max_canvas_pixels,
        ) < 1:
            raise ValueError(
                "Rendering sizes and task limits must be positive"
            )

        self.max_plot_links = (
            None
            if max_plot_links is None
            else int(max_plot_links)
        )

        if (
            self.max_plot_links is not None
            and self.max_plot_links < 1
        ):
            raise ValueError(
                "max_plot_links must be positive or None"
            )

        self.phase = (
            "before_solver"
            if self.post_xml_path is None
            else "after_solver"
        )

        self.output_path = output_path or _join_uri(
            self.alignment_base,
            "metrics",
            "matching_r2r",
            self.match_type,
        )

        self._remote_warp = None

    # --------------------------------------------------------------
    # Input/output
    # --------------------------------------------------------------

    def open_uri(self, uri, mode):
        options = _storage_options(uri, self.s3_anon)

        return fsspec.open(
            str(uri),
            mode,
            **options,
        ).open()

    def open_output(self, filename, mode):
        uri = _join_uri(self.output_path, filename)
        options = _storage_options(uri, self.s3_anon)

        fs, path = fsspec.core.url_to_fs(
            uri,
            **options,
        )

        parent = (
            path.rsplit("/", 1)[0]
            if "/" in path
            else ""
        )

        if parent:
            fs.makedirs(parent, exist_ok=True)

        return fs.open(path, mode)

    def read_json(self, uri):
        with self.open_uri(uri, "rt") as file:
            return json.load(file)

    def read_parquet(self, uri):
        with self.open_uri(uri, "rb") as file:
            return pd.read_parquet(
                file,
                engine="pyarrow",
            )

    def load_xml(self, uri):
        with self.open_uri(uri, "rb") as file:
            return ET.parse(file).getroot()

    def resolve_uri(self, path):
        path = str(path)

        if urlparse(path).scheme or os.path.isabs(path):
            return path

        return _join_uri(self.alignment_base, path)

    # --------------------------------------------------------------
    # XML geometry
    # --------------------------------------------------------------

    @staticmethod
    def affine_matrix(text):
        values = np.asarray(
            [
                float(value)
                for value in text.replace(",", " ").split()
            ],
            dtype=np.float64,
        )

        if values.size != 12:
            raise ValueError(
                f"Expected 12 affine values, got {values.size}"
            )

        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :4] = values.reshape(3, 4)

        return matrix

    def xml_transforms(self, root):
        missing = {
            int(view.get("setup"))
            for view in root.findall(".//MissingView")
            if int(view.get("timepoint", 0)) == self.timepoint
        }

        transforms = {}

        for registration in root.findall(".//ViewRegistration"):
            if (
                int(registration.get("timepoint", 0))
                != self.timepoint
            ):
                continue

            setup = int(registration.get("setup"))

            if setup in missing:
                continue

            if setup in transforms:
                raise ValueError(
                    f"Duplicate ViewRegistration for setup {setup}"
                )

            composed = np.eye(4, dtype=np.float64)

            # Same composition convention as MatchingMetrics.
            for transform in registration.findall("ViewTransform"):
                affine = transform.findtext("affine")

                if affine:
                    composed = (
                        composed @ self.affine_matrix(affine)
                    )

            if (
                not np.isfinite(composed).all()
                or abs(
                    np.linalg.det(composed[:3, :3])
                ) < 1e-12
            ):
                raise ValueError(
                    f"Invalid/noninvertible transform "
                    f"for setup {setup}"
                )

            transforms[setup] = composed

        return transforms

    @staticmethod
    def xml_sizes(root):
        return {
            int(view.findtext("id")): np.asarray(
                [
                    float(value)
                    for value in view.findtext("size").split()
                ],
                dtype=np.float64,
            )
            for view in root.findall(".//ViewSetup")
        }

    def _load_images(self, transforms, sizes):
        roots = self.image_roots_by_setup

        if self.fixed_root is not None:
            moving = set(transforms) - {self.fixed_setup_id}

            if (
                self.fixed_setup_id not in transforms
                or len(moving) != 1
            ):
                raise ValueError(
                    "fixed_root/moving_root require exactly two "
                    "active setups including fixed_setup_id"
                )

            roots = {
                self.fixed_setup_id: self.fixed_root,
                next(iter(moving)): self.moving_root,
            }

        if set(roots) != set(transforms):
            raise ValueError(
                "Image roots must map every active setup exactly; "
                f"XML={sorted(transforms)}, roots={sorted(roots)}"
            )

        images = {}

        for setup in sorted(transforms):
            info = _describe_image(
                roots[setup],
                self.image_level,
                self.s3_anon,
                self.image_downsample_xyz,
            )

            if tuple(info["base_size_xyz"]) != tuple(sizes[setup]):
                raise ValueError(
                    f"Setup {setup}: image level-0 XYZ="
                    f"{info['base_size_xyz']}, "
                    f"XML XYZ={tuple(sizes[setup])}"
                )

            images[setup] = info

            print(
                f"Image setup {setup}: {info['root']} | "
                f"level={info['level']} | "
                f"source spacing XYZ="
                f"{info['scale_xyz'].tolist()} | "
                f"source shape ZYX={info['shape_zyx']} | "
                f"display grid XYZ="
                f"{self.downsample_xyz.tolist()}",
                flush=True,
            )

        return images

    def _geometry(self, images, transforms, sizes):
        bounds = {
            stage: {}
            for stage in transforms
        }

        for stage, matrices in transforms.items():
            for setup, matrix in matrices.items():
                corners = _corners(
                    np.zeros(3),
                    sizes[setup],
                )

                scaled = (
                    _apply_affine(corners, matrix)
                    / self.downsample_xyz
                )

                bounds[stage][setup] = (
                    scaled.min(axis=0),
                    scaled.max(axis=0),
                )

        all_bounds = [
            bound
            for stage_bounds in bounds.values()
            for bound in stage_bounds.values()
        ]

        origin = np.floor(
            np.min(
                [bound[0] for bound in all_bounds],
                axis=0,
            )
        ) - 1

        end = np.ceil(
            np.max(
                [bound[1] for bound in all_bounds],
                axis=0,
            )
        ) + 2

        shape_xyz = (end - origin).astype(np.int64)

        shapes = {
            "xy": (
                int(shape_xyz[1]),
                int(shape_xyz[0]),
            ),
            "xz": (
                int(shape_xyz[2]),
                int(shape_xyz[0]),
            ),
        }

        if any(
            np.prod(shape, dtype=np.int64)
            > self.max_canvas_pixels
            for shape in shapes.values()
        ):
            raise ValueError(
                f"QC canvas too large: {shapes}; "
                "increase the display downsample_xyz"
            )

        world_to_canvas = np.diag(
            [*(1.0 / self.downsample_xyz), 1.0]
        )
        world_to_canvas[:3, 3] = -origin

        permutation = np.eye(4)[[2, 1, 0, 3]]

        geometry = {
            stage: {}
            for stage in transforms
        }

        for stage, matrices in transforms.items():
            for setup, matrix in matrices.items():
                info = images[setup]

                # Map source-level image voxels into the same
                # full-resolution local space as the saved points.
                source_to_local = np.diag(
                    [*info["scale_xyz"], 1.0]
                )
                source_to_local[:3, 3] = info["offset_xyz"]

                source_to_canvas = (
                    world_to_canvas
                    @ matrix
                    @ source_to_local
                )

                inverse_zyx = (
                    permutation
                    @ np.linalg.inv(source_to_canvas)
                    @ permutation
                )

                lo, hi = bounds[stage][setup]

                start_xyz = np.maximum(
                    0,
                    (
                        np.floor(lo - origin) - 1
                    ).astype(np.int64),
                )

                stop_xyz = np.minimum(
                    shape_xyz,
                    (
                        np.ceil(hi - origin) + 2
                    ).astype(np.int64),
                )

                geometry[stage][setup] = (
                    inverse_zyx,
                    start_xyz[::-1],
                    stop_xyz[::-1],
                )

        return origin, shapes, geometry

    # --------------------------------------------------------------
    # Saved full-resolution points and matches
    # --------------------------------------------------------------

    def read_points(self, manifest, setup):
        key = (
            f"{self.timepoint}/{setup}/{self.point_label}"
        )

        if key not in manifest:
            raise KeyError(
                f"Missing point manifest entry: {key}"
            )

        table = self.read_parquet(
            self.resolve_uri(manifest[key])
        )

        return table[["x", "y", "z"]].to_numpy(
            dtype=np.float64,
            copy=False,
        )

    def read_correspondences(self, index, setup):
        rows = index[
            (index["timepoint"].astype(int) == self.timepoint)
            & (index["setup"].astype(int) == setup)
            & (index["label"].astype(str) == self.point_label)
        ]

        paths = (
            rows["correspondences_path"]
            .dropna()
            .astype(str)
            .unique()
        )

        chunks = [
            self.read_parquet(self.resolve_uri(path))
            for path in paths
        ]

        if not chunks:
            return pd.DataFrame()

        return pd.concat(chunks, ignore_index=True)

    def read_matches(self, points, index):
        keys = set()
        raw_pairs = Counter()

        for setup in points:
            table = self.read_correspondences(index, setup)

            for row in table.itertuples(index=False):
                if (
                    int(row.target_timepoint) != self.timepoint
                    or str(row.target_label) != self.point_label
                ):
                    continue

                target = int(row.target_setup)

                if target == setup:
                    continue

                if target not in points:
                    raise ValueError(
                        f"Match target setup {target} "
                        "is absent from this XML"
                    )

                source_id = int(row.source_point_id)
                target_id = int(row.target_point_id)

                if (
                    not 0 <= source_id < len(points[setup])
                    or not 0 <= target_id < len(points[target])
                ):
                    raise IndexError(
                        f"Invalid point ID in match "
                        f"{setup} -> {target}"
                    )

                key = (
                    (setup, source_id, target, target_id)
                    if setup < target
                    else (target, target_id, setup, source_id)
                )

                raw_pairs[(key[0], key[2])] += 1
                keys.add(key)

        return sorted(keys), raw_pairs

    @staticmethod
    def summary(values):
        values = np.asarray(values, dtype=np.float64)

        if not len(values):
            return None

        return {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }

    # --------------------------------------------------------------
    # One 3-D warp pass produces both MIPs
    # --------------------------------------------------------------

    def _warp_mips(self, info, geometry, description):
        inverse, start, stop = geometry

        z0, y0, x0 = (int(v) for v in start)
        z1, y1, x1 = (int(v) for v in stop)

        xy = np.full(
            (y1 - y0, x1 - x0),
            -np.inf,
            dtype=np.float32,
        )
        xz = np.full(
            (z1 - z0, x1 - x0),
            -np.inf,
            dtype=np.float32,
        )

        block_shape = (
            self.slab_depth,
            self.tile_size,
            self.tile_size,
        )

        def blocks():
            for z, y, x in itertools.product(
                range(z0, z1, block_shape[0]),
                range(y0, y1, block_shape[1]),
                range(x0, x1, block_shape[2]),
            ):
                yield (
                    (z, y, x),
                    (
                        min(z + block_shape[0], z1),
                        min(y + block_shape[1], y1),
                        min(x + block_shape[2], x1),
                    ),
                )

        total = int(
            np.prod(
                [
                    (int(b - a) + step - 1) // step
                    for a, b, step in zip(
                        start,
                        stop,
                        block_shape,
                    )
                ]
            )
        )

        completed = 0
        interval = max(1, total // 10)

        def store(result):
            nonlocal completed

            block_start, block_stop, block_xy, block_xz = result

            bz0, by0, bx0 = block_start
            bz1, by1, bx1 = block_stop

            xy_region = xy[
                by0 - y0:by1 - y0,
                bx0 - x0:bx1 - x0,
            ]
            xz_region = xz[
                bz0 - z0:bz1 - z0,
                bx0 - x0:bx1 - x0,
            ]

            np.maximum(
                xy_region,
                block_xy,
                out=xy_region,
            )
            np.maximum(
                xz_region,
                block_xz,
                out=xz_region,
            )

            completed += 1

            if (
                completed % interval == 0
                or completed == total
            ):
                print(
                    f"{description}: {completed}/{total} "
                    "3-D blocks | XY + XZ",
                    flush=True,
                )

        iterator = iter(blocks())

        if not self.use_ray:
            for block_start, block_stop in iterator:
                store(
                    _warp_block(
                        info,
                        inverse,
                        block_start,
                        block_stop,
                        self.s3_anon,
                    )
                )

        else:
            import ray

            if not ray.is_initialized():
                ray.init()

            if self._remote_warp is None:
                self._remote_warp = ray.remote(_warp_block)

            def submit(block):
                block_start, block_stop = block

                return self._remote_warp.remote(
                    info,
                    inverse,
                    block_start,
                    block_stop,
                    self.s3_anon,
                )

            pending = [
                submit(block)
                for block in itertools.islice(
                    iterator,
                    self.max_pending_tasks,
                )
            ]

            try:
                while pending:
                    done, pending = ray.wait(
                        pending,
                        num_returns=1,
                    )

                    store(ray.get(done[0]))

                    block = next(iterator, None)

                    if block is not None:
                        pending.append(submit(block))

            except BaseException:
                for task in pending:
                    ray.cancel(task)
                raise

        return {
            "xy": ((y0, y1, x0, x1), xy),
            "xz": ((z0, z1, x0, x1), xz),
        }

    @staticmethod
    def _display_range(images):
        samples = []

        for image in images:
            flat = image.ravel()
            stride = max(
                1,
                int(np.ceil(len(flat) / 1_000_000)),
            )

            sample = flat[::stride]

            samples.append(
                sample[
                    np.isfinite(sample)
                    & (sample > 0)
                ]
            )

        values = np.concatenate(samples)

        if not len(values):
            return 0.0, 1.0

        lo, hi = np.percentile(values, [1.0, 99.8])

        if hi <= lo:
            hi = lo + 1.0

        return float(lo), float(hi)

    # --------------------------------------------------------------
    # Image and match plots
    # --------------------------------------------------------------

    def plot_matches(
        self,
        endpoints,
        distance_stats,
        transforms,
        sizes,
        world,
        valid,
        valid_keys,
    ):
        images = self._load_images(
            transforms["pre"],
            sizes,
        )

        origin, shapes, geometry = self._geometry(
            images,
            transforms,
            sizes,
        )

        stages = tuple(transforms)

        rgb = {
            stage: {
                plane: np.zeros(
                    (*shape, 3),
                    dtype=np.float32,
                )
                for plane, shape in shapes.items()
            }
            for stage in stages
        }

        colors = {}
        point_colors = {}

        for i, setup in enumerate(images):
            if len(images) == 2:
                fixed = setup == self.fixed_setup_id

                colors[setup] = np.asarray(
                    [0.0, 1.0, 0.0]
                    if fixed
                    else [1.0, 0.0, 0.0]
                )

                point_colors[setup] = (
                    "cyan" if fixed else "magenta"
                )

            else:
                colors[setup] = np.asarray(
                    plt.get_cmap("tab20")(i % 20)[:3]
                )
                point_colors[setup] = colors[setup]

        for setup, info in images.items():
            projections = {
                stage: self._warp_mips(
                    info,
                    geometry[stage][setup],
                    f"{stage.upper()} setup {setup}",
                )
                for stage in stages
            }

            for plane in ("xy", "xz"):
                lo, hi = self._display_range(
                    [
                        projections[stage][plane][1]
                        for stage in stages
                    ]
                )

                for stage in stages:
                    bounds, mip = projections[stage][plane]
                    a0, a1, b0, b1 = bounds

                    intensity = np.zeros_like(mip)
                    finite = np.isfinite(mip)

                    intensity[finite] = np.clip(
                        (mip[finite] - lo) / (hi - lo),
                        0,
                        1,
                    )

                    region = rgb[stage][plane][a0:a1, b0:b1]

                    for channel, color in enumerate(colors[setup]):
                        np.maximum(
                            region[..., channel],
                            intensity * color,
                            out=region[..., channel],
                        )

            del projections

        count = len(valid_keys)

        limit = (
            count
            if self.max_plot_links is None
            else min(count, self.max_plot_links)
        )

        keep = (
            np.linspace(
                0,
                count - 1,
                limit,
                dtype=int,
            )
            if limit
            else np.empty(0, dtype=int)
        )

        matched = {
            setup: set()
            for setup in images
        }

        for a, ia, b, ib in valid_keys:
            matched[a].add(ia)
            matched[b].add(ib)

        paths = {}

        for overlay in (False, True):
            figure, axes = plt.subplots(
                2,
                len(stages),
                figsize=(10 * len(stages), 12),
                squeeze=False,
            )

            try:
                for column, stage in enumerate(stages):
                    # Full-resolution world coordinates -> display.
                    display = {
                        setup: (
                            cloud / self.downsample_xyz - origin
                        )
                        for setup, cloud in world[stage].items()
                    }

                    for row, plane, dims in (
                        (0, "xy", (0, 1)),
                        (1, "xz", (0, 2)),
                    ):
                        axis = axes[row, column]
                        image = rgb[stage][plane]

                        axis.imshow(
                            image,
                            origin="upper",
                            interpolation="nearest",
                        )

                        if overlay and limit:
                            a, b = (
                                cloud / self.downsample_xyz - origin
                                for cloud in endpoints[stage]
                            )

                            segments = np.stack(
                                [
                                    a[keep][:, dims],
                                    b[keep][:, dims],
                                ],
                                axis=1,
                            )

                            axis.add_collection(
                                LineCollection(
                                    segments,
                                    colors="white",
                                    linewidths=0.4,
                                    alpha=0.3,
                                    rasterized=True,
                                )
                            )

                        for setup in images:
                            if overlay:
                                if self.show_all_points:
                                    cloud = display[setup][
                                        valid[setup]
                                    ]

                                    axis.scatter(
                                        cloud[:, dims[0]],
                                        cloud[:, dims[1]],
                                        s=1,
                                        c=[point_colors[setup]],
                                        alpha=0.15,
                                        edgecolors="none",
                                        rasterized=True,
                                    )

                                ids = np.asarray(
                                    sorted(matched[setup]),
                                    dtype=int,
                                )

                                cloud = display[setup][ids]

                                axis.scatter(
                                    cloud[:, dims[0]],
                                    cloud[:, dims[1]],
                                    s=3,
                                    c=[point_colors[setup]],
                                    alpha=0.8,
                                    edgecolors="none",
                                    rasterized=True,
                                    label=(
                                        f"setup {setup}: "
                                        "matched points"
                                    ),
                                )

                            else:
                                axis.plot(
                                    [],
                                    [],
                                    color=colors[setup],
                                    linewidth=3,
                                    label=f"setup {setup}: image",
                                )

                        if len(images) <= 12:
                            axis.legend(
                                loc="upper right",
                                fontsize=7,
                                markerscale=3,
                            )

                        stats = distance_stats[stage]

                        median = (
                            "n/a"
                            if stats is None
                            else f"{stats['median']:.3f}"
                        )

                        axis.set_title(
                            f"{stage.upper()} {plane.upper()} "
                            "warped MIP | "
                            f"3-D match median={median} XML units"
                        )

                        axis.set_xlim(
                            -0.5,
                            image.shape[1] - 0.5,
                        )
                        axis.set_ylim(
                            image.shape[0] - 0.5,
                            -0.5,
                        )
                        axis.axis("off")

                figure.suptitle(
                    f"{self.match_type.upper()} MATCHING QC | "
                    f"source level={self.image_level} | "
                    f"display XYZ={self.downsample_xyz.tolist()} | "
                    f"valid matches={count:,}"
                )

                figure.tight_layout()

                suffix = "" if overlay else "_images"
                filename = (
                    f"matching_{self.phase}{suffix}.png"
                )

                with self.open_output(filename, "wb") as file:
                    figure.savefig(
                        file,
                        format="png",
                        dpi=200,
                        bbox_inches="tight",
                    )

                key = "matches" if overlay else "images"

                paths[key] = _join_uri(
                    self.output_path,
                    filename,
                )

            finally:
                plt.close(figure)

        self._image_report = {
            "clean_plot_path": paths["images"],
            "canvas_origin_scaled_xyz": origin.tolist(),
            "canvas_shapes": {
                plane: list(shape)
                for plane, shape in shapes.items()
            },
            "display_downsample_xyz": (
                self.downsample_xyz.tolist()
            ),
            "image_level": self.image_level,
            "images": {
                str(setup): {
                    "root": info["root"],
                    "array_path": info["array_path"],
                    "shape_zyx": list(info["shape_zyx"]),
                    "source_spacing_xyz": (
                        info["scale_xyz"].tolist()
                    ),
                    "source_offset_xyz": (
                        info["offset_xyz"].tolist()
                    ),
                }
                for setup, info in images.items()
            },
            "image_colors_rgb": {
                str(setup): color.tolist()
                for setup, color in colors.items()
            },
            "show_all_points": self.show_all_points,
            "links_shown": limit,
            "projection_method": (
                "one 3-D warp per block, then XY/XZ MIPs"
            ),
        }

        return paths["matches"]

    # --------------------------------------------------------------
    # Statistics and rendering
    # --------------------------------------------------------------

    def run(self):
        print(
            f"\n=== {self.match_type.upper()} MATCHING QC: "
            f"{self.phase.upper()} ===",
            flush=True,
        )

        pre_root = self.load_xml(self.pre_xml_path)

        transforms = {
            "pre": self.xml_transforms(pre_root)
        }

        if not transforms["pre"]:
            raise ValueError(
                "No active ViewRegistrations "
                "for the requested timepoint"
            )

        if self.post_xml_path is not None:
            post_root = self.load_xml(self.post_xml_path)

            transforms["post"] = self.xml_transforms(
                post_root
            )

            if set(transforms["post"]) != set(transforms["pre"]):
                raise ValueError(
                    "PRE and POST XML active setups differ"
                )

        sizes = self.xml_sizes(pre_root)

        manifest = self.read_json(
            _join_uri(
                self.alignment_base,
                "manifest.json",
            )
        )["points"]

        index = self.read_parquet(
            _join_uri(
                self.alignment_base,
                "matches",
                "match_index.parquet",
            )
        )

        # Detection already restored these points to full resolution.
        points = {
            setup: self.read_points(manifest, setup)
            for setup in sorted(transforms["pre"])
        }

        keys, raw_pairs = self.read_matches(points, index)

        valid = {
            setup: (
                np.isfinite(cloud).all(axis=1)
                & np.all(
                    (cloud >= 0) & (cloud < sizes[setup]),
                    axis=1,
                )
            )
            for setup, cloud in points.items()
        }

        # Apply XML transforms before either metric or display scaling.
        world = {
            stage: {
                setup: _apply_affine(
                    points[setup],
                    matrix,
                )
                for setup, matrix in matrices.items()
            }
            for stage, matrices in transforms.items()
        }

        for stage in world:
            for setup in valid:
                valid[setup] &= np.isfinite(
                    world[stage][setup]
                ).all(axis=1)

        valid_keys = [
            (a, ia, b, ib)
            for a, ia, b, ib in keys
            if valid[a][ia] and valid[b][ib]
        ]

        matched_ids = {
            setup: set()
            for setup in points
        }
        valid_matched_ids = {
            setup: set()
            for setup in points
        }

        for a, ia, b, ib in keys:
            matched_ids[a].add(ia)
            matched_ids[b].add(ib)

        for a, ia, b, ib in valid_keys:
            valid_matched_ids[a].add(ia)
            valid_matched_ids[b].add(ib)

        tile_rows = []

        for setup, cloud in points.items():
            total = len(cloud)
            matched_count = len(matched_ids[setup])

            tile_rows.append(
                {
                    "setup": setup,
                    "saved_point_count": total,
                    "unique_matched_points": matched_count,
                    "valid_matched_points": len(
                        valid_matched_ids[setup]
                    ),
                    "matched_percent": (
                        100.0 * matched_count / total
                        if total
                        else None
                    ),
                }
            )

        endpoints = {}
        distances = {}
        scaled_distances = {}

        for stage in transforms:
            a = np.asarray(
                [
                    world[stage][a][ia]
                    for a, ia, _, _ in valid_keys
                ],
                dtype=np.float64,
            ).reshape(-1, 3)

            b = np.asarray(
                [
                    world[stage][b][ib]
                    for _, _, b, ib in valid_keys
                ],
                dtype=np.float64,
            ).reshape(-1, 3)

            endpoints[stage] = a, b
            delta = b - a

            distances[stage] = np.linalg.norm(
                delta,
                axis=1,
            )

            # Same [4,4,1] normalization as the working metrics.
            scaled_distances[stage] = np.linalg.norm(
                delta / self.metric_downsample_xyz,
                axis=1,
            )

        distance_stats = {
            stage: self.summary(values)
            for stage, values in distances.items()
        }

        scaled_distance_stats = {
            stage: self.summary(values)
            for stage, values in scaled_distances.items()
        }

        pair_counts = Counter(
            (a, b)
            for a, _, b, _ in keys
        )

        valid_pair_indices = {}

        for i, (a, _, b, _) in enumerate(valid_keys):
            valid_pair_indices.setdefault(
                (a, b),
                [],
            ).append(i)

        pair_rows = []

        for pair, count in sorted(pair_counts.items()):
            ids = valid_pair_indices.get(pair, [])

            row = {
                "setup_a": pair[0],
                "setup_b": pair[1],
                "raw_rows": raw_pairs[pair],
                "unique_matches": count,
                "valid_matches": len(ids),
            }

            for stage in transforms:
                stats = self.summary(
                    distances[stage][ids]
                )
                metric_stats = self.summary(
                    scaled_distances[stage][ids]
                )

                for name in (
                    "mean",
                    "median",
                    "p90",
                    "p95",
                    "max",
                ):
                    row[f"{stage}_{name}"] = (
                        None
                        if stats is None
                        else stats[name]
                    )
                    row[f"{stage}_scaled_{name}"] = (
                        None
                        if metric_stats is None
                        else metric_stats[name]
                    )

            pair_rows.append(row)

        print(
            f"Raw rows: {sum(raw_pairs.values()):,} | "
            f"unique matches: {len(keys):,} | "
            f"valid matches: {len(valid_keys):,}",
            flush=True,
        )

        print(
            pd.DataFrame(tile_rows).to_string(index=False),
            flush=True,
        )
        print(
            pd.DataFrame(pair_rows).to_string(index=False),
            flush=True,
        )
        print(
            f"Distances in composed XML units: "
            f"{distance_stats}",
            flush=True,
        )
        print(
            f"Metric scale XYZ: "
            f"{self.metric_downsample_xyz.tolist()} | "
            f"scaled distances: {scaled_distance_stats}",
            flush=True,
        )

        plot_path = self.plot_matches(
            endpoints,
            distance_stats,
            transforms,
            sizes,
            world,
            valid,
            valid_keys,
        )

        effect = None

        if "post" in distances:
            reduction = (
                distances["pre"] - distances["post"]
            )

            before = distance_stats["pre"]
            after = distance_stats["post"]

            metric_before = scaled_distance_stats["pre"]
            metric_after = scaled_distance_stats["post"]

            effect = {
                "improved": int(
                    np.count_nonzero(reduction > 1e-6)
                ),
                "worsened": int(
                    np.count_nonzero(reduction < -1e-6)
                ),
                "unchanged": int(
                    np.count_nonzero(
                        np.abs(reduction) <= 1e-6
                    )
                ),
                "median_reduction_percent": (
                    100.0
                    * (before["median"] - after["median"])
                    / before["median"]
                    if (
                        before is not None
                        and after is not None
                        and before["median"] > 1e-12
                    )
                    else None
                ),
                "scaled_median_reduction_percent": (
                    100.0
                    * (
                        metric_before["median"]
                        - metric_after["median"]
                    )
                    / metric_before["median"]
                    if (
                        metric_before is not None
                        and metric_after is not None
                        and metric_before["median"] > 1e-12
                    )
                    else None
                ),
            }

        report = {
            "phase": self.phase,
            "match_type": self.match_type,
            "pre_xml_path": self.pre_xml_path,
            "post_xml_path": self.post_xml_path,
            "raw_correspondence_rows": sum(raw_pairs.values()),
            "unique_match_count": len(keys),
            "valid_match_count": len(valid_keys),
            "invalid_match_count": (
                len(keys) - len(valid_keys)
            ),
            "distance_units": "composed XML coordinates",
            "metric_downsample_xyz": (
                self.metric_downsample_xyz.tolist()
            ),
            "downsample_xyz": (
                self.downsample_xyz.tolist()
            ),
            "image_level": self.image_level,
            "distances": distance_stats,
            "distances_scaled": scaled_distance_stats,
            "solver_effect": effect,
            "tiles": tile_rows,
            "pairs": pair_rows,
            "plot_path": plot_path,
            "rendering": self._image_report,
            "note": (
                "Detection restores saved points to full-resolution "
                "XML-local coordinates. XML transforms are applied "
                "before metric normalization or display scaling. "
                "Metric distances use metric_downsample_xyz. "
                "Rendering uses downsample_xyz. PRE distances describe "
                "existing XML placement, not RANSAC fitted residuals. "
                "Images are warped in 3-D before XY/XZ projection. "
                "Source image spacing comes from multiscale metadata."
            ),
        }

        for suffix, rows in (
            ("tiles", tile_rows),
            ("pairs", pair_rows),
        ):
            filename = (
                f"matching_{self.phase}_{suffix}.csv"
            )

            with self.open_output(filename, "wt") as file:
                pd.DataFrame(rows).to_csv(
                    file,
                    index=False,
                )

        filename = f"matching_{self.phase}.json"

        with self.open_output(filename, "wt") as file:
            json.dump(
                report,
                file,
                indent=2,
                allow_nan=False,
            )

        print(
            f"Saved: {plot_path}\n"
            f"Saved: {_join_uri(self.output_path, filename)}",
            flush=True,
        )

        return report
    