import dask.array as da
import numpy as np

from Rhapso.ph_corr.image_loader import ImageLoader

"""
Resolve tile image paths, prepare volumes, and extract requested image regions.

1. Resolve setup image paths using the configured image prefix.
2. Synchronize full-resolution Zarr tile sizes when preparing overlap geometry.
3. Open Zarr data at the selected pyramid level, or a full-resolution TIFF stack.
4. Normalize axes to TCZYX, adding missing dimensions.
5. Select timepoint zero and reduce channels using a single channel,
   their mean, or their combined magnitude.
6. Convert to float32 XYZ order and apply any remaining downsampling.
7. Extract an inclusive XYZ bounding box and compute the requested pixels.
"""

class TileVolumeReader:
    def __init__(self, file_type, channel_mode, channel, dsxy, dsz):
        """Store image format, channel selection, and downsampling settings."""
        self.file_type = file_type
        self.channel_mode = channel_mode
        self.channel = int(channel)
        self.dsxy = int(dsxy)
        self.dsz = int(dsz)
        self.canonical_axes = "tczyx"
        self._image_reader = None

    @property
    def image_reader(self):
        """Create the shared image reader when first needed."""
        if self._image_reader is None:
            from Rhapso.detection.image_reader import ImageReader

            self._image_reader = ImageReader(self.file_type)

        return self._image_reader

    def file_path_for_setup(self, data_global, setup, image_file_prefix):
        """Resolve a setup's image path using the supplied image prefix."""
        for record in data_global.get('imageLoader', []):
            if int(record['view_setup']) != int(setup):
                continue
            path = str(record['file_path'])
            prefix = str(image_file_prefix or '').rstrip('/')
            if self.file_type == 'tiff':
                import os
                from urllib.parse import urlparse
                if urlparse(path).scheme or os.path.isabs(path):
                    return path
            return f"{prefix}/{path.lstrip('/')}" if prefix else path
        raise ValueError(f'no imageLoader entry for setup {setup}')

    def sync_zarr_view_sizes(self, data_global, image_file_prefix):
        """Update setup and view sizes from full-resolution Zarr metadata.

        Inspect array dimensions without computing image pixels. Modify the
        supplied metadata in place and leave non-Zarr inputs unchanged.
        """
        if self.file_type != "zarr":
            return

        registrations = data_global["viewRegistrations"]
        view_setup = data_global["viewSetup"]
        actual_sizes = {}

        for setup in sorted({view[1] for view in registrations}):
            file_path = self.file_path_for_setup(
                data_global, setup, image_file_prefix
            )
            raw, axes = self.open_stack(file_path)
            canonical = self.canonical_stack(raw, axes)
            size_xyz = tuple(
                int(value) for value in canonical.shape[-3:][::-1]
            )

            if any(value <= 0 for value in size_xyz):
                raise ValueError(
                    f"Invalid Zarr dimensions for setup {setup}: {size_xyz}"
                )

            actual_sizes[setup] = size_xyz
            view_setup["byId"][setup]["size"] = size_xyz

        view_sizes = view_setup.setdefault("viewSizes", {})

        for view in set(view_sizes) | set(registrations):
            if view[1] in actual_sizes:
                view_sizes[view] = actual_sizes[view[1]]

    def open_stack(self, file_path):
        """Open full-resolution data for geometry inspection."""
        if self.file_type == "zarr":
            loaded = ImageLoader(1, 1).run(file_path)
            return loaded["stack"], loaded["axes"]

        if self.file_type == "tiff":
            stack = self.image_reader.open_tiff_stack(file_path)[0]
            return stack, self.canonical_axes

        raise ValueError(f"Unsupported file_type: {self.file_type}")

    def canonical_stack(self, raw, axes):
        """Reorder the stack to TCZYX, adding missing singleton dimensions."""
        if len(axes) != raw.ndim:
            raise ValueError(
                f"Axes {axes!r} describe {len(axes)} dimensions, "
                f"but the array has {raw.ndim}"
            )

        if (
            len(set(axes)) != len(axes)
            or not set(axes) <= set(self.canonical_axes)
        ):
            raise ValueError(
                f"Expected distinct axes from {self.canonical_axes!r}, "
                f"got {axes!r}"
            )

        array = raw

        for axis in self.canonical_axes:
            if axis not in axes:
                array = array[None]
                axes = axis + axes

        return array.transpose(
            [axes.index(axis) for axis in self.canonical_axes]
        )

    def reduce_channels(self, stack):
        """Reduce timepoint zero to a ZYX volume using the selected channel mode."""
        volume = stack[0]

        if self.channel_mode == "magnitude":
            return da.sqrt(
                (da.absolute(volume).astype(np.float32) ** 2).sum(axis=0)
            )

        if np.issubdtype(volume.dtype, np.complexfloating):
            raise ValueError(
                "Complex data requires channel_mode='magnitude'"
            )

        if self.channel_mode == "single":
            channel_count = volume.shape[0]

            if not 0 <= self.channel < channel_count:
                raise ValueError(
                    f"Channel {self.channel} out of range "
                    f"for {channel_count} channels"
                )

            return volume[self.channel]

        if self.channel_mode == "mean":
            return volume.mean(axis=0)

        raise ValueError(
            f"Unsupported channel_mode: {self.channel_mode!r}"
        )

    def prepare_stack(self, file_path):
        """Prepare a lazy float32 XYZ stack at the requested downsampling."""
        if self.file_type == "zarr":
            loaded = ImageLoader(self.dsxy, self.dsz).run(file_path)
            raw = loaded["stack"]
            axes = loaded["axes"]
            remaining = loaded["remaining_downsample_xyz"]
        else:
            raw, axes = self.open_stack(file_path)
            remaining = (self.dsxy, self.dsxy, self.dsz)

        canonical = self.canonical_stack(raw, axes)
        reduced = (
            self.reduce_channels(canonical)
            .astype(np.float32)
            .transpose()
        )

        for axis, factor in enumerate(remaining):
            factor = int(factor)

            while factor > 1:
                reduced = self.image_reader.downsample(reduced, axis)
                factor //= 2

        return reduced

    def read_box(self, stack, lower_bound, upper_bound):
        """Read an inclusive XYZ box and compute its image pixels."""
        x0, y0, z0 = map(int, lower_bound)
        x1, y1, z1 = map(int, upper_bound)
        box = stack[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1]

        return (
            box.compute()
            if hasattr(box, "compute")
            else np.asarray(box)
        )

    def run(self, file_path, lower_bound, upper_bound):
        """Prepare a tile volume and return the requested inclusive XYZ region."""
        return self.read_box(
            self.prepare_stack(file_path),
            lower_bound,
            upper_bound,
        )