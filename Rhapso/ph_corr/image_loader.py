from urllib.parse import urlsplit
import dask.array as da
import fsspec
import zarr

from Rhapso.ph_corr.zarr_level_selector import ZarrLevelSelector

"""
Load an OME-Zarr tile at the selected pyramid level.

1. Open a local or remote Zarr store, trying authenticated then anonymous
   access for S3.
2. Select a pyramid level using multiscale metadata and the requested
   XY and Z downsampling.
3. Validate the base and selected arrays against the declared axes.
4. Normalize axis names and determine the full-resolution XYZ tile size.
5. Return the selected level as a lazy Dask array, together with selection
   details, axes, tile size, and base and level coordinate transformations.
"""

class ImageLoader:
    def __init__(self, dsxy, dsz):
        self.selector = ZarrLevelSelector(dsxy, dsz)

    def open_zarr(self, file_path):
        """Open a local or remote Zarr store."""
        file_path = str(file_path).rstrip("/")
        scheme = urlsplit(file_path).scheme

        if not scheme or scheme == "file":
            local_path = fsspec.core.url_to_fs(file_path)[1]
            return zarr.open(local_path, mode="r")

        options_to_try = [{"anon": False}, {"anon": True}] if scheme == "s3" else [{}]
        last_error = None

        for options in options_to_try:
            try:
                if hasattr(zarr.storage, "FsspecStore"):
                    store = zarr.storage.FsspecStore.from_url(
                        file_path,
                        storage_options=options,
                        read_only=True,
                    )
                else:
                    store = fsspec.get_mapper(file_path, **options)

                return zarr.open(store, mode="r")
            except Exception as error:
                last_error = error

        raise last_error

    def run(self, file_path):
        """Open the selected pyramid level lazily."""
        root = self.open_zarr(file_path)

        if not isinstance(root, zarr.Group):
            raise ValueError(
                f"Expected an OME-Zarr tile group with multiscale metadata: {file_path}"
            )

        metadata = dict(root.attrs)
        selection = self.selector.run(metadata)

        base_array = root[selection["base_path"]]
        selected_array = root[selection["level_path"]]

        if not isinstance(base_array, zarr.Array):
            raise ValueError("The base pyramid path does not point to an array")

        if not isinstance(selected_array, zarr.Array):
            raise ValueError("The selected pyramid path does not point to an array")

        multiscales = metadata.get("multiscales") or (
            metadata.get("ome") or {}
        ).get("multiscales")
        multiscale = multiscales[0]

        axis_names = [
            str(axis["name"] if isinstance(axis, dict) else axis).lower()
            for axis in multiscale["axes"]
        ]
        aliases = {"time": "t", "channel": "c", "ch": "c"}
        axes = "".join(aliases.get(name, name) for name in axis_names)

        if len(axes) != base_array.ndim or len(axes) != selected_array.ndim:
            raise ValueError("Zarr array dimensions do not match the declared axes")

        full_resolution_size_xyz = tuple(
            int(base_array.shape[axes.index(axis)]) for axis in "xyz"
        )

        datasets = multiscale["datasets"]
        return {
            **selection,
            "stack": da.from_zarr(selected_array),
            "axes": axes,
            "full_resolution_size_xyz": full_resolution_size_xyz,
            "base_coordinate_transformations": datasets[0].get(
                "coordinateTransformations", []
            ),
            "level_coordinate_transformations": datasets[selection["level"]].get(
                "coordinateTransformations", []
            ),
        }
    