import dask.array as da
import numpy as np

"""
Tile Volume Reader loads an arbitrary box out of a tile and reduces its channels to a
single 3D volume for correlation.

The detection reader hardcodes the T and C axes to [0, 0, ...], so channel is effectively
a filename convention there -- one channel per XML, pre-split by
Rhapso/util/single_channel_xml.py. Phase correlation wants the opposite: read every
channel of one tile and combine them, because the signal worth correlating may be spread
across channels (PS-OCT orientation stores a complex value as two float channels, where
neither channel alone is meaningful but their magnitude is).

Opening and downsampling are delegated to ImageReader (open_zarr_array, open_tiff_stack,
interface_downsampling) so the Zarr v3/v2 and credentialed/anonymous fallbacks stay in
one place. That import is deferred to first use: image_reader subclasses bioio's
BioImage at module scope for the TIFF path, so importing it eagerly would make bioio a
hard requirement of this module even when reading Zarr.
"""


class TileVolumeReader:
    def __init__(self, file_type, channel_mode="single", channel=0, dsxy=1, dsz=1,
                 timepoint_index=0):
        self.file_type = file_type
        self.channel_mode = channel_mode
        self.channel = int(channel)
        self.dsxy = int(dsxy)
        self.dsz = int(dsz)
        self.timepoint_index = int(timepoint_index)
        self._image_reader = None

    @property
    def image_reader(self):
        if self._image_reader is None:
            from Rhapso.detection.image_reader import ImageReader

            self._image_reader = ImageReader(self.file_type)

        return self._image_reader

    def open_stack(self, file_path):
        """
        Open a tile as a dask array with axes (t, c, z, y, x).
        """
        if self.file_type == "zarr":
            return da.from_zarr(self.image_reader.open_zarr_array(file_path))

        if self.file_type == "tiff":
            # bioio hands back (i, t, c, z, y, x); drop the scene axis
            return self.image_reader.open_tiff_stack(file_path)[0]

        raise ValueError(f"Unsupported file_type: {self.file_type}")

    def reduce_channels(self, stack):
        """
        Collapse the channel axis of a (t, c, z, y, x) stack to a 3D (z, y, x) volume.

        single    -- one named channel, the closest thing to today's behaviour
        mean      -- average across channels, for when they are redundant views
        magnitude -- sqrt(sum of squares), the right reduction when channels are the
                     components of a vector or complex quantity rather than independent
                     measurements
        """
        volume = stack[self.timepoint_index]
        channel_count = int(volume.shape[0])

        if self.channel_mode == "single":
            if not 0 <= self.channel < channel_count:
                raise ValueError(
                    f"channel {self.channel} out of range for {channel_count} channel(s)"
                )

            return volume[self.channel]

        if self.channel_mode == "mean":
            return volume.mean(axis=0)

        if self.channel_mode == "magnitude":
            return da.sqrt((volume.astype(np.float32) ** 2).sum(axis=0))

        raise ValueError(
            f"unknown channel_mode {self.channel_mode!r}, expected "
            "'single', 'mean' or 'magnitude'"
        )

    def prepare_stack(self, file_path):
        """
        Open, reduce channels, transpose to xyz and downsample -- all lazily, so nothing
        is materialised until a box is requested.

        The zyx -> xyz transpose and the dsxy-on-axes-0/1, dsz-on-axis-2 downsampling
        match Rhapso/detection/image_reader.py exactly. Detection and matching work in
        XYZ; fusion and multiscale work in ZYX. Diverging here would put the synthetic
        points in a different space from the DoG points and the solver would silently fit
        the wrong thing.
        """
        reduced = self.reduce_channels(self.open_stack(file_path))
        reduced = reduced.astype(np.float32).transpose()

        return self.image_reader.interface_downsampling(reduced, self.dsxy, self.dsz)

    def read_box(self, stack, lower_bound, upper_bound):
        """
        Materialise one inclusive box in downsampled xyz voxel coordinates.

        Accepts an already-materialised array as well as a lazy one, so callers and
        tests can hand over plain numpy without a special case.
        """
        lb = [int(v) for v in lower_bound]
        ub = [int(v) for v in upper_bound]

        box = stack[lb[0]:ub[0] + 1, lb[1]:ub[1] + 1, lb[2]:ub[2] + 1]

        return box.compute() if hasattr(box, "compute") else np.asarray(box)

    def run(self, file_path, lower_bound, upper_bound):
        """
        Executes the entry point of the script.
        """
        return self.read_box(self.prepare_stack(file_path), lower_bound, upper_bound)
