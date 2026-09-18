import time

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


CANONICAL_AXES = "tczyx"

# Transient object-store conditions worth another attempt. Everything else -- a missing
# chunk, a decode failure, a shape or axis mismatch -- is a fact about the data and
# retrying it only delays the real error.
RETRIABLE_TYPES = (
    TimeoutError, ConnectionError, ConnectionResetError,
    ConnectionAbortedError, BrokenPipeError,
)
RETRIABLE_STATUS = {408, 429, 500, 502, 503, 504}
RETRIABLE_NAMES = {
    "ClientOSError", "ServerTimeoutError", "ServerDisconnectedError",
    "ClientPayloadError", "ClientConnectorError", "ClientConnectionError",
    "ReadTimeoutError", "ConnectTimeoutError", "EndpointConnectionError",
    "IncompleteReadError", "ResponseStreamingError", "ConnectionClosedError",
}
RETRIABLE_CODES = {
    "SlowDown", "Throttling", "ThrottlingException", "RequestTimeout",
    "RequestTimeTooSkewed", "InternalError", "ServiceUnavailable",
    "RequestLimitExceeded", "TooManyRequests",
}


def is_retriable(error):
    """
    Is this failure worth another attempt?

    The check walks the __cause__/__context__ chain rather than matching the outermost
    type, because the outermost type does not discriminate: fsspec's
    ReferenceFileSystem raises ReferenceNotReachable for a 503 AND for a genuinely
    absent chunk. Only the wrapped cause says which happened, so an `except` clause
    narrow enough to be correct cannot be written -- the test has to be on the chain.
    """
    seen = set()

    while error is not None and id(error) not in seen:
        seen.add(id(error))

        if isinstance(error, RETRIABLE_TYPES):
            return True

        if type(error).__name__ in RETRIABLE_NAMES:
            return True

        # botocore style: error.response["ResponseMetadata"]["HTTPStatusCode"]
        response = getattr(error, "response", None)

        if isinstance(response, dict):
            metadata = response.get("ResponseMetadata") or {}

            if metadata.get("HTTPStatusCode") in RETRIABLE_STATUS:
                return True

            if (response.get("Error") or {}).get("Code") in RETRIABLE_CODES:
                return True

        # aiohttp / urllib style: a plain status attribute
        for attribute in ("status", "status_code", "code"):
            value = getattr(error, attribute, None)

            if isinstance(value, int) and value in RETRIABLE_STATUS:
                return True

        # urllib wraps the real failure in URLError.reason rather than chaining it,
        # so following only __cause__/__context__ would miss a connection reset.
        reason = getattr(error, "reason", None)

        if isinstance(reason, BaseException):
            error = reason
            continue

        error = error.__cause__ or error.__context__

    return False


class TileVolumeReader:
    def __init__(self, file_type, channel_mode="single", channel=0, dsxy=1, dsz=1,
                 timepoint_index=0, source_axes="tczyx", storage_options=None,
                 read_attempts=4, read_backoff=2.0):
        self.file_type = file_type
        self.channel_mode = channel_mode
        self.channel = int(channel)
        self.dsxy = int(dsxy)
        self.dsz = int(dsz)
        self.timepoint_index = int(timepoint_index)
        self.source_axes = str(source_axes).lower()
        self.storage_options = storage_options
        self.read_attempts = int(read_attempts)
        self.read_backoff = float(read_backoff)
        self._image_reader = None

    @property
    def image_reader(self):
        if self._image_reader is None:
            from Rhapso.detection.image_reader import ImageReader

            self._image_reader = ImageReader(self.file_type)

        return self._image_reader

    def open_stack(self, file_path):
        """
        Open a tile as a dask array, in whatever axis order it is stored in.
        """
        if self.file_type == "zarr":
            array = self.image_reader.open_zarr_array(
                file_path, storage_options=self.storage_options
            )

            return da.from_zarr(array), self.resolve_axes(array)

        if self.file_type == "tiff":
            # bioio hands back (i, t, c, z, y, x); drop the scene axis
            return self.image_reader.open_tiff_stack(file_path)[0], self.resolve_axes(None)

        raise ValueError(f"Unsupported file_type: {self.file_type}")

    def resolve_axes(self, array):
        """
        The axis order for ONE array, without remembering it.

        Caching the inferred order on the reader is a bug waiting to happen: a single
        reader serves both tiles of a pair, and a mosaic need not be homogeneous. Slice
        004 is not -- 23 tiles are (z, x, y, channel) and one is (z, x, y) -- so a
        remembered "zxyc" makes the next tile fail with "describes 4 axes but the array
        has 3".
        """
        if self.source_axes != "auto":
            return self.source_axes

        if array is None:
            raise ValueError("source_axes='auto' is only supported for zarr sources")

        return self.axes_from_metadata(array)

    def axes_from_metadata(self, array):
        """
        Read the axis order off the array's own dimension_names.

        Lets the data describe itself rather than being configured twice: a virtual
        OME-Zarr wrapper writes dimension_names, and this picks them up. Names are
        mapped onto tczyx, so "channel" becomes "c" and anything unrecognised is an
        error rather than a silent mis-order.
        """
        names = getattr(getattr(array, "metadata", None), "dimension_names", None)

        if not names:
            raise ValueError(
                "source_axes='auto' needs dimension_names in the array metadata; "
                "name the order explicitly instead"
            )

        aliases = {"t": "t", "time": "t", "c": "c", "channel": "c", "ch": "c",
                   "z": "z", "y": "y", "x": "x"}
        axes = ""

        for name in names:
            key = str(name).strip().lower()

            if key not in aliases:
                raise ValueError(
                    f"dimension name {name!r} is not one of {sorted(aliases)}; "
                    "name source_axes explicitly"
                )

            axes += aliases[key]

        return axes

    def canonical_stack(self, raw, axes=None):
        """
        Reorder an array of arbitrary axis order into (t, c, z, y, x).

        OME-Zarr is (t, c, z, y, x), but plenty of real arrays are not: the PS-OCT
        orientation tiles are (z, x, y, channel), with the channel axis last and no
        timepoint at all. Rather than rewrite terabytes to satisfy the convention, name
        the source order and transpose -- lazily, so it costs nothing until a box is
        read. Missing axes are inserted with length 1.
        """
        axes = axes or self.source_axes

        if len(axes) != raw.ndim:
            raise ValueError(
                f"source_axes {axes!r} describes {len(axes)} axes but the array has "
                f"{raw.ndim}"
            )

        if len(set(axes)) != len(axes) or not set(axes) <= set(CANONICAL_AXES):
            raise ValueError(
                f"source_axes {axes!r} must be distinct letters drawn from "
                f"{CANONICAL_AXES!r}"
            )

        array = raw

        for axis in CANONICAL_AXES:
            if axis not in axes:
                array = array[None]
                axes = axis + axes

        return array.transpose([axes.index(axis) for axis in CANONICAL_AXES])

    def reduce_channels(self, stack):
        """
        Collapse the channel axis of a (t, c, z, y, x) stack to a 3D (z, y, x) volume.

        single    -- one named channel, the closest thing to today's behaviour
        mean      -- average across channels, for when they are redundant views
        magnitude -- sqrt(sum of |value|^2), the right reduction when channels are the
                     components of a vector or complex quantity rather than independent
                     measurements

        magnitude is also what makes a complex array work: taking abs() before squaring
        means one complex channel and two real channels holding the same complex value
        reduce to the identical result. The PS-OCT orientation tiles come both ways --
        23 of slice 004 are float32 with a length-2 channel axis, one is complex64 with
        no channel axis at all -- and magnitude is the only mode that spans that.
        """
        volume = stack[self.timepoint_index]
        channel_count = int(volume.shape[0])
        is_complex = np.issubdtype(volume.dtype, np.complexfloating)

        if self.channel_mode == "magnitude":
            return da.sqrt((da.absolute(volume).astype(np.float32) ** 2).sum(axis=0))

        if is_complex:
            raise ValueError(
                f"channel_mode {self.channel_mode!r} would keep a complex dtype, which "
                "the correlator cannot consume; use 'magnitude' for complex data"
            )

        if self.channel_mode == "single":
            if not 0 <= self.channel < channel_count:
                raise ValueError(
                    f"channel {self.channel} out of range for {channel_count} channel(s)"
                )

            return volume[self.channel]

        if self.channel_mode == "mean":
            return volume.mean(axis=0)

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
        raw, axes = self.open_stack(file_path)
        reduced = self.reduce_channels(self.canonical_stack(raw, axes))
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

        if not hasattr(box, "compute"):
            return np.asarray(box)

        # Object stores throttle, time out and drop connections under load, and a
        # virtual store surfaces all of that the same way a missing chunk would --
        # fsspec's ReferenceFileSystem raises ReferenceNotReachable for any fetch
        # failure, not just a 404. Without a retry a transient 503 looks exactly like
        # absent data, which is a genuinely misleading diagnosis.
        last = None

        for attempt in range(self.read_attempts):
            try:
                return box.compute()
            except Exception as exc:  # noqa: BLE001 - re-raised unless transient
                if not is_retriable(exc):
                    raise

                last = exc

                if attempt + 1 < self.read_attempts:
                    time.sleep(self.read_backoff * (2 ** attempt))

        raise RuntimeError(
            f"read failed after {self.read_attempts} transient errors "
            f"({type(last).__name__}: {last})"
        ) from last

    def run(self, file_path, lower_bound, upper_bound):
        """
        Executes the entry point of the script.
        """
        return self.read_box(self.prepare_stack(file_path), lower_bound, upper_bound)
