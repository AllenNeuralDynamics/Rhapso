import unittest

import dask.array as da
import numpy as np

from Rhapso.matching.tile_volume_reader import TileVolumeReader, is_retriable

"""
Tests for channel reduction.

Rhapso's detection reader hardcodes the T and C axes to [0, 0, ...], so this is the only
place that looks at more than one channel. Stacks here are (t, c, z, y, x), matching OME.
"""


class TestTileVolumeReader(unittest.TestCase):
    @staticmethod
    def stack(channels):
        """
        A (1, c, z, y, x) dask stack from a list of 3D numpy channels.
        """
        return da.from_array(np.stack(channels)[None, ...], chunks=-1)

    # ------------------------------------------------------------------
    def test_single_channel_selects_that_channel(self):
        zeros = np.zeros((4, 4, 4))
        ones = np.ones((4, 4, 4))
        stack = self.stack([zeros, ones * 7.0])

        for channel, expected in ((0, 0.0), (1, 7.0)):
            reader = TileVolumeReader("zarr", channel_mode="single", channel=channel)
            result = np.asarray(reader.reduce_channels(stack))

            np.testing.assert_allclose(result, np.full((4, 4, 4), expected))

    def test_mean_averages_channels(self):
        stack = self.stack([np.full((3, 3, 3), 2.0), np.full((3, 3, 3), 4.0)])

        reader = TileVolumeReader("zarr", channel_mode="mean")
        result = np.asarray(reader.reduce_channels(stack))

        np.testing.assert_allclose(result, np.full((3, 3, 3), 3.0))

    def test_magnitude_is_the_root_sum_of_squares(self):
        """
        The PS-OCT case: two float channels are the real and imaginary parts of one
        complex value, so neither channel alone is meaningful but the magnitude is.
        """
        stack = self.stack([np.full((2, 2, 2), 3.0), np.full((2, 2, 2), 4.0)])

        reader = TileVolumeReader("zarr", channel_mode="magnitude")
        result = np.asarray(reader.reduce_channels(stack))

        np.testing.assert_allclose(result, np.full((2, 2, 2), 5.0), rtol=1e-6)

    def test_magnitude_recovers_structure_neither_channel_shows(self):
        """
        Construct channels whose individual variance is flat-ish but whose magnitude
        carries the structure -- the reduction has to be doing real work, not just
        picking a channel.
        """
        rng = np.random.default_rng(0)
        angle = rng.uniform(0, 2 * np.pi, size=(8, 8, 8))
        amplitude = np.linspace(1.0, 5.0, 8).reshape(8, 1, 1) * np.ones((8, 8, 8))

        real = amplitude * np.cos(angle)
        imag = amplitude * np.sin(angle)
        stack = self.stack([real, imag])

        magnitude = np.asarray(
            TileVolumeReader("zarr", channel_mode="magnitude").reduce_channels(stack)
        )

        np.testing.assert_allclose(magnitude, amplitude, rtol=1e-5)
        # a single channel is dominated by the random phase, so its profile along z is
        # far less ordered than the magnitude's
        single = np.asarray(
            TileVolumeReader("zarr", channel_mode="single", channel=0).reduce_channels(stack)
        )
        self.assertGreater(
            np.corrcoef(magnitude.mean(axis=(1, 2)), amplitude.mean(axis=(1, 2)))[0, 1],
            np.corrcoef(single.mean(axis=(1, 2)), amplitude.mean(axis=(1, 2)))[0, 1],
        )

    # ------------------------------------------------------------------
    def test_channel_out_of_range_raises(self):
        stack = self.stack([np.zeros((2, 2, 2))])
        reader = TileVolumeReader("zarr", channel_mode="single", channel=3)

        with self.assertRaisesRegex(ValueError, "out of range"):
            reader.reduce_channels(stack)

    def test_unknown_channel_mode_raises(self):
        stack = self.stack([np.zeros((2, 2, 2))])
        reader = TileVolumeReader("zarr", channel_mode="nope")

        with self.assertRaisesRegex(ValueError, "'single'.*'mean'.*'magnitude'"):
            reader.reduce_channels(stack)

    def test_unknown_file_type_raises(self):
        reader = TileVolumeReader("nifti")

        with self.assertRaisesRegex(ValueError, "Unsupported file_type"):
            reader.open_stack("somewhere.nii")

    def test_read_box_is_inclusive(self):
        volume = np.arange(4 * 4 * 4, dtype=float).reshape(4, 4, 4)
        reader = TileVolumeReader("zarr")

        box = reader.read_box(volume, (1, 1, 1), (2, 2, 2))

        self.assertEqual(box.shape, (2, 2, 2))
        np.testing.assert_allclose(box, volume[1:3, 1:3, 1:3])


if __name__ == "__main__":
    unittest.main()


class TestCanonicalStack(unittest.TestCase):
    """
    Axis reordering. The PS-OCT tiles are (z, x, y, channel) with no timepoint, so the
    reader has to be told the source order rather than assuming OME's (t, c, z, y, x).
    """

    def test_default_order_is_a_no_op(self):
        raw = da.from_array(np.zeros((1, 2, 5, 6, 7)), chunks=-1)
        reader = TileVolumeReader("zarr")

        self.assertEqual(reader.canonical_stack(raw).shape, (1, 2, 5, 6, 7))

    def test_psoct_order_is_reordered_and_padded(self):
        # (z, x, y, channel) -> (t, c, z, y, x)
        raw = da.from_array(np.zeros((191, 100, 120, 2)), chunks=-1)
        reader = TileVolumeReader("zarr", source_axes="zxyc")

        self.assertEqual(reader.canonical_stack(raw).shape, (1, 2, 191, 120, 100))

    def test_reordering_preserves_values(self):
        rng = np.random.default_rng(0)
        volume = rng.normal(size=(4, 5, 6, 2))          # z, x, y, c
        raw = da.from_array(volume, chunks=-1)

        canonical = np.asarray(
            TileVolumeReader("zarr", source_axes="zxyc").canonical_stack(raw)
        )

        # canonical[0, c, z, y, x] must equal volume[z, x, y, c]
        for c in (0, 1):
            for z in range(4):
                np.testing.assert_allclose(canonical[0, c, z], volume[z, :, :, c].T)

    def test_psoct_reduction_gives_zyx_magnitude(self):
        real = np.full((3, 4, 5), 3.0)
        imag = np.full((3, 4, 5), 4.0)
        raw = da.from_array(np.stack([real, imag], axis=-1), chunks=-1)   # z, x, y, c

        reader = TileVolumeReader("zarr", source_axes="zxyc", channel_mode="magnitude")
        result = np.asarray(reader.reduce_channels(reader.canonical_stack(raw)))

        self.assertEqual(result.shape, (3, 5, 4))          # z, y, x
        np.testing.assert_allclose(result, 5.0, rtol=1e-6)

    def test_wrong_length_and_bad_letters_raise(self):
        raw = da.from_array(np.zeros((4, 4, 4, 4)), chunks=-1)

        with self.assertRaisesRegex(ValueError, "describes 3 axes"):
            TileVolumeReader("zarr", source_axes="zyx").canonical_stack(raw)

        with self.assertRaisesRegex(ValueError, "distinct letters"):
            TileVolumeReader("zarr", source_axes="zzyx").canonical_stack(raw)

        with self.assertRaisesRegex(ValueError, "distinct letters"):
            TileVolumeReader("zarr", source_axes="zyxq").canonical_stack(raw)


class TestPerArrayAxes(unittest.TestCase):
    """
    One reader serves both tiles of a pair, and a mosaic need not be homogeneous.
    """

    class FakeZarr:
        def __init__(self, array, names):
            self._array = array
            self.metadata = type("M", (), {"dimension_names": names})()
            self.shape = array.shape
            self.dtype = array.dtype

        def __array__(self, dtype=None):
            return self._array

    def test_auto_axes_are_not_remembered_between_arrays(self):
        four = np.zeros((4, 5, 6, 2))          # z, x, y, channel
        three = np.zeros((4, 5, 6))            # z, x, y

        reader = TileVolumeReader("zarr", source_axes="auto", channel_mode="magnitude")

        self.assertEqual(
            reader.resolve_axes(self.FakeZarr(four, ("z", "x", "y", "channel"))), "zxyc"
        )
        # the reader must not have latched onto the first answer
        self.assertEqual(reader.source_axes, "auto")
        self.assertEqual(
            reader.resolve_axes(self.FakeZarr(three, ("z", "x", "y"))), "zxy"
        )

    def test_explicit_axes_win_over_inference(self):
        reader = TileVolumeReader("zarr", source_axes="zxyc")
        four = np.zeros((4, 5, 6, 2))

        self.assertEqual(
            reader.resolve_axes(self.FakeZarr(four, ("t", "c", "z", "y"))), "zxyc"
        )

    def test_canonical_stack_accepts_a_per_call_order(self):
        reader = TileVolumeReader("zarr", source_axes="auto")
        raw = da.from_array(np.zeros((4, 5, 6)), chunks=-1)

        self.assertEqual(reader.canonical_stack(raw, "zxy").shape, (1, 1, 4, 6, 5))


class TestRetriable(unittest.TestCase):
    """
    fsspec wraps a 503 and a genuine 404 in the SAME exception type, so the decision has
    to be made on the wrapped cause, not the outermost class.
    """

    @staticmethod
    def wrapped(cause):
        try:
            try:
                raise cause
            except Exception as inner:
                raise RuntimeError("Reference 'c/0/0/0/0' failed to fetch") from inner
        except RuntimeError as outer:
            return outer

    def test_transient_causes_are_retriable(self):
        for cause in (TimeoutError("timed out"), ConnectionResetError("reset"),
                      ConnectionError("dropped")):
            self.assertTrue(is_retriable(self.wrapped(cause)), cause)

    def test_missing_data_is_not_retriable(self):
        for cause in (FileNotFoundError("no such chunk"), KeyError("c/0/0/0/0")):
            self.assertFalse(is_retriable(self.wrapped(cause)), cause)

    def test_programming_errors_are_not_retriable(self):
        error = ValueError("source_axes 'zxyc' describes 4 axes but the array has 3")

        self.assertFalse(is_retriable(error))

    def test_http_status_on_the_cause_is_inspected(self):
        slow = type("ClientResponseError", (Exception,), {})()
        slow.status = 503
        self.assertTrue(is_retriable(self.wrapped(slow)))

        gone = type("ClientResponseError", (Exception,), {})()
        gone.status = 404
        self.assertFalse(is_retriable(self.wrapped(gone)))

    def test_botocore_style_error_code_is_inspected(self):
        throttled = type("ClientError", (Exception,), {})()
        throttled.response = {"Error": {"Code": "SlowDown"},
                              "ResponseMetadata": {"HTTPStatusCode": 503}}
        self.assertTrue(is_retriable(throttled))

        missing = type("ClientError", (Exception,), {})()
        missing.response = {"Error": {"Code": "NoSuchKey"},
                            "ResponseMetadata": {"HTTPStatusCode": 404}}
        self.assertFalse(is_retriable(missing))

    def test_a_cycle_in_the_chain_terminates(self):
        a = ValueError("a")
        b = ValueError("b")
        a.__cause__ = b
        b.__cause__ = a

        self.assertFalse(is_retriable(a))

    def test_urllib_reason_is_followed(self):
        """
        urllib does not chain: URLError keeps the real failure in .reason, so a
        connection reset arrives as URLError(ConnectionResetError(...)) with an empty
        __cause__. Following only the standard chain silently calls it permanent.
        """
        import urllib.error

        reset = urllib.error.URLError(ConnectionResetError(54, "Connection reset by peer"))
        self.assertTrue(is_retriable(reset))

        self.assertTrue(is_retriable(urllib.error.HTTPError("u", 503, "busy", {}, None)))
        self.assertFalse(is_retriable(urllib.error.HTTPError("u", 404, "gone", {}, None)))
