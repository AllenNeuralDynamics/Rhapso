import unittest

import numpy as np
from scipy.ndimage import shift as ndimage_shift

from Rhapso.matching.phase_correlation import PhaseCorrelation

"""
Tests for FFT phase-correlation tile matching.

The shift convention under test is a[i + m] ~= b[i], so a feature at cutout-relative
index i in b sits at index i + m in a.
"""


class TestPhaseCorrelation(unittest.TestCase):
    @staticmethod
    def textured_volume(shape=(48, 48, 48), seed=0):
        """
        Smooth random texture. Smoothing matters: white noise correlates only at exactly
        zero lag, which would make sub-voxel refinement meaningless.
        """
        rng = np.random.default_rng(seed)
        volume = rng.normal(size=shape)

        # cheap separable smoothing, so the field has structure a few voxels wide
        for axis in range(3):
            volume = np.apply_along_axis(
                lambda v: np.convolve(v, np.ones(5) / 5.0, mode="same"), axis, volume
            )

        return volume

    @staticmethod
    def shifted_pair(volume, lag):
        """
        Two equal-shaped cutouts of `volume` whose contents differ by integer `lag`,
        constructed so that a[i + lag] == b[i] -- the module's convention.
        """
        lag = np.asarray(lag, dtype=int)
        margin = int(np.abs(lag).max()) + 6
        shape = np.asarray(volume.shape) - 2 * margin

        base = np.full(3, margin, dtype=int)
        a_lo = base
        b_lo = base + lag

        a = volume[
            a_lo[0]:a_lo[0] + shape[0],
            a_lo[1]:a_lo[1] + shape[1],
            a_lo[2]:a_lo[2] + shape[2],
        ]
        b = volume[
            b_lo[0]:b_lo[0] + shape[0],
            b_lo[1]:b_lo[1] + shape[1],
            b_lo[2]:b_lo[2] + shape[2],
        ]

        return np.ascontiguousarray(a), np.ascontiguousarray(b)

    # ------------------------------------------------------------------
    def test_phase_recovers_integer_shift(self):
        volume = self.textured_volume()

        for lag in [(0, 0, 0), (3, -2, 1), (-4, 5, -3)]:
            a, b = self.shifted_pair(volume, lag)
            pc = PhaseCorrelation(method="phase", peak_mode="absolute", max_shift=(12, 12, 12))
            shift, quality = pc.correlate(a, b)

            self.assertIsNotNone(shift, f"phase rejected lag {lag}: {quality}")
            np.testing.assert_array_equal(np.rint(shift).astype(int), np.asarray(lag))

    def test_ncc_recovers_integer_shift(self):
        volume = self.textured_volume()

        for lag in [(0, 0, 0), (3, -2, 1), (-4, 5, -3)]:
            a, b = self.shifted_pair(volume, lag)
            pc = PhaseCorrelation(method="ncc", peak_mode="absolute", max_shift=(8, 8, 8))
            shift, quality = pc.correlate(a, b)

            self.assertIsNotNone(shift, f"ncc rejected lag {lag}: {quality}")
            np.testing.assert_array_equal(np.rint(shift).astype(int), np.asarray(lag))
            self.assertGreater(quality["peak"], 0.9)

    def test_subvoxel_refinement_beats_absolute(self):
        volume = self.textured_volume(seed=3)
        true_lag = np.array([2.0, -1.0, 0.0])
        subvoxel = np.array([0.35, -0.25, 0.4])

        a, b_int = self.shifted_pair(volume, true_lag.astype(int))
        # move b by the fractional remainder, so the total lag is non-integer
        b = ndimage_shift(b_int, -subvoxel, order=3, mode="nearest")
        expected = true_lag + subvoxel

        for mode, tolerance in (("absolute", 1.0), ("centroid", 0.4), ("quadratic", 0.4)):
            pc = PhaseCorrelation(
                method="phase", peak_mode=mode, centroid_radius=2, max_shift=(12, 12, 12)
            )
            shift, quality = pc.correlate(a, b)

            self.assertIsNotNone(shift, f"{mode} rejected the pair: {quality}")
            error = np.abs(np.asarray(shift) - expected).max()
            self.assertLessEqual(
                error, tolerance, f"{mode} error {error:.3f} exceeded {tolerance}"
            )

    # ------------------------------------------------------------------
    def test_quality_gate_rejects_noise(self):
        rng = np.random.default_rng(11)
        a = rng.normal(size=(32, 32, 32))
        b = rng.normal(size=(32, 32, 32))

        pc = PhaseCorrelation(method="ncc", peak_mode="absolute", min_peak=0.3,
                              max_shift=(6, 6, 6))
        shift, quality = pc.correlate(a, b)

        self.assertIsNone(shift)
        self.assertEqual(quality["reason"], "peak below min_peak")

    @staticmethod
    def periodic_pair(period=8.0, shape=36, noise=0.05, seed=5):
        """
        Two cutouts of a pattern repeating every `period` voxels, each with its own noise.

        The independent noise matters. With a and b bit-identical the cross-power spectrum
        is all ones and phase correlation returns a perfect delta whatever the content, so
        an ambiguity test built that way would pass vacuously.
        """
        grid = np.arange(shape + 12)
        pattern = np.sin(2 * np.pi * grid / period)
        volume = (
            pattern[:, None, None] * pattern[None, :, None] * pattern[None, None, :]
        )
        core = volume[6:6 + shape, 6:6 + shape, 6:6 + shape]

        rng = np.random.default_rng(seed)

        return (
            core + rng.normal(scale=noise, size=core.shape),
            core + rng.normal(scale=noise, size=core.shape),
        )

    def test_quality_gate_rejects_ambiguous_periodic_pattern(self):
        a, b = self.periodic_pair()

        # NCC scores this pair ~0.98, so min_peak passes and only the ratio can reject it
        pc = PhaseCorrelation(method="ncc", peak_mode="absolute", min_peak=0.5,
                              min_peak_ratio=1.5, exclusion_radius=3,
                              max_shift=(12, 12, 12))
        shift, quality = pc.correlate(a, b)

        self.assertIsNone(shift)
        self.assertEqual(quality["reason"], "ambiguous peak, ratio below min_peak_ratio")
        self.assertGreater(
            quality["peak"], 0.5, "the ratio gate, not min_peak, must do the rejecting"
        )

    def test_quality_gate_accepts_unambiguous_texture(self):
        """
        The mirror of the ambiguity test: a real match must clear the same gate, otherwise
        min_peak_ratio would simply reject everything.
        """
        volume = self.textured_volume(seed=7)
        a, b = self.shifted_pair(volume, (3, -1, 2))

        pc = PhaseCorrelation(method="phase", peak_mode="absolute", min_peak=0.2,
                              min_peak_ratio=1.5, exclusion_radius=3,
                              max_shift=(12, 12, 12))
        shift, quality = pc.correlate(a, b)

        self.assertIsNotNone(shift, f"gate rejected a good match: {quality}")
        np.testing.assert_array_equal(np.rint(shift).astype(int), np.array([3, -1, 2]))
        self.assertGreater(quality["peak_ratio"], 1.5)

    def test_flat_cutout_is_rejected(self):
        a = np.zeros((16, 16, 16))
        b = np.zeros((16, 16, 16))

        pc = PhaseCorrelation()
        shift, quality = pc.correlate(a, b)

        self.assertIsNone(shift)
        self.assertEqual(quality["reason"], "flat cutout")

    def test_shift_beyond_max_shift_is_rejected(self):
        volume = self.textured_volume()
        a, b = self.shifted_pair(volume, (6, 0, 0))

        pc = PhaseCorrelation(method="phase", peak_mode="absolute", max_shift=(2, 2, 2))
        shift, quality = pc.correlate(a, b)

        self.assertIsNone(shift)
        self.assertEqual(quality["reason"], "shift exceeds max_shift")

    # ------------------------------------------------------------------
    def test_mismatched_shapes_raise(self):
        pc = PhaseCorrelation()

        with self.assertRaisesRegex(ValueError, "same shape"):
            pc.correlate(np.zeros((8, 8, 8)), np.zeros((8, 8, 4)))

    def test_non_3d_input_raises(self):
        pc = PhaseCorrelation()

        with self.assertRaisesRegex(ValueError, "3D"):
            pc.correlate(np.zeros((8, 8)), np.zeros((8, 8)))

    def test_unknown_method_and_peak_mode_raise(self):
        volume = self.textured_volume(shape=(24, 24, 24))
        a, b = self.shifted_pair(volume, (1, 0, 0))

        with self.assertRaisesRegex(ValueError, "'phase'.*'ncc'"):
            PhaseCorrelation(method="nope").correlate(a, b)

        with self.assertRaisesRegex(ValueError, "'absolute'.*'centroid'.*'quadratic'"):
            PhaseCorrelation(method="phase", peak_mode="nope").correlate(a, b)


if __name__ == "__main__":
    unittest.main()


class TestLogTransform(unittest.TestCase):
    """
    log1p compression before correlating, matching what register_seams does on PS-OCT
    amplitude (~3 decades of range with a 0.08 median).

    These tests check the two things that are actually demonstrable -- that the option
    compresses the range and that it does not break shift recovery. They deliberately do
    NOT assert that it improves the peak: on synthetic heavy-tailed data it makes no
    measurable difference either way, and against non-corresponding bright specks both
    variants fail. It is kept because it is the transform register_seams was tuned with,
    not because a synthetic benefit could be shown.
    """

    def test_log_transform_compresses_the_range(self):
        # lognormal, to mimic the ~3 decades real amplitude spans
        volume = np.random.default_rng(4).lognormal(sigma=2.0, size=(16, 16, 16))

        plain = PhaseCorrelation(log_transform=False).prepare(volume, False)
        logged = PhaseCorrelation(log_transform=True).prepare(volume, False)

        self.assertGreater(np.ptp(plain) / np.ptp(logged), 20.0)

    def test_log_transform_still_recovers_the_shift(self):
        amplitude = np.exp(3.0 * TestPhaseCorrelation.textured_volume(seed=4))
        a, b = TestPhaseCorrelation.shifted_pair(amplitude, (2, -1, 1))

        for method in ("phase", "ncc"):
            pc = PhaseCorrelation(method=method, peak_mode="absolute",
                                  max_shift=(8, 8, 8), log_transform=True)
            shift, quality = pc.correlate(a, b)

            self.assertIsNotNone(shift, f"{method}: {quality}")
            np.testing.assert_array_equal(
                np.rint(shift).astype(int), np.array([2, -1, 1])
            )
