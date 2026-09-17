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
    def doubled_pair(offset=6, noise=0.02, seed=5):
        """
        A pair with two equally good alignments, both well inside the search window.

        b contains the texture twice, once aligned with a and once displaced by
        `offset`, so the correlation surface has two comparable interior peaks. A
        perfectly periodic pattern would also be ambiguous, but every lag ties and
        argmax then lands on the lowest one -- which trips the boundary check instead of
        the ratio gate, testing the wrong thing.
        """
        volume = TestPhaseCorrelation.textured_volume(seed=seed)
        a, shifted = TestPhaseCorrelation.shifted_pair(volume, (0, 0, offset))
        rng = np.random.default_rng(seed + 1)

        return (
            a + rng.normal(scale=noise, size=a.shape),
            a + shifted + rng.normal(scale=noise, size=a.shape),
        )

    def test_quality_gate_rejects_ambiguous_peaks(self):
        a, b = self.doubled_pair(offset=6)

        pc = PhaseCorrelation(method="ncc", peak_mode="absolute", min_peak=0.3,
                              min_peak_ratio=1.5, exclusion_radius=3,
                              max_shift=(14, 14, 14))
        shift, quality = pc.correlate(a, b)

        self.assertIsNone(shift, f"two equal alignments must not be picked between: {quality}")
        self.assertEqual(quality["reason"], "ambiguous peak, ratio below min_peak_ratio")
        self.assertGreater(
            quality["peak"], 0.3, "the ratio gate, not min_peak, must do the rejecting"
        )
        self.assertGreaterEqual(
            quality["edge_distance"], 1,
            "and not the boundary check either -- both peaks are interior",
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

    def test_peak_on_the_search_bound_is_rejected(self):
        """
        The failure that otherwise passes silently.

        If max_shift is smaller than the real displacement, the ncc surface is cut off
        before the true peak. What is left is a broad shoulder whose maximum sits on the
        boundary face and still scores high, so min_peak passes and a boundary lag gets
        returned as though it were a measurement. That is exactly how a first run of the
        PS-OCT pipeline reported an 883 px stride for a true 931: the search allowed
        +-25 and the correction needed was +31.
        """
        volume = self.textured_volume()
        a, b = self.shifted_pair(volume, (0, 9, 0))

        pc = PhaseCorrelation(method="ncc", peak_mode="absolute", min_peak=0.1,
                              max_shift=(4, 4, 4))
        shift, quality = pc.correlate(a, b)

        self.assertIsNone(shift, f"a clipped peak must not be reported: {quality}")
        self.assertIn("edge of the search window", quality["reason"])
        self.assertIn("increase max_shift", quality["reason"])
        self.assertEqual(quality["edge_distance"], 0)
        # the point being that the peak value alone looks perfectly healthy
        self.assertGreater(quality["peak"], 0.1)

    def test_interior_peak_reports_its_margin(self):
        """The same measurement, with room to breathe, is accepted and reports slack."""
        volume = self.textured_volume()
        a, b = self.shifted_pair(volume, (0, 9, 0))

        pc = PhaseCorrelation(method="ncc", peak_mode="absolute", min_peak=0.1,
                              max_shift=(14, 14, 14))
        shift, quality = pc.correlate(a, b)

        self.assertIsNotNone(shift, f"{quality}")
        np.testing.assert_array_equal(np.rint(shift).astype(int), np.array([0, 9, 0]))
        self.assertGreaterEqual(quality["edge_distance"], 1)

    def test_boundary_tolerance_can_demand_more_slack(self):
        volume = self.textured_volume()
        a, b = self.shifted_pair(volume, (0, 9, 0))

        # the peak is 1 voxel clear of the bound; asking for 3 must reject it
        strict = PhaseCorrelation(method="ncc", peak_mode="absolute", min_peak=0.1,
                                  max_shift=(10, 10, 10), boundary_tolerance=3)
        shift, quality = strict.correlate(a, b)

        self.assertIsNone(shift)
        self.assertIn("edge of the search window", quality["reason"])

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
