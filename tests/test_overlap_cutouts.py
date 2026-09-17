import unittest

import numpy as np

from Rhapso.matching.overlap_cutouts import OverlapCutouts

"""
Tests for overlap cutout placement.

Boxes are inclusive integer bounds in each tile's own downsampled xyz voxel space, and a
pair's box_a and box_b must describe the same physical region under the current layout.
"""


class TestOverlapCutouts(unittest.TestCase):
    @staticmethod
    def translation(offset):
        matrix = np.eye(4)
        matrix[:3, 3] = np.asarray(offset, dtype=float)

        return matrix

    # ------------------------------------------------------------------
    def test_overlap_region_matches_a_ten_percent_seam(self):
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(cutout_mode="single")

        # B sits 900 voxels along x, so they share x in [900, 999]
        overlap = cutter.overlap_in_a(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )

        self.assertIsNotNone(overlap)
        lower, upper = overlap
        np.testing.assert_array_equal(lower, np.array([900, 0, 0]))
        np.testing.assert_array_equal(upper, np.array([999, 999, 199]))

    def test_non_overlapping_tiles_yield_nothing(self):
        size = (100, 100, 100)
        cutter = OverlapCutouts()

        self.assertIsNone(
            cutter.overlap_in_a(
                self.translation((0, 0, 0)), size, self.translation((500, 0, 0)), size
            )
        )
        self.assertEqual(
            cutter.run(
                self.translation((0, 0, 0)), size, self.translation((500, 0, 0)), size
            ),
            [],
        )

    def test_edge_margin_shrinks_the_overlap(self):
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(
            cutout_mode="single", edge_margin=((0, 0, 0), (25, 0, 0))
        )

        lower, upper = cutter.overlap_in_a(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )

        # A's usable x now stops at 974 rather than 999
        np.testing.assert_array_equal(lower, np.array([900, 0, 0]))
        np.testing.assert_array_equal(upper, np.array([974, 999, 199]))

    # ------------------------------------------------------------------
    def test_paired_boxes_describe_the_same_physical_region(self):
        size = (1000, 1000, 200)
        offset = np.array([900, 7, -3])
        cutter = OverlapCutouts(
            cutout_mode="grid", cutout_size=(64, 64, 32), grid_counts=(1, 3, 2)
        )

        cutouts = cutter.run(
            self.translation((0, 0, 0)), size, self.translation(offset), size
        )

        self.assertGreater(len(cutouts), 0)

        for cutout in cutouts:
            a_lower, a_upper = cutout["box_a"]
            b_lower, b_upper = cutout["box_b"]

            # identical shape is a hard requirement of the correlation
            np.testing.assert_array_equal(a_upper - a_lower, b_upper - b_lower)

            # A-local p is B-local p - offset for these pure translations
            np.testing.assert_allclose(b_lower, a_lower - offset, atol=1.0)

    def test_paired_boxes_stay_consistent_under_an_edge_margin(self):
        """
        Regression: clipping each tile's box into its own usable range independently lets
        B's box slide while A's does not, so the pair stops describing the same physical
        region and the measured shift is silently offset by however far B moved. The
        high-side margin trims A's trailing edge, which is inside the overlap, so B's
        box has to move with A's rather than being clipped on its own.
        """
        size = (256, 128, 64)
        offset = np.array([196, 0, 0])
        cutter = OverlapCutouts(
            cutout_mode="grid", cutout_size=(32, 48, 32), grid_counts=(1, 2, 2),
            edge_margin=((0, 0, 0), (25, 0, 0)),
        )

        cutouts = cutter.run(
            self.translation((0, 0, 0)), size, self.translation(offset), size
        )

        self.assertGreater(len(cutouts), 0)

        for cutout in cutouts:
            a_lower, a_upper = cutout["box_a"]
            b_lower, b_upper = cutout["box_b"]

            np.testing.assert_array_equal(a_upper - a_lower, b_upper - b_lower)
            # the pair must remain exactly one layout offset apart
            np.testing.assert_array_equal(a_lower - b_lower, offset)

    def test_boxes_that_cannot_satisfy_both_tiles_are_dropped(self):
        """
        When the margins leave no origin that keeps both boxes legal, the cutout must be
        dropped rather than placed somewhere inconsistent. A symmetric margin does this
        readily: it trims A's trailing edge and B's leading edge, i.e. both ends of the
        same overlap.
        """
        size = (256, 128, 64)
        cutter = OverlapCutouts(
            cutout_mode="grid", cutout_size=(32, 32, 32), grid_counts=(1, 1, 1),
            edge_margin=(40, 0, 0),
        )

        cutouts = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((196, 0, 0)), size
        )

        self.assertEqual(cutouts, [])

    def test_grid_mode_produces_the_requested_count(self):
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(
            cutout_mode="grid", cutout_size=(32, 32, 32), grid_counts=(2, 3, 2)
        )

        cutouts = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )

        self.assertEqual(len(cutouts), 2 * 3 * 2)

    def test_grid_centers_are_not_collinear(self):
        """
        The solver's affine fit needs spatially spread correspondences and raises on a
        rank-deficient fit, so the grid must actually span the overlap.
        """
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(
            cutout_mode="grid", cutout_size=(32, 32, 32), grid_counts=(2, 3, 2)
        )

        cutouts = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )
        centers = np.array([c["center_a"] for c in cutouts])
        centered = centers - centers.mean(axis=0)

        self.assertEqual(np.linalg.matrix_rank(centered, tol=1e-6), 3)

    def test_single_mode_gives_one_capped_box(self):
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(cutout_mode="single", max_cutout=(64, 128, 32))

        cutouts = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )

        self.assertEqual(len(cutouts), 1)
        lower, upper = cutouts[0]["box_a"]
        np.testing.assert_array_equal(upper - lower + 1, np.array([64, 128, 32]))

    def test_boxes_stay_inside_both_tiles(self):
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(
            cutout_mode="grid", cutout_size=(64, 64, 64), grid_counts=(2, 2, 2),
            edge_margin=((0, 5, 2), (10, 5, 2)),
        )

        cutouts = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((900, 3, 0)), size
        )

        self.assertGreater(len(cutouts), 0)

        for cutout in cutouts:
            for key, limit in (("box_a", size), ("box_b", size)):
                lower, upper = cutout[key]
                self.assertTrue(np.all(lower >= 0), f"{key} {lower} below zero")
                self.assertTrue(
                    np.all(upper < np.asarray(limit)), f"{key} {upper} outside {limit}"
                )

    def test_overlap_thinner_than_the_cutout_still_yields_a_box(self):
        size = (1000, 1000, 40)
        cutter = OverlapCutouts(
            cutout_mode="grid", cutout_size=(64, 64, 64), grid_counts=(2, 2, 2),
            min_cutout=(16, 16, 8),
        )

        cutouts = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )

        self.assertGreater(len(cutouts), 0)
        _lower, _upper = cutouts[0]["box_a"]
        # z was clamped to the 40-voxel tile rather than the requested 64
        self.assertEqual(int(cutouts[0]["size"][2]), 40)

    def test_edge_margin_accepts_symmetric_and_per_side_forms(self):
        symmetric = OverlapCutouts(edge_margin=(3, 2, 1))
        np.testing.assert_array_equal(symmetric.edge_margin_low, [3, 2, 1])
        np.testing.assert_array_equal(symmetric.edge_margin_high, [3, 2, 1])

        per_side = OverlapCutouts(edge_margin=((0, 0, 0), (25, 0, 0)))
        np.testing.assert_array_equal(per_side.edge_margin_low, [0, 0, 0])
        np.testing.assert_array_equal(per_side.edge_margin_high, [25, 0, 0])

        with self.assertRaisesRegex(ValueError, "edge_margin must be"):
            OverlapCutouts(edge_margin=(1, 2))

    def test_unknown_cutout_mode_raises(self):
        size = (100, 100, 100)
        cutter = OverlapCutouts(cutout_mode="nope")

        with self.assertRaisesRegex(ValueError, "'single'.*'grid'"):
            cutter.run(
                self.translation((0, 0, 0)), size, self.translation((50, 0, 0)), size
            )


if __name__ == "__main__":
    unittest.main()
