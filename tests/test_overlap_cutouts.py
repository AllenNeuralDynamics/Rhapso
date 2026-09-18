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


class TestWindowMode(unittest.TestCase):
    """
    cutout_mode="window": a large box in A (the window) and a small box in B (the
    template), sized so the template stays fully contained anywhere within
    search_margin of its predicted position -- register_seams.py's own geometry.
    """

    @staticmethod
    def translation(offset):
        matrix = np.eye(4)
        matrix[:3, 3] = np.asarray(offset, dtype=float)

        return matrix

    def test_window_contains_template_at_every_extreme(self):
        """
        The property the whole mode exists for: the template box must fit entirely
        inside the window box on every axis, with room to spare for the search margin.
        """
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(
            cutout_mode="window", cutout_size=(50, 50, 100),
            grid_counts=(1, 1, 1), search_margin=(20, 20, 15),
        )

        boxes = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )

        self.assertEqual(len(boxes), 1)
        box = boxes[0]
        (wlo, whi), (tlo, thi) = box["box_a"], box["box_b"]

        window_size = whi - wlo + 1
        template_size = thi - tlo + 1
        np.testing.assert_array_equal(template_size, np.array([50, 50, 100]))
        # window must be at least template + 2*search_margin, up to the overlap's extent
        self.assertTrue(np.all(window_size >= template_size))
        self.assertTrue(np.all(window_size - template_size >= 2 * np.array([20, 20, 15]) - 1))
        self.assertNotIn("size", box)
        self.assertIn("origin", box)

    def test_origin_is_zero_when_layout_is_already_correct(self):
        """
        If A and B are placed exactly as the (pure-translation) registrations say, the
        template's predicted position coincides with where it is centred in the window
        -- i.e. origin should equal the offset of the template's centre from the
        window's own lower corner.
        """
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(
            cutout_mode="window", cutout_size=(40, 40, 40),
            grid_counts=(1, 1, 1), search_margin=(10, 10, 10),
        )

        boxes = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )

        box = boxes[0]
        (wlo, _whi), (tlo, thi) = box["box_a"], box["box_b"]
        template_size = thi - tlo + 1

        # template_lower's predicted position in A == tlo + delta; delta here is the
        # A-minus-B centre offset, which for a pure x-translation of 900 is (900,0,0)
        # (a-side centre and b-side centre are the SAME physical point, so a_center -
        # b_center = the tile offset). origin = (tlo + delta) - wlo.
        expected_template_lower_in_a = tlo + np.array([900, 0, 0])
        np.testing.assert_array_equal(box["origin"], (expected_template_lower_in_a - wlo).astype(float))
        # and independently: since the window is centred on the SAME predicted point as
        # the template, origin should just be the window's own half-size (minus template
        # half-size adjustment) -- sanity check via direct recomputation
        self.assertTrue(np.all(box["origin"] >= 0))
        self.assertTrue(np.all(box["origin"] + template_size <= (box["box_a"][1] - wlo + 1)))

    def test_grid_counts_places_several_non_coplanar_templates(self):
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(
            cutout_mode="window", cutout_size=(30, 30, 30),
            grid_counts=(2, 2, 2), search_margin=(10, 10, 10),
        )

        boxes = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )

        self.assertGreaterEqual(len(boxes), 4)
        centers = np.array([box["center_a"] for box in boxes])
        self.assertGreater(len(set(centers[:, 2].round(3))), 1)   # not all one z-plane

    def test_template_too_big_for_the_overlap_is_dropped(self):
        """
        window_and_template directly (rather than through run()): box_centers() already
        clamps the requested size against the A-side overlap span before this method
        ever sees it, so a too-big REQUEST cannot be constructed through run() -- a too-
        small B-side usable region is what actually exercises the drop path.
        """
        cutter = OverlapCutouts(search_margin=(10, 10, 10), min_cutout=(16, 16, 8))
        a_limits = (np.array([0, 0, 0]), np.array([999, 999, 199]))
        b_limits = (np.array([0, 0, 0]), np.array([999, 999, 5]))    # only 6 z-voxels

        placed = cutter.window_and_template(
            np.array([50.0, 50.0, 50.0]), np.array([0.0, 0.0, 0.0]),
            (50, 50, 50), a_limits, b_limits,
        )

        self.assertIsNone(placed)   # template z-size clamps to 6, below min_cutout's 8

    def test_window_extends_past_the_naive_overlap_estimate(self):
        """
        The estimated overlap along the seam axis is only 100 voxels wide (a 10%
        overlap on a 1000-voxel tile) -- far narrower than a search_margin of 200 needs.
        The window must be free to reach past that estimate into the rest of tile A's
        own usable range, since the estimate came from the very layout the search
        exists to correct: capping the window at [900, 999] would search only inside
        the naive guess and could never find a true offset outside it.
        """
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(
            cutout_mode="window", cutout_size=(50, 50, 50),
            grid_counts=(1, 1, 1), search_margin=(200, 200, 200),
        )

        boxes = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )

        self.assertEqual(len(boxes), 1)
        (wlo, whi), (tlo, thi) = boxes[0]["box_a"], boxes[0]["box_b"]
        window_size = whi - wlo + 1
        template_size = thi - tlo + 1

        # the window reaches well below x=900 -- into tile A proper, not just the
        # nominal overlap -- and still stays inside tile A's own bounds [0, 999]
        self.assertLess(wlo[0], 900)
        self.assertGreaterEqual(wlo[0], 0)
        self.assertLessEqual(whi[0], 999)
        # and it actually achieves close to the requested margin, rather than being
        # silently capped back down to the template size
        self.assertGreaterEqual(window_size[0], template_size[0] + 2 * 200 - 1)

    def test_window_still_stays_within_tile_a_bounds(self):
        """
        The window's freedom to exceed the overlap estimate is not unlimited -- it is
        still tile A's own data, so it cannot exceed tile A's own usable extent.
        """
        size = (1000, 1000, 200)
        cutter = OverlapCutouts(
            cutout_mode="window", cutout_size=(50, 50, 50),
            grid_counts=(1, 1, 1), search_margin=(5000, 5000, 5000),
        )

        boxes = cutter.run(
            self.translation((0, 0, 0)), size, self.translation((900, 0, 0)), size
        )

        self.assertEqual(len(boxes), 1)
        (wlo, whi), _template = boxes[0]["box_a"], boxes[0]["box_b"]
        self.assertGreaterEqual(wlo[0], 0)
        self.assertLessEqual(whi[0], 999)

    def test_unknown_cutout_mode_still_raises(self):
        cutter = OverlapCutouts(cutout_mode="not-a-mode")

        with self.assertRaisesRegex(ValueError, "single.*grid.*window"):
            cutter.box_centers(np.zeros(3), np.array([100, 100, 100]))

    def test_no_placement_room_gives_one_position_not_duplicates(self):
        """
        A template exactly as wide as the overlap along an axis leaves zero room to
        spread multiple positions there (high == low in the inset math). Requesting
        count > 1 on that axis must fall back to ONE position, not repeat the same
        point count times -- a repeated point is a duplicate correspondence, not a
        second measurement, and would make a solver's fit look better than it is.
        """
        cutter = OverlapCutouts(cutout_mode="grid", cutout_size=(100, 30, 30),
                                grid_counts=(2, 2, 2))
        # overlap exactly 100 wide in x -- the template's own x-size -- so the x
        # inset band has zero width
        lower, upper = np.array([900, 0, 0]), np.array([999, 999, 199])

        centers, _size = cutter.box_centers(lower, upper)
        xs = sorted({round(float(c[0]), 6) for c in centers})

        self.assertEqual(xs, [949.5])
        self.assertEqual(len(centers), 1 * 2 * 2)   # x collapses; y, z still spread
