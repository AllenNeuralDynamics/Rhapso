import unittest

import numpy as np

from Rhapso.solver.compute_tiles import ComputeTiles
from Rhapso.solver.global_optimization import GlobalOptimization
from Rhapso.solver.pre_align_tiles import PreAlignTiles

"""
Tests for run_type="translation": a pure-translation model, sharing every fitting slot
and dispatch path rigid_fit_model already uses, with the rotation step simply omitted.

translation_fit_model is not a restricted rigid fit computed the expensive way -- it is
what rigid_fit_model's own math reduces to when R = I: t = qc - R @ pc becomes
t = qc - pc, with no eigendecomposition or quaternion involved. The tests below check
both that it recovers the right translation and, just as importantly, that it truly
cannot express any rotation even when the data would let a rigid fit find one.
"""


def make_model():
    """The identity model ComputeTiles.create_default_model_3d() would hand back."""
    return {
        "m00": 1.0, "m01": 0.0, "m02": 0.0, "m03": 0.0,
        "m10": 0.0, "m11": 1.0, "m12": 0.0, "m13": 0.0,
        "m20": 0.0, "m21": 0.0, "m22": 1.0, "m23": 0.0,
    }


class TestGlobalOptimizationTranslationFitModel(unittest.TestCase):
    """translation_fit_model in isolation, against the vectorised tile arrays."""

    @staticmethod
    def optimizer():
        return GlobalOptimization(
            tiles=[], relative_threshold=3.5, absolute_threshold=7.0, min_matches=3,
            damp=1.0, regularization_weight=1.0, max_iterations=1,
            max_allowed_error=float("inf"), max_cleanup_rounds=0, max_plateauwidth=10,
            run_type="translation", metrics_output_path="", initial_pos={},
        )

    def test_recovers_a_pure_translation(self):
        rng = np.random.default_rng(0)
        p1_l = rng.normal(size=(6, 3), scale=10.0)
        true_t = np.array([12.0, -7.0, 4.0])
        p2_w = p1_l + true_t

        tile = {
            "_p1_l": p1_l, "_p2_w": p2_w,
            "_weights": np.ones(6),
        }

        fitted = self.optimizer().translation_fit_model(make_model(), tile)

        np.testing.assert_allclose(
            [fitted["m03"], fitted["m13"], fitted["m23"]], true_t, atol=1e-9
        )
        # and the rotation block must be untouched identity, not a fitted one
        self.assertEqual(
            [fitted["m00"], fitted["m01"], fitted["m02"],
             fitted["m10"], fitted["m11"], fitted["m12"],
             fitted["m20"], fitted["m21"], fitted["m22"]],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )

    def test_cannot_express_a_true_rotation(self):
        """
        The property that makes this a genuinely different model, not just a rigid fit
        with good luck: given data with a REAL rotation in it, a rigid fit would find
        that rotation (this is what rigid_fit_model is for), but translation_fit_model
        must not -- it should fall back to the best pure-translation compromise instead,
        with visible residual error, rather than silently rotating anyway.
        """
        # points spread across all three axes, so a rotation actually moves them
        p1_l = np.array([
            [10.0, 0.0, 0.0], [-10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0], [0.0, -10.0, 0.0],
            [0.0, 0.0, 10.0], [0.0, 0.0, -10.0],
        ])
        angle = np.radians(30.0)
        c, s = np.cos(angle), np.sin(angle)
        true_rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        p2_w = p1_l @ true_rotation.T   # a true 30 degree rotation, zero translation

        tile = {"_p1_l": p1_l, "_p2_w": p2_w, "_weights": np.ones(len(p1_l))}
        fitted = self.optimizer().translation_fit_model(make_model(), tile)

        # rotation block is identity, exactly as requested
        self.assertEqual(fitted["m00"], 1.0)
        self.assertEqual(fitted["m11"], 1.0)
        self.assertEqual(fitted["m22"], 1.0)
        self.assertEqual(fitted["m01"], 0.0)

        # the fitted translation is the weighted mean difference (both centroids are at
        # the origin for this symmetric point set, so it is exactly zero) -- NOT the
        # rotation a rigid fit would have found
        np.testing.assert_allclose(
            [fitted["m03"], fitted["m13"], fitted["m23"]], [0.0, 0.0, 0.0], atol=1e-9
        )

        # applying the fitted (translation-only) model leaves real residual error,
        # because a translation genuinely cannot correct a rotation. Analytically: the
        # 4 in-plane points each move by the 30-degree chord 2*10*sin(15deg) ~= 5.18,
        # and the 2 points on the rotation axis (z) do not move at all, so the mean over
        # all 6 is (4*5.18 + 2*0) / 6 ~= 3.45 -- small only because 2 of 6 points happen
        # to sit on the rotation axis, not because the fit is secretly rotating.
        predicted = p1_l + [fitted["m03"], fitted["m13"], fitted["m23"]]
        residual = np.linalg.norm(predicted - p2_w, axis=1)
        expected_chord = 2 * 10.0 * np.sin(angle / 2)
        np.testing.assert_allclose(residual, [expected_chord] * 4 + [0.0, 0.0], atol=1e-9)
        self.assertGreater(residual.mean(), 3.0)

    def test_no_active_matches_returns_the_model_unchanged(self):
        model = make_model()
        tile = {
            "_p1_l": np.zeros((3, 3)), "_p2_w": np.ones((3, 3)),
            "_weights": np.zeros(3),   # every match inactive
        }

        result = self.optimizer().translation_fit_model(model, tile)

        self.assertIs(result, model)
        self.assertEqual(result["m03"], 0.0)

    def test_mismatched_lengths_raise(self):
        """
        Same failure mode as rigid_fit_model, which this mirrors exactly: the boolean
        mask indexes _p1_l and _p2_w directly, so a length mismatch surfaces as an
        IndexError from numpy before the explicit ValueError check is ever reached --
        that check exists for a mismatch the masking step itself cannot already catch
        (e.g. weights of a different length that still happens to mask cleanly). Either
        way, malformed input must not be silently accepted.
        """
        tile = {
            "_p1_l": np.zeros((3, 3)), "_p2_w": np.zeros((2, 3)),
            "_weights": np.ones(3),
        }

        with self.assertRaises((ValueError, IndexError)):
            self.optimizer().translation_fit_model(make_model(), tile)


class TestGlobalOptimizationTranslationEndToEnd(unittest.TestCase):
    """
    A full run_type="translation" solve on two tiles, following ComputeTiles.flip_matches'
    own convention: a match's p1/p2 are the SAME dict objects shared with the partner
    tile's flipped copy, which is how one tile's fit propagates to the other.
    """

    @staticmethod
    def point(xyz):
        xyz = list(xyz)
        return {"l": list(xyz), "w": list(xyz)}

    def build_tiles(self, true_translation, n_points=6, seed=1):
        rng = np.random.default_rng(seed)
        p1_local = rng.normal(size=(n_points, 3), scale=10.0)
        # the same physical points, in tile B's own (as yet unregistered) local frame
        p2_local = p1_local - np.asarray(true_translation)

        matches_a, matches_b = [], []

        for i in range(n_points):
            # tile A's own copy of point i is fixed (A never moves)
            a_point = self.point(p1_local[i])
            # tile B's own copy starts at an intentionally WRONG world guess (identity,
            # ignoring true_translation), which the solver has to correct
            b_point = self.point(p2_local[i])

            matches_a.append({"p1": a_point, "p2": b_point, "label": "phasecorr"})
            matches_b.append({"p1": b_point, "p2": a_point, "label": "phasecorr"})

        compute = ComputeTiles.__new__(ComputeTiles)   # only need create_models()

        tile_a = {
            "view": "A", "matches": matches_a, "model": compute.create_models(),
            "connected_tiles": [], "cost": 0, "distance": 0, "fixed": True,
        }
        tile_b = {
            "view": "B", "matches": matches_b, "model": compute.create_models(),
            "connected_tiles": [], "cost": 0, "distance": 0, "fixed": False,
        }

        return [tile_a, tile_b], p1_local, p2_local

    def solve(self, tiles, run_type="translation"):
        optimizer = GlobalOptimization(
            tiles=tiles, relative_threshold=3.5, absolute_threshold=7.0, min_matches=3,
            damp=1.0, regularization_weight=1.0, max_iterations=200,
            max_allowed_error=float("inf"), max_cleanup_rounds=0, max_plateauwidth=20,
            run_type=run_type, metrics_output_path="", initial_pos={},
        )
        return optimizer.run()

    def test_recovers_the_true_offset(self):
        true_translation = np.array([12.0, -7.0, 4.0])
        tiles, _p1, _p2 = self.build_tiles(true_translation)

        solved_tiles, _stats = self.solve(tiles)
        model = solved_tiles[1]["model"]["b"]

        np.testing.assert_allclose(
            [model["m03"], model["m13"], model["m23"]], true_translation, atol=1e-6
        )
        self.assertEqual(model["m01"], 0.0)
        self.assertEqual(model["m00"], 1.0)

    def test_fixed_tile_is_never_moved(self):
        tiles, p1_local, _p2 = self.build_tiles(np.array([5.0, 5.0, 5.0]))

        solved_tiles, _stats = self.solve(tiles)

        for match, expected in zip(solved_tiles[0]["matches"], p1_local):
            np.testing.assert_allclose(match["p1"]["w"], expected)

    def test_get_active_model_returns_the_b_slot(self):
        tiles, _p1, _p2 = self.build_tiles(np.array([1.0, 2.0, 3.0]))
        optimizer = GlobalOptimization(
            tiles=tiles, relative_threshold=3.5, absolute_threshold=7.0, min_matches=3,
            damp=1.0, regularization_weight=1.0, max_iterations=1,
            max_allowed_error=float("inf"), max_cleanup_rounds=0, max_plateauwidth=10,
            run_type="translation", metrics_output_path="", initial_pos={},
        )

        self.assertIs(
            optimizer.get_active_model(tiles[1]), tiles[1]["model"]["b"]
        )

    def test_unknown_run_type_still_raises(self):
        tiles, _p1, _p2 = self.build_tiles(np.array([0.0, 0.0, 0.0]))
        optimizer = GlobalOptimization(
            tiles=tiles, relative_threshold=3.5, absolute_threshold=7.0, min_matches=3,
            damp=1.0, regularization_weight=1.0, max_iterations=1,
            max_allowed_error=float("inf"), max_cleanup_rounds=0, max_plateauwidth=10,
            run_type="not-a-real-run-type", metrics_output_path="", initial_pos={},
        )

        with self.assertRaisesRegex(ValueError, "Unknown run_type"):
            optimizer.get_active_model(tiles[1])


class TestPreAlignTilesTranslationFitModel(unittest.TestCase):
    """
    PreAlignTiles keeps its own copy of this fitting logic for BFS seeding (the same
    duplication rigid_fit_model/affine_fit_model already have between the two files, not
    something introduced here) -- so it needs its own equivalent test.
    """

    @staticmethod
    def match(p1_l, p2_w, weight=1.0):
        return {
            "p1": {"l": list(p1_l), "w": list(p1_l)},
            "p2": {"w": list(p2_w)},
            "base_weight": weight,
        }

    def test_recovers_a_pure_translation(self):
        rng = np.random.default_rng(2)
        p1 = rng.normal(size=(5, 3), scale=8.0)
        true_t = np.array([3.0, -9.0, 1.5])
        matches = [self.match(p, p + true_t) for p in p1]

        pre = PreAlignTiles(
            min_matches=3, run_type="translation", fixed_tile=None,
            regularization_weight=1.0,
        )
        fitted = pre.translation_fit_model(make_model(), matches)

        np.testing.assert_allclose(
            [fitted["m03"], fitted["m13"], fitted["m23"]], true_t, atol=1e-9
        )
        self.assertEqual(fitted["m01"], 0.0)
        self.assertEqual(fitted["m00"], 1.0)

    def test_empty_matches_returns_the_model_unchanged(self):
        model = make_model()
        pre = PreAlignTiles(
            min_matches=3, run_type="translation", fixed_tile=None,
            regularization_weight=1.0,
        )

        self.assertIs(pre.translation_fit_model(model, []), model)

    def test_zero_total_weight_raises(self):
        matches = [self.match([0, 0, 0], [1, 1, 1], weight=0.0)]
        pre = PreAlignTiles(
            min_matches=3, run_type="translation", fixed_tile=None,
            regularization_weight=1.0,
        )

        with self.assertRaisesRegex(ValueError, "positive total weight"):
            pre.translation_fit_model(make_model(), matches)

    def test_fit_dispatches_to_translation_and_stops(self):
        """
        fit() must not fall through into the rigid/affine branch for run_type=
        "translation" -- it should compute translation_fit_model and return early,
        leaving the "a"/"regularized" slots untouched.
        """
        p1 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1, 1, 1]])
        true_t = np.array([2.0, 2.0, 2.0])
        matches = [self.match(p, p + true_t) for p in p1]

        compute = ComputeTiles.__new__(ComputeTiles)
        tile = {"model": compute.create_models()}

        pre = PreAlignTiles(
            min_matches=3, run_type="translation", fixed_tile=None,
            regularization_weight=1.0,
        )
        result = pre.fit(tile, matches)

        np.testing.assert_allclose(
            [result["model"]["b"]["m03"], result["model"]["b"]["m13"],
             result["model"]["b"]["m23"]],
            true_t, atol=1e-9,
        )
        # untouched sentinel values from create_default_model_3d(), not a fitted affine
        self.assertEqual(result["model"]["a"]["cost"], 1.7976931348623157e+308)

    def test_apply_transform_to_tile_uses_the_b_slot(self):
        pre = PreAlignTiles(
            min_matches=3, run_type="translation", fixed_tile=None,
            regularization_weight=1.0,
        )
        model = make_model()
        model["m03"], model["m13"], model["m23"] = 5.0, 6.0, 7.0

        tile = {
            "model": {"b": model},
            "matches": [{"p1": {"l": [1.0, 2.0, 3.0], "w": [0.0, 0.0, 0.0]}}],
        }
        pre.apply_transform_to_tile(tile)

        np.testing.assert_allclose(
            tile["matches"][0]["p1"]["w"], [6.0, 8.0, 10.0]
        )

    def test_apply_transform_to_tile_raises_on_unknown_run_type(self):
        pre = PreAlignTiles(
            min_matches=3, run_type="not-a-real-run-type", fixed_tile=None,
            regularization_weight=1.0,
        )
        tile = {"model": {"b": make_model()}, "matches": []}

        with self.assertRaisesRegex(ValueError, "Unknown run_type"):
            pre.apply_transform_to_tile(tile)


if __name__ == "__main__":
    unittest.main()
