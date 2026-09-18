import csv
import json
import os
import shutil
import tempfile
import contextlib
import io
import unittest

import numpy as np
import pandas as pd

from Rhapso.pipelines.ray.phase_correlation_matching import (
    PhaseCorrelationMatching,
    ratio_for_qc,
)

"""
Integration test for the phase-correlation matching stage.

The thing worth testing here is the seam, not the FFT: Rhapso stores correspondences as
positional row indices into a view's points.parquet, so a match is only meaningful if the
ids line up with the rows and the coordinates land in the space the solver expects. This
drives correlate_one_pair and assemble with an injected volume source, then reads the
store back and checks the displacement it implies.
"""

TILE_SIZE = (256, 128, 64)
TRUE_OFFSET = np.array([200, 0, 0])      # where tile B actually sits, full-res xyz
LAYOUT_OFFSET = np.array([196, 3, -2])   # where the XML thinks it sits


class FakeReader:
    """
    Stands in for TileVolumeReader, serving boxes out of in-memory volumes.

    Mirrors the interface the stage uses -- prepare_stack then read_box -- and the
    downsample factors are 1 in these tests so boxes index the volume directly.
    """

    def __init__(self, volumes_by_path):
        self.volumes_by_path = volumes_by_path

    def prepare_stack(self, file_path):
        return self.volumes_by_path[file_path]

    def read_box(self, stack, lower_bound, upper_bound):
        lb = [int(round(v)) for v in lower_bound]
        ub = [int(round(v)) for v in upper_bound]

        return stack[lb[0]:ub[0] + 1, lb[1]:ub[1] + 1, lb[2]:ub[2] + 1]


class TestPhaseCorrelationMatching(unittest.TestCase):
    def setUp(self):
        self.output = tempfile.mkdtemp(prefix="rhapso_pc_")

    def tearDown(self):
        shutil.rmtree(self.output, ignore_errors=True)

    # ------------------------------------------------------------------
    @staticmethod
    def scene(shape=(512, 160, 96), seed=1):
        """
        One smooth random field that both tiles are cut from, so their overlap really
        does contain the same structure.
        """
        rng = np.random.default_rng(seed)
        volume = rng.normal(size=shape)

        for axis in range(3):
            volume = np.apply_along_axis(
                lambda v: np.convolve(v, np.ones(5) / 5.0, mode="same"), axis, volume
            )

        return volume

    @classmethod
    def tiles(cls):
        scene = cls.scene()
        origin_a = np.array([0, 0, 0])
        origin_b = TRUE_OFFSET

        def cut(origin):
            return np.ascontiguousarray(
                scene[
                    origin[0]:origin[0] + TILE_SIZE[0],
                    origin[1]:origin[1] + TILE_SIZE[1],
                    origin[2]:origin[2] + TILE_SIZE[2],
                ]
            )

        return cut(origin_a), cut(origin_b)

    @staticmethod
    def affine_text(offset):
        matrix = np.eye(4)
        matrix[:3, 3] = np.asarray(offset, dtype=float)

        return " ".join(str(v) for v in matrix[:3, :4].reshape(-1))

    def fixtures(self):
        view_a, view_b = (0, 0), (0, 1)
        data_global = {
            "viewsInterestPoints": {
                view_a: {"timepoint": 0, "setup": 0, "label": [], "params": "", "path": ""},
                view_b: {"timepoint": 0, "setup": 1, "label": [], "params": "", "path": ""},
            },
            "viewSetup": {
                "byId": {
                    0: {"id": 0, "size": TILE_SIZE},
                    1: {"id": 1, "size": TILE_SIZE},
                }
            },
            "imageLoader": [
                {"view_setup": 0, "file_path": "tile_a.zarr"},
                {"view_setup": 1, "file_path": "tile_b.zarr"},
            ],
        }
        view_registrations = {
            view_a: [{"affine": self.affine_text((0, 0, 0))}],
            view_b: [{"affine": self.affine_text(LAYOUT_OFFSET)}],
        }

        return data_global, view_registrations, view_a, view_b

    def stage(self, **overrides):
        kwargs = dict(
            xml_input_path=None,
            n5_output_path=self.output,
            input_type="zarr",
            image_file_prefix="",
            label="phasecorr",
            method="phase",
            peak_mode="absolute",
            cutout_mode="grid",
            cutout_size=(48, 48, 32),
            grid_counts=(2, 2, 2),
            min_peak=0.05,
            min_peak_ratio=1.1,
            max_shift=(24, 24, 16),
            dsxy=1,
            dsz=1,
        )
        kwargs.update(overrides)

        return PhaseCorrelationMatching(**kwargs)

    def settings_from(self, stage):
        return {
            "label": stage.label, "method": stage.method, "window": stage.window,
            "channel_mode": stage.channel_mode, "channel": stage.channel,
            "cutout_mode": stage.cutout_mode, "cutout_size": stage.cutout_size,
            "grid_counts": stage.grid_counts, "max_cutout": stage.max_cutout,
            "edge_margin": stage.edge_margin, "peak_mode": stage.peak_mode,
            "centroid_radius": stage.centroid_radius, "min_peak": stage.min_peak,
            "min_peak_ratio": stage.min_peak_ratio,
            "exclusion_radius": stage.exclusion_radius, "max_shift": stage.max_shift,
            "dsxy": stage.dsxy, "dsz": stage.dsz, "input_type": stage.input_type,
            "image_file_prefix": stage.image_file_prefix,
            "source_axes": stage.source_axes, "log_transform": stage.log_transform,
            "storage_options": stage.storage_options,
        }

    def correlate(self, stage):
        data_global, view_registrations, view_a, view_b = self.fixtures()
        volume_a, volume_b = self.tiles()
        reader = FakeReader({"tile_a.zarr": volume_a, "tile_b.zarr": volume_b})

        result = stage.correlate_one_pair(
            view_a, view_b, "(tpId=0, setupId=0)", "(tpId=0, setupId=1)",
            self.settings_from(stage), data_global, view_registrations, reader=reader,
        )

        return result, data_global

    # ------------------------------------------------------------------
    def test_recovers_the_layout_error(self):
        """
        The layout says B is at LAYOUT_OFFSET but it is really at TRUE_OFFSET, so every
        cutout should report the difference.
        """
        result, _data_global = self.correlate(self.stage())

        self.assertIsNone(result["error"])
        accepted = [c for c in result["cutouts"] if c["shift"] is not None]
        self.assertGreater(len(accepted), 0, f"nothing accepted: {result['cutouts']}")

        expected = TRUE_OFFSET - LAYOUT_OFFSET

        for cutout in accepted:
            np.testing.assert_allclose(
                np.rint(cutout["shift"]).astype(int), expected, atol=1
            )

    def test_window_mode_recovers_the_layout_error(self):
        """
        cutout_mode="window": same fixture, same true layout error, but through the
        template-in-window geometry instead of the symmetric +-half search. Both must
        agree, since they are measuring the same physical displacement.
        """
        result, _data_global = self.correlate(
            self.stage(cutout_mode="window", cutout_size=(24, 24, 16),
                      grid_counts=(2, 2, 2), max_shift=(16, 16, 12))
        )

        self.assertIsNone(result["error"])
        accepted = [c for c in result["cutouts"] if c["shift"] is not None]
        self.assertGreater(len(accepted), 0, f"nothing accepted: {result['cutouts']}")

        expected = TRUE_OFFSET - LAYOUT_OFFSET

        for cutout in accepted:
            np.testing.assert_allclose(
                np.rint(cutout["shift"]).astype(int), expected, atol=1
            )

    def test_window_mode_boxes_are_not_the_same_size(self):
        """
        The whole point of the mode: box_a (window) is larger than box_b (template),
        unlike grid/single mode where they are always identical.
        """
        from Rhapso.matching.overlap_cutouts import OverlapCutouts
        from Rhapso.matching.phase_correlation import PhaseCorrelation

        data_global, view_registrations, view_a, view_b = self.fixtures()
        stage = self.stage(cutout_mode="window", cutout_size=(24, 24, 16),
                           grid_counts=(2, 2, 2), max_shift=(16, 16, 12))
        matrix_a = stage.compose_matrix(view_registrations, view_a)
        matrix_b = stage.compose_matrix(view_registrations, view_b)

        cutter = OverlapCutouts(
            cutout_mode="window", cutout_size=(24, 24, 16), grid_counts=(2, 2, 2),
            search_margin=(16, 16, 12),
        )
        boxes = cutter.run(matrix_a, TILE_SIZE, matrix_b, TILE_SIZE)

        self.assertGreater(len(boxes), 0)
        for box in boxes:
            (wlo, whi), (tlo, thi) = box["box_a"], box["box_b"]
            self.assertTrue(np.all(whi - wlo + 1 > thi - tlo + 1))

    def test_edge_margin_excludes_scan_flyback(self):
        """
        The PS-OCT motivating case: the trailing columns of every x scan line carry
        flyback ringing, and for an x seam that corruption sits inside the overlap. A
        high-side margin has to exclude it -- and it must be high-side only, since a
        symmetric margin would also eat B's leading edge, which is the same overlap.
        """
        flyback = 25
        volume_a, volume_b = self.tiles()
        rng = np.random.default_rng(2)

        for volume in (volume_a, volume_b):
            volume[-flyback:] = rng.normal(
                scale=3.0, size=(flyback,) + volume.shape[1:]
            )

        data_global, view_registrations, view_a, view_b = self.fixtures()
        reader = FakeReader({"tile_a.zarr": volume_a, "tile_b.zarr": volume_b})
        expected = TRUE_OFFSET - LAYOUT_OFFSET

        outcomes = {}

        for name, margin in (
            ("none", (0, 0, 0)),
            ("high_side", ((0, 0, 0), (flyback, 0, 0))),
        ):
            stage = self.stage(
                edge_margin=margin, cutout_size=(32, 48, 32), grid_counts=(1, 2, 2),
                min_peak=0.0, min_peak_ratio=1.0,
            )
            result = stage.correlate_one_pair(
                view_a, view_b, "(tpId=0, setupId=0)", "(tpId=0, setupId=1)",
                self.settings_from(stage), data_global, view_registrations,
                reader=reader,
            )
            accepted = [c for c in result["cutouts"] if c["shift"] is not None]
            correct = sum(
                1 for c in accepted
                if np.abs(np.rint(c["shift"]).astype(int) - expected).max() <= 1
            )
            outcomes[name] = {
                "peak": float(np.mean([c["peak"] for c in accepted])),
                "correct": correct,
                "total": len(accepted),
            }

        # with the margin every cutout should land on the true offset
        self.assertEqual(
            outcomes["high_side"]["correct"], outcomes["high_side"]["total"]
        )
        self.assertGreater(outcomes["high_side"]["peak"], 0.4)

        # without it the correlation is dominated by the corrupt columns
        self.assertLess(outcomes["none"]["peak"], outcomes["high_side"]["peak"] / 2)
        self.assertLess(outcomes["none"]["correct"], outcomes["high_side"]["correct"])

    def test_store_round_trip_is_self_consistent(self):
        """
        Read the written store back the way the solver does and check that the ids
        resolve to rows and that the implied displacement is the layout error.
        """
        stage = self.stage()
        result, data_global = self.correlate(stage)
        stage.assemble([result], data_global)

        manifest = json.load(open(f"{self.output}/manifest.json"))
        self.assertEqual(manifest["coordinate_order"], "x,y,z")
        self.assertIn("0/0/phasecorr", manifest["points"])
        self.assertIn("0/1/phasecorr", manifest["points"])

        points_a = pd.read_parquet(
            f"{self.output}/points/timepoint=0/setup=0/label=phasecorr/points.parquet"
        )
        points_b = pd.read_parquet(
            f"{self.output}/points/timepoint=0/setup=1/label=phasecorr/points.parquet"
        )
        corr = pd.read_parquet(
            f"{self.output}/matches/timepoint=0/setup=0/label=phasecorr/"
            "correspondences.parquet"
        )

        self.assertGreater(len(corr), 0)
        # point_id is the row index, and every correspondence must resolve
        self.assertTrue((points_a["point_id"].to_numpy() == np.arange(len(points_a))).all())
        self.assertTrue(corr["source_point_id"].max() < len(points_a))
        self.assertTrue(corr["target_point_id"].max() < len(points_b))
        self.assertEqual(set(corr["target_setup"].unique().tolist()), {1})

        pa = points_a[["x", "y", "z"]].to_numpy()
        pb = points_b[["x", "y", "z"]].to_numpy()
        expected = TRUE_OFFSET - LAYOUT_OFFSET

        for _, row in corr.iterrows():
            a = pa[int(row["source_point_id"])]
            b = pb[int(row["target_point_id"])]
            # a is B's point re-expressed in A's frame, so a - (b + layout) is the error
            np.testing.assert_allclose(
                np.rint(a - (b + LAYOUT_OFFSET)).astype(int), expected, atol=1
            )

    def test_points_are_inside_the_tile(self):
        """
        Coordinates must be full-res tile voxels, which means inside the tile's size --
        the check that catches a downsample or axis-order mistake.
        """
        stage = self.stage()
        result, data_global = self.correlate(stage)
        stage.assemble([result], data_global)

        for setup in (0, 1):
            points = pd.read_parquet(
                f"{self.output}/points/timepoint=0/setup={setup}/"
                "label=phasecorr/points.parquet"
            )[["x", "y", "z"]].to_numpy()

            self.assertTrue(np.all(points >= -1.0), f"setup {setup}: {points.min(axis=0)}")
            self.assertTrue(
                np.all(points <= np.asarray(TILE_SIZE) + 1.0),
                f"setup {setup}: {points.max(axis=0)} outside {TILE_SIZE}",
            )

    def test_label_is_registered_so_matches_are_written(self):
        """
        SaveMatches only writes labels it finds in viewsInterestPoints; an unregistered
        label would be dropped without complaint.
        """
        stage = self.stage()
        result, data_global = self.correlate(stage)
        stage.assemble([result], data_global)

        for view in ((0, 0), (0, 1)):
            self.assertIn("phasecorr", data_global["viewsInterestPoints"][view]["label"])

    def test_label_is_not_treated_as_synthetic_by_the_solver(self):
        """
        ModelAndTileSetup derives weight and synthetic-ness from the label string:
        splitPoints* is downweighted 33x and exempted from outlier rejection. Our label
        must avoid those prefixes or the constraints would barely count.
        """
        label = self.stage().label

        self.assertFalse(label.startswith("splitPoints"))
        self.assertNotEqual(label, "weakLink")

    def test_min_matches_per_pair_drops_a_sparse_pair(self):
        stage = self.stage(min_matches_per_pair=1000)
        result, data_global = self.correlate(stage)
        all_results = stage.assemble([result], data_global)

        self.assertEqual(all_results, [])

    def test_pair_error_is_contained(self):
        stage = self.stage()
        all_results = stage.assemble(
            [{"error": "boom", "cutouts": []}], *[self.fixtures()[0]]
        )

        self.assertEqual(all_results, [])


if __name__ == "__main__":
    unittest.main()


class TestCoplanarWarning(unittest.TestCase):
    """
    Coplanar correspondences let a 3D rigid fit rotate freely out of the plane, so the
    solver can converge to a mirrored layout. On the real PS-OCT mosaic that produced a
    solve with x and z both negated and RMS 298 px, from matching that reported 146 of
    152 cutouts accepted -- nothing upstream looked wrong.
    """

    @staticmethod
    def results(z_values):
        """One pair record whose accepted cutouts sit on the given z planes."""
        cutouts = [
            {"view_a": "(tpId=0, setupId=0)", "view_b": "(tpId=0, setupId=1)",
             "center_a": [x * 100.0, y * 100.0, z],
             "center_b": [x * 100.0, y * 100.0, z],
             "peak": 0.9, "peak_ratio": 2.0, "edge_distance": 5, "reason": None,
             "shift": [0.0, 0.0, 0.0],
             "point_a": [x * 100.0, y * 100.0, z],
             "point_b": [x * 100.0, y * 100.0, z]}
            for x in (0, 1, 2) for y in (0, 1, 2) for z in z_values
        ]

        return [{"error": None, "cutouts": cutouts}]

    def warning_for(self, z_values, match_type="rigid"):
        stage = PhaseCorrelationMatching("x.xml", "out", "zarr", "", match_type=match_type)
        buffer = io.StringIO()

        with contextlib.redirect_stdout(buffer):
            stage.assemble(self.results(z_values), {})

        return buffer.getvalue()

    def test_single_z_plane_warns(self):
        output = self.warning_for([50.0])

        self.assertIn("coplanar", output)
        self.assertIn("2 cutouts along every", output)

    def test_single_z_plane_does_not_warn_for_translation(self):
        """
        Translation has no rotational degrees of freedom to leave unconstrained, so
        coplanar cutouts are not a problem for it -- the warning would be a correct but
        irrelevant false alarm for exactly the config (fewer, coplanar cutouts) that a
        translation-only solve is meant to make workable.
        """
        output = self.warning_for([50.0], match_type="translation")

        self.assertNotIn("coplanar", output)

    def test_two_z_planes_do_not_warn(self):
        self.assertNotIn("coplanar", self.warning_for([20.0, 140.0]))


class TestQcRatioColumn(unittest.TestCase):
    """
    method="phase" reports no peak_ratio, because among peaks drawn from a phase surface
    the runner-up measures nothing (see PhaseCorrelation's module docstring). The QC
    column has to say "not measured" rather than crash on float(None) or invent a zero,
    which would read as a rejected-for-ambiguity row.
    """

    def test_missing_ratio_becomes_nan(self):
        self.assertTrue(np.isnan(ratio_for_qc(None)))

    def test_a_real_ratio_survives_including_zero(self):
        self.assertEqual(ratio_for_qc(0.0), 0.0)
        self.assertEqual(ratio_for_qc(1.25), 1.25)
        self.assertEqual(ratio_for_qc(np.float64(3.5)), 3.5)

    def test_qc_csv_writes_a_phase_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "qc.csv")
            stage = PhaseCorrelationMatching("x.xml", "out", "zarr", "",
                                             method="phase", qc_csv_path=path)

            row = {"view_a": "(tpId=0, setupId=0)", "view_b": "(tpId=0, setupId=1)",
                   "center_a": [1.0, 2.0, 3.0], "center_b": [1.0, 2.0, 3.0],
                   "peak": 0.97, "peak_ratio": ratio_for_qc(None),
                   "edge_distance": 4, "reason": None, "shift": [0.5, -0.25, 0.0]}

            with contextlib.redirect_stdout(io.StringIO()):
                stage.write_qc([row])

            # a real reader, not split(","): the view strings contain commas themselves
            with open(path, newline="") as handle:
                header, body = list(csv.reader(handle))[:2]

            columns = dict(zip(header, body))
            self.assertEqual(columns["Correlation"], "0.97")
            self.assertEqual(columns["PeakRatio"], "nan")
            self.assertEqual(columns["Accepted"], "True")
