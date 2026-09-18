from collections import defaultdict
import csv

import fsspec
import numpy as np
import ray

from Rhapso.matching.xml_parser import XMLParserMatching
from Rhapso.matching.generate_pairs import GeneratePairs
from Rhapso.matching.overlap_cutouts import OverlapCutouts
from Rhapso.matching.phase_correlation import PhaseCorrelation
from Rhapso.matching.save_matches import SaveMatches
from Rhapso.matching.save_phase_correlation_points import SavePhaseCorrelationPoints
from Rhapso.matching.tile_volume_reader import TileVolumeReader

"""
Phase Correlation Matching measures a displacement in every overlap by FFT and emits the
results as ordinary point correspondences, so the existing solver aligns the tiles
without knowing where the constraints came from.

Structure follows Rhapso/pipelines/ray/interest_point_matching.py: parse the XML, let the
current layout decide which tiles overlap, fan out one Ray task per pair, then write
points and matches. GeneratePairs is reused unchanged -- its face-neighbour test already
answers "which tiles overlap in the current layout", which is what drives the search.

Coordinate spaces, which are the easy thing to get wrong here:
  - View registration matrices map FULL-RESOLUTION tile voxels to world, so all the
    overlap and cutout geometry is done in full-res voxels.
  - Reads happen in downsampled space for speed, so boxes are divided by the downsample
    factors at read time and the measured shift is multiplied back up.
  - Saved points are full-res tile voxels, matching detection, which upsamples its peaks
    through the mipmap transform before saving (difference_of_gaussian.upsample_coordinates).
    The half-voxel offset of the downsample cancels because the shift is a difference.
"""


def ratio_for_qc(ratio):
    """
    peak_ratio as a CSV-friendly float. method="phase" reports None -- it has no
    meaningful ratio to give (see PhaseCorrelation's module docstring) -- which becomes
    nan so the column reads as "not measured" rather than as a real low ratio.
    """
    return np.nan if ratio is None else float(ratio)


class PhaseCorrelationMatching:
    def __init__(self, xml_input_path, n5_output_path, input_type, image_file_prefix,
                 match_type="rigid", label="phasecorr", method="phase", window=True,
                 channel_mode="single", channel=0, cutout_mode="grid",
                 cutout_size=(128, 128, 64), grid_counts=(3, 3, 2),
                 max_cutout=(512, 512, 256), edge_margin=(0, 0, 0),
                 peak_mode="centroid", centroid_radius=2, min_peak=0.15,
                 min_peak_ratio=1.25, exclusion_radius=3, max_shift=(64, 64, 32),
                 candidate_count=5,
                 dsxy=1, dsz=1, min_matches_per_pair=1, qc_csv_path=None,
                 source_axes="tczyx", log_transform=False, storage_options=None,
                 max_concurrency=4):
        self.xml_input_path = xml_input_path
        self.n5_output_path = n5_output_path
        self.input_type = input_type
        self.image_file_prefix = image_file_prefix
        self.match_type = match_type
        self.label = label
        self.method = method
        self.window = window
        self.channel_mode = channel_mode
        self.channel = channel
        self.cutout_mode = cutout_mode
        self.cutout_size = cutout_size
        self.grid_counts = grid_counts
        self.max_cutout = max_cutout
        self.edge_margin = edge_margin
        self.peak_mode = peak_mode
        self.centroid_radius = centroid_radius
        self.min_peak = min_peak
        self.min_peak_ratio = min_peak_ratio
        self.exclusion_radius = exclusion_radius
        self.max_shift = max_shift
        self.candidate_count = int(candidate_count)
        self.dsxy = int(dsxy)
        self.dsz = int(dsz)
        self.min_matches_per_pair = int(min_matches_per_pair)
        self.qc_csv_path = qc_csv_path
        self.source_axes = source_axes
        self.log_transform = log_transform
        self.storage_options = storage_options
        self.max_concurrency = int(max_concurrency)

    # ------------------------------------------------------------------
    def compose_matrix(self, view_registrations, view):
        """
        Compose a view's registration chain into one 4x4, full-res voxels to world.
        """
        matrix = np.eye(4, dtype=float)

        for model in view_registrations.get(view, []):
            values = np.fromstring(
                str(model["affine"]).replace(",", " "), sep=" ", dtype=float
            )

            if values.size != 12:
                raise ValueError(
                    f"Expected 12 affine values for view {view}, got {values.size}"
                )

            transform = np.eye(4, dtype=float)
            transform[:3, :4] = values.reshape(3, 4)
            matrix = matrix @ transform

        return matrix

    def file_path_for_setup(self, data_global, setup):
        """
        The image path for a setup, from the XML's image loader records.

        An empty prefix must leave the path untouched rather than rooting it at "/",
        which is the normal case for XMLs carrying absolute or already-complete paths.
        """
        for record in data_global.get("imageLoader", []):
            if int(record["view_setup"]) != int(setup):
                continue

            path = str(record["file_path"])
            prefix = str(self.image_file_prefix or "").rstrip("/")

            return f"{prefix}/{path.lstrip('/')}" if prefix else path

        raise ValueError(f"no imageLoader entry for setup {setup}")

    def downsample_factors(self):
        # xyz, matching the geometry's axis order
        return np.array([self.dsxy, self.dsxy, self.dsz], dtype=float)

    # ------------------------------------------------------------------
    def match(self):
        print("Starting Phase Correlation Matching")

        parser = XMLParserMatching(self.xml_input_path, self.input_type)
        data_global = parser.run()

        generate_pairs = GeneratePairs(data_global, self.match_type)
        process_pairs, view_registrations = generate_pairs.run()

        print(f"Overlapping pairs to correlate: {len(process_pairs)}")

        settings = {
            "label": self.label,
            "method": self.method,
            "window": self.window,
            "channel_mode": self.channel_mode,
            "channel": self.channel,
            "cutout_mode": self.cutout_mode,
            "cutout_size": self.cutout_size,
            "grid_counts": self.grid_counts,
            "max_cutout": self.max_cutout,
            "edge_margin": self.edge_margin,
            "peak_mode": self.peak_mode,
            "centroid_radius": self.centroid_radius,
            "min_peak": self.min_peak,
            "min_peak_ratio": self.min_peak_ratio,
            "exclusion_radius": self.exclusion_radius,
            "max_shift": self.max_shift,
            "candidate_count": self.candidate_count,
            "dsxy": self.dsxy,
            "dsz": self.dsz,
            "input_type": self.input_type,
            "image_file_prefix": self.image_file_prefix,
            "source_axes": self.source_axes,
            "log_transform": self.log_transform,
            "storage_options": self.storage_options,
        }

        @ray.remote
        def correlate_pair(view_a, view_b, view_a_str, view_b_str, settings,
                           data_global, view_registrations):
            # Errors are contained per pair. The interest-point matcher lets an
            # exception in one pair kill the whole ray.get; detection does not, and
            # this follows detection.
            try:
                stage = PhaseCorrelationMatching(
                    None, None, settings["input_type"], settings["image_file_prefix"]
                )

                return stage.correlate_one_pair(
                    view_a, view_b, view_a_str, view_b_str, settings,
                    data_global, view_registrations,
                )
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                return {"error": f"{view_a_str} / {view_b_str}: {exc}", "cutouts": []}

        # Bounded fan-out. Ray schedules greedily -- one task per CPU by default -- and
        # the existing matcher submits every pair at once. Each task here pulls whole
        # multi-MB chunks from an object store, so an unbounded stampede exhausts
        # connections and the reads start failing. The README's own Ray tip says to
        # throttle explicitly; this does.
        pending = list(process_pairs)
        futures = []
        results = []

        while pending or futures:
            while pending and len(futures) < self.max_concurrency:
                view_a, view_b, view_a_str, view_b_str, _label = pending.pop(0)
                futures.append(
                    correlate_pair.remote(
                        view_a, view_b, view_a_str, view_b_str, settings,
                        data_global, view_registrations,
                    )
                )

            done, futures = ray.wait(futures, num_returns=1)
            results.extend(ray.get(done))

            # Every pair, not every fifth: these tasks are network-bound and can take
            # minutes each, and a progress line that only appears every fifth completion
            # is indistinguishable from a hang.
            last = results[-1] if results else {}
            note = f" [{len(last.get('cutouts', []))} cutouts]" if last else ""
            print(f"  correlated {len(results)}/{len(process_pairs)} pairs{note}",
                  flush=True)

        return self.assemble(results, data_global)

    def correlate_one_pair(self, view_a, view_b, view_a_str, view_b_str, settings,
                           data_global, view_registrations, reader=None):
        """
        Correlate every cutout of one overlapping pair. Runs inside a Ray task.

        `reader` exists so tests can inject a volume source and exercise this without
        touching zarr or S3; production passes None and one is built from settings.
        """
        setup_a, setup_b = int(view_a[1]), int(view_b[1])
        size_a = data_global["viewSetup"]["byId"][setup_a]["size"]
        size_b = data_global["viewSetup"]["byId"][setup_b]["size"]

        matrix_a = self.compose_matrix(view_registrations, view_a)
        matrix_b = self.compose_matrix(view_registrations, view_b)

        cutter = OverlapCutouts(
            cutout_mode=settings["cutout_mode"],
            cutout_size=settings["cutout_size"],
            grid_counts=settings["grid_counts"],
            max_cutout=settings["max_cutout"],
            edge_margin=settings["edge_margin"],
            # only consulted for cutout_mode="window": the window is sized to keep the
            # template fully contained anywhere within this many full-res voxels of its
            # predicted position, which is exactly the range correlate_template's own
            # max_shift bound will search -- so this reuses max_shift rather than
            # introducing a second knob a caller would have to keep in sync by hand.
            search_margin=settings["max_shift"],
        )
        boxes = cutter.run(matrix_a, size_a, matrix_b, size_b)

        if not boxes:
            return {"error": None, "cutouts": []}

        factors = np.array(
            [settings["dsxy"], settings["dsxy"], settings["dsz"]], dtype=float
        )
        if reader is None:
            reader = TileVolumeReader(
                settings["input_type"],
                channel_mode=settings["channel_mode"],
                channel=settings["channel"],
                dsxy=settings["dsxy"],
                dsz=settings["dsz"],
                source_axes=settings.get("source_axes", "tczyx"),
                storage_options=settings.get("storage_options"),
            )

        # open each tile once and reuse the lazy stack across all of its cutouts
        stack_a = reader.prepare_stack(self.file_path_for_setup(data_global, setup_a))
        stack_b = reader.prepare_stack(self.file_path_for_setup(data_global, setup_b))

        correlator = PhaseCorrelation(
            method=settings["method"],
            window=settings["window"],
            peak_mode=settings["peak_mode"],
            centroid_radius=settings["centroid_radius"],
            min_peak=settings["min_peak"],
            min_peak_ratio=settings["min_peak_ratio"],
            exclusion_radius=settings["exclusion_radius"],
            candidate_count=settings.get("candidate_count", 5),
            log_transform=settings.get("log_transform", False),
            # max_shift is configured in xyz full-res but the correlation works in
            # downsampled zyx, so convert
            max_shift=np.maximum(
                np.rint(
                    np.asarray(settings["max_shift"], dtype=float)[::-1]
                    / factors[::-1]
                ),
                1,
            ).astype(int),
        )

        is_window_mode = settings["cutout_mode"] == "window"
        accepted = []

        for box in boxes:
            a_lower, a_upper = box["box_a"]
            b_lower, b_upper = box["box_b"]
            ds_lower_a = np.floor(a_lower / factors).astype(np.int64)
            ds_lower_b = np.floor(b_lower / factors).astype(np.int64)

            if is_window_mode:
                # window and template are different sizes by design, so each side's
                # downsampled extent is derived from its OWN bounds rather than from one
                # shared "size" -- there is nothing to keep consistent between them here,
                # unlike the symmetric modes where box_a and box_b describe the same
                # physical region and must therefore round to the same shape.
                ds_size_a = np.maximum(np.rint((a_upper - a_lower + 1) / factors), 1).astype(np.int64)
                ds_size_b = np.maximum(np.rint((b_upper - b_lower + 1) / factors), 1).astype(np.int64)
            else:
                # Derive both downsampled boxes from one shared size rather than
                # dividing each box independently, so the two volumes are guaranteed the
                # same shape even when the tiles' origins land on different sides of a
                # grid line.
                ds_size_a = ds_size_b = np.maximum(
                    np.rint(box["size"] / factors), 1
                ).astype(np.int64)

            volume_a = reader.read_box(stack_a, ds_lower_a, ds_lower_a + ds_size_a - 1)
            volume_b = reader.read_box(stack_b, ds_lower_b, ds_lower_b + ds_size_b - 1)

            if is_window_mode:
                if np.any(np.asarray(volume_a.shape) < np.asarray(volume_b.shape)):
                    # clipped at a tile edge until the template no longer fits inside
                    # the window; nothing to salvage
                    continue

                # correlation axes are zyx, the geometry is xyz
                origin_zyx = (np.asarray(box["origin"], dtype=float) / factors)[::-1]
                shift_zyx, quality = correlator.correlate_template(
                    volume_a.transpose(2, 1, 0), volume_b.transpose(2, 1, 0), origin_zyx
                )
            else:
                if volume_a.shape != volume_b.shape:
                    # a box clipped at a tile edge; nothing to salvage
                    continue

                shift_zyx, quality = correlator.correlate(
                    volume_a.transpose(2, 1, 0), volume_b.transpose(2, 1, 0)
                )

            record = {
                "view_a": view_a_str,
                "view_b": view_b_str,
                "center_a": box["center_a"].tolist(),
                "center_b": box["center_b"].tolist(),
                "peak": float(quality.get("peak", 0.0)),
                # method="phase" reports no ratio at all; nan rather than a made-up
                # number, so the QC column reads as "not measured"
                "peak_ratio": ratio_for_qc(quality.get("peak_ratio")),
                "edge_distance": int(quality.get("edge_distance", -1)),
                "reason": quality.get("reason"),
                "shift": None,
            }

            if shift_zyx is not None:
                shift_xyz = np.asarray(shift_zyx, dtype=float)[::-1]
                record["shift"] = (shift_xyz * factors).tolist()

                if is_window_mode:
                    # point_b is simply the template's own centre; point_a is where that
                    # centre actually landed in A once the measured correction is
                    # applied to the position the layout predicted (origin).
                    origin_xyz = np.asarray(box["origin"], dtype=float) / factors
                    template_ctr = (ds_size_b - 1) / 2.0
                    record["point_a"] = (
                        (ds_lower_a + origin_xyz + shift_xyz + template_ctr) * factors
                    ).tolist()
                    record["point_b"] = ((ds_lower_b + template_ctr) * factors).tolist()
                else:
                    # Place the correspondence from the downsampled grid the shift was
                    # actually measured on. Cutout-relative index u in b matches u + m in
                    # a, so with ctr the cutout centre both endpoints follow directly and
                    # the residual between the two tiles' grid offsets cancels.
                    ctr = (ds_size_a - 1) / 2.0
                    record["point_a"] = ((ds_lower_a + ctr + shift_xyz) * factors).tolist()
                    record["point_b"] = ((ds_lower_b + ctr) * factors).tolist()

            accepted.append(record)

        return {"error": None, "cutouts": accepted}

    # ------------------------------------------------------------------
    def assemble(self, results, data_global):
        """
        Turn per-pair correlation records into a points store and the 8-tuples that
        SaveMatches consumes.
        """
        points_by_view = defaultdict(list)
        pair_records = defaultdict(list)
        qc_rows = []
        errors = []

        for result in results:
            if result.get("error"):
                errors.append(result["error"])
                continue

            for record in result["cutouts"]:
                qc_rows.append(record)

                if record["shift"] is None:
                    continue

                pair_records[(record["view_a"], record["view_b"])].append(record)

        all_results = []

        for (view_a_str, view_b_str), records in sorted(pair_records.items()):
            if len(records) < self.min_matches_per_pair:
                print(
                    f"Dropping {view_a_str} / {view_b_str}: "
                    f"{len(records)} match(es) below min_matches_per_pair"
                )
                continue

            key_a = self.parse_view(view_a_str)
            key_b = self.parse_view(view_b_str)

            for record in records:
                index_a = len(points_by_view[key_a])
                points_by_view[key_a].append(record["point_a"])

                index_b = len(points_by_view[key_b])
                points_by_view[key_b].append(record["point_b"])

                all_results.append(
                    (
                        index_a,
                        np.asarray(record["point_a"], dtype=float),
                        view_a_str,
                        self.label,
                        index_b,
                        np.asarray(record["point_b"], dtype=float),
                        view_b_str,
                        self.label,
                    )
                )

        for message in errors:
            print(f"Pair failed: {message}")

        accepted = sum(1 for row in qc_rows if row["shift"] is not None)
        print(
            f"Correlated {len(qc_rows)} cutout(s), accepted {accepted}, "
            f"emitted {len(all_results)} correspondence(s) across "
            f"{len(points_by_view)} view(s)"
        )

        rejected = defaultdict(int)

        for row in qc_rows:
            if row["shift"] is None and row["reason"]:
                rejected[row["reason"]] += 1

        for reason, count in sorted(rejected.items(), key=lambda kv: -kv[1]):
            print(f"  rejected {count:>5}: {reason}")

        # Worth shouting about: a search window too small for the layout error is the
        # one failure that would otherwise look like a successful solve on wrong data.
        on_bound = sum(count for reason, count in rejected.items()
                       if "edge of the search window" in reason)

        if on_bound and on_bound >= 0.25 * max(len(qc_rows), 1):
            print(
                f"\nWARNING: {on_bound} of {len(qc_rows)} cutouts peaked on the edge of "
                "the search window.\n"
                "         max_shift is too small for this layout error, so the true "
                "displacement is\n"
                "         outside the searched box. Increase max_shift and re-run."
            )

        # Coplanar correspondences do not constrain a 3D rigid fit: rotation about the
        # in-plane axes is free, and the solver can converge to a mirrored layout that
        # looks converged and is wrong. Cheap to detect, and invisible otherwise.
        #
        # This does not apply to a translation-only solve: translation has no rotational
        # degrees of freedom to leave unconstrained in the first place, so a warning here
        # would be a correct-but-irrelevant false alarm for exactly the case
        # (match_type="translation") where fewer, coplanar cutouts per pair are the
        # right choice, not a problem to avoid.
        if all_results and self.match_type != "translation":
            centres = np.array(
                [np.asarray(row["center_a"], dtype=float)
                 for row in qc_rows if row["shift"] is not None]
            )

            if len(centres) >= 4:
                spread = np.linalg.svd(
                    centres - centres.mean(axis=0), compute_uv=False
                )
                thinnest = float(spread[2] / spread[0]) if spread[0] > 0 else 0.0

                if thinnest < 1e-3:
                    print(
                        f"\nWARNING: the accepted correspondences are coplanar "
                        f"(thinnest/widest extent {thinnest:.2e}).\n"
                        "         A 3D rigid or affine fit cannot constrain rotation "
                        "out of that plane, so the\n"
                        "         solve may converge to a mirrored layout. Use at least "
                        "2 cutouts along every\n"
                        "         axis of grid_counts."
                    )

        if not all_results:
            print(
                "No correspondences survived the quality gate. Loosen min_peak / "
                "min_peak_ratio, or check channel_mode and edge_margin."
            )

        # points must exist before matches, since matches reference their row indices
        SavePhaseCorrelationPoints(
            {view: np.asarray(points, dtype=float)
             for view, points in points_by_view.items()},
            self.n5_output_path,
            self.label,
        ).run()

        self.register_labels(data_global, points_by_view)

        SaveMatches(
            all_results, self.n5_output_path, data_global, self.match_type
        ).run()

        self.write_qc(qc_rows)

        print("Phase Correlation Matching is Done")

        return all_results

    def parse_view(self, view_str):
        timepoint = int(str(view_str).split("tpId=")[1].split(",")[0])
        setup = int(str(view_str).split("setupId=")[1].split(")")[0])

        return timepoint, setup

    def register_labels(self, data_global, points_by_view):
        """
        Add our label to viewsInterestPoints so SaveMatches writes a file per view.

        SaveMatches iterates the views and labels it finds there, so a label it has never
        seen would be silently dropped.
        """
        views = data_global.setdefault("viewsInterestPoints", {})

        for view in points_by_view:
            entry = views.setdefault(
                view,
                {"timepoint": view[0], "setup": view[1], "label": [], "params": "", "path": ""},
            )
            labels = entry.get("label", [])

            if not isinstance(labels, list):
                labels = [labels]

            if self.label not in labels:
                labels.append(self.label)

            entry["label"] = labels

    def write_qc(self, qc_rows):
        """
        Per-cutout diagnostics, in the column layout Rhapso/evaluation/ph_corr_qc.py
        already parses for BigStitcher's phase-correlation output, so its existing plots
        and solver-dropped-link cross-referencing work on this too.
        """
        if not self.qc_csv_path or not qc_rows:
            return

        fs, path = fsspec.core.url_to_fs(self.qc_csv_path)
        parent = path.rsplit("/", 1)[0] if "/" in path else ""

        if parent:
            fs.makedirs(parent, exist_ok=True)

        with fs.open(path, "w") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["TileA", "TileB", "ShiftX", "ShiftY", "ShiftZ", "Correlation",
                 "PeakRatio", "EdgeDistance", "CenterX", "CenterY", "CenterZ",
                 "Accepted", "Reason"]
            )

            for row in qc_rows:
                shift = row["shift"] or [np.nan, np.nan, np.nan]
                writer.writerow(
                    [
                        row["view_a"], row["view_b"],
                        shift[0], shift[1], shift[2],
                        row["peak"], row["peak_ratio"], row["edge_distance"],
                        row["center_a"][0], row["center_a"][1], row["center_a"][2],
                        row["shift"] is not None,
                        row["reason"] or "",
                    ]
                )

        print(f"Phase correlation QC written to {self.qc_csv_path}")

    def run(self):
        self.match()


# DEBUG PHASE CORRELATION MATCHING
# parser = XMLParserMatching(self.xml_input_path, self.input_type)
# data_global = parser.run()
# process_pairs, view_registrations = GeneratePairs(data_global, self.match_type).run()
#
# results = []
# for view_a, view_b, view_a_str, view_b_str, _label in process_pairs:
#     results.append(
#         self.correlate_one_pair(
#             view_a, view_b, view_a_str, view_b_str, settings,
#             data_global, view_registrations,
#         )
#     )
# self.assemble(results, data_global)
