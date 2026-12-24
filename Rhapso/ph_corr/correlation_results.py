import csv
from collections import defaultdict
import xml.etree.ElementTree as ET
import fsspec
import numpy as np

from Rhapso.ph_corr.overlap_chunk_metadata import OverlapChunkMetadata
from Rhapso.ph_corr.save_links import SaveLinks
from Rhapso.ph_corr.save_phase_correlation_points import (
    SavePhaseCorrelationPoints,
)

"""
Assemble phase-correlation results and save solver inputs, XML links, and QC.

1. Collect diagnostics and group accepted records by view pair.
2. Assign endpoint row indices and build point correspondences.
3. Report task errors, rejection counts, and spatial-support diagnostics.
4. Save endpoint points before the matches that reference them.
5. Register point labels in memory and save correspondences and XML results.
6. Write per-overlap QC and return the emitted correspondences.
"""

class CorrelationResults:
    def __init__(
        self, results, data_global, n5_output_path, label,
        match_type, xml_input_path, qc_csv_path,
    ):
        """Store correlation records, dataset metadata, and output destinations."""
        self.results = results
        self.data_global = data_global
        self.n5_output_path = n5_output_path
        self.label = label
        self.match_type = match_type
        self.xml_input_path = xml_input_path
        self.qc_csv_path = qc_csv_path

    @staticmethod
    def parse_view(view_str):
        """Extract integer timepoint and setup IDs from a formatted view string."""
        timepoint = int(
            str(view_str).split("tpId=")[1].split(",")[0]
        )
        setup = int(
            str(view_str).split("setupId=")[1].split(")")[0]
        )

        return timepoint, setup

    def register_labels(self, points_by_view):
        """Register the phase-correlation label for matched views in memory."""
        views = self.data_global.setdefault("viewsInterestPoints", {})

        for view in points_by_view:
            entry = views.setdefault(
                view,
                {
                    "timepoint": view[0],
                    "setup": view[1],
                    "label": [],
                    "params": "",
                    "path": "",
                },
            )

            labels = entry.get("label", [])

            if not isinstance(labels, list):
                labels = [labels]

            if self.label not in labels:
                labels.append(self.label)

            entry["label"] = labels

    def build_stitching_results(self, emitted_pairs):
        """Build pairwise XML translations and quality metadata in world coordinates."""
        stitching = ET.Element("StitchingResults")
        registrations = self.data_global["viewRegistrations"]
        setups = self.data_global["viewSetup"]["byId"]

        matrices = {}
        bounds = {}

        for view in {
            view
            for view_a, view_b, _ in emitted_pairs
            for view in (view_a, view_b)
        }:
            matrix = OverlapChunkMetadata.compose_matrix(
                registrations, view
            )[:3]

            size = np.asarray(
                setups[view[1]]["size"],
                dtype=float,
            )
            edges = matrix[:, :3] * (size - 1)
            origin = matrix[:, 3]

            matrices[view] = matrix
            bounds[view] = (
                origin + np.minimum(edges, 0).sum(axis=1),
                origin + np.maximum(edges, 0).sum(axis=1),
            )

        for view_a, view_b, records in emitted_pairs:
            matrix_a = matrices[view_a]
            matrix_b = matrices[view_b]

            points_a = np.asarray([
                record["point_a"] for record in records
            ])
            points_b = np.asarray([
                record["point_b"] for record in records
            ])

            world_a = points_a @ matrix_a[:, :3].T + matrix_a[:, 3]
            world_b = points_b @ matrix_b[:, :3].T + matrix_b[:, 3]

            # Translate B so its matched points land on A.
            shift = np.eye(4)[:3]
            shift[:, 3] = np.median(world_a - world_b, axis=0)

            correlation = np.median([
                record["peak"] for record in records
            ])
            registration_hash = matrix_a.sum() + 13 * matrix_b.sum()

            min_a, max_a = bounds[view_a]
            min_b, max_b = bounds[view_b]

            lower = np.maximum(min_a, min_b)
            upper = np.maximum(lower, np.minimum(max_a, max_b))

            pair = ET.SubElement(
                stitching,
                "PairwiseResult",
                view_setup_a=str(view_a[1]),
                view_setup_b=str(view_b[1]),
                tp_a=str(view_a[0]),
                tp_b=str(view_b[0]),
            )

            ET.SubElement(pair, "shift").text = " ".join(
                map(str, shift.ravel())
            )
            ET.SubElement(pair, "correlation").text = str(correlation)
            ET.SubElement(pair, "hash").text = str(registration_hash)
            ET.SubElement(pair, "overlap_boundingbox").text = " ".join(
                map(str, np.concatenate((lower, upper)))
            )

        return stitching

    def report_results(self, qc_rows, errors, all_results, points_by_view):
        """Report accepted matches, rejection reasons, and spatial-support diagnostics."""
        for message in errors:
            print(f"Pair failed: {message}")

        accepted = sum(
            1 for row in qc_rows if row["shift"] is not None
        )

        print(
            f"Correlated {len(qc_rows)} overlap(s), accepted {accepted}, "
            f"emitted {len(all_results)} correspondence(s) across "
            f"{len(points_by_view)} view(s)"
        )

        rejected = defaultdict(int)

        for row in qc_rows:
            if row["shift"] is None and row["reason"]:
                rejected[row["reason"]] += 1

        for reason, count in sorted(
            rejected.items(),
            key=lambda item: -item[1],
        ):
            print(f"  rejected {count:>5}: {reason}")

        on_bound = sum(
            count
            for reason, count in rejected.items()
            if "edge of the search window" in reason
        )

        if on_bound and on_bound >= 0.25 * max(len(qc_rows), 1):
            print(
                f"\nWARNING: {on_bound} of {len(qc_rows)} overlaps peaked "
                "on the edge of the search window.\n"
                "         max_shift is too small for this layout error, "
                "so the true displacement is\n"
                "         outside the searched box. Increase max_shift "
                "and re-run."
            )

        if all_results and self.match_type != "translation":
            centres = np.array([
                np.asarray(row["center_a"], dtype=float)
                for row in qc_rows
                if row["shift"] is not None
            ])

            if len(centres) >= 4:
                spread = np.linalg.svd(
                    centres - centres.mean(axis=0),
                    compute_uv=False,
                )
                thinnest = (
                    float(spread[2] / spread[0])
                    if spread[0] > 0
                    else 0.0
                )

                if thinnest < 1e-3:
                    print(
                        "\nWARNING: the accepted correspondences are "
                        f"coplanar (thinnest/widest extent {thinnest:.2e}).\n"
                        "         A 3D rigid or affine fit cannot constrain "
                        "rotation out of that plane, so the\n"
                        "         solve may converge to a mirrored layout."
                    )

        if not all_results:
            print(
                "No overlap correspondences survived the quality gate."
            )

    def write_qc(self, qc_rows):
        """Write per-overlap shifts, quality scores, and rejection reasons as CSV."""
        if not self.qc_csv_path or not qc_rows:
            return

        fs, path = fsspec.core.url_to_fs(self.qc_csv_path)
        parent = path.rsplit("/", 1)[0] if "/" in path else ""

        if parent:
            fs.makedirs(parent, exist_ok=True)

        with fs.open(path, "w") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "TileA",
                "TileB",
                "ShiftX",
                "ShiftY",
                "ShiftZ",
                "Correlation",
                "PeakRatio",
                "EdgeDistance",
                "CenterX",
                "CenterY",
                "CenterZ",
                "Accepted",
                "Reason",
            ])

            for row in qc_rows:
                shift = row["shift"] or [np.nan, np.nan, np.nan]

                writer.writerow([
                    row["view_a"],
                    row["view_b"],
                    shift[0],
                    shift[1],
                    shift[2],
                    row["peak"],
                    row["peak_ratio"],
                    row["edge_distance"],
                    row["center_a"][0],
                    row["center_a"][1],
                    row["center_a"][2],
                    row["shift"] is not None,
                    row["reason"] or "",
                ])

        print(
            f"Phase correlation QC written to {self.qc_csv_path}"
        )

    def run(self):
        """Assemble endpoint correspondences, save outputs, and return matches."""
        points_by_view = defaultdict(list)
        pair_records = defaultdict(list)
        qc_rows = []
        errors = []

        for result in self.results:
            if result.get("error"):
                errors.append(result["error"])
                continue

            for record in result["cutouts"]:
                qc_rows.append(record)

                if record["shift"] is None:
                    continue

                pair_records[
                    (record["view_a"], record["view_b"])
                ].append(record)

        all_results = []
        emitted_pairs = []

        for (view_a_str, view_b_str), records in sorted(
            pair_records.items()
        ):
            key_a = self.parse_view(view_a_str)
            key_b = self.parse_view(view_b_str)
            emitted_pairs.append((key_a, key_b, records))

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

        self.report_results(
            qc_rows,
            errors,
            all_results,
            points_by_view,
        )

        # Save points before matches, which reference their row indices.
        save_points = SavePhaseCorrelationPoints(
            {
                view: np.asarray(points, dtype=float)
                for view, points in points_by_view.items()
            },
            self.n5_output_path,
            self.label,
        )
        save_points.run()

        self.register_labels(points_by_view)

        stitching_results = self.build_stitching_results(
            emitted_pairs
        )

        save_links = SaveLinks(
            all_results,
            self.n5_output_path,
            self.data_global,
            self.match_type,
            xml_path=self.xml_input_path,
            stitching_results=stitching_results,
        )
        save_links.run()

        self.write_qc(qc_rows)

        print("Phase Correlation Matching is Done")

        return all_results
    