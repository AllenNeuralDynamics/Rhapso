import json
import fsspec

from .metrics_utils import MetricsUtils
from .pairwise_csv import PairwiseCSVWriter
from .corr_shift_plots import CorrAndShiftPlots
from .dropped_links_report import DroppedLinksReport
from .max_projection import NominalMaxProjectionMosaic

"""
Generate phase-correlation alignment QC using XML and saved solver metrics.

1. Read pairwise correlation and shift results from the dataset XML.
2. Load rejected edges directly from the solver metrics JSON file.
3. Normalize dropped setup pairs and retain their maximum recorded errors.
4. Pass dropped-link annotations to the existing CSV, plot, mosaic, and report components.
5. Write QC outputs without creating or reading an intermediate dropped-links CSV.
"""

class RunMetrics:
    def __init__(self, solver_metrics_path, xml_path, output_path):
        """Store input and output paths; defer reads until alignment QC runs."""
        self.solver_metrics_path = str(solver_metrics_path) if solver_metrics_path else None
        self.xml_path = str(xml_path)
        self.output_path = str(output_path)
        self.xy_thres = 2.0
        self.view_scale_level = "2"
        self.zarr_scale_level = "2"

    def load_solver_dropped_pairs(self):
        """Read rejected edges and return undirected setup pairs and their errors.

        Use the same pair keys as the existing QC components. If a pair appears
        more than once, retain its largest error, matching the former CSV loader.
        """
        dropped_pairs = set()
        pair_errors = {}

        if not self.solver_metrics_path:
            return dropped_pairs, pair_errors

        with fsspec.open(self.solver_metrics_path, "rt") as file:
            history = json.load(file)

        rejected_edges = history["solve_metrics_per_tile"]["weak_edge_rejection"]["rejected_edges"]

        for edge in rejected_edges:
            a, b = (int(value) for value in edge["edge_key"])
            pair = (min(a, b), max(a, b))
            dropped_pairs.add(pair)

            if edge.get("error") is not None:
                error = float(edge["error"])
                pair_errors[pair] = max(pair_errors[pair], error) if pair in pair_errors else error

        return dropped_pairs, pair_errors

    def run_alignment_metrics(self):
        """Load pairwise results and solver rejections, then generate alignment QC."""
        self.utils = MetricsUtils()
        root = self.utils.load_xml_root(self.xml_path)
        rows = self.utils.extract_pairwise_rows(root, self.xy_thres)
        rows_sorted = sorted(rows, key=lambda row: row[5], reverse=True)

        dropped_pairs, pair_errors = self.load_solver_dropped_pairs()
        dropped_txt_uri = None

        if self.solver_metrics_path:
            print(f"Loaded {len(dropped_pairs)} dropped pair(s) from solver metrics.")
        else:
            print("No solver metrics supplied; continuing without dropped-link annotations.")

        # Preserve the existing component convention when no dropped pairs exist.
        dropped_pairs = dropped_pairs or None

        csv_writer = PairwiseCSVWriter(self.output_path)
        corr_shift = CorrAndShiftPlots(self.output_path)
        max_projection = NominalMaxProjectionMosaic(
            self.xml_path, self.output_path, self.view_scale_level, self.zarr_scale_level
        )
        dropped_report = DroppedLinksReport(self.output_path)

        csv_uri = csv_writer.write(rows_sorted, dropped_pairs)
        corr_png_uri, shifts_all_png_uri, shifts_kept_png_uri, split_shift_png_uris = (
            corr_shift.make_plots(rows_sorted, dropped_pairs)
        )
        max_projection_png_uri, max_projection_links_png_uri = max_projection.run(
            dropped_pairs=dropped_pairs
        )

        if dropped_pairs:
            dropped_txt_uri = dropped_report.write(rows_sorted, dropped_pairs, pair_errors)

        print("QC done.")
        print("  CSV  :", csv_uri)
        print("  Plots:")
        print("    corr vs rank        :", corr_png_uri)
        print("    shifts (all)        :", shifts_all_png_uri)
        print("    shifts (kept)       :", shifts_kept_png_uri)

        for name, uri in split_shift_png_uris.items():
            print(f"    {name:<24}: {uri}")

        print("    max projection      :", max_projection_png_uri)
        print("    max projection links:", max_projection_links_png_uri)

        if dropped_txt_uri:
            print("    dropped link metrics:", dropped_txt_uri)
