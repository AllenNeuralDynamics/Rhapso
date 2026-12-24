import ray

from Rhapso.ph_corr.xml_parser import XMLParserPhaseCorrelation
from Rhapso.ph_corr.tile_volume_reader import TileVolumeReader
from Rhapso.ph_corr.generate_pairs import GeneratePairs
from Rhapso.ph_corr.overlap_chunk_metadata import OverlapChunkMetadata
from Rhapso.ph_corr.overlap_matching import OverlapMatching
from Rhapso.ph_corr.correlation_results import CorrelationResults

"""
Run phase-correlation matching across the full shared overlap of each tile pair.

1. Parse the input XML and synchronize full-resolution Zarr tile sizes.
2. Generate overlapping view pairs and build paired read boxes.
3. Submit one Ray task per overlap and collect correlation results.
4. Assemble and save endpoint points, correspondences, XML results, and QC.
"""

class PhaseCorrelation:
    def __init__(
        self, xml_input_path, n5_output_path, input_type, image_file_prefix,
        match_type, label, method, window, channel_mode, channel, peak_mode, centroid_radius,
        min_peak, min_peak_ratio, exclusion_radius, max_shift, candidate_count, dsxy, dsz,
        qc_csv_path, include_diagonals,
    ):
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
        self.peak_mode = peak_mode
        self.centroid_radius = centroid_radius
        self.min_peak = min_peak
        self.min_peak_ratio = min_peak_ratio
        self.exclusion_radius = exclusion_radius
        self.max_shift = max_shift
        self.candidate_count = int(candidate_count)
        self.dsxy = int(dsxy)
        self.dsz = int(dsz)
        self.qc_csv_path = qc_csv_path
        self.include_diagonals = include_diagonals

    def match(self):
        """Prepare metadata, distribute overlap matching, and save assembled results."""
        print("Starting Phase Correlation Matching")

        # Load dataset metadata and synchronize full-resolution tile dimensions.
        parser = XMLParserPhaseCorrelation(self.xml_input_path, self.input_type)
        data_global = parser.run()

        reader = TileVolumeReader(
            self.input_type, self.channel_mode, self.channel, self.dsxy, self.dsz
        )
        reader.sync_zarr_view_sizes(data_global, self.image_file_prefix)

        # Generate overlapping tile pairs and their paired read boxes.
        generate_pairs = GeneratePairs(
            data_global, self.match_type, self.label, self.include_diagonals
        )
        process_pairs, view_registrations = generate_pairs.run()
        print(f"Overlapping pairs to correlate: {len(process_pairs)}")

        metadata_builder = OverlapChunkMetadata(self.dsxy, self.dsz)
        overlap_metadata = metadata_builder.run(
            process_pairs, data_global, view_registrations, self.image_file_prefix, reader
        )

        # Configure the component used by each overlap task.
        overlap_matching = OverlapMatching(
            self.method, self.window, self.channel_mode, self.channel,
            self.peak_mode, self.centroid_radius, self.min_peak, self.min_peak_ratio,
            self.exclusion_radius, self.max_shift, self.candidate_count,
            self.dsxy, self.dsz, self.input_type,
        )

        # Distribute overlap processing through Ray.
        @ray.remote
        def correlate_overlap_task(metadata, matcher):
            """Process one overlap and return failures with the pair's identifiers."""
            try:
                return matcher.run(metadata)
            except Exception as exc:
                return {
                    "error": f"{metadata['view_a_str']} / {metadata['view_b_str']}: {exc}",
                    "cutouts": [],
                }

        matcher_ref = ray.put(overlap_matching)
        futures = [
            correlate_overlap_task.remote(metadata, matcher_ref) for metadata in overlap_metadata
        ]
        print(f"Submitted {len(futures)} overlap tasks", flush=True)

        results = ray.get(futures)
        print(f"Correlated {len(results)}/{len(futures)} overlap tasks", flush=True)

        # Assemble and save points, matches, XML results, and QC.
        correlation_results = CorrelationResults(
            results, data_global, self.n5_output_path, self.label, self.match_type,
            self.xml_input_path, self.qc_csv_path,
        )
        return correlation_results.run()

    def run(self):
        """Execute the phase-correlation matching pipeline."""
        self.match()
