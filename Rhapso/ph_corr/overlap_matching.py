import numpy as np

from Rhapso.ph_corr.correlation_estimator import CorrelationEstimator
from Rhapso.ph_corr.tile_volume_reader import TileVolumeReader

"""
Read and correlate one tile pair's full shared overlap.

1. Open lazy downsampled tile volumes.
2. Clip paired read boxes to a common valid region inside both images.
3. Convert XYZ image regions to ZYX order for the correlation estimator.
4. Convert accepted shifts and matched endpoints to full-resolution XYZ.
5. Return correlation records containing quality scores and rejection reasons.
"""

class OverlapMatching:
    def __init__(
        self, method, window, channel_mode, channel, peak_mode, centroid_radius,
        min_peak, min_peak_ratio, exclusion_radius, max_shift, candidate_count,
        dsxy, dsz, input_type,
    ):
        """Store image-reading, downsampling, and correlation parameters."""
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
        self.candidate_count = candidate_count
        self.dsxy = dsxy
        self.dsz = dsz
        self.input_type = input_type

    @staticmethod
    def ratio_for_qc(ratio):
        """Represent a missing peak ratio as NaN for downstream QC output."""
        return np.nan if ratio is None else float(ratio)

    def correlate_overlap(self, metadata):
        """Open both tile volumes and correlate their paired overlap box."""
        reader = TileVolumeReader(
            self.input_type, self.channel_mode, self.channel, self.dsxy, self.dsz
        )
        stack_a = reader.prepare_stack(metadata["file_path_a"])
        stack_b = reader.prepare_stack(metadata["file_path_b"])

        return self.correlate_boxes(
            [metadata["box"]], stack_a, stack_b, reader,
            metadata["view_a_str"], metadata["view_b_str"],
        )

    def correlate_boxes(self, boxes, stack_a, stack_b, reader, view_a_str, view_b_str):
        """Correlate equally sized regions and record shifts, endpoints, and quality."""
        factors = np.array([self.dsxy, self.dsxy, self.dsz], dtype=float)
        correlator = CorrelationEstimator(
            method=self.method, window=self.window, peak_mode=self.peak_mode,
            centroid_radius=self.centroid_radius, min_peak=self.min_peak,
            min_peak_ratio=self.min_peak_ratio, exclusion_radius=self.exclusion_radius,
            candidate_count=self.candidate_count,
            # Convert full-resolution XYZ limits to downsampled ZYX.
            max_shift=np.maximum(
                np.rint(np.asarray(self.max_shift, dtype=float)[::-1] / factors[::-1]), 1
            ).astype(int),
        )

        records = []

        for box in boxes:
            a_lower = np.asarray(box["box_a"][0])
            b_lower = np.asarray(box["box_b"][0])
            ds_lower_a = np.floor(a_lower / factors).astype(np.int64)
            ds_lower_b = np.floor(b_lower / factors).astype(np.int64)
            requested_size = np.maximum(
                np.rint(np.asarray(box["size"]) / factors), 1
            ).astype(np.int64)

            # Find one shared interval that fits inside both stacks.
            common_lower = np.maximum(0, np.maximum(-ds_lower_a, -ds_lower_b))
            common_upper = np.minimum(
                requested_size,
                np.minimum(
                    np.asarray(stack_a.shape, dtype=np.int64) - ds_lower_a,
                    np.asarray(stack_b.shape, dtype=np.int64) - ds_lower_b,
                ),
            )

            if np.any(common_upper <= common_lower):
                continue

            # Adjust both origins equally and use the same valid size.
            ds_lower_a = ds_lower_a + common_lower
            ds_lower_b = ds_lower_b + common_lower
            ds_size = common_upper - common_lower

            volume_a = reader.read_box(stack_a, ds_lower_a, ds_lower_a + ds_size - 1)
            volume_b = reader.read_box(stack_b, ds_lower_b, ds_lower_b + ds_size - 1)

            if volume_a.shape != volume_b.shape:
                print(
                    f"{view_a_str} / {view_b_str}: skipping shape mismatch; "
                    f"A={volume_a.shape}, B={volume_b.shape}; "
                    f"requested XYZ size={ds_size.tolist()}; "
                    f"A start={ds_lower_a.tolist()}, B start={ds_lower_b.tolist()}",
                    flush=True,
                )
                continue

            shift_zyx, quality = correlator.correlate(
                volume_a.transpose(2, 1, 0), volume_b.transpose(2, 1, 0)
            )
            record = {
                "view_a": view_a_str,
                "view_b": view_b_str,
                "center_a": np.asarray(box["center_a"]).tolist(),
                "center_b": np.asarray(box["center_b"]).tolist(),
                "peak": float(quality.get("peak", 0.0)),
                "peak_ratio": self.ratio_for_qc(quality.get("peak_ratio")),
                "edge_distance": int(quality.get("edge_distance", -1)),
                "reason": quality.get("reason"),
                "shift": None,
            }

            if shift_zyx is not None:
                shift_xyz = np.asarray(shift_zyx, dtype=float)[::-1]
                record["shift"] = (shift_xyz * factors).tolist()

                # Convert matched endpoints back to full-resolution XYZ.
                center = (ds_size - 1) / 2.0
                record["point_a"] = ((ds_lower_a + center + shift_xyz) * factors).tolist()
                record["point_b"] = ((ds_lower_b + center) * factors).tolist()

            records.append(record)

        return {"error": None, "cutouts": records}

    def run(self, metadata):
        """Read and correlate one overlap supplied by a pipeline task."""
        return self.correlate_overlap(metadata)
    