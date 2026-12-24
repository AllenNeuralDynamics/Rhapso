"""Pre/post-solver QC coordinator; public MatchingQC API."""

from .detection_qc import _join_uri
from .matching_qc_common import MatchingQCCommon
from .matching_statistics import MatchingStatisticsMixin
from .matching_baseline_qc import MatchingBaselineQCMixin
from .matching_mosaic_qc import MatchingMosaicQCMixin
from .split_original_qc import SplitOriginalQCMixin
from .alignment_decision_qc import AlignmentDecisionQCMixin
from .overlap_error_grid_qc import run_overlap_error_grid
from .deformation_grid_qc import run_deformation_grid

class MatchingQC(
    AlignmentDecisionQCMixin,
    SplitOriginalQCMixin,
    MatchingStatisticsMixin,
    MatchingBaselineQCMixin,
    MatchingMosaicQCMixin,
    MatchingQCCommon,
):
    """Coordinate QC checks while sharing metadata and image warps."""

    DEFAULT_CHECKS = (
        "baseline",
        "mosaic",
        "decision",
    )

    AVAILABLE_CHECKS = frozenset((
        "baseline",
        "mosaic",
        "decision",
    ))

    def __init__(
        self,
        pre_xml_path,
        post_xml_path,
        alignment_base,
        match_type=None,
        image_file_prefix=None,
        downsample_xyz=(8.0, 8.0, 8.0),
        output_path=None,
        timepoint=0,
        point_label=None,
        s3_anon=False,
        tile_size=256,
        slab_depth=64,
        max_pending_tasks=16,
        max_canvas_pixels=100_000_000,
        grid_bins_zyx=(4, 8, 8),
        max_plot_links=10_000,
        use_ray=True,
        split=False,
        *,
        solver_metrics_path,
        checks=None,
        original_overlaps_per_page=6,
        decision_options=None,
    ):
        self.pre_xml_path = str(pre_xml_path)
        self.post_xml_path = str(post_xml_path)
        self.solver_metrics_path = str(solver_metrics_path)

        requested_type = (
            None
            if match_type is None
            else str(match_type).strip().lower()
        )

        if requested_type not in {
            None, "rigid", "affine", "split", "split-affine"
        }:
            raise ValueError(
                "match_type must be rigid, affine, split, "
                "split-affine, or None"
            )

        self.split = bool(
            split or requested_type in {"split", "split-affine"}
        )

        if point_label is None:
            point_label = "beads_split" if self.split else "beads"

        if self.split and str(point_label).startswith("splitPoints"):
            raise ValueError(
                "Use a real point label, normally 'beads_split'; "
                "splitPoints labels are synthetic"
            )

        stage = "split" if self.split else (requested_type or "auto")

        if output_path is None:
            output_path = _join_uri(
                alignment_base,
                f"metrics/matching/{stage}",
            )

        super().__init__(
            xml_file_path=pre_xml_path,
            alignment_base=alignment_base,
            image_file_prefix=image_file_prefix,
            downsample_xyz=downsample_xyz,
            output_path=output_path,
            timepoint=timepoint,
            point_label=point_label,
            s3_anon=s3_anon,
            tile_size=tile_size,
            max_pending_tasks=max_pending_tasks,
            max_canvas_pixels=max_canvas_pixels,
            use_ray=use_ray,
        )

        if requested_type is None or requested_type == "split":
            metadata = self._read_json(
                _join_uri(
                    self.alignment_base,
                    "matches/manifest.json",
                )
            )
            self.match_type = (
                str(metadata["match_type"]).strip().lower()
            )
        else:
            self.match_type = requested_type

        self.slab_depth = int(slab_depth)

        if self.slab_depth < 1:
            raise ValueError("slab_depth must be positive")

        self.grid_bins_zyx = tuple(
            int(value) for value in grid_bins_zyx
        )

        if (
            len(self.grid_bins_zyx) != 3
            or min(self.grid_bins_zyx) < 1
        ):
            raise ValueError(
                "grid_bins_zyx must contain three positive integers"
            )

        self.max_plot_links = (
            None if max_plot_links is None else int(max_plot_links)
        )

        if (
            self.max_plot_links is not None
            and self.max_plot_links < 1
        ):
            raise ValueError(
                "max_plot_links must be positive, "
                "or None for all links"
            )

        if (
            isinstance(original_overlaps_per_page, bool)
            or not isinstance(original_overlaps_per_page, int)
            or original_overlaps_per_page < 1
        ):
            raise ValueError(
                "original_overlaps_per_page must be a positive integer"
            )

        self.original_overlaps_per_page = original_overlaps_per_page

        self._remote_warp = None
        self._sampled_crops = {}
        self._split_sources = {}
        self._prepared_sources = {}

        self.checks = tuple(
            check for check in self._normalize_checks(checks)
            if check != "decision" or self.split
        )

        self.decision_options = (
            {} if decision_options is None else dict(decision_options)
        )
        self._decision_run_data = None

    def _load_matching_data(self):
        data = super()._load_matching_data()

        if self._decision_run_data is not None:
            self._decision_run_data["physical"] = data

        return data

    def _regroup_split_matching_data(self, physical):
        data = super()._regroup_split_matching_data(physical)

        if self._decision_run_data is not None:
            self._decision_run_data["original"] = data

        return data

    def _calculate_matching_statistics(self, data):
        statistics = super()._calculate_matching_statistics(data)

        if self._decision_run_data is not None:
            self._decision_run_data["statistics"] = statistics

        return statistics

    @classmethod
    def _normalize_checks(cls, checks):
        if checks is None:
            return cls.DEFAULT_CHECKS

        if isinstance(checks, str):
            checks = (checks,)

        selected = tuple(dict.fromkeys(
            str(check).strip().lower()
            for check in checks
        ))

        unknown = set(selected) - cls.AVAILABLE_CHECKS

        if unknown:
            raise ValueError(
                f"Unknown QC checks: {sorted(unknown)}; "
                f"choose from {sorted(cls.AVAILABLE_CHECKS)}"
            )

        return selected

    def run(self):
        run_overlap_error_grid(self)
        run_deformation_grid(self)

        if self.split:
            if "decision" not in self.checks:
                return self._run_original_split_qc()

            self._decision_run_data = {}

            try:
                summary = self._run_original_split_qc()
                cached = self._decision_run_data

                summary["decision_qc"] = (
                    self._run_alignment_decision_qc(
                        cached["original"],
                        cached["statistics"],
                        physical=cached["physical"],
                        **self.decision_options,
                    )
                )

                return summary

            finally:
                self._decision_run_data = None

        print(
            f"\n=== {self.match_type.upper()} "
            "MATCHING QC: PRE / POST SOLVER ==="
        )

        data = self._load_matching_data()
        statistics = self._calculate_matching_statistics(data)

        decision_result = None

        if "decision" in self.checks:
            decision_result = self._run_alignment_decision_qc(
                data,
                statistics,
                physical=data,
                **self.decision_options,
            )

        pair_inputs = dict(
            pair_rows=statistics.pair_rows,
            pair_indices=statistics.pair_indices,
            valid_keys=statistics.valid_keys,
            global_points=statistics.global_points,
        )

        if "baseline" in self.checks:
            self._plot_fitting_baseline(
                **pair_inputs,
                overlaps_per_page=30,
                reference_error=None,
            )

        scale_qc_paths = None

        if "scale" in self.checks:
            scale_qc_paths = self._plot_split_scale_qc(
                **pair_inputs,
                points=data.points,
                tiles=data.tiles,
                pre_transforms=data.transforms["pre"],
                split_grids=((2, 2, 2), (4, 4, 4)),
                holdout_grid=(8, 8, 8),
                cv_folds=4,
                min_train=8,
                min_test=8,
                min_coverage=0.5,
                smoothing=0.02,
                max_rbf_points=300,
                seed=0,
                reference_error=None,
                distance_label="XML coordinate units",
            )

        deformation_paths = None

        if "deformation" in self.checks:
            deformation_paths = self._plot_deformation_qc(
                **pair_inputs
            )

        images = None
        quality_grid_paths = {}
        outlier_rows = []
        outlier_image_path = None
        mosaic_path = None
        shown = 0

        if {"mosaic", "overlaps"}.intersection(self.checks):
            images = self._build_matching_images(data, statistics)

            if "overlaps" in self.checks:
                (
                    quality_grid_paths,
                    outlier_rows,
                    outlier_image_path,
                ) = self._run_overlap_qc(
                    data,
                    statistics,
                    images,
                )

            if "mosaic" in self.checks:
                mosaic_path, shown = self._save_matching_mosaic(
                    data,
                    statistics,
                    images,
                )

        summary = self._matching_summary(
            data,
            statistics,
            images,
            scale_qc_paths=scale_qc_paths,
            quality_grid_paths=quality_grid_paths,
            outlier_rows=outlier_rows,
            outlier_image_path=outlier_image_path,
            mosaic_path=mosaic_path,
            shown=shown,
        )

        if "deformation" in self.checks:
            summary["deformation_qc_paths"] = deformation_paths

        if "decision" in self.checks:
            summary["decision_qc"] = decision_result

        return summary
    