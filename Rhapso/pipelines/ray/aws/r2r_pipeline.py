import yaml

from Rhapso.pipelines.ray.r2r import R2R
from Rhapso.r2r.registration_and_alignment import (
    CLUSTER_DIR,
    CLUSTER_YML,
    REMOTE_PYTHON,
    RegistrationAndAlignment,
)

PARAM_FILE_PATH = "Rhapso/pipelines/ray/param/r2r/HCR_831990-s5.yml"

def main(param_file_path=PARAM_FILE_PATH):
    with open(param_file_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    missing_roots = [name for name in ("fixed_root", "moving_root") if not config.get(name)]
    if missing_roots:
        raise ValueError("Set these input paths in the YAML: " + ", ".join(missing_roots))

    registration = RegistrationAndAlignment(
        fixed_image_multiscale_root=config["fixed_root"],
        moving_image_multiscale_root=config["moving_root"],

        # Interest point detection
        file_type=config["file_type"],
        dsxy=config["dsxy"],
        dsz=config["dsz"],
        sigma=config["sigma"],
        raw_threshold_fixed=config["raw_threshold_fixed"],
        filtered_threshold_fixed=config["filtered_threshold_fixed"],
        raw_threshold_moving=config["raw_threshold_moving"],
        filtered_threshold_moving=config["filtered_threshold_moving"],
        background=config["background"],
        sigma_ratio=config["sigma_ratio"],
        min_distance=config["min_distance"],
        min_intensity=config["min_intensity"],
        max_intensity=config["max_intensity"],
        median_filter=config["median_filter"],
        combine_distance=config["combine_distance"],
        chunks_per_bound=config["chunks_per_bound"],
        max_spots=config["max_spots"],
        overlap_only=config["overlap_only"],

        # Shared matching parameters
        input_type=config["input_type"],
        num_iterations=config["num_iterations"],

        # Affine matching
        match_type_affine=config["match_type_affine"],
        num_neighbors_affine=config["num_neighbors_affine"],
        redundancy_affine=config["redundancy_affine"],
        significance_affine=config["significance_affine"],
        search_radius_affine=config["search_radius_affine"],
        num_required_neighbors_affine=config["num_required_neighbors_affine"],
        ransac_sample_size_affine=config["ransac_sample_size_affine"],
        model_min_inliers_affine=config["model_min_inliers_affine"],
        inlier_threshold_affine=config["inlier_threshold_affine"],
        min_inlier_ratio_affine=config["min_inlier_ratio_affine"],
        regularization_weight_matching_affine=config["regularization_weight_matching_affine"],

        # Split-affine matching
        match_type_split_affine=config["match_type_split_affine"],
        num_neighbors_split_affine=config["num_neighbors_split_affine"],
        redundancy_split_affine=config["redundancy_split_affine"],
        significance_split_affine=config["significance_split_affine"],
        search_radius_split_affine=config["search_radius_split_affine"],
        num_required_neighbors_split_affine=config["num_required_neighbors_split_affine"],
        ransac_sample_size_split_affine=config["ransac_sample_size_split_affine"],
        model_min_inliers_split_affine=config["model_min_inliers_split_affine"],
        inlier_threshold_split_affine=config["inlier_threshold_split_affine"],
        min_inlier_ratio_split_affine=config["min_inlier_ratio_split_affine"],
        regularization_weight_matching_split_affine=config["regularization_weight_matching_split_affine"],

        # Shared solver parameters
        damp=config["damp"],
        max_iterations=config["max_iterations"],
        max_allowed_error=config["max_allowed_error"],
        max_plateauwidth=config["max_plateauwidth"],
        min_matches=config["min_matches"],

        # Affine solver
        run_type_solver_affine=config["run_type_solver_affine"],
        relative_threshold_affine=config["relative_threshold_affine"],
        absolute_threshold_affine=config["absolute_threshold_affine"],
        max_cleanup_rounds_affine=config["max_cleanup_rounds_affine"],
        regularization_weight_solver_affine=config["regularization_weight_solver_affine"],

        # Split dataset
        n5_path_split=config["n5_path_split"],
        point_density=config["point_density"],
        min_points=config["min_points"],
        max_points=config["max_points"],
        error=config["error"],
        exclude_radius=config["exclude_radius"],
        target_image_size=config["target_image_size"],
        target_overlap=config["target_overlap"],

        # Metrics
        downsample_xyz=config["downsample_xyz"],
        r2r_registration_base=config["r2r_registration_base"],
        r2r_alignment_base=config["r2r_alignment_base"],
        pre_xml_path_affine=config["pre_xml_path_affine"],
        post_xml_path_affine=config["post_xml_path_affine"],
        pre_xml_path_split_affine=config["pre_xml_path_split_affine"],
        post_xml_path_split_affine=config["post_xml_path_split_affine"],
        split_xml_path_split_affine=config["split_xml_path_split_affine"],

        # Optional stage overrides, rigid parameters, and solver histories
        sigma_fixed=config.get("sigma_fixed"),
        sigma_moving=config.get("sigma_moving"),
        num_iterations_rigid=config.get("num_iterations_rigid"),
        num_iterations_affine=config.get("num_iterations_affine"),
        num_iterations_split_affine=config.get("num_iterations_split_affine"),
        match_type_rigid=config.get("match_type_rigid"),
        num_neighbors_rigid=config.get("num_neighbors_rigid"),
        redundancy_rigid=config.get("redundancy_rigid"),
        significance_rigid=config.get("significance_rigid"),
        search_radius_rigid=config.get("search_radius_rigid"),
        num_required_neighbors_rigid=config.get("num_required_neighbors_rigid"),
        ransac_sample_size_rigid=config.get("ransac_sample_size_rigid"),
        model_min_inliers_rigid=config.get("model_min_inliers_rigid"),
        inlier_threshold_rigid=config.get("inlier_threshold_rigid"),
        min_inlier_ratio_rigid=config.get("min_inlier_ratio_rigid"),
        regularization_weight_matching_rigid=config.get("regularization_weight_matching_rigid"),
        run_type_solver_rigid=config.get("run_type_solver_rigid"),
        relative_threshold_rigid=config.get("relative_threshold_rigid"),
        absolute_threshold_rigid=config.get("absolute_threshold_rigid"),
        max_cleanup_rounds_rigid=config.get("max_cleanup_rounds_rigid"),
        regularization_weight_solver_rigid=config.get("regularization_weight_solver_rigid"),
        run_type_solver_split_affine=config.get("run_type_solver_split_affine"),
        relative_threshold_split_affine=config.get("relative_threshold_split_affine"),
        absolute_threshold_split_affine=config.get("absolute_threshold_split_affine"),
        max_cleanup_rounds_split_affine=config.get("max_cleanup_rounds_split_affine"),
        regularization_weight_solver_split_affine=config.get("regularization_weight_solver_split_affine"),
        pre_xml_path_rigid=config.get("pre_xml_path_rigid"),
        post_xml_path_rigid=config.get("post_xml_path_rigid"),
        solver_history_path_rigid=config.get("solver_history_path_rigid"),
        solver_history_path_affine=config.get("solver_history_path_affine"),
        solver_history_path_split_affine=config.get("solver_history_path_split_affine"),

        # QC settings; defaults match the supplied implementation
        matching_qc_metric_downsample_xyz=config.get("matching_qc_metric_downsample_xyz", (4.0, 4.0, 1.0)),
        matching_qc_image_level=config.get("matching_qc_image_level", 4),
        matching_qc_downsample_xyz=config.get("matching_qc_downsample_xyz", (16.0, 16.0, 16.0)),
        matching_qc_tile_size=config.get("matching_qc_tile_size", 256),
        matching_qc_slab_depth=config.get("matching_qc_slab_depth", 32),
        matching_qc_max_pending_tasks=config.get("matching_qc_max_pending_tasks", 32),

        # Cluster configuration
        remote_python=config.get("remote_python", REMOTE_PYTHON),
        cluster_dir=config.get("cluster_dir", CLUSTER_DIR),
        cluster_yml=config.get("cluster_yml", CLUSTER_YML),
    )

    pipeline = R2R(
        fixed_root=config["fixed_root"],
        moving_root=config["moving_root"],
        output_dir=config["output_dir"],
        registration=registration,
        block_shape_zyx=tuple(config["block_shape_zyx"]),
        field_level=config["field_level"],
        output_level=config["output_level"],
        fixed_setup_id=config.get("fixed_setup_id", 1_000_000),
        post_prewarp_qc_downsample_xyz=config.get("post_prewarp_qc_downsample_xyz", (8, 8, 8)),
    )

    return pipeline.run()


if __name__ == "__main__":
    main()
