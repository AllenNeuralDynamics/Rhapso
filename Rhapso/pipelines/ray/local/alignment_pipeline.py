from Rhapso.pipelines.ray.interest_point_detection import InterestPointDetection
from Rhapso.pipelines.ray.interest_point_matching import InterestPointMatching
from Rhapso.pipelines.ray.phase_correlation_matching import PhaseCorrelationMatching
from Rhapso.pipelines.ray.solver import Solver
from Rhapso.pipelines.ray.split_dataset import SplitDataset
from Rhapso.evaluation.matching_metrics import MatchingMetrics
import yaml
import ray

# Initialize Ray
ray.init()

# Point to param file
PARAM_FILE_PATH = "Rhapso/pipelines/ray/param/alignment/exaSPIM_794495.yml"

# Load param file
with open(PARAM_FILE_PATH, "r") as file:
    config = yaml.safe_load(file)

# -- INITIALIZE EACH COMPONENT --

# INTEREST POINT DETECTION
interest_point_detection = InterestPointDetection(
    dsxy=config['dsxy'],
    dsz=config['dsz'],
    min_intensity=config['min_intensity'],
    max_intensity=config['max_intensity'],
    sigma=config['sigma'],
    threshold=config['threshold'],
    file_type=config['file_type'],
    xml_file_path=config['xml_file_path_detection'],
    image_file_prefix=config['image_file_prefix'],
    xml_output_file_path=config['xml_output_file_path'],
    n5_output_file_prefix=config['n5_output_file_prefix'],
    combine_distance=config['combine_distance'],
    chunks_per_bound=config['chunks_per_bound'],
    run_type=config['run_type'],
    max_spots=config['max_spots'],
    median_filter=config['median_filter'],
    overlap_only=config['overlap_only']
) 

# INTEREST POINT MATCHING RIGID
interest_point_matching_rigid = InterestPointMatching(
    xml_input_path=config['xml_file_path_matching_rigid'],
    n5_output_path=config['n5_matching_output_path'],
    input_type = config['input_type'],
    match_type=config['match_type_rigid'],
    num_neighbors=config['num_neighbors_rigid'],
    redundancy=config['redundancy_rigid'],
    significance=config['significance_rigid'],
    search_radius=config['search_radius_rigid'],
    num_required_neighbors=config['num_required_neighbors_rigid'],
    ransac_sample_size=config['ransac_sample_size_rigid'],
    model_min_inliers=config['model_min_inliers_rigid'],
    inlier_threshold=config['inlier_threshold_rigid'],
    min_inlier_ratio=config['min_inlier_ratio_rigid'],
    num_iterations=config['num_iterations_rigid'],
    regularization_weight=config['regularization_weight_matching_rigid'],
    image_file_prefix=config['image_file_prefix'],
)             

# INTEREST POINT MATCHING AFFINE
interest_point_matching_affine = InterestPointMatching(
    xml_input_path=config['xml_file_path_matching_affine'],
    n5_output_path=config['n5_matching_output_path'],
    input_type = config['input_type'],
    match_type=config['match_type_affine'],
    num_neighbors=config['num_neighbors_affine'],
    redundancy=config['redundancy_affine'],
    significance=config['significance_affine'],
    search_radius=config['search_radius_affine'],
    num_required_neighbors=config['num_required_neighbors_affine'],
    ransac_sample_size=config['ransac_sample_size_affine'],
    model_min_inliers=config['model_min_inliers_affine'],
    inlier_threshold=config['inlier_threshold_affine'],
    min_inlier_ratio=config['min_inlier_ratio_affine'],
    num_iterations=config['num_iterations_affine'],
    regularization_weight=config['regularization_weight_matching_affine'],
    image_file_prefix=config['image_file_prefix'],
)

# INTEREST POINT MATCHING SPLIT AFFINE
interest_point_matching_split_affine = InterestPointMatching(
    xml_input_path=config['xml_file_path_matching_split_affine'],
    n5_output_path=config['n5_matching_output_path'],
    input_type = config['input_type'],
    match_type=config['match_type_split_affine'],
    num_neighbors=config['num_neighbors_split_affine'],
    redundancy=config['redundancy_split_affine'],
    significance=config['significance_split_affine'],
    search_radius=config['search_radius_split_affine'],
    num_required_neighbors=config['num_required_neighbors_split_affine'],
    ransac_sample_size=config['ransac_sample_size_split_affine'],
    model_min_inliers=config['model_min_inliers_split_affine'],
    inlier_threshold=config['inlier_threshold_split_affine'],
    min_inlier_ratio=config['min_inlier_ratio_split_affine'],
    num_iterations=config['num_iterations_split_affine'],
    regularization_weight=config['regularization_weight_matching_split_affine'],
    image_file_prefix=config['image_file_prefix'],
)

# SOLVER RIGID
solver_rigid = Solver(
    xml_file_path_output=config["xml_file_path_output_rigid"],
    n5_input_path=config["n5_input_path"],
    xml_file_path=config["xml_file_path_solver_rigid"],
    run_type=config["run_type_solver_rigid"],
    relative_threshold=config["relative_threshold_rigid"],
    absolute_threshold=config["absolute_threshold_rigid"],
    max_cleanup_rounds=config["max_cleanup_rounds_rigid"],
    min_matches=config["min_matches"],
    damp=config["damp"],
    regularization_weight=config["regularization_weight_solver_rigid"],
    max_iterations=config["max_iterations"],
    max_allowed_error=config["max_allowed_error"],
    max_plateauwidth=config["max_plateauwidth"],
    metrics_output_path=config["metrics_output_path_rigid"],
    fixed_tile=config["fixed_tile_rigid"],
)

# SOLVER AFFINE
solver_affine = Solver(
    xml_file_path_output=config["xml_file_path_output_affine"],
    n5_input_path=config["n5_input_path"],
    xml_file_path=config["xml_file_path_solver_affine"],
    run_type=config["run_type_solver_affine"],
    relative_threshold=config["relative_threshold_affine"],
    absolute_threshold=config["absolute_threshold_affine"],
    max_cleanup_rounds=config["max_cleanup_rounds_affine"],
    min_matches=config["min_matches"],
    damp=config["damp"],
    regularization_weight=config["regularization_weight_solver_affine"],
    max_iterations=config["max_iterations"],
    max_allowed_error=config["max_allowed_error"],
    max_plateauwidth=config["max_plateauwidth"],
    metrics_output_path=config["metrics_output_path_affine"],
    fixed_tile=config["fixed_tile_affine"],
)

# SOLVER SPLIT AFFINE
solver_split_affine = Solver(
    xml_file_path_output=config["xml_file_path_output_split_affine"],
    n5_input_path=config["n5_input_path"],
    xml_file_path=config["xml_file_path_solver_split_affine"],
    run_type=config["run_type_solver_split_affine"],
    relative_threshold=config["relative_threshold_split_affine"],
    absolute_threshold=config["absolute_threshold_split_affine"],
    max_cleanup_rounds=config["max_cleanup_rounds_split_affine"],
    min_matches=config["min_matches"],
    damp=config["damp"],
    regularization_weight=config["regularization_weight_solver_split_affine"],
    max_iterations=config["max_iterations"],
    max_allowed_error=config["max_allowed_error"],
    max_plateauwidth=config["max_plateauwidth"],
    metrics_output_path=config["metrics_output_path_split_affine"],
    fixed_tile=config["fixed_tile_split_affine"],
)

# SPLIT DATASETS
split_dataset = SplitDataset(
    xml_file_path=config['xml_file_path_split'],
    xml_output_file_path=config['xml_output_file_path_split'],
    n5_path=config['n5_path_split'],
    point_density=config['point_density'],
    min_points=config['min_points'],
    max_points=config['max_points'],
    error=config['error'],
    exclude_radius=config['exclude_radius'], 
    target_image_size=config['target_image_size'],
    target_overlap=config['target_overlap'],
)

metrics_rigid = MatchingMetrics(
    pre_xml_path=config["pre_xml_path_rigid"],
    post_xml_path=config["post_xml_path_rigid"],
    alignment_base=config["alignment_base"],
    downsample_xyz=config["downsample_xyz"],
    match_type=config["match_type_rigid"],
    solver_history_path=config["solver_history_path_rigid"],
)

metrics_affine = MatchingMetrics(
    pre_xml_path=config["pre_xml_path_affine"],
    post_xml_path=config["post_xml_path_affine"],
    alignment_base=config["alignment_base"],
    downsample_xyz=config["downsample_xyz"],
    match_type=config["match_type_affine"],
    solver_history_path=config["solver_history_path_affine"],
)

metrics_split_affine = MatchingMetrics(
    pre_xml_path=config["pre_xml_path_split_affine"],
    post_xml_path=config["post_xml_path_split_affine"],
    alignment_base=config["alignment_base"],
    downsample_xyz=config["downsample_xyz"],
    match_type=config["match_type_split_affine"],
    split_xml_path=config["split_xml_path_split_affine"],
    solver_history_path=config["solver_history_path_split_affine"],
)

# PHASE CORRELATION MATCHING
# An alternative to interest point detection + matching for data with no localisable
# features. It measures a displacement per overlap by FFT and writes the results as
# ordinary correspondences, so the solver stages below are unchanged. Enable it with
# use_phase_correlation: true in the param file.
phase_correlation_matching = PhaseCorrelationMatching(
    xml_input_path=config["xml_file_path_matching_rigid"],
    n5_output_path=config["n5_matching_output_path"],
    input_type=config["file_type"],
    image_file_prefix=config["image_file_prefix"],
    match_type=config["match_type_rigid"],
    label=config.get("phase_correlation_label", "phasecorr"),
    method=config.get("pc_method", "phase"),
    window=config.get("pc_window", True),
    channel_mode=config.get("pc_channel_mode", "single"),
    channel=config.get("pc_channel", 0),
    cutout_mode=config.get("pc_cutout_mode", "grid"),
    cutout_size=config.get("pc_cutout_size", [128, 128, 64]),
    grid_counts=config.get("pc_grid_counts", [3, 3, 2]),
    max_cutout=config.get("pc_max_cutout", [512, 512, 256]),
    edge_margin=config.get("pc_edge_margin", [0, 0, 0]),
    peak_mode=config.get("pc_peak_mode", "centroid"),
    centroid_radius=config.get("pc_centroid_radius", 2),
    min_peak=config.get("pc_min_peak", 0.15),
    min_peak_ratio=config.get("pc_min_peak_ratio", 1.25),
    exclusion_radius=config.get("pc_exclusion_radius", 3),
    candidate_count=config.get("pc_candidate_count", 5),
    max_shift=config.get("pc_max_shift", [64, 64, 32]),
    dsxy=config.get("pc_dsxy", 1),
    dsz=config.get("pc_dsz", 1),
    min_matches_per_pair=config.get("pc_min_matches_per_pair", 1),
    qc_csv_path=config.get("pc_qc_csv_path"),
)

# Pipeline Entry
print("-----STARTING ALIGNMENT PIPELINE------")
if config.get("use_phase_correlation", False):
    print("-----STARTING PHASE CORRELATION-----")
    phase_correlation_matching.run()
else:
    interest_point_detection.run()

print("-----STARTING RIGID-----")

if not config.get("use_phase_correlation", False):
    interest_point_matching_rigid.run()
solver_rigid.run()
metrics_rigid.run()
print("-----STARTING AFFINE-----")
interest_point_matching_affine.run()
solver_affine.run()
metrics_affine.run()
print("-----STARTING SPLIT AFFINE-----")
split_dataset.run()
interest_point_matching_split_affine.run()
solver_split_affine.run()
metrics_split_affine.run()
print("-----ALIGNMENT PIPELINE DONE------")
