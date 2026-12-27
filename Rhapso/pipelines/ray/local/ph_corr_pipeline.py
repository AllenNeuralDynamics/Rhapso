import yaml
import ray

from Rhapso.pipelines.ray.phase_correlation import PhaseCorrelation
from Rhapso.pipelines.ray.solver import Solver
from Rhapso.evaluation.ph_corr.run_metrics import RunMetrics
from Rhapso.util.generate_xml_from_zarr import GenerateXML

# Initialize Ray
ray.init()

# Point to param file
PARAM_FILE_PATH = "Rhapso/pipelines/ray/param/ph_corr/HCR_831990.yml"

# Load param file
with open(PARAM_FILE_PATH, "r") as file:
    config = yaml.safe_load(file)

# -- INITIALIZE EACH COMPONENT --

# GENERATE INPUT XML
generate_xml = GenerateXML(
    dataset_path=config["image_file_prefix"],
    output_xml_path=config["xml_file_path_detection"],
    channel=config["channel"],
)

# PHASE CORRELATION MATCHING
phase_correlation_matching = PhaseCorrelation(
    xml_input_path=config["xml_input_path"],
    n5_output_path=config["n5_output_path"],
    input_type=config["input_type"],
    image_file_prefix=config["image_file_prefix"],
    match_type=config["match_type_rigid"],
    label=config["phase_correlation_label"],
    method=config["method"],
    window=config["window"],
    channel_mode=config["channel_mode"],
    channel=config["channel"],
    peak_mode=config["peak_mode"],
    centroid_radius=config["centroid_radius"],
    min_peak=config["min_peak"],
    min_peak_ratio=config["min_peak_ratio"],
    exclusion_radius=config["exclusion_radius"],
    candidate_count=config["candidate_count"],
    max_shift=config["max_shift"],
    dsxy=config["dsxy"],
    dsz=config["dsz"],
    qc_csv_path=config["qc_csv_path"],
    include_diagonals=config["include_diagonals"],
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

run_metrics = RunMetrics(
    solver_metrics_path=config["solver_history_path_rigid"],
    xml_path=config["post_xml_path_rigid"],
    output_path=config["alignment_base"].rstrip("/") + "/qc/rigid",
)

print("-----STARTING PHASE CORRELATION-----")
if config.get("run_generate_xml", False):
    generate_xml.run()
phase_correlation_matching.run()
solver_rigid.run()
run_metrics.run_alignment_metrics()
