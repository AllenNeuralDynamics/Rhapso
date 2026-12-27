from pathlib import Path
import subprocess
import yaml

from Rhapso.pipelines.ray.solver import Solver
from Rhapso.evaluation.ph_corr.run_metrics import RunMetrics
from Rhapso.util.generate_xml_from_zarr import GenerateXML

REMOTE_PYTHON = "/home/ubuntu/rhapso-py311/bin/python"
REMOTE_CONFIG_PATH = "/tmp/rhapso_alignment.yml"
CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "param/ph_corr/HCR_831990.yml"
).as_posix()

with open(CONFIG_PATH) as file:
    config = yaml.safe_load(file)

phase_correlation_cmd = (
    "bash -lc \""
    f"{REMOTE_PYTHON} - <<\\\"PY\\\"\n"
    "import yaml\n"
    "import ray\n"
    "from Rhapso.pipelines.ray.phase_correlation import PhaseCorrelation\n"
    f"with open({REMOTE_CONFIG_PATH!r}) as file:\n"
    "    cfg = yaml.safe_load(file)\n"
    "ray.init(address=\\\"auto\\\")\n"
    "phase_correlation_matching = PhaseCorrelation(\n"
    "    xml_input_path=cfg[\\\"xml_input_path\\\"],\n"
    "    n5_output_path=cfg[\\\"n5_output_path\\\"],\n"
    "    input_type=cfg[\\\"input_type\\\"],\n"
    "    image_file_prefix=cfg[\\\"image_file_prefix\\\"],\n"
    "    match_type=cfg[\\\"match_type_rigid\\\"],\n"
    "    label=cfg[\\\"phase_correlation_label\\\"],\n"
    "    method=cfg[\\\"method\\\"],\n"
    "    window=cfg[\\\"window\\\"],\n"
    "    channel_mode=cfg[\\\"channel_mode\\\"],\n"
    "    channel=cfg[\\\"channel\\\"],\n"
    "    peak_mode=cfg[\\\"peak_mode\\\"],\n"
    "    centroid_radius=cfg[\\\"centroid_radius\\\"],\n"
    "    min_peak=cfg[\\\"min_peak\\\"],\n"
    "    min_peak_ratio=cfg[\\\"min_peak_ratio\\\"],\n"
    "    exclusion_radius=cfg[\\\"exclusion_radius\\\"],\n"
    "    candidate_count=cfg[\\\"candidate_count\\\"],\n"
    "    max_shift=cfg[\\\"max_shift\\\"],\n"
    "    dsxy=cfg[\\\"dsxy\\\"],\n"
    "    dsz=cfg[\\\"dsz\\\"],\n"
    "    qc_csv_path=cfg[\\\"qc_csv_path\\\"],\n"
    "    include_diagonals=cfg[\\\"include_diagonals\\\"],\n"
    ")\n"
    "phase_correlation_matching.run()\n"
    "ray.shutdown()\n"
    "PY\n"
    "\""
)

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

generate_xml = GenerateXML(
    dataset_path=config["image_file_prefix"],
    output_xml_path=config["xml_file_path_detection"],
    channel=config["channel"],
)

prefix = (Path(__file__).resolve().parent / "config/dev").as_posix()
unified_yml = "alignment_cluster_sean.yml"

def exec_on_cluster(name, yml, cmd, cwd):
    print(f"\n=== {name} ===")
    print("$", " ".join(["ray", "exec", yml, cmd]))
    subprocess.run(["ray", "exec", yml, cmd], check=True, cwd=cwd)

print("\n=== Start cluster ===")
print("$", " ".join(["ray", "up", unified_yml, "-y"]))
subprocess.run(["ray", "up", unified_yml, "-y"], check=True, cwd=prefix)

try:
    if config.get("run_generate_xml", False):
        generate_xml.run()
    subprocess.run(
        ["ray", "rsync-up", unified_yml, CONFIG_PATH, REMOTE_CONFIG_PATH],
        check=True,
        cwd=prefix,
    )
    exec_on_cluster("Phase correlation", unified_yml, phase_correlation_cmd, prefix)
    solver_rigid.run()
    run_metrics.run_alignment_metrics()

except subprocess.CalledProcessError as e:
    print(f"Pipeline error: {e}")
    raise

finally:
    print("\n=== Tear down cluster ===")
    print("$", " ".join(["ray", "down", unified_yml, "-y"]))
    subprocess.run(["ray", "down", unified_yml, "-y"], cwd=prefix)

print("\nPipeline complete.")