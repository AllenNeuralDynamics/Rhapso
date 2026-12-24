import base64
import copy
import os
import shlex
import subprocess
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path
import fsspec
import yaml

from Rhapso.r2r.xml_prep import XMLPrep
from Rhapso.r2r.data_prep import DataPrep
from Rhapso.evaluation.matching_metrics import MatchingMetrics
from Rhapso.pipelines.ray.solver import Solver

REMOTE_PYTHON = "/home/ubuntu/rhapso-py311/bin/python"
CLUSTER_DIR = (Path(__file__).resolve().parents[1] / "pipelines/ray/aws/config/dev").as_posix()
CLUSTER_YML = "alignment_cluster_sean.yml"

class RegistrationAndAlignment:
    def __init__(self, fixed_image_multiscale_root, moving_image_multiscale_root, ip_registration_config_file):
        self.fixed_image_multiscale_root = fixed_image_multiscale_root
        self.moving_image_multiscale_root = moving_image_multiscale_root
        self.cluster_started = False

        with fsspec.open(ip_registration_config_file, "rt") as file:
            self.config = yaml.safe_load(file)

    def start_cluster(self):
        if self.cluster_started:
            return

        print("\n=== Start Ray cluster ===")
        subprocess.run(["ray", "up", CLUSTER_YML, "-y"], check=True, cwd=CLUSTER_DIR)
        self.cluster_started = True

    def stop_cluster(self):
        if not self.cluster_started:
            return

        print("\n=== Tear down Ray cluster ===")
        subprocess.run(["ray", "down", CLUSTER_YML, "-y"], cwd=CLUSTER_DIR)
        self.cluster_started = False

    def run_on_cluster(self, name, script):
        self.start_cluster()
        encoded = base64.b64encode(script.encode()).decode()
        command = f"printf %s {shlex.quote(encoded)} | base64 -d | {shlex.quote(REMOTE_PYTHON)}"
        print(f"\n=== {name} ===")
        subprocess.run(
            ["ray", "exec", CLUSTER_YML, command],
            check=True,
            cwd=CLUSTER_DIR,
        )   

    def get_param(self, parameter, stage=None):
        if stage is not None:
            stage_key = f"{parameter}_{stage}"
            if stage_key in self.config:
                return self.config[stage_key]

        if parameter in self.config:
            return self.config[parameter]
    
    def detect_interest_points(
        self,
        input_xml_path,
        image_root,
        output_xml_path,
        point_store_dir,
        image_type,
    ):
        if image_type not in {"fixed", "moving"}:
            raise ValueError(
                f"image_type must be 'fixed' or 'moving', got '{image_type}'"
            )

        image_prefix = image_root.rstrip("/").rsplit("/", 1)[0] + "/"
        point_store_dir = point_store_dir.rstrip("/") + "/"

        sigma = self.get_param("sigma", image_type)
        raw_threshold = self.get_param("raw_threshold", image_type)
        filtered_threshold = self.get_param("filtered_threshold", image_type)
        background = self.get_param("background")
        sigma_ratio = self.get_param("sigma_ratio")
        min_distance = self.get_param("min_distance")

        print(f"\n=== {image_type.capitalize()} detection parameters ===")
        print(f"Sigma:              {sigma}")
        print(f"Raw threshold:      {raw_threshold}")
        print(f"Filtered threshold: {filtered_threshold}")
        print(f"Background:         {background}")
        print(f"Sigma ratio:        {sigma_ratio}")
        print(f"Min distance:       {min_distance}")

        script = textwrap.dedent(f"""
            from Rhapso.pipelines.ray.interest_point_detection_r2r import InterestPointDetectionR2R

            detection = InterestPointDetectionR2R(
                dsxy={self.get_param("dsxy")!r},
                dsz={self.get_param("dsz")!r},
                min_intensity={self.get_param("min_intensity")!r},
                max_intensity={self.get_param("max_intensity")!r},
                sigma={sigma!r},
                raw_threshold={raw_threshold!r},
                filtered_threshold={filtered_threshold!r},
                background={background!r},
                sigma_ratio={sigma_ratio!r},
                min_distance={min_distance!r},
                file_type={self.get_param("file_type")!r},
                xml_file_path={input_xml_path!r},
                image_file_prefix={image_prefix!r},
                xml_output_file_path={output_xml_path!r},
                n5_output_file_prefix={point_store_dir!r},
                combine_distance={self.get_param("combine_distance")!r},
                chunks_per_bound={self.get_param("chunks_per_bound")!r},
                max_spots={self.get_param("max_spots")!r},
                median_filter={self.get_param("median_filter")!r},
                overlap_only={self.get_param("overlap_only")!r},
            )

            detection.run()
        """).strip()

        self.run_on_cluster(f"{image_type.capitalize()} interest-point detection", script)
        return output_xml_path

    def split_moving_dataset(self, input_xml_path, output_xml_path, point_store_path):
        target_image_size = tuple(self.config["target_image_size"])
        target_overlap = tuple(self.config["target_overlap"])
        point_store_path = point_store_path.rstrip("/")

        script = textwrap.dedent(f"""
            from Rhapso.pipelines.ray.split_dataset import SplitDataset

            split_dataset = SplitDataset(
                xml_file_path={input_xml_path!r},
                xml_output_file_path={output_xml_path!r},
                n5_path={point_store_path!r},
                point_density={self.config["point_density"]!r},
                min_points={self.config["min_points"]!r},
                max_points={self.config["max_points"]!r},
                error={self.config["error"]!r},
                exclude_radius={self.config["exclude_radius"]!r},
                target_image_size={target_image_size!r},
                target_overlap={target_overlap!r},
            )

            split_dataset.run()
        """).strip()

        self.run_on_cluster("Split moving dataset", script)

        if output_xml_path.startswith("s3://"):
            with fsspec.open(output_xml_path, "rb") as file:
                tree = ET.parse(file)
        else:
            tree = ET.parse(output_xml_path)

        root = tree.getroot()
        zgroups = root.find("./SequenceDescription/ImageLoader/ImageLoader/zgroups")
        setup_ids = root.find("./SequenceDescription/ImageLoader/SetupIds")

        if zgroups is None:
            raise ValueError("Split XML is missing the nested Zarr zgroups")

        if setup_ids is None:
            raise ValueError("Split XML is missing SetupIds")

        source_zgroups = {}

        for zgroup in zgroups.findall("zgroup"):
            setup_id = int(zgroup.get("setup"))
            timepoint = int(zgroup.get("timepoint") or zgroup.get("tp") or 0)
            source_zgroups[(timepoint, setup_id)] = copy.deepcopy(zgroup)

        definitions = [
            (int(definition.findtext("NewId")), int(definition.findtext("OldId")))
            for definition in setup_ids.findall("SetupIdDefinition")
        ]

        for zgroup in list(zgroups.findall("zgroup")):
            zgroups.remove(zgroup)

        for new_id, old_id in definitions:
            matching_sources = [
                (timepoint, source_zgroup)
                for (timepoint, setup_id), source_zgroup in source_zgroups.items()
                if setup_id == old_id
            ]

            if not matching_sources:
                raise ValueError(f"No Zarr path found for split OldId {old_id}")

            for timepoint, source_zgroup in matching_sources:
                split_zgroup = copy.deepcopy(source_zgroup)
                split_zgroup.set("setup", str(new_id))

                if "tp" in split_zgroup.attrib:
                    split_zgroup.set("tp", str(timepoint))
                else:
                    split_zgroup.set("timepoint", str(timepoint))

                zgroups.append(split_zgroup)

        ET.indent(tree, space="  ")

        if output_xml_path.startswith("s3://"):
            with fsspec.open(output_xml_path, "wb") as file:
                tree.write(file, encoding="UTF-8", xml_declaration=True)
        else:
            tree.write(output_xml_path, encoding="UTF-8", xml_declaration=True)

        return output_xml_path

    def match_interest_points(self, input_xml_path, point_store_path, stage, fixed_id):
        point_store_path = point_store_path.rstrip("/") + "/"
        param_stage = stage.replace("-", "_")

        script = textwrap.dedent(f"""
            import os
            os.environ["RAY_DEDUP_LOGS"] = "0"
                                 
            from Rhapso.pipelines.ray.interest_point_matching_r2r import InterestPointMatchingR2R                              

            matching = InterestPointMatchingR2R(
                xml_input_path={input_xml_path!r},
                n5_output_path={point_store_path!r},
                input_type={self.get_param("input_type", param_stage)!r},
                match_type={self.get_param("match_type", param_stage)!r},
                num_neighbors={self.get_param("num_neighbors", param_stage)!r},
                redundancy={self.get_param("redundancy", param_stage)!r},
                significance={self.get_param("significance", param_stage)!r},
                search_radius={self.get_param("search_radius", param_stage)!r},
                num_required_neighbors={self.get_param("num_required_neighbors", param_stage)!r},
                ransac_sample_size={self.get_param("ransac_sample_size", param_stage)!r},
                model_min_inliers={self.get_param("model_min_inliers", param_stage)!r},
                inlier_threshold={self.get_param("inlier_threshold", param_stage)!r},
                min_inlier_ratio={self.get_param("min_inlier_ratio", param_stage)!r},
                num_iterations={self.get_param("num_iterations", param_stage)!r},
                regularization_weight={self.get_param("regularization_weight_matching", param_stage)!r},
                image_file_prefix={self.moving_image_multiscale_root!r},
                fixed_id={fixed_id!r},
            )

            matching.run()
        """).strip()

        self.run_on_cluster(
            f"{stage.replace('-', ' ').title()} matching",
            script,
        )

        if stage in {"rigid", "affine"}:
            qc_script = textwrap.dedent(f"""
                import ray
                from Rhapso.evaluation.matching_qc_r2r import MatchingQCR2R

                ray.init(address="auto", ignore_reinit_error=True)

                MatchingQCR2R(
                    pre_xml_path={input_xml_path!r},
                    post_xml_path=None,
                    alignment_base={point_store_path!r},
                    match_type={stage!r},
                    fixed_root={self.fixed_image_multiscale_root!r},
                    moving_root={self.moving_image_multiscale_root!r},
                    fixed_setup_id={fixed_id!r},
                    metric_downsample_xyz=(4.0, 4.0, 1.0),
                    image_level=4,
                    downsample_xyz=(16.0, 16.0, 16.0),
                    tile_size=256,
                    slab_depth=32,
                    max_pending_tasks=32,
                    output_path={os.path.join(os.path.dirname(input_xml_path), "metrics", "matching_r2r", stage)!r},
                ).run()
            """).strip()

            self.run_on_cluster(
                f"{stage.title()} matching QC before solver",
                qc_script,
            )

    def solve_interest_points(self, input_xml_path, fixed_setup_id, output_dir, point_store_path, stage):
        point_store_path = point_store_path.rstrip("/") + "/"
        registered_xml_path = os.path.join(output_dir, f"{stage}.registered.xml")
        metrics_output_path = os.path.join(output_dir, "metrics", f"{stage}.metrics.json")
        param_stage = stage.replace("-", "_")

        if not metrics_output_path.startswith("s3://"):
            os.makedirs(os.path.dirname(metrics_output_path), exist_ok=True)

        solver = Solver(
            xml_file_path_output=registered_xml_path,
            n5_input_path=point_store_path,
            xml_file_path=input_xml_path,
            run_type=self.get_param("run_type_solver", param_stage),
            relative_threshold=self.get_param("relative_threshold", param_stage),
            absolute_threshold=self.get_param("absolute_threshold", param_stage),
            max_cleanup_rounds=self.get_param("max_cleanup_rounds", param_stage),
            min_matches=self.get_param("min_matches", param_stage),
            damp=self.get_param("damp", param_stage),
            regularization_weight=self.get_param("regularization_weight_solver", param_stage),
            max_iterations=self.get_param("max_iterations", param_stage),
            max_allowed_error=self.get_param("max_allowed_error", param_stage),
            max_plateauwidth=self.get_param("max_plateauwidth", param_stage),
            metrics_output_path=metrics_output_path,
            fixed_tile=f"timepoint: 0, setup: {fixed_setup_id}",
        )

        print(f"\n=== {stage.replace('_', ' ').title()} solver ===")
        solver.run()

        config = self.config

        if stage == "rigid":
            metrics_affine = MatchingMetrics(
                pre_xml_path=config["pre_xml_path_rigid"],
                post_xml_path=config["post_xml_path_rigid"],
                alignment_base=config["r2r_alignment_base"],
                downsample_xyz=config["downsample_xyz"],
                match_type="rigid",
                solver_history_path=config.get("solver_history_path_rigid"),
            )
            metrics_affine.run()
        
        elif stage  == "affine":
            metrics_affine = MatchingMetrics(
                pre_xml_path=config["pre_xml_path_affine"],
                post_xml_path=config["post_xml_path_affine"],
                alignment_base=config["r2r_alignment_base"],
                downsample_xyz=config["downsample_xyz"],
                match_type="affine",
                solver_history_path=config.get("solver_history_path_affine"),
            )
            metrics_affine.run() 

        else:
            metrics_affine = MatchingMetrics(
                pre_xml_path=config["pre_xml_path_split_affine"],
                post_xml_path=config["post_xml_path_split_affine"],
                split_xml_path=config["split_xml_path_split_affine"],
                alignment_base=config["r2r_alignment_base"],
                downsample_xyz=config["downsample_xyz"],
                match_type="split-affine",
                solver_history_path=config.get("solver_history_path_split_affine"),
            )
            metrics_affine.run()
        
        if stage in {"rigid", "affine"}:
            qc_script = textwrap.dedent(f"""
                import ray
                from Rhapso.evaluation.matching_qc_r2r import MatchingQCR2R

                ray.init(address="auto", ignore_reinit_error=True)

                MatchingQCR2R(
                    pre_xml_path={input_xml_path!r},
                    post_xml_path={registered_xml_path!r},
                    alignment_base={point_store_path!r},
                    match_type={stage!r},
                    fixed_root={self.fixed_image_multiscale_root!r},
                    moving_root={self.moving_image_multiscale_root!r},
                    fixed_setup_id={fixed_setup_id!r},
                    metric_downsample_xyz=(4.0, 4.0, 1.0),
                    image_level=4,
                    downsample_xyz=(16.0, 16.0, 16.0),
                    tile_size=256,
                    slab_depth=32,
                    max_pending_tasks=32,
                    output_path={os.path.join(os.path.dirname(input_xml_path), "metrics", "matching_r2r", stage)!r},
                ).run()
            """).strip()

            self.run_on_cluster(
                f"{stage.title()} matching QC after solver",
                qc_script,
            )
            
        return registered_xml_path
    
    def run_detection_qc(
        self,
        detected_xml,
        point_store_path,
        output_dir,
        fixed_id,
    ):
        output_path = os.path.join(
            output_dir,
            "metrics",
            "detection.png",
        )

        script = textwrap.dedent(f"""
            import ray
            from Rhapso.evaluation.detection_qc_r2r import DetectionQCR2R

            ray.init(address="auto", ignore_reinit_error=True)

            DetectionQCR2R(
                fixed_root={self.fixed_image_multiscale_root!r},
                moving_root={self.moving_image_multiscale_root!r},
                detected_xml={detected_xml!r},
                alignment_base={point_store_path!r},
                downsample_xyz={self.config.get("downsample_xyz", [8.0, 8.0, 8.0])!r},
                output_path={output_path!r},
                fixed_id={fixed_id!r},
            ).run()
        """).strip()

        self.run_on_cluster(
            "Detection QC before matching",
            script,
        )

    def align_interest_points(self, input_xml_path, fixed_setup_id, output_dir, point_store_path, stage):
        self.match_interest_points(input_xml_path, point_store_path, stage, fixed_setup_id)
        return self.solve_interest_points(input_xml_path, fixed_setup_id, output_dir, point_store_path, stage)

    def run_alignment_pipeline(self, fixed_root, moving_root, fixed_detected_xml, moving_detected_xml, fixed_points, 
                               moving_points, combined_points, output_dir, fixed_id):
        xml_prep = XMLPrep(fixed_root, moving_root)
        data_prep = DataPrep()

        combined_xml = xml_prep.combine_detected_xmls(
            moving_detected_xml, fixed_detected_xml, os.path.join(output_dir, "combined.detected.xml")
        )

        data_prep.combine_interest_point_stores(moving_points, fixed_points, combined_points)

        self.run_detection_qc(
            detected_xml=combined_xml,
            point_store_path=combined_points,
            output_dir=output_dir,
            fixed_id=fixed_id,
        )

        affine_xml = self.align_interest_points(combined_xml, fixed_id, output_dir, combined_points, "affine")

        moving_affine_xml = xml_prep.extract_setup(
            affine_xml, os.path.join(output_dir, "moving.rigid.registered.xml"), 0
        )

        moving_split_xml = os.path.join(output_dir, "moving.split.only.xml")
        moving_split_xml = self.split_moving_dataset(moving_affine_xml, moving_split_xml, combined_points)

        split_xml = xml_prep.add_setup_from_xml(
            moving_split_xml, affine_xml, fixed_id, os.path.join(output_dir, "moving.split.dataset.xml")
        )

        moving_ids = xml_prep.get_split_ids(split_xml)

        if not moving_ids:
            raise RuntimeError("No moving tiles remain after split filtering")

        self.match_interest_points(split_xml, combined_points, "split-affine", fixed_id)

        return split_xml, moving_ids
        