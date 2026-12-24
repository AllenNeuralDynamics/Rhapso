import os

from Rhapso.r2r.xml_prep import XMLPrep
from Rhapso.r2r.registration_and_alignment import RegistrationAndAlignment
from Rhapso.r2r.create_displacement_field import CreateDisplacementField
from Rhapso.r2r.prewarp_moving_inputs import PrewarpMovingInputs
from Rhapso.evaluation.r2r.post_prewarp_qc import PostPrewarpQC

class R2R:
    def __init__(self, fixed_root, moving_root, output_dir, alignment_config, 
                 block_shape_zyx, field_level, output_level):
        self.fixed_root = fixed_root
        self.moving_root = moving_root
        self.output_dir = output_dir
        self.alignment_config = alignment_config
        self.block_shape_zyx = block_shape_zyx
        self.field_level = field_level
        self.output_level = output_level

    def r2r(self):
        xml_prep = XMLPrep(self.fixed_root, self.moving_root)
        registration = RegistrationAndAlignment(self.fixed_root, self.moving_root, self.alignment_config)

        registration_dir = os.path.join(self.output_dir, "registration")
        final_dir = os.path.join(self.output_dir, "final")

        if not registration_dir.startswith("s3://"):
            os.makedirs(registration_dir, exist_ok=True)

        try:
            fixed_xml = xml_prep.create_dataset_xml(self.fixed_root, "fixed.dataset.xml", registration_dir)
            moving_xml = xml_prep.create_dataset_xml(self.moving_root, "moving.dataset.xml", registration_dir)

            moving_ids = xml_prep.get_setup_ids(moving_xml)

            if not moving_ids:
                raise RuntimeError("No moving setup found")

            fixed_id = 1_000_000
            xml_prep.renumber_fixed_setup(fixed_xml, fixed_id)

            fixed_points = os.path.join(registration_dir, "fixed_interestpoints")
            moving_points = os.path.join(registration_dir, "moving_interestpoints")
            combined_points = os.path.join(registration_dir, "interestpoints")

            fixed_detected_xml = registration.detect_interest_points(
                fixed_xml, self.fixed_root, os.path.join(registration_dir, "fixed.detected.xml"), fixed_points, "fixed"
            )

            moving_detected_xml = registration.detect_interest_points(
                moving_xml, self.moving_root, os.path.join(registration_dir, "moving.detected.xml"), moving_points, "moving"
            )

            fixed_points = os.path.join(registration_dir, "fixed_interestpoints")
            moving_points = os.path.join(registration_dir, "moving_interestpoints")
            combined_points = os.path.join(registration_dir, "interestpoints")

            fixed_detected_xml = os.path.join(registration_dir, "fixed.detected.xml")
            moving_detected_xml = os.path.join(registration_dir, "moving.detected.xml")

            xml_prep.normalize_calibration(fixed_detected_xml, moving_detected_xml)

            split_xml, split_moving_ids = registration.run_alignment_pipeline(
                self.fixed_root, self.moving_root, fixed_detected_xml, moving_detected_xml, fixed_points, moving_points, 
                combined_points,registration_dir, fixed_id
            )

            field_path = os.path.join(registration_dir, "displacement_field.zarr")
            landmark_path = os.path.join(final_dir, "landmarks.zarr")

            CreateDisplacementField(
                self.fixed_root, self.moving_root, combined_points, split_xml, field_path, self.field_level,
                fixed_id, self.block_shape_zyx, split_moving_ids
            ).run(landmark_path, self.output_level)

            final_moving_root = PrewarpMovingInputs(self.fixed_root, self.moving_root, [field_path], final_dir, 
                                                    self.block_shape_zyx, self.output_level).run()
            
            PostPrewarpQC(
                fixed_root=self.fixed_root,
                warped_moving_root=final_moving_root,
                landmark_path=landmark_path,
                output_dir=final_dir,
                downsample_xyz=(8, 8, 8),
            ).run()

            return final_moving_root, [field_path]

        finally:
            registration.stop_cluster()

    def run(self):
        return self.r2r()
