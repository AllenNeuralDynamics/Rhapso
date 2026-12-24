import zarr
import fsspec
import s3fs
import os
import copy
import xml.etree.ElementTree as ET

class XMLPrep():
    def __init__(self, fixed_image_multiscale_root, moving_image_multiscale_root):
        self.fixed_image_multiscale_root = fixed_image_multiscale_root
        self.moving_image_multiscale_root = moving_image_multiscale_root
    
    def add_setup_from_xml(self, target_xml_path, source_xml_path, setup_id, output_xml_path):
        if target_xml_path.startswith("s3://"):
            with fsspec.open(target_xml_path, "rb") as file:
                target_tree = ET.parse(file)
        else:
            target_tree = ET.parse(target_xml_path)

        if source_xml_path.startswith("s3://"):
            with fsspec.open(source_xml_path, "rb") as file:
                source_root = ET.parse(file).getroot()
        else:
            source_root = ET.parse(source_xml_path).getroot()

        target_root = target_tree.getroot()
        setup_id = str(setup_id)

        source_view_setup = next(
            (
                view_setup
                for view_setup in source_root.findall("./SequenceDescription/ViewSetups/ViewSetup")
                if view_setup.findtext("id") == setup_id
            ),
            None,
        )

        if source_view_setup is None:
            raise ValueError(f"Setup {setup_id} is missing from {source_xml_path}")

        target_view_setups = target_root.find("./SequenceDescription/ViewSetups")
        existing_setup_ids = {
            view_setup.findtext("id")
            for view_setup in target_view_setups.findall("ViewSetup")
        }

        if setup_id in existing_setup_ids:
            raise ValueError(f"Setup ID {setup_id} already exists in {target_xml_path}")

        insert_index = next(
            (i for i, child in enumerate(target_view_setups) if child.tag == "Attributes"),
            len(target_view_setups),
        )
        target_view_setups.insert(insert_index, copy.deepcopy(source_view_setup))

        nested_view_setups = target_root.find("./SequenceDescription/ImageLoader/SequenceDescription/ViewSetups")

        if nested_view_setups is None:
            raise ValueError("Split XML is missing the nested ViewSetups")

        nested_insert_index = next(
            (i for i, child in enumerate(nested_view_setups) if child.tag == "Attributes"),
            len(nested_view_setups),
        )
        nested_view_setups.insert(nested_insert_index, copy.deepcopy(source_view_setup))

        setup_ids = target_root.find("./SequenceDescription/ImageLoader/SetupIds")

        if setup_ids is None:
            raise ValueError("Split XML is missing SetupIds")

        definition = ET.SubElement(setup_ids, "SetupIdDefinition")
        ET.SubElement(definition, "NewId").text = setup_id
        ET.SubElement(definition, "OldId").text = setup_id
        ET.SubElement(definition, "min").text = "0 0 0"
        ET.SubElement(definition, "max").text = source_view_setup.findtext("size")

        source_registration = next(
            (
                registration
                for registration in source_root.findall("./ViewRegistrations/ViewRegistration")
                if registration.get("setup") == setup_id
            ),
            None,
        )

        if source_registration is None:
            raise ValueError(f"Registration for setup {setup_id} is missing from {source_xml_path}")

        target_root.find("./ViewRegistrations").append(copy.deepcopy(source_registration))

        target_interest_points = target_root.find("./ViewInterestPoints")

        if target_interest_points is None:
            target_interest_points = ET.SubElement(target_root, "ViewInterestPoints")

        source_interest_points = [
            entry
            for entry in source_root.findall("./ViewInterestPoints/ViewInterestPointsFile")
            if entry.get("setup") == setup_id
        ]

        if not source_interest_points:
            raise ValueError(f"Interest points for setup {setup_id} are missing from {source_xml_path}")

        for entry in source_interest_points:
            target_interest_points.append(copy.deepcopy(entry))

            if entry.get("label") == "beads":
                split_entry = copy.deepcopy(entry)
                split_entry.set("label", "beads_split")
                target_interest_points.append(split_entry)

        ET.indent(target_tree, space="  ")

        if output_xml_path.startswith("s3://"):
            with fsspec.open(output_xml_path, "wb") as file:
                target_tree.write(file, encoding="UTF-8", xml_declaration=True)
        else:
            target_tree.write(output_xml_path, encoding="UTF-8", xml_declaration=True)

        print(f"Added setup {setup_id}: {output_xml_path}")
        return output_xml_path
    
    def extract_setup(self, input_xml_path, output_xml_path, setup_id):
        if input_xml_path.startswith("s3://"):
            with fsspec.open(input_xml_path, "rb") as file:
                tree = ET.parse(file)
        else:
            tree = ET.parse(input_xml_path)

        root = tree.getroot()
        setup_id = str(setup_id)

        for zgroups_path in [
            "./SequenceDescription/ImageLoader/zgroups",
            "./SequenceDescription/ImageLoader/ImageLoader/zgroups",
        ]:
            zgroups = root.find(zgroups_path)

            if zgroups is not None:
                for zgroup in list(zgroups.findall("zgroup")):
                    if zgroup.get("setup") != setup_id:
                        zgroups.remove(zgroup)

        view_setups = root.find("./SequenceDescription/ViewSetups")

        for view_setup in list(view_setups.findall("ViewSetup")):
            if view_setup.findtext("id") != setup_id:
                view_setups.remove(view_setup)

        view_registrations = root.find("./ViewRegistrations")

        for registration in list(view_registrations.findall("ViewRegistration")):
            if registration.get("setup") != setup_id:
                view_registrations.remove(registration)

        view_interest_points = root.find("./ViewInterestPoints")

        if view_interest_points is not None:
            for entry in list(view_interest_points.findall("ViewInterestPointsFile")):
                if entry.get("setup") != setup_id:
                    view_interest_points.remove(entry)

        missing_views = root.find("./SequenceDescription/MissingViews")

        if missing_views is not None:
            for missing_view in list(missing_views):
                if missing_view.get("setup") != setup_id:
                    missing_views.remove(missing_view)

        ET.indent(tree, space="  ")

        if output_xml_path.startswith("s3://"):
            with fsspec.open(output_xml_path, "wb") as file:
                tree.write(file, encoding="UTF-8", xml_declaration=True)
        else:
            tree.write(output_xml_path, encoding="UTF-8", xml_declaration=True)

        print(f"Extracted setup {setup_id}: {output_xml_path}")
        return output_xml_path

    def set_xml_calibration(self, xml_path, calibration_xyz):
        if xml_path.startswith("s3://"):
            with fsspec.open(xml_path, "rb") as file:
                tree = ET.parse(file)
        else:
            tree = ET.parse(xml_path)

        root = tree.getroot()
        x, y, z = calibration_xyz

        for registration in root.findall("./ViewRegistrations/ViewRegistration"):
            transform = next(
                (
                    t for t in registration.findall("ViewTransform")
                    if t.findtext("Name") == "calibration"
                ),
                None,
            )

            if transform is None:
                transform = ET.Element("ViewTransform", type="affine")
                ET.SubElement(transform, "Name").text = "calibration"
                registration.insert(0, transform)

            affine = transform.find("affine")
            if affine is None:
                affine = ET.SubElement(transform, "affine")

            affine.text = f"{x} 0 0 0 0 {y} 0 0 0 0 {z} 0"

        ET.indent(tree, space="  ")

        if xml_path.startswith("s3://"):
            with fsspec.open(xml_path, "wb") as file:
                tree.write(file, encoding="UTF-8", xml_declaration=True)
        else:
            tree.write(xml_path, encoding="UTF-8", xml_declaration=True)
    
    def get_spacing_zyx(self, image_root):
        path = image_root.rstrip("/")

        try:
            root = zarr.open(fsspec.get_mapper(path, anon=False), mode="r")
        except Exception:
            root = zarr.open(fsspec.get_mapper(path, anon=True), mode="r")
        level_meta = next(
            d for d in root.attrs["multiscales"][0]["datasets"]
            if str(d["path"]).strip("/") == "0"
        )
        scale = next(
            t for t in level_meta["coordinateTransformations"]
            if t["type"] == "scale"
        )
        return tuple(float(v) for v in scale["scale"][-3:])

    def normalize_calibration(self, fixed_detected_xml_path, moving_detected_xml_path):
        fixed_spacing = self.get_spacing_zyx(self.fixed_image_multiscale_root)
        moving_spacing = self.get_spacing_zyx(self.moving_image_multiscale_root)

        scale_zyx = tuple(f / m for f, m in zip(fixed_spacing, moving_spacing))
        moving_z_scale = moving_spacing[0] / moving_spacing[1]

        fixed_cal_xyz = (
            scale_zyx[2],
            scale_zyx[1],
            scale_zyx[0] * moving_z_scale,
        )
        moving_cal_xyz = (1.0, 1.0, moving_z_scale)

        self.set_xml_calibration(fixed_detected_xml_path, fixed_cal_xyz)
        self.set_xml_calibration(moving_detected_xml_path, moving_cal_xyz)

        print(f"Fixed calibration XYZ: {fixed_cal_xyz}")
        print(f"Moving calibration XYZ: {moving_cal_xyz}")
    
    def get_split_ids(self, xml_path):
        if xml_path.startswith("s3://"):
            with fsspec.open(xml_path, "rb") as file:
                root = ET.parse(file).getroot()
        else:
            root = ET.parse(xml_path).getroot()

        return [
            int(definition.findtext("NewId"))
            for definition in root.findall(
                "./SequenceDescription/ImageLoader/SetupIds/SetupIdDefinition"
            )
            if int(definition.findtext("OldId")) == 0
        ]
    
    def get_setup_ids(self, xml_path):
        if xml_path.startswith("s3://"):
            with fsspec.open(xml_path, "rb") as file:
                root = ET.parse(file).getroot()
        else:
            root = ET.parse(xml_path).getroot()

        return [
            int(view_setup.findtext("id"))
            for view_setup in root.findall("./SequenceDescription/ViewSetups/ViewSetup")
        ]
  
    def renumber_fixed_setup(self, fixed_xml_path, new_id):
        if fixed_xml_path.startswith("s3://"):
            with fsspec.open(fixed_xml_path, "rb") as file:
                tree = ET.parse(file)
        else:
            tree = ET.parse(fixed_xml_path)

        root = tree.getroot()
        new_id = str(new_id)

        for zgroup in root.findall("./SequenceDescription/ImageLoader/zgroups/zgroup"):
            zgroup.set("setup", new_id)

        root.find("./SequenceDescription/ViewSetups/ViewSetup/id").text = new_id

        for registration in root.findall("./ViewRegistrations/ViewRegistration"):
            registration.set("setup", new_id)

        ET.indent(tree, space="  ")

        if fixed_xml_path.startswith("s3://"):
            with fsspec.open(fixed_xml_path, "wb") as file:
                tree.write(file, encoding="UTF-8", xml_declaration=True)
        else:
            tree.write(fixed_xml_path, encoding="UTF-8", xml_declaration=True)

        print(f"Renumbered fixed setup ID to {new_id}")

    def build_dataset_xml(self, image_root, xml_filename, xml_output_dir, setup_0_size_xyz, setup_0_voxel_size_xyz):
        root_path = image_root.rstrip("/")

        if root_path.startswith("s3://"):
            s3_path = root_path.removeprefix("s3://")
            s3_bucket, object_key = s3_path.split("/", 1)
            setup_0_path, setup_0_name = object_key.rsplit("/", 1)
        else:
            s3_bucket = None
            setup_0_path, setup_0_name = root_path.rsplit("/", 1)

        size_text = " ".join(map(str, setup_0_size_xyz))
        voxel_text = " ".join(map(str, setup_0_voxel_size_xyz))

        root = ET.Element("SpimData", version="0.2")
        ET.SubElement(root, "BasePath", type="relative").text = "."

        sequence = ET.SubElement(root, "SequenceDescription")

        loader = ET.SubElement(sequence, "ImageLoader", format="bdv.multimg.zarr", version="1.0")

        if s3_bucket is not None:
            ET.SubElement(loader, "s3bucket").text = s3_bucket

        ET.SubElement(loader, "zarr", type="absolute").text = setup_0_path

        zgroups = ET.SubElement(loader, "zgroups")
        zgroup = ET.SubElement(zgroups, "zgroup", setup="0", timepoint="0")
        ET.SubElement(zgroup, "path").text = setup_0_name

        view_setups = ET.SubElement(sequence, "ViewSetups")
        view_setup = ET.SubElement(view_setups, "ViewSetup")

        ET.SubElement(view_setup, "id").text = "0"
        ET.SubElement(view_setup, "size").text = size_text

        voxel_size = ET.SubElement(view_setup, "voxelSize")
        ET.SubElement(voxel_size, "unit").text = "micrometer"
        ET.SubElement(voxel_size, "size").text = voxel_text

        attributes = ET.SubElement(view_setup, "attributes")
        ET.SubElement(attributes, "illumination").text = "0"
        ET.SubElement(attributes, "channel").text = "0"
        ET.SubElement(attributes, "tile").text = "0"
        ET.SubElement(attributes, "angle").text = "0"

        for name, element_name in [
            ("illumination", "Illumination"),
            ("channel", "Channel"),
            ("tile", "Tile"),
            ("angle", "Angle"),
        ]:
            attribute_group = ET.SubElement(view_setups, "Attributes", name=name)
            attribute = ET.SubElement(attribute_group, element_name)
            ET.SubElement(attribute, "id").text = "0"
            ET.SubElement(attribute, "name").text = "0"

        timepoints = ET.SubElement(sequence, "Timepoints", type="range")
        ET.SubElement(timepoints, "first").text = "0"
        ET.SubElement(timepoints, "last").text = "0"
        ET.SubElement(sequence, "MissingViews")

        registrations = ET.SubElement(root, "ViewRegistrations")
        registration = ET.SubElement(registrations, "ViewRegistration", timepoint="0", setup="0")

        transform = ET.SubElement(registration, "ViewTransform", type="affine")
        ET.SubElement(transform, "Name").text = "calibration"

        voxel_x, voxel_y, voxel_z = setup_0_voxel_size_xyz
        ET.SubElement(transform, "affine").text = (
            f"{voxel_x} 0 0 0 "
            f"0 {voxel_y} 0 0 "
            f"0 0 {voxel_z} 0"
        )

        for section in [
            "ViewInterestPoints",
            "BoundingBoxes",
            "PointSpreadFunctions",
            "StitchingResults",
            "IntensityAdjustments",
        ]:
            ET.SubElement(root, section)

        xml_path = (
            f"{xml_output_dir.rstrip('/')}/{xml_filename}"
            if xml_output_dir.startswith("s3://")
            else os.path.join(xml_output_dir, xml_filename)
        )

        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")

        if xml_path.startswith("s3://"):
            with fsspec.open(xml_path, "wb") as file:
                tree.write(file, encoding="UTF-8", xml_declaration=True)
        else:
            os.makedirs(xml_output_dir, exist_ok=True)
            tree.write(xml_path, encoding="UTF-8", xml_declaration=True)

        print(f"XML saved: {xml_path}")
        return xml_path

    def create_dataset_xml(self, image_root, xml_filename, xml_output_dir):
        root_path = image_root.rstrip("/").replace("s3://", "", 1)

        def open_group(anon):
            s3 = s3fs.S3FileSystem(anon=anon)
            store = s3fs.S3Map(root=root_path, s3=s3, check=False)
            return zarr.open_group(store, mode="r")

        try:
            group = open_group(anon=False)
        except Exception:
            group = open_group(anon=True)

        base_image = group["0"]
        base_size_xyz = list(base_image.shape[-3:][::-1])

        base_metadata = next(
            dataset
            for dataset in group.attrs["multiscales"][0]["datasets"]
            if str(dataset["path"]).strip("/") == "0"
        )

        base_scale = next(
            transform
            for transform in base_metadata["coordinateTransformations"]
            if transform["type"] == "scale"
        )

        base_voxel_size_xyz = list(base_scale["scale"][-3:][::-1])

        return self.build_dataset_xml(image_root, xml_filename, xml_output_dir, base_size_xyz, 
                                      base_voxel_size_xyz)

    def combine_detected_xmls(self, moving_detected_xml_path, fixed_detected_xml_path, output_xml_path):
        if moving_detected_xml_path.startswith("s3://"):
            with fsspec.open(moving_detected_xml_path, "rb") as file:
                moving_tree = ET.parse(file)
        else:
            moving_tree = ET.parse(moving_detected_xml_path)

        if fixed_detected_xml_path.startswith("s3://"):
            with fsspec.open(fixed_detected_xml_path, "rb") as file:
                fixed_root = ET.parse(file).getroot()
        else:
            fixed_root = ET.parse(fixed_detected_xml_path).getroot()

        moving_root = moving_tree.getroot()

        moving_view_setups = moving_root.find("./SequenceDescription/ViewSetups")
        fixed_view_setup = fixed_root.find("./SequenceDescription/ViewSetups/ViewSetup")

        existing_setup_ids = {
            setup.findtext("id")
            for setup in moving_view_setups.findall("ViewSetup")
        }

        if fixed_view_setup.findtext("id") not in existing_setup_ids:
            insert_index = next(
                (i for i, child in enumerate(moving_view_setups) if child.tag == "Attributes"),
                len(moving_view_setups),
            )
            moving_view_setups.insert(insert_index, copy.deepcopy(fixed_view_setup))

        moving_registrations = moving_root.find("./ViewRegistrations")
        existing_registration_ids = {
            (registration.get("timepoint"), registration.get("setup"))
            for registration in moving_registrations.findall("ViewRegistration")
        }

        for registration in fixed_root.findall("./ViewRegistrations/ViewRegistration"):
            key = (registration.get("timepoint"), registration.get("setup"))
            if key not in existing_registration_ids:
                moving_registrations.append(copy.deepcopy(registration))

        moving_interest_points = moving_root.find("./ViewInterestPoints")
        if moving_interest_points is None:
            moving_interest_points = ET.SubElement(moving_root, "ViewInterestPoints")

        existing_interest_point_ids = {
            (entry.get("timepoint"), entry.get("setup"), entry.get("label"))
            for entry in moving_interest_points.findall("ViewInterestPointsFile")
        }

        for entry in fixed_root.findall("./ViewInterestPoints/ViewInterestPointsFile"):
            key = (entry.get("timepoint"), entry.get("setup"), entry.get("label"))
            if key not in existing_interest_point_ids:
                moving_interest_points.append(copy.deepcopy(entry))

        ET.indent(moving_tree, space="  ")

        if output_xml_path.startswith("s3://"):
            with fsspec.open(output_xml_path, "wb") as file:
                moving_tree.write(file, encoding="UTF-8", xml_declaration=True)
        else:
            moving_tree.write(output_xml_path, encoding="UTF-8", xml_declaration=True)

        print(f"Combined detected XML: {output_xml_path}")
        return output_xml_path
