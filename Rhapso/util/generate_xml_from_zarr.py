from __future__ import annotations
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

"""
Generate nominal SpimData XML from tiled OME-Zarr v2 or v3 metadata only.
"""

class GenerateXML:
    def __init__(self, dataset_path, output_xml_path, channel):
        self.dataset_path = str(dataset_path).rstrip("/") or "/"
        self.output_xml_path = str(output_xml_path)
        self.channel = str(channel)
        self.tile_count = 0

    def _setup_storage(self):
        self.bucket = None
        self.s3 = None
        if self.dataset_path.startswith("s3://"):
            parsed = urlparse(self.dataset_path)
            self.bucket = parsed.netloc
            self.prefix = parsed.path.strip("/")
            self.s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
        else:
            self.prefix = str(Path(self.dataset_path).expanduser().resolve())

    def _add(self, parent, tag, text=None, **attributes):
        element = ET.SubElement(parent, tag, attributes)
        if text is not None:
            element.text = str(text)
        return element

    def _natural_key(self, value):
        key = []
        for part in re.split(r"(\d+)", value):
            if part.isdigit():
                key.append((1, int(part)))
            else:
                key.append((0, part.casefold()))
        return key

    def _key(self, relative_path):
        relative_path = str(PurePosixPath(relative_path))
        if relative_path == ".":
            relative_path = ""
        return "/".join(part for part in (self.prefix, relative_path) if part)

    def _read_json(self, relative_path):
        if self.bucket:
            response = self.s3.get_object(Bucket=self.bucket, Key=self._key(relative_path))
            body = response["Body"]
            try:
                return json.loads(body.read().decode("utf-8"))
            finally:
                body.close()
        with open(Path(self.prefix) / relative_path, encoding="utf-8") as file:
            return json.load(file)

    def _read_metadata(self, path):
        try:
            return self._read_json(path)
        except FileNotFoundError:
            return None
        except ClientError as error:
            if error.response["Error"]["Code"] in ("NoSuchKey", "404", "NotFound"):
                return None
            raise

    def _read_attributes(self, tile):
        metadata = self._read_metadata(str(PurePosixPath(tile) / "zarr.json"))
        if metadata is not None:
            if metadata.get("zarr_format") != 3:
                raise ValueError(f"{tile}: expected Zarr v3 metadata in zarr.json")
            if metadata.get("node_type") != "group":
                return {}
            attributes = metadata.get("attributes", {}).copy()
            attributes.update(attributes.get("ome", {}))
            return attributes
        return self._read_metadata(str(PurePosixPath(tile) / ".zattrs")) or {}

    def _read_array_metadata(self, path):
        metadata = self._read_metadata(str(PurePosixPath(path) / "zarr.json"))
        if metadata is not None:
            if metadata.get("zarr_format") != 3 or metadata.get("node_type") != "array":
                raise ValueError(f"{path}: expected Zarr v3 array metadata")
            return metadata
        return self._read_json(str(PurePosixPath(path) / ".zarray"))

    def _children(self, relative_path):
        if self.bucket:
            prefix = self._key(relative_path).rstrip("/")
            prefix = prefix + "/" if prefix else ""
            children = []
            for page in self.s3.get_paginator("list_objects_v2").paginate(
                    Bucket=self.bucket, Prefix=prefix, Delimiter="/"):
                children.extend(item["Prefix"][len(prefix):].rstrip("/")
                                for item in page.get("CommonPrefixes", []))
        else:
            children = [path.name for path in (Path(self.prefix) / relative_path).iterdir()
                        if path.is_dir() and not path.is_symlink()]
        return [str(PurePosixPath(relative_path) / child) for child in sorted(set(children), key=self._natural_key)]

    def _channel(self, tile, attributes):
        channels = attributes.get("omero", {}).get("channels", [])
        label = None
        if len(channels) == 1 and channels[0].get("label") is not None:
            label = str(channels[0]["label"]).strip()

        # Display labels can contain a full tile filename and channel index.
        for value in (label, PurePosixPath(tile).name):
            if not value:
                continue
            match = re.search(
                r"(?:^|[_\-\s])(?:ch|channel)[_\-\s]+([^.:/\s]+)",
                value,
                flags=re.IGNORECASE,
            )
            if match:
                return match.group(1)

        return label or None

    def _tiles(self):
        found = []
        root_attributes = self._read_attributes(".")
        if root_attributes and root_attributes.get("multiscales"):
            candidates = ["."]
        else:
            candidates = self._children(".")
        for relative in candidates:
            if relative == ".":
                attributes = root_attributes
            else:
                attributes = self._read_attributes(relative)
            if attributes and attributes.get("multiscales"):
                channel = self._channel(PurePosixPath(self.prefix).name if relative == "." else relative,
                                        attributes)
                if channel is not None and channel != self.channel:
                    continue
                found.append((relative, attributes, self.channel))
        if not found:
            raise ValueError(f"No matching OME-Zarr images found under {self.dataset_path!r}")
        return sorted(found, key=lambda item: self._natural_key(item[0]))

    def _geometry(self, tile, attributes):
        multiscales = attributes["multiscales"]
        if len(multiscales) != 1:
            raise ValueError(f"{tile}: expected exactly one multiscale image per store")
        multiscale = multiscales[0]
        datasets = multiscale.get("datasets", [])
        if not datasets:
            raise ValueError(f"{tile}: no resolution datasets")
        level = next((item for item in datasets if str(item["path"]).strip("/") == "0"), datasets[0])
        level_path = PurePosixPath(str(level["path"]))
        if level_path.is_absolute() or ".." in level_path.parts:
            raise ValueError(f"{tile}: resolution path must stay within the tile store")
        array_metadata = self._read_array_metadata(str(PurePosixPath(tile) / level_path))
        shape = array_metadata["shape"]
        ndim = len(shape)
        axes = multiscale.get("axes")
        if axes is None:
            axes = array_metadata.get("dimension_names")
        if axes is None:
            axes = {3: ["z", "y", "x"], 4: ["c", "z", "y", "x"],
                    5: ["t", "c", "z", "y", "x"]}.get(ndim)
        if axes is None or len(axes) != ndim:
            raise ValueError(f"{tile}: invalid or unsupported axes")
        names = [axis if isinstance(axis, str) else axis["name"] for axis in axes]
        if len(set(names)) != ndim or not all(axis in names for axis in ("x", "y", "z")):
            raise ValueError(f"{tile}: expected distinct X,Y,Z axes")
        if any(size != 1 for axis, size in zip(names, shape) if axis not in ("x", "y", "z")):
            raise ValueError(f"{tile}: nonspatial T/C dimensions must be singleton")
        if any(not isinstance(size, int) or size <= 0 for size in shape):
            raise ValueError(f"{tile}: array dimensions must be positive integers")
        scale, translation = [1.0] * ndim, [0.0] * ndim
        has_scale = has_translation = False
        # NGFF image-level transformations follow the resolution-level ones.
        for transform in (list(level.get("coordinateTransformations", [])) +
                          list(multiscale.get("coordinateTransformations", []))):
            kind = transform["type"]
            if kind not in ("scale", "translation"):
                raise ValueError(f"{tile}: unsupported transform {kind!r}")
            values = [float(value) for value in transform[kind]]
            if len(values) != ndim or not all(math.isfinite(value) for value in values):
                raise ValueError(f"{tile}: invalid {kind} vector")
            if kind == "scale":
                if any(value <= 0 for value in values):
                    raise ValueError(f"{tile}: voxel scales must be positive")
                scale = [a * b for a, b in zip(scale, values)]
                translation = [a * b for a, b in zip(translation, values)]
                has_scale = True
            else:
                translation = [a + b for a, b in zip(translation, values)]
                has_translation = True
        if not has_scale:
            raise ValueError(f"{tile}: explicit voxel scale metadata are required")
        units = {"micrometer": 1.0, "micrometre": 1.0, "um": 1.0, "µm": 1.0,
                 "nanometer": 0.001, "nm": 0.001, "millimeter": 1000.0,
                 "mm": 1000.0, "meter": 1e6, "m": 1e6}
        size_xyz, scale_xyz, translation_xyz = [], [], []
        for name in ("x", "y", "z"):
            index = names.index(name)
            axis = axes[index]
            unit = axis.get("unit", "micrometer") if isinstance(axis, dict) else "micrometer"
            if unit not in units:
                raise ValueError(f"{tile}: unsupported spatial unit {unit!r}")
            size_xyz.append(shape[index])
            scale_xyz.append(scale[index] * units[unit])
            translation_xyz.append(translation[index] / scale[index])
        return size_xyz, scale_xyz, translation_xyz if has_translation else None

    def _acquisition_geometry(self, tiles, geometry):
        def read_document(candidate):
            if not self.bucket:
                with open(candidate, encoding="utf-8") as handle:
                    return json.load(handle)
            response = self.s3.get_object(
                Bucket=self.bucket, Key=str(candidate)
            )
            body = response["Body"]
            try:
                return json.loads(body.read().decode("utf-8"))
            finally:
                body.close()

        folder = (
            PurePosixPath(self.prefix)
            if self.bucket else Path(self.prefix)
        )
        acquisition = None
        for parent in (folder, *folder.parents):
            try:
                acquisition = read_document(parent / "acquisition.json")
                metadata_folder = parent
                break
            except FileNotFoundError:
                continue
            except ClientError as error:
                if error.response["Error"]["Code"] in (
                    "NoSuchKey", "404", "NotFound"
                ):
                    continue
                raise
        if acquisition is None:
            raise ValueError(
                "No acquisition.json found to supply nominal tile positions."
            )

        system = acquisition.get("coordinate_system", {})
        axes = [
            axis.get("name", "").lower()
            for axis in system.get("axes", [])
        ]
        units = {
            "micrometer": 1.0, "micrometre": 1.0,
            "um": 1.0, "µm": 1.0,
            "nanometer": 0.001, "nm": 0.001,
            "millimeter": 1000.0, "mm": 1000.0,
        }
        if (
            axes != ["x", "y", "z"]
            or system.get("axis_unit") not in units
        ):
            raise ValueError(
                "Acquisition positions require known XYZ axes "
                "and physical units."
            )
        factor = units[system["axis_unit"]]

        records = {}
        for stream in acquisition.get("data_streams", []):
            for config in stream.get("configurations", []):
                for image in config.get("images", []):
                    if str(image.get("channel_name")) == str(self.channel):
                        name = PurePosixPath(
                            image.get("file_name", "")
                        ).name
                        records.setdefault(name, []).append(image)

        crop = None
        result = []

        for (tile, _, _), (shape, voxel_size, _) in zip(tiles, geometry):
            name = PurePosixPath(
                self.prefix if tile == "." else tile
            ).name
            matches = records.get(name, [])
            if len(matches) != 1:
                raise ValueError(
                    f"{name}: expected one acquisition image, "
                    f"found {len(matches)}."
                )

            image = matches[0]
            transforms = image.get(
                "image_to_acquisition_transform", []
            )
            if (
                [item.get("object_type") for item in transforms]
                != ["Scale", "Translation"]
                or image.get("imaging_angle", 0) not in (None, 0)
            ):
                raise ValueError(
                    f"{name}: unsupported acquisition transform "
                    "or imaging angle."
                )

            scale = transforms[0].get("scale", [])
            position = transforms[1].get("translation", [])
            if (
                len(scale) != 3 or len(position) != 3
                or any(
                    type(value) not in {int, float}
                    or not math.isfinite(value)
                    for value in list(scale) + list(position)
                )
            ):
                raise ValueError(
                    f"{name}: invalid acquisition XYZ transform."
                )

            if any(
                not math.isclose(
                    a * factor, b, rel_tol=1e-6, abs_tol=1e-9
                )
                for a, b in zip(scale, voxel_size)
            ):
                raise ValueError(
                    f"{name}: acquisition and Zarr voxel sizes differ."
                )

            dimensions = image.get("dimensions", {}).get("scale")
            offset = [0, 0, 0]

            if dimensions != list(shape):
                if crop is None:
                    processing = read_document(
                        metadata_folder / "processing.json"
                    )
                    steps = []
                    for process in processing.get("data_processes", []):
                        code = process.get("code") or {}
                        parameters = code.get("parameters") or {}
                        if (
                            code.get("name")
                            == "aind-z1-radial-correction"
                            and str(
                                parameters.get("output_location", "")
                            ).rstrip("/")
                            == self.dataset_path.rstrip("/")
                        ):
                            steps.append(code)

                    if (
                        len(steps) != 1
                        or steps[0].get("commit_hash")
                        != "c3510a2b1369f82251ec73e6d739079390534f34"
                    ):
                        raise ValueError(
                            "Changed image dimensions require "
                            "a verified processing transform."
                        )

                    shift = steps[0]["parameters"].get("corner_shift")
                    if (
                        type(shift) not in {int, float}
                        or not math.isfinite(shift)
                        or shift < 0
                    ):
                        raise ValueError(
                            "Invalid radial-correction crop parameters."
                        )

                    edge = math.ceil(shift / math.sqrt(2)) + 1
                    crop = [edge, edge, 0]

                if (
                    not isinstance(dimensions, list)
                    or len(dimensions) != 3
                    or any(
                        a - b != 2 * c
                        for a, b, c in zip(dimensions, shape, crop)
                    )
                ):
                    raise ValueError(
                        f"{name}: image dimensions do not match "
                        "the documented crop."
                    )
                offset = crop

            # Convert physical XYZ positions to full-resolution voxel XYZ.
            translation = [
                p * factor / v + o
                for p, v, o in zip(position, voxel_size, offset)
            ]
            result.append((shape, voxel_size, translation))

        if (
            len(result) > 1
            and len({tuple(item[2]) for item in result}) == 1
        ):
            raise ValueError(
                "Acquisition metadata also gives all selected "
                "tiles the same position."
            )

        source = str(metadata_folder / "acquisition.json")
        if self.bucket:
            source = f"s3://{self.bucket}/{source}"
        print(
            f"Using acquisition positions for {len(result)} tiles: {source}"
        )
        if crop is not None:
            print(
                "Applied documented radial-correction crop "
                f"offset XYZ: {crop}"
            )
        return result

    def _fallback_geometry(self, tiles, geometry):
        # Preserve acquisition/crop handling for stores with explicit origins.
        if any(item[2] is None for item in geometry):
            published = self._published_geometry(tiles, geometry)
            if published is not None:
                return published
        return self._acquisition_geometry(tiles, geometry)

    def _published_geometry(self, tiles, geometry):
        """Use an explicit published layout for the exact processed tile URLs."""
        folder = PurePosixPath(self.prefix) if self.bucket else Path(self.prefix)
        document = None
        for parent in (folder, *folder.parents):
            candidate = parent / "radially_corrected_neuroglancer.json"
            try:
                if self.bucket:
                    response = self.s3.get_object(Bucket=self.bucket, Key=str(candidate))
                    body = response["Body"]
                    try:
                        document = json.loads(body.read().decode("utf-8"))
                    finally:
                        body.close()
                else:
                    with open(candidate, encoding="utf-8") as handle:
                        document = json.load(handle)
                break
            except FileNotFoundError:
                continue
            except ClientError as error:
                if error.response["Error"]["Code"] in ("NoSuchKey", "404", "NotFound"):
                    continue
                raise
        if document is None:
            return None

        sources = {}
        for layer in document.get("layers", []):
            if layer.get("type") != "image":
                continue
            entries = layer.get("source", [])
            if not isinstance(entries, list):
                entries = [entries]
            for entry in entries:
                if isinstance(entry, dict) and isinstance(entry.get("url"), str):
                    url = entry["url"].removeprefix("zarr://").rstrip("/")
                    sources.setdefault(url, []).append(entry)

        units = {"m": 1e6, "meter": 1e6, "mm": 1000.0,
                 "millimeter": 1000.0, "um": 1.0, "µm": 1.0,
                 "micrometer": 1.0, "nm": 0.001, "nanometer": 0.001}
        result = []
        for (tile, attrs, _), (shape, voxel, _) in zip(tiles, geometry):
            url = (f"s3://{self.bucket}/{self._key(tile)}" if self.bucket
                   else str((Path(self.prefix) / tile).resolve())).rstrip("/")
            entries = sources.get(url, [])
            if len(entries) != 1:
                raise ValueError(f"{tile}: published layout must contain exactly one matching tile URL.")
            transform = entries[0].get("transform", {})
            if "inputDimensions" in transform:
                raise ValueError(f"{tile}: published input-dimension overrides are unsupported.")
            axes = attrs["multiscales"][0].get("axes", [])
            names = [axis if isinstance(axis, str) else axis["name"] for axis in axes]
            dimensions = transform.get("outputDimensions", {})
            output_names = list(dimensions)
            normalized = [name.rstrip("'") for name in output_names]
            matrix = transform.get("matrix", [])
            count = len(names)
            if (not count or len(set(names)) != count or normalized != names
                    or len(matrix) != count
                    or any(not isinstance(row, list) or len(row) != count + 1 for row in matrix)
                    or any(type(v) not in {int, float} or not math.isfinite(v)
                           for row in matrix for v in row)):
                raise ValueError(f"{tile}: invalid published layout axes or matrix.")
            if any(not math.isclose(matrix[i][j], float(i == j), rel_tol=0, abs_tol=1e-12)
                   for i in range(count) for j in range(count)):
                raise ValueError(f"{tile}: published layout must use translation-only transforms.")
            translation = []
            for axis, spacing in zip(("x", "y", "z"), voxel):
                index = names.index(axis)
                calibration = dimensions[output_names[index]]
                if (not isinstance(calibration, list) or len(calibration) != 2
                        or type(calibration[0]) not in {int, float}
                        or not math.isfinite(calibration[0])
                        or calibration[1] not in units
                        or not math.isclose(calibration[0] * units[calibration[1]], spacing,
                                            rel_tol=1e-6, abs_tol=1e-9)):
                    raise ValueError(f"{tile}: published layout and Zarr voxel sizes differ.")
                translation.append(matrix[index][-1])
            result.append((shape, voxel, translation))
        if len(result) > 1 and len({tuple(item[2]) for item in result}) == 1:
            raise ValueError("Published layout gives all selected tiles the same position.")
        source = f"s3://{self.bucket}/{candidate}" if self.bucket else str(candidate)
        print(f"Using published tile layout for {len(result)} tiles: {source}")
        return result

    def run(self):
        self._setup_storage()
        tiles = self._tiles()
        geometry = [self._geometry(tile, attrs) for tile, attrs, _ in tiles]

        nominal_positions = [None if item[2] is None else tuple(item[2]) for item in geometry]
        if any(p is None for p in nominal_positions) or len(nominal_positions) > 1 and all(
            all(
                math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
                for a, b in zip(position, nominal_positions[0])
            )
            for position in nominal_positions[1:]
        ):
            geometry = self._fallback_geometry(tiles, geometry)
        reference_scale = geometry[0][1]
        if any(not all(math.isclose(a, b, rel_tol=1e-6, abs_tol=0.0)
                       for a, b in zip(reference_scale, values[1])) for values in geometry):
            raise ValueError("All tiles must share voxel sizes for nominal voxel-coordinate placement")
        channels = sorted({channel for _, _, channel in tiles}, key=self._natural_key)
        channel_ids = {channel: index for index, channel in enumerate(channels)}
        root = ET.Element("SpimData", version="0.2")
        self._add(root, "BasePath", ".", type="relative")
        sequence = self._add(root, "SequenceDescription")
        loader = self._add(sequence, "ImageLoader", format="bdv.multimg.zarr", version="1.0")
        if self.bucket:
            self._add(loader, "s3bucket", self.bucket)
        self._add(loader, "zarr", self.prefix, type="absolute")
        zgroups = self._add(loader, "zgroups")
        setups = self._add(sequence, "ViewSetups")
        registrations = self._add(root, "ViewRegistrations")
        for setup_id, ((tile, _, channel), (shape, scale, translation)) in enumerate(zip(tiles, geometry)):
            name = (Path(self.prefix).name if tile == "." else tile)
            group = self._add(zgroups, "zgroup", setup=str(setup_id), timepoint="0")
            self._add(group, "path", tile)
            setup = self._add(setups, "ViewSetup")
            self._add(setup, "id", setup_id)
            self._add(setup, "name", name)
            self._add(setup, "size", " ".join(map(str, shape)))
            voxel_size = self._add(setup, "voxelSize")
            self._add(voxel_size, "unit", "µm")
            self._add(voxel_size, "size", " ".join(map(str, scale)))
            attributes = self._add(setup, "attributes")
            for key, value in (("illumination", 0), ("channel", channel_ids[channel]),
                               ("tile", setup_id), ("angle", 0)):
                self._add(attributes, key, value)
            registration = self._add(registrations, "ViewRegistration", timepoint="0", setup=str(setup_id))
            transform = self._add(registration, "ViewTransform", type="affine")
            self._add(transform, "Name", "Translation to Nominal Grid")
            x, y, z = translation
            self._add(transform, "affine", f"1.0 0.0 0.0 {x:.12g} 0.0 1.0 0.0 {y:.12g} 0.0 0.0 1.0 {z:.12g}")
        for key, element_name, values in (
            ("illumination", "Illumination", [(0, "0")]),
            ("channel", "Channel", list(enumerate(channels))),
            ("tile", "Tile", [(index, tile) for index, (tile, _, _) in enumerate(tiles)]),
            ("angle", "Angle", [(0, "0")]),
        ):
            attributes = self._add(setups, "Attributes", name=key)
            for item_id, name in values:
                item = self._add(attributes, element_name)
                self._add(item, "id", item_id)
                self._add(item, "name", name)
        timepoints = self._add(sequence, "Timepoints", type="pattern")
        self._add(timepoints, "integerpattern", "0")
        self._add(sequence, "MissingViews")
        tree = ET.ElementTree(root)
        ET.indent(tree, space="\t")
        if self.output_xml_path.startswith("s3://"):
            parsed = urlparse(self.output_xml_path)
            if not parsed.netloc or not parsed.path.strip("/"):
                raise ValueError("Output S3 URI must include a bucket and object key")
            buffer = io.BytesIO()
            tree.write(buffer, encoding="utf-8", xml_declaration=True)
            boto3.client("s3").put_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"),
                                         Body=buffer.getvalue(), ContentType="application/xml")
        else:
            path = Path(self.output_xml_path).expanduser().resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            tree.write(path, encoding="utf-8", xml_declaration=True)
        self.tile_count = len(tiles)
        print(f"Wrote XML for {self.tile_count} tile images: {self.output_xml_path}")
        return self.output_xml_path
