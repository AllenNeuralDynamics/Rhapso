
"""Build an unregistered SpimData filemap XML from TIFF headers."""
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET


class GenerateXML:
    def __init__(self, dataset_path, output_xml_path, channel=None):
        self.dataset_path = Path(dataset_path).expanduser().resolve()
        self.output_xml_path = Path(output_xml_path).expanduser().resolve()
        self.tile_count = 0

    @staticmethod
    def _natural(value):
        return [(1, int(v)) if v.isdigit() else (0, v.lower())
                for v in re.split(r"(\d+)", str(value))]

    @staticmethod
    def _microns(value, unit):
        factors = {"um": 1, "µm": 1, "μm": 1, "micrometer": 1,
                   "nm": .001, "mm": 1000, "m": 1e6}
        if unit not in factors:
            raise ValueError(f"Unsupported TIFF spatial unit: {unit!r}")
        result = float(value) * factors[unit]
        if not math.isfinite(result) or result <= 0:
            raise ValueError("TIFF voxel sizes must be positive finite values.")
        return result

    def _header(self, path):
        from tifffile import TiffFile
        with TiffFile(path) as tif:
            if len(tif.series) != 1:
                raise ValueError(f"{path.name}: expected one image series per TIFF.")
            series = tif.series[0]
            axes = dict(zip(series.axes, series.shape))
            if not {"X", "Y"} <= axes.keys() or any(
                n != 1 for axis, n in axes.items() if axis not in "XYZ"
            ):
                raise ValueError(
                    f"{path.name}: expected a single-channel XYZ stack; "
                    f"got {series.axes}, {series.shape}."
                )
            shape = tuple(int(axes.get(axis, 1)) for axis in "XYZ")
            if tif.ome_metadata:
                images = ET.fromstring(tif.ome_metadata).findall(".//{*}Image")
                if len(images) != 1:
                    raise ValueError(f"{path.name}: expected one OME Image.")
                pixels = images[0].find("{*}Pixels")
                voxel = []
                for axis in "XYZ":
                    key = "PhysicalSize" + axis
                    if pixels is None or key not in pixels.attrib:
                        raise ValueError(f"{path.name}: missing {key} metadata.")
                    voxel.append(self._microns(
                        pixels.get(key), pixels.get(key + "Unit", "µm")
                    ))
            else:
                metadata = tif.imagej_metadata or {}
                info = metadata.get("Info", "")
                voxel = []
                for axis in "XYZ":
                    match = re.search(
                        r"Voxel_size_" + axis + r"\s*:\s*([\d.eE+\-]+)\s*(\S+)",
                        info, re.I,
                    )
                    if not match:
                        raise ValueError(
                            f"{path.name}: missing explicit "
                            f"Voxel_size_{axis} in ImageJ Info."
                        )
                    voxel.append(self._microns(*match.groups()))
            return shape, tuple(voxel)

    def run(self):
        if not self.dataset_path.is_dir():
            raise ValueError(
                "TIFF XML generation currently requires a local image directory."
            )
        files = sorted(
            (p for p in self.dataset_path.rglob("*")
             if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}),
            key=self._natural,
        )
        if not files:
            raise ValueError(f"No TIFF files under {self.dataset_path}")
        pattern = re.compile(
            r"^(.*)_TL(\d+)_Angle(-?\d+(?:\.\d+)?)$", re.I
        )
        matches = [
            pattern.fullmatch(p.stem.removesuffix(".ome")) for p in files
        ]
        if any(matches) and not all(matches):
            raise ValueError(
                "Mixed TIFF naming schemes; separate the datasets "
                "before XML generation."
            )
        records = []
        for path, match in zip(files, matches):
            relative = path.relative_to(self.dataset_path).as_posix()
            key = (
                str(path.parent.relative_to(self.dataset_path)),
                match[1], float(match[3]),
            ) if match else (relative,)
            records.append(dict(
                path=relative, key=key,
                time=int(match[2]) if match else 0,
                angle=match[3] if match else "0",
                header=self._header(path),
            ))
        times = sorted({r["time"] for r in records})
        time_ids = {t: i for i, t in enumerate(times)}
        views = {}
        seen = set()
        for r in records:
            pair = (r["key"], r["time"])
            if pair in seen:
                raise ValueError(f"Duplicate TIFF view/timepoint: {r['path']}")
            seen.add(pair)
            if r["key"] in views:
                first = views[r["key"]]
                if first["header"][0] != r["header"][0] or any(
                    not math.isclose(a, b, rel_tol=1e-6)
                    for a, b in zip(first["header"][1], r["header"][1])
                ):
                    raise ValueError(
                        "TIFF view size/calibration changes between "
                        f"timepoints: {r['path']}"
                    )
            else:
                views[r["key"]] = r
        ids = {key: i for i, key in enumerate(views)}
        angles = sorted({r["angle"] for r in records}, key=float)
        angle_ids = {angle: i for i, angle in enumerate(angles)}
        root = ET.Element("SpimData", version="0.2")
        root.append(ET.Comment(
            "Unregistered views: angle labels are metadata, "
            "not assumed rotation transforms."
        ))

        def add(parent, tag, text=None, **attrs):
            node = ET.SubElement(parent, tag, attrs)
            if text is not None:
                node.text = str(text)
            return node

        add(root, "BasePath", str(self.dataset_path), type="absolute")
        sequence = add(root, "SequenceDescription")
        loader = add(
            sequence, "ImageLoader", format="spimreconstruction.filemap"
        )
        add(loader, "imglib2container", "ArrayImgFactory")
        mappings = add(loader, "files")
        setups = add(sequence, "ViewSetups")
        for key, r in views.items():
            setup = add(setups, "ViewSetup")
            add(setup, "id", ids[key])
            add(setup, "name", r["path"])
            shape, voxel = r["header"]
            add(setup, "size", " ".join(map(str, shape)))
            size = add(setup, "voxelSize")
            add(size, "unit", "µm")
            add(size, "size", " ".join(map(str, voxel)))
            attrs = add(setup, "attributes")
            for name, value in (
                ("illumination", 0), ("channel", 0),
                ("tile", ids[key]), ("angle", angle_ids[r["angle"]]),
            ):
                add(attrs, name, value)
        for name, tag, labels in (
            ("illumination", "Illumination", ["0"]),
            ("channel", "Channel", ["0"]),
            ("tile", "Tile", [r["path"] for r in views.values()]),
            ("angle", "Angle", angles),
        ):
            attrs = add(setups, "Attributes", name=name)
            for index, label in enumerate(labels):
                item = add(attrs, tag)
                add(item, "id", index)
                add(item, "name", label)
        tp = add(sequence, "Timepoints", type="pattern")
        add(tp, "integerpattern", ",".join(map(str, time_ids.values())))
        missing = add(sequence, "MissingViews")
        registrations = add(root, "ViewRegistrations")
        for key in views:
            for t in times:
                if (key, t) not in seen:
                    add(
                        missing, "MissingView",
                        setup=str(ids[key]), timepoint=str(time_ids[t]),
                    )
        reference = min(v for r in records for v in r["header"][1])
        for r in records:
            setup = str(ids[r["key"]])
            time = str(time_ids[r["time"]])
            mapping = add(
                mappings, "FileMapping", view_setup=setup,
                timepoint=time, series="0", channel="0",
            )
            add(mapping, "file", r["path"], type="relative")
            registration = add(
                registrations, "ViewRegistration",
                setup=setup, timepoint=time,
            )
            transform = add(registration, "ViewTransform", type="affine")
            add(transform, "Name", "Translation to Nominal Grid")
            add(transform, "affine", "1 0 0 0 0 1 0 0 0 0 1 0")
            sx, sy, sz = (v / reference for v in r["header"][1])
            transform = add(registration, "ViewTransform", type="affine")
            add(transform, "Name", "calibration")
            add(
                transform, "affine",
                f"{sx:.12g} 0 0 0 0 {sy:.12g} 0 0 0 0 {sz:.12g} 0",
            )
        for tag in (
            "ViewInterestPoints", "BoundingBoxes", "PointSpreadFunctions",
            "StitchingResults", "IntensityAdjustments",
        ):
            add(root, tag)
        self.output_xml_path.parent.mkdir(parents=True, exist_ok=True)
        tree = ET.ElementTree(root)
        ET.indent(tree, space="\t")
        tree.write(
            self.output_xml_path, encoding="utf-8", xml_declaration=True
        )
        self.tile_count = len(views)
        print(f"Wrote unregistered TIFF XML: {self.output_xml_path}")
        print(
            f"Views: {len(views)} | timepoints: {dict(time_ids)} "
            f"| files: {len(records)}"
        )
        return str(self.output_xml_path)
