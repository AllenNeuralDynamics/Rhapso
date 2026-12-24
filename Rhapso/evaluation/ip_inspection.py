"""
Compare fixed and moving interest-point coordinates before their XMLs and
point stores are combined.

No matches are loaded and no plots are created. Each tile's detected points are
loaded from its own manifest, transformed into nominal space with its own XML,
and inverse-mapped into the other tile's local image coordinates.

The key result is whether fixed points map below moving Z=0 or above
moving Z=(size_z - 1), and vice versa. Those coordinates do not exist in the
other input image and therefore cannot produce matches.
"""

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import urlparse

import fsspec
import numpy as np
import pandas as pd


# =============================================================================
# INPUTS
# =============================================================================

REGISTRATION_BASE = (
    "s3://aind-scratch-data/sean.fite/prot-r2r/"
    "HCR_823476-12/registration"
)

FIXED_XML_PATH = f"{REGISTRATION_BASE}/fixed.detected.xml"
FIXED_POINTS_BASE = f"{REGISTRATION_BASE}/fixed_interestpoints"

MOVING_XML_PATH = f"{REGISTRATION_BASE}/moving.detected.xml"
MOVING_POINTS_BASE = f"{REGISTRATION_BASE}/moving_interestpoints"

# The fixed XML retains setup 1000000; the moving XML uses setup 0.
FIXED_SETUP = 1_000_000
MOVING_SETUP = 0
TIMEPOINT = 0
POINT_LABEL = "beads"

Z_BIN_COUNT = 16
EDGE_ROWS = 8
BOUNDARY_TOLERANCE_PX = 1e-6


# =============================================================================
# DATA MODEL
# =============================================================================

@dataclass
class Tile:
    name: str
    setup: int
    xml_path: str
    points_base: str
    size_xyz: np.ndarray
    transform: np.ndarray
    points_local: np.ndarray
    points_nominal: np.ndarray
    image_nominal_min: np.ndarray
    image_nominal_max: np.ndarray


# =============================================================================
# IO
# =============================================================================

def has_uri_scheme(path):
    return bool(urlparse(str(path)).scheme)


def join_uri(base, *parts):
    result = str(base).rstrip("/")
    for part in parts:
        part = str(part)
        if has_uri_scheme(part):
            result = part.rstrip("/")
        elif not has_uri_scheme(result) and os.path.isabs(part):
            result = part.rstrip("/")
        else:
            result = f"{result.rstrip('/')}/{part.lstrip('/')}"
    return result


def resolve_uri(base, path):
    path = str(path)
    if has_uri_scheme(path):
        return path
    if not has_uri_scheme(base) and os.path.isabs(path):
        return path
    return join_uri(base, path)


def open_uri(uri, mode):
    fs, path = fsspec.core.url_to_fs(str(uri))
    return fs.open(path, mode)


def read_json(uri):
    with open_uri(uri, "rt") as handle:
        return json.load(handle)


def read_parquet(uri):
    with open_uri(uri, "rb") as handle:
        return pd.read_parquet(handle, engine="pyarrow")


def read_xml(uri):
    with open_uri(uri, "rb") as handle:
        return ET.parse(handle).getroot()


# =============================================================================
# LOADING + TRANSFORMS
# =============================================================================

def affine_matrix(text):
    values = [float(value) for value in text.replace(",", " ").split()]
    if len(values) != 12:
        raise RuntimeError(f"Expected 12 affine values, got {len(values)}")

    matrix = np.eye(4, dtype=np.float64)
    matrix[0, :4] = values[0:4]
    matrix[1, :4] = values[4:8]
    matrix[2, :4] = values[8:12]
    return matrix


def setup_size(root, setup):
    for view_setup in root.findall(".//ViewSetup"):
        if int(view_setup.findtext("id")) != int(setup):
            continue
        size_text = view_setup.findtext("size")
        if size_text is None:
            break
        size = np.asarray(
            [int(float(value)) for value in size_text.replace(",", " ").split()],
            dtype=np.int64,
        )
        if size.shape != (3,):
            raise RuntimeError(f"Setup {setup} does not have an XYZ image size")
        return size
    raise KeyError(f"Setup {setup} has no image size in the XML")


def setup_transform(root, setup, timepoint):
    for registration in root.findall(".//ViewRegistration"):
        if int(registration.get("setup")) != int(setup):
            continue
        if int(registration.get("timepoint", 0)) != int(timepoint):
            continue

        composed = np.eye(4, dtype=np.float64)
        for view_transform in registration.findall("ViewTransform"):
            affine = view_transform.findtext("affine")
            if affine:
                composed = composed @ affine_matrix(affine)
        return composed

    raise KeyError(
        f"Setup {setup} has no transform at timepoint {timepoint} in the XML"
    )


def apply_affine(points, matrix):
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float64)
    homogeneous = np.column_stack(
        [points, np.ones(len(points), dtype=np.float64)]
    )
    return (homogeneous @ matrix.T)[:, :3]


def image_corners(size_xyz):
    maximum = np.asarray(size_xyz, dtype=np.float64) - 1.0
    return np.asarray(
        [
            [x, y, z]
            for x in (0.0, maximum[0])
            for y in (0.0, maximum[1])
            for z in (0.0, maximum[2])
        ],
        dtype=np.float64,
    )


def load_tile(name, xml_path, points_base, setup):
    root = read_xml(xml_path)
    size_xyz = setup_size(root, setup)
    transform = setup_transform(root, setup, TIMEPOINT)

    manifest_uri = join_uri(points_base, "manifest.json")
    manifest_json = read_json(manifest_uri)
    manifest = manifest_json.get("points", manifest_json)
    key = f"{TIMEPOINT}/{setup}/{POINT_LABEL}"
    if key not in manifest:
        available = ", ".join(sorted(str(value) for value in manifest))
        raise KeyError(
            f"Missing point entry {key!r} in {manifest_uri}. "
            f"Available entries: {available}"
        )

    point_uri = resolve_uri(points_base, manifest[key])
    point_frame = read_parquet(point_uri)
    required = ["x", "y", "z"]
    missing = [column for column in required if column not in point_frame.columns]
    if missing:
        raise KeyError(f"Point table {point_uri} is missing columns {missing}")

    points_local = point_frame[required].to_numpy(dtype=np.float64, copy=False)
    points_nominal = apply_affine(points_local, transform)
    nominal_corners = apply_affine(image_corners(size_xyz), transform)

    return Tile(
        name=name,
        setup=setup,
        xml_path=xml_path,
        points_base=points_base,
        size_xyz=size_xyz,
        transform=transform,
        points_local=points_local,
        points_nominal=points_nominal,
        image_nominal_min=np.min(nominal_corners, axis=0),
        image_nominal_max=np.max(nominal_corners, axis=0),
    )


# =============================================================================
# CROSS-TILE SUPPORT TEST
# =============================================================================

def map_source_into_target(source, target):
    target_local = apply_affine(
        source.points_nominal,
        np.linalg.inv(target.transform),
    )

    target_max = target.size_xyz.astype(np.float64) - 1.0
    below = target_local < -BOUNDARY_TOLERANCE_PX
    above = target_local > target_max + BOUNDARY_TOLERANCE_PX
    inside_by_axis = ~(below | above)

    return {
        "target_local": target_local,
        "below": below,
        "above": above,
        "inside_volume": np.all(inside_by_axis, axis=1),
    }


# =============================================================================
# REPORTING
# =============================================================================

def bounds(points):
    if len(points) == 0:
        empty = np.full(3, np.nan)
        return empty, empty
    return np.min(points, axis=0), np.max(points, axis=0)


def xyz(values):
    return "(" + ", ".join(f"{value:,.3f}" for value in values) + ")"


def pct(count, total):
    return 100.0 * count / total if total else float("nan")


def print_tile(tile):
    point_local_min, point_local_max = bounds(tile.points_local)
    point_nominal_min, point_nominal_max = bounds(tile.points_nominal)

    print(f"\n{tile.name.upper()}")
    print(f"  XML:                              {tile.xml_path}")
    print(f"  points base:                      {tile.points_base}")
    print(f"  setup:                            {tile.setup}")
    print(f"  image size xyz:                   {tuple(int(v) for v in tile.size_xyz)}")
    print(f"  detected points:                  {len(tile.points_local):,}")
    print(f"  local point min xyz:              {xyz(point_local_min)}")
    print(f"  local point max xyz:              {xyz(point_local_max)}")
    print(f"  nominal point min xyz:            {xyz(point_nominal_min)}")
    print(f"  nominal point max xyz:            {xyz(point_nominal_max)}")
    print(f"  nominal image min xyz:            {xyz(tile.image_nominal_min)}")
    print(f"  nominal image max xyz:            {xyz(tile.image_nominal_max)}")


def print_support(source, target, mapping):
    total = len(source.points_local)
    inside = int(np.count_nonzero(mapping["inside_volume"]))
    outside = total - inside

    print(f"\n{source.name} points mapped into {target.name} image coordinates")
    print(
        f"  inside target XYZ volume:         {inside:>10,} / {total:,} "
        f"({pct(inside, total):6.2f}%)"
    )
    print(
        f"  outside target on any axis:       {outside:>10,} / {total:,} "
        f"({pct(outside, total):6.2f}%)"
    )
    print(f"  target valid max xyz:             {xyz(target.size_xyz - 1.0)}")

    for axis_index, axis_name in enumerate(("X", "Y", "Z")):
        low = int(np.count_nonzero(mapping["below"][:, axis_index]))
        high = int(np.count_nonzero(mapping["above"][:, axis_index]))
        print(
            f"  target {axis_name} < 0:                    {low:>10,} "
            f"({pct(low, total):6.2f}%)"
        )
        print(
            f"  target {axis_name} > max:                  {high:>10,} "
            f"({pct(high, total):6.2f}%)"
        )


def print_z_bins(fixed, moving):
    shared_min = max(fixed.image_nominal_min[2], moving.image_nominal_min[2])
    shared_max = min(fixed.image_nominal_max[2], moving.image_nominal_max[2])

    print("\nSHARED NOMINAL-Z POINT COUNTS")
    if shared_max <= shared_min:
        print("  The fixed and moving images have no shared nominal-Z interval.")
        return

    edges = np.linspace(shared_min, shared_max, Z_BIN_COUNT + 1)
    fixed_counts, _ = np.histogram(fixed.points_nominal[:, 2], bins=edges)
    moving_counts, _ = np.histogram(moving.points_nominal[:, 2], bins=edges)

    print(f"  shared nominal Z: {shared_min:,.3f} through {shared_max:,.3f}")
    print("\n      z_start       z_end        fixed       moving   moving/fixed")
    for index in range(Z_BIN_COUNT):
        ratio = (
            moving_counts[index] / fixed_counts[index]
            if fixed_counts[index]
            else float("nan")
        )
        print(
            f"  {edges[index]:11.3f} {edges[index + 1]:11.3f} "
            f"{fixed_counts[index]:12,d} {moving_counts[index]:12,d} "
            f"{ratio:14.3f}"
        )


def edge_rows(source, mapping, indices):
    target = mapping["target_local"]
    return pd.DataFrame(
        {
            "src_x": source.points_local[indices, 0],
            "src_y": source.points_local[indices, 1],
            "src_z": source.points_local[indices, 2],
            "nom_z": source.points_nominal[indices, 2],
            "target_x": target[indices, 0],
            "target_y": target[indices, 1],
            "target_z": target[indices, 2],
            "inside_target": mapping["inside_volume"][indices],
        }
    )


def print_edge_rows(source, target, mapping):
    if len(source.points_local) == 0:
        return

    count = min(EDGE_ROWS, len(source.points_local))
    order = np.argsort(source.points_nominal[:, 2])
    low = order[:count]
    high = order[-count:][::-1]
    options = {
        "index": False,
        "float_format": lambda value: f"{value:10.3f}",
    }

    print(f"\n{source.name}: lowest nominal-Z points mapped into {target.name}")
    print(edge_rows(source, mapping, low).to_string(**options))
    print(f"\n{source.name}: highest nominal-Z points mapped into {target.name}")
    print(edge_rows(source, mapping, high).to_string(**options))


def main():
    fixed = load_tile(
        "fixed",
        FIXED_XML_PATH,
        FIXED_POINTS_BASE,
        FIXED_SETUP,
    )
    moving = load_tile(
        "moving",
        MOVING_XML_PATH,
        MOVING_POINTS_BASE,
        MOVING_SETUP,
    )

    fixed_to_moving = map_source_into_target(fixed, moving)
    moving_to_fixed = map_source_into_target(moving, fixed)

    print("=" * 100)
    print("SEPARATE FIXED / MOVING INTEREST-POINT Z COVERAGE")
    print("=" * 100)
    print_tile(fixed)
    print_tile(moving)

    print("\n" + "-" * 100)
    print("DO POINT COORDINATES EXIST IN THE OTHER INPUT IMAGE?")
    print_support(fixed, moving, fixed_to_moving)
    print_support(moving, fixed, moving_to_fixed)

    print_z_bins(fixed, moving)

    print("\n" + "-" * 100)
    print("LOWEST AND HIGHEST Z COORDINATES")
    print_edge_rows(fixed, moving, fixed_to_moving)
    print_edge_rows(moving, fixed, moving_to_fixed)

    print("\n" + "-" * 100)
    print("INTERPRETATION")
    print("  * target Z < 0 or target Z > max means the other input has no image")
    print("    slice at that coordinate, so a match is impossible there.")
    print("  * inside target XYZ means both inputs contain image data at that")
    print("    coordinate. Missing matches there are due to detection, content,")
    print("    nonlinear change, or matching rather than the input bounding box.")
    print("  * Calibration converts each local Z coordinate into the same nominal")
    print("    scale; it does not create the slices missing from the shorter input.")
    print("=" * 100)


if __name__ == "__main__":
    main()
