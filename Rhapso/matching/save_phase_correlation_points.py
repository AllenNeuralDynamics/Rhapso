import json

import fsspec
import numpy as np
import pandas as pd

"""
Save Phase Correlation Points writes the cutout centres as interest points so the
existing solver can consume phase-correlation results as ordinary correspondences.

Rhapso's match format stores correspondences as point-ID references -- source_point_id
and target_point_id are positional row indices into a view's points.parquet -- so a
measured shift only becomes a constraint once both of its endpoints exist as points. This
mirrors Rhapso/split_dataset/save_points.py, which does the same thing for split
"fake points", including merging into the manifest and point index that detection wrote
rather than replacing them.

Points are written in each view's downsampled xyz voxel coordinates, matching the
"coordinate_order": "x,y,z" the manifest declares and the space
Rhapso/detection/save_interest_points.py writes.
"""


class SavePhaseCorrelationPoints:
    def __init__(self, points_by_view, n5_output_path, label):
        self.points_by_view = points_by_view
        self.alignment_prefix = str(n5_output_path).rstrip("/")
        self.label = str(label)

    def join_uri(self, *parts):
        return "/".join(
            str(part).strip("/") if i > 0 else str(part).rstrip("/")
            for i, part in enumerate(parts)
            if part is not None
        )

    def get_fs_and_path(self, uri):
        return fsspec.core.url_to_fs(uri)

    def ensure_parent_dir(self, uri):
        fs, path = self.get_fs_and_path(uri)
        parent = path.rsplit("/", 1)[0] if "/" in path else ""

        if parent:
            fs.makedirs(parent, exist_ok=True)

        return fs, path

    def exists(self, uri):
        fs, path = self.get_fs_and_path(uri)

        return fs.exists(path)

    def read_json(self, uri):
        fs, path = self.get_fs_and_path(uri)

        with fs.open(path, "r") as f:
            return json.load(f)

    def write_json(self, uri, obj):
        fs, path = self.ensure_parent_dir(uri)

        with fs.open(path, "w") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write("\n")

    def read_parquet(self, uri):
        fs, path = self.get_fs_and_path(uri)

        with fs.open(path, "rb") as f:
            return pd.read_parquet(f, engine="pyarrow")

    def write_parquet(self, uri, df):
        fs, path = self.ensure_parent_dir(uri)

        with fs.open(path, "wb") as f:
            df.to_parquet(f, engine="pyarrow", index=False)

    def point_relative_path(self, timepoint, setup):
        return (
            f"points/"
            f"timepoint={int(timepoint)}/"
            f"setup={int(setup)}/"
            f"label={self.label}/"
            f"points.parquet"
        )

    def manifest_uri(self):
        return self.join_uri(self.alignment_prefix, "manifest.json")

    def point_index_uri(self):
        return self.join_uri(self.alignment_prefix, "point_index.parquet")

    def points_to_dataframe(self, coordinates):
        """
        Build the points table. point_id is the row index, which is what correspondences
        reference -- so these rows must never be reordered after the matches are written.
        """
        coords = np.asarray(coordinates, dtype=np.float64).reshape(-1, 3)

        return pd.DataFrame(
            {
                "point_id": np.arange(len(coords), dtype=np.uint64),
                "x": coords[:, 0],
                "y": coords[:, 1],
                "z": coords[:, 2],
                "intensity": np.full(len(coords), np.nan, dtype=np.float32),
            }
        )

    def load_manifest(self):
        uri = self.manifest_uri()

        if self.exists(uri):
            return self.read_json(uri)

        return {
            "format": "rhapso-interest-points",
            "format_version": 1,
            "coordinate_order": "x,y,z",
            "storage": {
                "point_index": "point_index.parquet",
                "points_root": "points/",
            },
            "points": {},
            "detection": {},
        }

    def load_point_index(self):
        uri = self.point_index_uri()

        if self.exists(uri):
            return self.read_parquet(uri)

        return pd.DataFrame(
            columns=["timepoint", "setup", "label", "path", "num_points"]
        )

    def save_points(self):
        manifest = self.load_manifest()
        manifest.setdefault("points", {})
        manifest.setdefault("storage", {})
        manifest.setdefault("detection", {})

        manifest["format"] = "rhapso-interest-points"
        manifest["format_version"] = 1
        manifest["coordinate_order"] = "x,y,z"
        manifest["storage"]["point_index"] = "point_index.parquet"
        manifest["storage"]["points_root"] = "points/"

        old_index_df = self.load_point_index()
        new_index_rows = []

        for (timepoint, setup), coordinates in sorted(self.points_by_view.items()):
            points_df = self.points_to_dataframe(coordinates)
            rel_path = self.point_relative_path(timepoint, setup)

            self.write_parquet(
                self.join_uri(self.alignment_prefix, rel_path), points_df
            )

            manifest["points"][f"{int(timepoint)}/{int(setup)}/{self.label}"] = rel_path

            new_index_rows.append(
                {
                    "timepoint": int(timepoint),
                    "setup": int(setup),
                    "label": self.label,
                    "path": rel_path,
                    "num_points": int(len(points_df)),
                }
            )

        index_df = pd.concat(
            [old_index_df, pd.DataFrame(new_index_rows)], ignore_index=True
        )
        index_df = (
            index_df
            .drop_duplicates(["timepoint", "setup", "label"], keep="last")
            .sort_values(["timepoint", "setup", "label"])
            .reset_index(drop=True)
        )

        index_df["timepoint"] = index_df["timepoint"].astype("int32")
        index_df["setup"] = index_df["setup"].astype("int32")
        index_df["label"] = index_df["label"].astype(str)
        index_df["path"] = index_df["path"].astype(str)
        index_df["num_points"] = index_df["num_points"].astype("int64")

        self.write_json(self.manifest_uri(), manifest)
        self.write_parquet(self.point_index_uri(), index_df)

    def run(self):
        """
        Executes the entry point of the script.
        """
        if not self.points_by_view:
            print("No phase correlation points to save")
            return

        self.save_points()
        print(f"Phase Correlation Points Saved ({len(self.points_by_view)} views)")
