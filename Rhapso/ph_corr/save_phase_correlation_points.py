import json
import fsspec
import numpy as np
import pandas as pd

"""
Save phase-correlation endpoints as interest points for the existing solver.

1. Load the existing point manifest and index, or initialize them if absent.
2. Build point tables in downsampled XYZ voxel coordinates, preserving input
   order so point IDs match the row indices referenced by correspondences.
3. Save each view's points as Parquet under the specified label, with
   sequential point IDs and NaN intensity values.
4. Merge output paths and point counts into the manifest and index,
   replacing entries for the same timepoint, setup, and label.
5. Write the updated manifest and point index, preserving unrelated entries.
"""

class SavePhaseCorrelationPoints:
    def __init__(self, points_by_view, n5_output_path, label):
        """Store per-view coordinates, the output prefix, and the point label."""
        self.points_by_view = points_by_view
        self.alignment_prefix = str(n5_output_path).rstrip("/")
        self.label = str(label)

    def join_uri(self, *parts):
        """Join path components while preserving the first component's URI scheme."""
        return "/".join(
            str(part).strip("/") if i > 0 else str(part).rstrip("/")
            for i, part in enumerate(parts)
            if part is not None
        )

    def get_fs_and_path(self, uri):
        """Resolve a local or remote URI to its filesystem and path."""
        return fsspec.core.url_to_fs(uri)

    def ensure_parent_dir(self, uri):
        """Resolve the filesystem and path, creating the parent directory if needed."""
        fs, path = self.get_fs_and_path(uri)
        parent = path.rsplit("/", 1)[0] if "/" in path else ""

        if parent:
            fs.makedirs(parent, exist_ok=True)

        return fs, path

    def exists(self, uri):
        """Check whether a local or remote path exists."""
        fs, path = self.get_fs_and_path(uri)

        return fs.exists(path)

    def read_json(self, uri):
        """Read JSON from a local or remote source."""
        fs, path = self.get_fs_and_path(uri)

        with fs.open(path, "r") as f:
            return json.load(f)

    def write_json(self, uri, obj):
        """Write formatted JSON to a local or remote destination."""
        fs, path = self.ensure_parent_dir(uri)

        with fs.open(path, "w") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write("\n")

    def read_parquet(self, uri):
        """Read a local or remote Parquet table into a DataFrame."""
        fs, path = self.get_fs_and_path(uri)

        with fs.open(path, "rb") as f:
            return pd.read_parquet(f, engine="pyarrow")

    def write_parquet(self, uri, df):
        """Write a DataFrame as Parquet without its pandas index."""
        fs, path = self.ensure_parent_dir(uri)

        with fs.open(path, "wb") as f:
            df.to_parquet(f, engine="pyarrow", index=False)

    def point_relative_path(self, timepoint, setup):
        """Return the point table path relative to the output prefix."""
        return (
            f"points/"
            f"timepoint={int(timepoint)}/"
            f"setup={int(setup)}/"
            f"label={self.label}/"
            f"points.parquet"
        )

    def manifest_uri(self):
        """Return the root interest-point manifest location."""
        return self.join_uri(self.alignment_prefix, "manifest.json")

    def point_index_uri(self):
        """Return the root point index location."""
        return self.join_uri(self.alignment_prefix, "point_index.parquet")

    def points_to_dataframe(self, coordinates):
        """Build an XYZ point table with sequential IDs and NaN intensities.

        Preserve coordinate order because correspondences reference positional
        row indices. These rows must not be reordered after matches are written.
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
        """Load the existing interest-point manifest or initialize an empty one."""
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
        """Load the existing point index or return an empty table with its columns."""
        uri = self.point_index_uri()

        if self.exists(uri):
            return self.read_parquet(uri)

        return pd.DataFrame(
            columns=["timepoint", "setup", "label", "path", "num_points"]
        )

    def save_points(self):
        """Save each view's point table and merge its metadata into existing outputs.

        Replace manifest and index entries for matching timepoint, setup, and
        label combinations while preserving unrelated entries.
        """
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
        """Save points and update their metadata, skipping an empty view mapping."""
        if not self.points_by_view:
            print("No phase correlation points to save")
            return

        self.save_points()
        print(f"Phase Correlation Points Saved ({len(self.points_by_view)} views)")
