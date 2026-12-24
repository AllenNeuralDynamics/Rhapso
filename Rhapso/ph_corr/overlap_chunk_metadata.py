import numpy as np

"""
Build paired read boxes for the full shared downsampled overlap.

1. Compose each view's voxel-to-world registration matrix.
2. Resolve tile image paths through the supplied tile volume reader.
3. Validate tile sizes and affine registrations.
4. Require both tiles in each pair to share the same linear registration.
5. Convert their relative translation to an integer downsampled-grid offset.
6. Find the full shared usable overlap, skipping pairs with fewer than
   three downsampled voxels along any axis.
7. Return paired bounding boxes and centers in full-resolution XYZ coordinates,
   together with view identifiers and file paths, without reading image pixels.
"""

class OverlapChunkMetadata:
    def __init__(self, dsxy, dsz):
        """Store the configured XY and Z downsampling factors in XYZ order."""
        self.factors = np.asarray((dsxy, dsxy, dsz), dtype=np.int64)

    @staticmethod
    def compose_matrix(view_registrations, view):
        """Compose a view's voxel-to-world registration in stored order."""
        matrix = np.eye(4, dtype=float)

        for model in view_registrations.get(view, []):
            values = np.fromstring(
                str(model["affine"]).replace(",", " "),
                sep=" ",
                dtype=float,
            )

            if values.size != 12:
                raise ValueError(
                    f"Expected 12 affine values for view {view}, "
                    f"got {values.size}"
                )

            transform = np.eye(4, dtype=float)
            transform[:3, :4] = values.reshape(3, 4)
            matrix = matrix @ transform

        return matrix

    @staticmethod
    def _xyz(value, name, minimum):
        """Validate three finite integer XYZ values and return an integer array."""
        values = np.asarray(value, dtype=float)

        if (
            values.shape != (3,)
            or not np.all(np.isfinite(values))
            or np.any(values < minimum)
            or np.any(values != np.floor(values))
        ):
            raise ValueError(
                f"{name} must be three finite integers >= {minimum}"
            )

        return values.astype(np.int64)

    @staticmethod
    def _matrix(matrix):
        """Validate and return a finite 4x4 affine registration matrix."""
        matrix = np.asarray(matrix, dtype=float)

        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError(
                "Full-overlap correlation requires a finite 4x4 matrix"
            )

        if not np.allclose(matrix[3], (0, 0, 0, 1)):
            raise ValueError(
                "Full-overlap correlation requires an affine matrix"
            )

        return matrix

    def _usable_grid(self, size):
        """Return zero-based XYZ grid bounds with an exclusive stop,
        omitting incomplete downsampling blocks at the tile edges.
        """
        size = self._xyz(size, "tile size", 1)

        return np.zeros(3, dtype=np.int64), size // self.factors

    def iter_pair(
        self, view_a, view_b, view_a_str, view_b_str,
        file_path_a, file_path_b, matrix_a, size_a, matrix_b, size_b,
    ):
        """Yield metadata for the full shared overlap on a common voxel grid.

        Require matching linear registrations and round the relative translation
        to the nearest downsampled voxel. Yield nothing when the overlap contains
        fewer than three downsampled voxels along any axis.

        Bounding boxes use inclusive full-resolution XYZ coordinates. Centers
        and overlap size are also expressed in full-resolution voxel units.
        """
        matrix_a = self._matrix(matrix_a)
        matrix_b = self._matrix(matrix_b)
        relative = np.linalg.solve(matrix_b, matrix_a)

        if not np.allclose(
            relative[:3, :3],
            np.eye(3),
            rtol=1e-6,
            atol=1e-6,
        ):
            raise ValueError(
                f"{view_a_str} / {view_b_str}: full-overlap correlation "
                "requires both tiles to have the same linear registration"
            )

        a_lower, a_stop = self._usable_grid(size_a)
        b_lower, b_stop = self._usable_grid(size_b)

        delta = np.rint(
            -relative[:3, 3] / self.factors
        ).astype(np.int64)

        lower = np.maximum(a_lower, b_lower + delta)
        stop = np.minimum(a_stop, b_stop + delta)

        if np.any(stop - lower < 3):
            return

        center_a = (lower + stop - 1) / 2.0 * self.factors
        center_b = center_a - delta * self.factors

        box_a = (
            lower * self.factors,
            stop * self.factors - 1,
        )
        box_b = (
            (lower - delta) * self.factors,
            (stop - delta) * self.factors - 1,
        )

        yield {
            "view_a": tuple(int(v) for v in view_a),
            "view_b": tuple(int(v) for v in view_b),
            "view_a_str": view_a_str,
            "view_b_str": view_b_str,
            "file_path_a": str(file_path_a),
            "file_path_b": str(file_path_b),
            "box": {
                "box_a": tuple(bound.tolist() for bound in box_a),
                "box_b": tuple(bound.tolist() for bound in box_b),
                "size": ((stop - lower) * self.factors).tolist(),
                "center_a": center_a.tolist(),
                "center_b": center_b.tolist(),
            },
        }

    def run(
        self, process_pairs, data_global, view_registrations,
        image_file_prefix, reader,
    ):
        """Build overlap metadata for all generated view pairs.

        Use the supplied tile volume reader to resolve image paths.
        Pairs without sufficient usable overlap contribute no metadata.
        """
        metadata = []
        setups = data_global["viewSetup"]["byId"]

        for view_a, view_b, view_a_str, view_b_str, _label in process_pairs:
            file_path_a = reader.file_path_for_setup(
                data_global,
                view_a[1],
                image_file_prefix,
            )
            file_path_b = reader.file_path_for_setup(
                data_global,
                view_b[1],
                image_file_prefix,
            )

            matrix_a = self.compose_matrix(view_registrations, view_a)
            matrix_b = self.compose_matrix(view_registrations, view_b)

            metadata.extend(
                self.iter_pair(
                    view_a,
                    view_b,
                    view_a_str,
                    view_b_str,
                    file_path_a,
                    file_path_b,
                    matrix_a,
                    setups[view_a[1]]["size"],
                    matrix_b,
                    setups[view_b[1]]["size"],
                )
            )

        return metadata
    