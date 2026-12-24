from itertools import combinations
import numpy as np
from functools import partial

"""
Generate phase-correlation pairs 

1. Compose each view's registration transforms.
2. Calculate world-space bounding boxes from tile sizes and transforms.
3. Compare views within each timepoint, or across all timepoints for split-affine.
4. Select overlapping pairs using shared-extent thresholds and the diagonal
   setting, or padded bounding-box overlap for split-affine.
5. Return the selected pairs with view identifiers, labels, and registrations.
"""

class GeneratePairs:
    def __init__(self, data_global, match_type, label, include_diagonals):
        self.data_global = data_global
        self.match_type = match_type
        self.label = label
        self.include_diagonals = include_diagonals

    def transform_matrix(self, view):
        """Compose registrations in the same order as phase correlation."""
        matrix = np.eye(4, dtype=float)

        for model in self.data_global["viewRegistrations"][view]:
            values = np.fromstring(
                str(model["affine"]).replace(",", " "),
                sep=" ",
                dtype=float,
            )

            if values.size != 12 or not np.all(np.isfinite(values)):
                raise ValueError(
                    f"Expected 12 finite affine values for view {view}"
                )

            transform = np.eye(4, dtype=float)
            transform[:3, :4] = values.reshape(3, 4)
            matrix = matrix @ transform

        return matrix

    def bounding_box(self, view):
        """Return world-space XYZ bounds of a full-resolution tile."""
        setup = view[1]
        setups = self.data_global["viewSetup"]["byId"]

        if setup not in setups:
            raise ValueError(f"No viewSetup metadata for view {view}")

        size = np.asarray(setups[setup]["size"], dtype=float)

        if (
            size.shape != (3,)
            or not np.all(np.isfinite(size))
            or np.any(size < 1)
        ):
            raise ValueError(
                f"Expected three positive XYZ dimensions for view {view}"
            )

        matrix = self.transform_matrix(view)
        contributions = matrix[:3, :3] * (size - 1.0)

        minimum = (
            matrix[:3, 3]
            + np.minimum(contributions, 0.0).sum(axis=1)
        )
        maximum = (
            matrix[:3, 3]
            + np.maximum(contributions, 0.0).sum(axis=1)
        )

        return minimum, maximum

    @staticmethod
    def is_face_neighbor(box_a, box_b, include_diagonals):
        """Require positive overlap on all axes and 50% shared extent
        on at least one axis with diagonals enabled, otherwise two axes.
        """
        min_shared_fraction = 0.5

        minimum_a, maximum_a = box_a
        minimum_b, maximum_b = box_b

        shared = (
            np.minimum(maximum_a, maximum_b)
            - np.maximum(minimum_a, minimum_b)
        )

        if np.any(shared <= 0):
            return False

        extent_a = maximum_a - minimum_a
        extent_b = maximum_b - minimum_b

        shared_fraction = shared / np.maximum(
            np.minimum(extent_a, extent_b),
            1e-9,
        )

        min_axes = 1 if include_diagonals else 2
        return np.count_nonzero(shared_fraction >= min_shared_fraction) >= min_axes

    @staticmethod
    def overlaps_for_split(box_a, box_b):
        """Preserve the existing padded overlap test for split-affine."""
        minimum_a, maximum_a = box_a
        minimum_b, maximum_b = box_b

        minimum_a = np.rint(minimum_a) - 1
        maximum_a = np.rint(maximum_a) + 1
        minimum_b = np.rint(minimum_b) - 1
        maximum_b = np.rint(maximum_b) + 1

        return bool(
            np.all(
                (maximum_a >= minimum_b)
                & (maximum_b >= minimum_a)
            )
        )

    def generate_pairs(self):
        """
        Return process_pairs and view_registrations.
        """
        view_registrations = self.data_global.get("viewRegistrations")

        if not view_registrations:
            raise ValueError(
                "Phase correlation requires XML viewRegistrations"
            )

        views = sorted(view_registrations)
        boxes = {
            view: self.bounding_box(view)
            for view in views
        }

        if self.match_type == "split-affine":
            # Preserve the existing split-affine behavior:
            # consider all views, including across timepoints.
            groups = [views]
            accepts = self.overlaps_for_split
        else:
            timepoint_groups = {}

            for view in views:
                timepoint_groups.setdefault(view[0], []).append(view)

            groups = timepoint_groups.values()
            accepts = partial(self.is_face_neighbor, include_diagonals=self.include_diagonals)

        process_pairs = []

        for group in groups:
            for view_a, view_b in combinations(group, 2):
                if not accepts(boxes[view_a], boxes[view_b]):
                    continue

                view_a_str = (
                    f"(tpId={view_a[0]}, setupId={view_a[1]})"
                )
                view_b_str = (
                    f"(tpId={view_b[0]}, setupId={view_b[1]})"
                )

                process_pairs.append(
                    (
                        view_a,
                        view_b,
                        view_a_str,
                        view_b_str,
                        self.label,
                    )
                )

        return process_pairs, view_registrations

    def run(self):
        result = self.generate_pairs()
        print(f"Phase Correlation Pairs Generated: {len(result[0])}")

        return result