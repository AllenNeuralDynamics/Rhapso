import numpy as np

"""
Overlap Cutouts turns a pair of overlapping tiles into the list of boxes to correlate.

The current layout decides everything here: the composed view registrations say where
each tile sits, their intersection is the region worth correlating, and the boxes are
placed inside that intersection. Both tiles' boxes describe the same physical region
under the current layout, so a perfect layout would correlate to a zero shift and the
measured shift is exactly the layout's error.

Coordinates are inclusive integer bounds in each tile's own downsampled xyz voxel space,
which is the space the interest-point store uses.
"""


class OverlapCutouts:
    def __init__(self, cutout_mode="grid", cutout_size=(128, 128, 64),
                 grid_counts=(3, 3, 2), max_cutout=(512, 512, 256),
                 edge_margin=(0, 0, 0), min_cutout=(16, 16, 8)):
        self.cutout_mode = cutout_mode
        self.cutout_size = np.asarray(cutout_size, dtype=np.int64)
        self.grid_counts = np.asarray(grid_counts, dtype=np.int64)
        self.max_cutout = np.asarray(max_cutout, dtype=np.int64)
        self.min_cutout = np.asarray(min_cutout, dtype=np.int64)
        self.edge_margin_low, self.edge_margin_high = self.parse_edge_margin(edge_margin)

    def parse_edge_margin(self, edge_margin):
        """
        Accept either (x, y, z) for a symmetric trim or ((x, y, z), (x, y, z)) for
        separate low-side and high-side trims.

        Per-side matters. A seam sits at one tile's HIGH edge and the other's LOW edge,
        so a symmetric margin eats the overlap from both directions at once -- a 25
        voxel trim on a 35 voxel overlap leaves 10 usable voxels and every cutout gets
        dropped. Scan flyback only corrupts the end of each line, so the useful setting
        is high-side only: ((0, 0, 0), (25, 0, 0)).
        """
        margin = np.asarray(edge_margin, dtype=np.int64)

        if margin.shape == (3,):
            return margin.copy(), margin.copy()

        if margin.shape == (2, 3):
            return margin[0].copy(), margin[1].copy()

        raise ValueError(
            "edge_margin must be (x, y, z) or ((x, y, z), (x, y, z)) for (low, high), "
            f"got shape {margin.shape}"
        )

    # ------------------------------------------------------------------
    def world_bounds(self, matrix, size):
        """
        World-space axis-aligned bounds of a tile's voxel box under `matrix`.

        Same accumulate-the-signed-contributions trick as
        GeneratePairs.get_bounding_boxes and OverlapDetection.estimate_bounds; kept in
        terms of the 4x4 so callers can pass a composed registration directly.
        """
        matrix = np.asarray(matrix, dtype=float)

        if matrix.shape == (3, 4):
            matrix = np.vstack([matrix, [0.0, 0.0, 0.0, 1.0]])

        linear = matrix[:3, :3]
        translation = matrix[:3, 3]

        minimum = translation.copy()
        maximum = translation.copy()
        extents = np.asarray(size, dtype=float) - 1.0

        for out_axis in range(3):
            for in_axis in range(3):
                contribution = extents[in_axis] * linear[out_axis, in_axis]

                if contribution < 0:
                    minimum[out_axis] += contribution
                else:
                    maximum[out_axis] += contribution

        return minimum, maximum

    def usable_box(self, size):
        """
        A tile's own voxel box after trimming the configured margins off each axis.

        This is where scan artifacts get excluded -- for the PS-OCT data the last ~25
        columns of every x scan line carry flyback ringing, and correlating against them
        biases the match.
        """
        size = np.asarray(size, dtype=np.int64)

        return self.edge_margin_low.copy(), size - 1 - self.edge_margin_high

    def intersect(self, lower_a, upper_a, lower_b, upper_b):
        """
        Intersection of two inclusive boxes, or None when they do not meet.
        """
        lower = np.maximum(lower_a, lower_b)
        upper = np.minimum(upper_a, upper_b)

        if np.any(upper < lower):
            return None

        return lower, upper

    # ------------------------------------------------------------------
    def overlap_in_a(self, matrix_a, size_a, matrix_b, size_b):
        """
        The overlap region expressed in tile A's voxel coordinates, honouring both tiles'
        edge margins.

        Tile B's world bounds are pulled back through A's inverse registration, so the
        result is a box in A's own index space that both tiles cover.
        """
        b_min, b_max = self.world_bounds(matrix_b, size_b)

        matrix_a = np.asarray(matrix_a, dtype=float)

        if matrix_a.shape == (3, 4):
            matrix_a = np.vstack([matrix_a, [0.0, 0.0, 0.0, 1.0]])

        inverse_a = np.linalg.inv(matrix_a)

        # map the 8 corners of B's world box back into A's index space
        corners = np.array(
            [[x, y, z, 1.0]
             for x in (b_min[0], b_max[0])
             for y in (b_min[1], b_max[1])
             for z in (b_min[2], b_max[2])]
        )
        local = (inverse_a @ corners.T).T[:, :3]

        b_in_a_lower = np.floor(local.min(axis=0)).astype(np.int64)
        b_in_a_upper = np.ceil(local.max(axis=0)).astype(np.int64)

        a_lower, a_upper = self.usable_box(size_a)

        return self.intersect(a_lower, a_upper, b_in_a_lower, b_in_a_upper)

    def a_to_b(self, point_a, matrix_a, matrix_b):
        """
        Map a point from tile A's voxel space into tile B's, through world space.
        """
        for matrix in (matrix_a, matrix_b):
            if np.asarray(matrix).shape == (3, 4):
                raise ValueError("pass composed 4x4 matrices")

        world = np.asarray(matrix_a, dtype=float) @ np.append(
            np.asarray(point_a, dtype=float), 1.0
        )
        local_b = np.linalg.inv(np.asarray(matrix_b, dtype=float)) @ world

        return local_b[:3]

    # ------------------------------------------------------------------
    def box_centers(self, lower, upper):
        """
        Centres of the boxes to correlate inside an inclusive overlap box.

        In single mode that is the overlap's own centre. In grid mode the centres are
        spread evenly with a half-step inset, so no box hangs off the overlap edge.

        Grid mode is not a nicety. One shift per tile pair constrains translation only;
        the solver's affine fit needs at least four correspondences per tile and raises
        on a rank-deficient fit, so an affine stage has nothing to work with until each
        overlap contributes several well-spread measurements.
        """
        span = upper - lower + 1

        if self.cutout_mode == "single":
            size = np.minimum(span, self.max_cutout)
            center = (lower + upper) / 2.0

            return [center], size

        if self.cutout_mode != "grid":
            raise ValueError(
                f"unknown cutout_mode {self.cutout_mode!r}, expected 'single' or 'grid'"
            )

        size = np.minimum(self.cutout_size, span)
        counts = np.maximum(self.grid_counts, 1)

        # a box of `size` centred at c needs c - size/2 >= lower, so the usable band of
        # centres is inset by half a box at each end
        axes = []

        for axis in range(3):
            half = size[axis] / 2.0
            low = lower[axis] + half
            high = upper[axis] + 1 - half

            if high < low:
                axes.append(np.array([(lower[axis] + upper[axis]) / 2.0]))
                continue

            count = int(counts[axis])

            if count == 1:
                axes.append(np.array([(low + high) / 2.0]))
                continue

            axes.append(np.linspace(low, high, count))

        centers = [
            np.array([x, y, z])
            for x in axes[0]
            for y in axes[1]
            for z in axes[2]
        ]

        return centers, size

    def paired_boxes(self, center_a, delta, size, overlap, b_limits):
        """
        Place matched boxes in both tiles, clipping them JOINTLY.

        Clipping each tile's box into its own usable range independently is wrong and
        fails silently: with an edge margin only B's box slides, so box_a and box_b stop
        describing the same physical region and the measured shift is offset by however
        far B moved. Instead solve for the single band of box_a origins that keeps both
        boxes legal, then derive box_b from the chosen origin.

        `delta` is the A-minus-B index offset, so box_b_lower = box_a_lower - delta.
        """
        size = np.asarray(size, dtype=np.int64)

        if np.any(size < self.min_cutout):
            return None

        lower_a, upper_a = overlap
        lower_b, upper_b = b_limits
        delta = np.rint(np.asarray(delta, dtype=float)).astype(np.int64)

        low = np.maximum(lower_a, lower_b + delta)
        high = np.minimum(upper_a - size + 1, upper_b - size + 1 + delta)

        if np.any(high < low):
            return None

        desired = np.rint(np.asarray(center_a, dtype=float) - size / 2.0).astype(np.int64)
        box_a_lower = np.clip(desired, low, high)
        box_b_lower = box_a_lower - delta

        return (
            (box_a_lower, box_a_lower + size - 1),
            (box_b_lower, box_b_lower + size - 1),
        )

    # ------------------------------------------------------------------
    def cutouts(self, matrix_a, size_a, matrix_b, size_b):
        """
        Boxes to correlate, as a list of dicts with matched boxes in both tiles.

        Each entry's box_a and box_b describe the same physical region under the current
        layout and have identical shape, which is what phase correlation requires.
        """
        overlap = self.overlap_in_a(matrix_a, size_a, matrix_b, size_b)

        if overlap is None:
            return []

        lower_a, upper_a = overlap
        centers, size = self.box_centers(lower_a, upper_a)

        b_limits = self.usable_box(size_b)
        results = []

        for center in centers:
            center_b = self.a_to_b(center, matrix_a, matrix_b)
            placed = self.paired_boxes(
                center, np.asarray(center) - center_b, size, overlap, b_limits
            )

            if placed is None:
                continue

            box_a, box_b = placed
            results.append(
                {
                    "box_a": box_a,
                    "box_b": box_b,
                    # report the centres the boxes actually landed on, not the requested
                    # ones, so downstream diagnostics match the data that was compared
                    "center_a": (box_a[0] + box_a[1]) / 2.0,
                    "center_b": (box_b[0] + box_b[1]) / 2.0,
                    "size": size.copy(),
                }
            )

        return results

    def run(self, matrix_a, size_a, matrix_b, size_b):
        """
        Executes the entry point of the script.
        """
        return self.cutouts(matrix_a, size_a, matrix_b, size_b)
