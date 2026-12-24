import math

"""
Select an OME-Zarr pyramid level for the requested downsampling.

1. Validate that requested XY and Z factors are positive powers of two.
2. Read multiscale metadata and validate the dataset list and spatial axes.
3. Calculate each level's XYZ downsampling relative to the base level
   using its scale transformations.
4. Select the level with the greatest combined downsampling whose factors
   are powers of two and divide the requested factors without exceeding them.
5. Fall back to the base level when no suitable higher level is available.
6. Return the selected level, base and selected paths, stored downsampling
   factors, and remaining factors to apply after loading.
"""

class ZarrLevelSelector:
    def __init__(self, dsxy, dsz):
        self.dsxy = self.validate_factor(dsxy)
        self.dsz = self.validate_factor(dsz)

    @staticmethod
    def validate_factor(value):
        factor = int(value)

        if factor != value or factor < 1 or factor & (factor - 1):
            raise ValueError(
                f"Downsampling must be a positive power of two: {value}"
            )

        return factor

    @staticmethod
    def scale_xyz(dataset, axes):
        """Read XYZ scale from a pyramid level's metadata."""
        scales = [
            transform["scale"]
            for transform in dataset.get("coordinateTransformations", [])
            if transform.get("type") == "scale"
        ]

        if not scales:
            return None

        if any(len(scale) != len(axes) for scale in scales):
            raise ValueError(
                "Zarr scale dimensions do not match the axes"
            )

        result = tuple(
            math.prod(
                float(scale[axes.index(axis)])
                for scale in scales
            )
            for axis in "xyz"
        )

        if any(
            not math.isfinite(value) or value <= 0
            for value in result
        ):
            raise ValueError(
                "Zarr spatial scales must be finite and positive"
            )

        return result

    def run(self, metadata):
        """
        Accept root .zattrs or zarr.json metadata.

        Return the selected dataset path, its XYZ downsampling factors,
        and the remaining XYZ factors to apply after loading.
        """
        attrs = metadata.get("attributes", metadata)
        multiscales = attrs.get("multiscales") or (
            attrs.get("ome") or {}
        ).get("multiscales")

        if not multiscales or len(multiscales) != 1:
            raise ValueError(
                "Expected one multiscale image in the Zarr metadata"
            )

        multiscale = multiscales[0]
        datasets = multiscale.get("datasets") or []

        if not datasets:
            raise ValueError(
                "No pyramid datasets found in the Zarr metadata"
            )

        axes = [
            str(
                axis["name"] if isinstance(axis, dict) else axis
            ).lower()
            for axis in multiscale.get("axes", [])
        ]

        if (
            len(set(axes)) != len(axes)
            or not all(axis in axes for axis in "xyz")
        ):
            raise ValueError(
                "Multiscale metadata must declare distinct X, Y, Z axes"
            )

        requested = (self.dsxy, self.dsxy, self.dsz)
        base_scale = self.scale_xyz(datasets[0], axes)

        best_level = 0
        best_factors = (1, 1, 1)

        for level, dataset in enumerate(datasets[1:], start=1):
            scale = self.scale_xyz(dataset, axes)

            # Keep the base level if the scale cannot be established.
            if scale is None or base_scale is None:
                continue

            ratios = tuple(
                value / base
                for value, base in zip(scale, base_scale)
            )
            factors = tuple(round(ratio) for ratio in ratios)

            # Accept integer power-of-two factors only.
            if not all(
                math.isclose(
                    ratio, factor, rel_tol=1e-6, abs_tol=1e-6
                )
                and factor >= 1
                and not (factor & (factor - 1))
                for ratio, factor in zip(ratios, factors)
            ):
                continue

            # The stored level must not exceed requested downsampling.
            if not all(
                factor <= target and target % factor == 0
                for factor, target in zip(factors, requested)
            ):
                continue

            if math.prod(factors) > math.prod(best_factors):
                best_level = level
                best_factors = factors

        return {
            "level": best_level,
            "base_path": str(datasets[0]["path"]),
            "level_path": str(datasets[best_level]["path"]),
            "level_downsample_xyz": best_factors,
            "remaining_downsample_xyz": tuple(
                target // factor
                for target, factor in zip(requested, best_factors)
            ),
        }
    