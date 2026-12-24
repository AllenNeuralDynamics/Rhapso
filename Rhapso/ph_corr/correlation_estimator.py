from scipy import fft as scipy_fft
import numpy as np

from Rhapso.detection.difference_of_gaussian_normalized import (
    DifferenceOfGaussianNormalized as DifferenceOfGaussian,
)

"""
Estimate translation shifts between 3D image volumes in ZYX order.

1. Validate the input volumes and reject flat cutouts.
2. Clean and mean-center the data, optionally applying a Hann window
   for phase correlation.
3. Compute a phase-correlation, normalized cross-correlation (NCC),
   or template-matching surface.
4. In phase mode, rank separated candidate peaks by NCC over their
   actual image overlap.
5. Reject weak peaks, ambiguous peaks where a peak ratio is available,
   and peaks on the search boundary.
6. Keep integer shifts or refine them using centroid or quadratic fitting.
7. Enforce the configured shift limits and return the shift with
   quality diagnostics and a rejection reason when applicable.
"""

class CorrelationEstimator:
    def __init__(self, method, window, peak_mode, centroid_radius, min_peak, 
                 min_peak_ratio, exclusion_radius, max_shift, candidate_count
    ):
        self.method = method
        self.window = window
        self.peak_mode = peak_mode
        self.centroid_radius = int(centroid_radius)
        self.min_peak = float(min_peak)
        self.min_peak_ratio = float(min_peak_ratio)
        self.exclusion_radius = int(exclusion_radius)
        self.max_shift = None if max_shift is None else np.asarray(max_shift, dtype=np.int64)
        self.candidate_count = int(candidate_count)
        self.log_transform = False
        self.boundary_tolerance = 1

    def hann_window(self, shape):
        w = np.ones(shape, dtype=np.float64)

        for axis, n in enumerate(shape):
            if n < 2:
                continue

            h = np.hanning(n)
            w *= h.reshape([-1 if i == axis else 1 for i in range(len(shape))])

        return w

    def prepare(self, volume, apply_window):
        v = np.asarray(volume, dtype=np.float64)
        v = np.where(np.isfinite(v), v, 0.0)

        if self.log_transform:
            v = np.log1p(np.maximum(v, 0.0))

        v = v - v.mean()

        if apply_window:
            v = v * self.hann_window(v.shape)

        return v

    def phase_surface(self, a, b):
        """Return the phase-correlation surface and its zero-lag index."""
        fa = scipy_fft.fftn(a)
        fb = scipy_fft.fftn(b)

        cross = fa * np.conj(fb)
        cross /= np.abs(cross) + 1e-12

        surface = np.real(scipy_fft.ifftn(cross))
        center = np.asarray([n // 2 for n in surface.shape], dtype=np.int64)

        return scipy_fft.fftshift(surface), center

    def ncc_surface(self, a, b, half):
        """Score the actual overlap at each lag within the search bounds."""
        shape = np.asarray(a.shape, dtype=np.int64)
        half = np.minimum(np.asarray(half, dtype=np.int64), shape - 1)

        pad = [int(s + h) for s, h in zip(shape, half)]
        fa = scipy_fft.rfftn(a, pad)
        fb = scipy_fft.rfftn(b[::-1, ::-1, ::-1], pad)
        full = scipy_fft.irfftn(fa * fb, pad)

        pa, paa = self.prefix_sums(a), self.prefix_sums(a * a)
        pb, pbb = self.prefix_sums(b), self.prefix_sums(b * b)

        az0, az1, bz0, bz1, dz = self.span_arrays(int(half[0]), int(shape[0]))
        ay0, ay1, by0, by1, dy = self.span_arrays(int(half[1]), int(shape[1]))
        ax0, ax1, bx0, bx1, dx = self.span_arrays(int(half[2]), int(shape[2]))

        sa = self.gather_box_all(pa, az0, az1, ay0, ay1, ax0, ax1)
        saa = self.gather_box_all(paa, az0, az1, ay0, ay1, ax0, ax1)
        sb = self.gather_box_all(pb, bz0, bz1, by0, by1, bx0, bx1)
        sbb = self.gather_box_all(pbb, bz0, bz1, by0, by1, bx0, bx1)

        n = (
            (az1 - az0).astype(np.float64)[:, None, None]
            * (ay1 - ay0).astype(np.float64)[None, :, None]
            * (ax1 - ax0).astype(np.float64)[None, None, :]
        )

        va = saa - sa * sa / n
        vb = sbb - sb * sb / n

        # Lag m is stored at m + shape - 1 in the FFT output.
        zi = (dz + int(shape[0]) - 1)[:, None, None]
        yi = (dy + int(shape[1]) - 1)[None, :, None]
        xi = (dx + int(shape[2]) - 1)[None, None, :]
        sab = full[zi, yi, xi]

        with np.errstate(invalid="ignore", divide="ignore"):
            surface = (sab - sa * sb / n) / np.sqrt(va * vb)

        invalid = (n < 8) | (va <= 0.0) | (vb <= 0.0) | ~np.isfinite(surface)
        surface[invalid] = -1.0

        return surface, half.copy()

    def ncc_at_lag(self, a, b, lag):
        """Score one lag. Return -1 for flat or insufficient overlap."""
        slices_a, slices_b = [], []

        for d, n in zip(np.asarray(lag, dtype=np.int64), a.shape):
            d = int(d)
            slices_a.append(slice(max(d, 0), n + min(d, 0)))
            slices_b.append(slice(max(-d, 0), n - max(d, 0)))

        av = a[tuple(slices_a)]
        bv = b[tuple(slices_b)]
        n = av.size

        if n < 8:
            return -1.0

        sa = av.sum()
        sb = bv.sum()
        # einsum avoids copying the overlap or allocating a product array.
        saa = np.einsum("ijk,ijk->", av, av)
        sbb = np.einsum("ijk,ijk->", bv, bv)
        sab = np.einsum("ijk,ijk->", av, bv)

        va = saa - sa * sa / n
        vb = sbb - sb * sb / n

        if va <= 0.0 or vb <= 0.0:
            return -1.0

        return float((sab - sa * sb / n) / np.sqrt(va * vb))

    def top_candidates(self, surface, count):
        """Pick peaks in descending order, masking each peak’s neighborhood."""
        remaining = np.array(surface, dtype=np.float64)
        picks = []

        for _ in range(max(int(count), 1)):
            if not np.any(np.isfinite(remaining)):
                break

            index = np.unravel_index(int(np.argmax(remaining)), remaining.shape)

            if not np.isfinite(remaining[index]):
                break

            picks.append(index)

            lo = [max(0, int(p) - self.exclusion_radius) for p in index]
            hi = [min(int(s), int(p) + self.exclusion_radius + 1)
                  for p, s in zip(index, remaining.shape)]
            remaining[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = -np.inf

        return picks

    def crop_to_max_shift(self, surface, center):
        """Crop to the search bounds and return the adjusted zero-lag index."""
        if self.max_shift is None:
            return surface, np.asarray(center, dtype=np.int64)

        center = np.asarray(center, dtype=np.int64)
        lo = np.maximum(0, center - self.max_shift)
        hi = np.minimum(np.asarray(surface.shape, dtype=np.int64),
                        center + self.max_shift + 1)

        return surface[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], center - lo

    def span_arrays(self, half, n):
        """Return matching slices for each lag along one axis."""
        d = np.arange(-half, half + 1, dtype=np.int64)
        a0 = np.maximum(d, 0)
        a1 = n + np.minimum(d, 0)
        b0 = np.maximum(-d, 0)
        b1 = n - np.maximum(d, 0)

        return a0, a1, b0, b1, d

    def gather_box_all(self, p, z0, z1, y0, y1, x0, x1):
        """Sum the prefix-sum boxes for all lags by inclusion-exclusion."""
        Z0, Z1 = z0[:, None, None], z1[:, None, None]
        Y0, Y1 = y0[None, :, None], y1[None, :, None]
        X0, X1 = x0[None, None, :], x1[None, None, :]

        return (
            p[Z1, Y1, X1] - p[Z0, Y1, X1] - p[Z1, Y0, X1] - p[Z1, Y1, X0]
            + p[Z0, Y0, X1] + p[Z0, Y1, X0] + p[Z1, Y0, X0] - p[Z0, Y0, X0]
        )

    def prefix_sums(self, v):
        p = np.zeros([s + 1 for s in v.shape], dtype=np.float64)
        p[1:, 1:, 1:] = v.cumsum(0).cumsum(1).cumsum(2)

        return p

    def sliding_box_sums(self, prefix, shape):
        dz, dy, dx = shape

        return (
            prefix[dz:, dy:, dx:] - prefix[:-dz, dy:, dx:] - prefix[dz:, :-dy, dx:]
            - prefix[dz:, dy:, :-dx] + prefix[:-dz, :-dy, dx:] + prefix[:-dz, dy:, :-dx]
            + prefix[dz:, :-dy, :-dx] - prefix[:-dz, :-dy, :-dx]
        )

    def template_surface(self, window, template):
        """Score the template at each position where it fits in the window."""
        window = np.asarray(window, dtype=np.float64)
        template = np.asarray(template, dtype=np.float64)

        if window.ndim != 3 or template.ndim != 3:
            raise ValueError("expected 3D window and template volumes")

        if np.any(np.asarray(window.shape) < np.asarray(template.shape)):
            raise ValueError(
                f"window {window.shape} must be at least as large as template "
                f"{template.shape} on every axis"
            )

        n = template.size
        template_mean = template.mean()
        template_var = float(((template - template_mean) ** 2).sum())

        pad = [w + t - 1 for w, t in zip(window.shape, template.shape)]
        fw = scipy_fft.rfftn(window, pad)
        ft = scipy_fft.rfftn(template[::-1, ::-1, ::-1], pad)
        full = scipy_fft.irfftn(fw * ft, pad)

        tz, ty, tx = template.shape
        # Keep positions where the full template fits.
        numerator = full[tz - 1: window.shape[0], ty - 1: window.shape[1],
                         tx - 1: window.shape[2]]

        window_sum = self.sliding_box_sums(self.prefix_sums(window), template.shape)
        window_sq_sum = self.sliding_box_sums(self.prefix_sums(window * window), template.shape)
        window_var = window_sq_sum - window_sum * window_sum / n

        with np.errstate(invalid="ignore", divide="ignore"):
            surface = (numerator - window_sum * template_mean) / np.sqrt(
                window_var * template_var
            )

        surface[~np.isfinite(surface)] = -1.0

        return surface

    def peak_ratio(self, surface, peak_index, peak_value):
        """Compare the best peak with the strongest peak outside its neighborhood."""
        masked = surface.copy()

        lo = [max(0, int(p) - self.exclusion_radius) for p in peak_index]
        hi = [min(int(s), int(p) + self.exclusion_radius + 1)
              for p, s in zip(peak_index, surface.shape)]
        masked[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = -np.inf

        runner_up = float(np.max(masked)) if np.any(np.isfinite(masked)) else 0.0

        if runner_up <= 0.0:
            return np.inf

        return float(peak_value) / runner_up

    def centroid_offset(self, surface, peak_index):
        """Refine the peak using weights above the local correlation floor."""
        r = self.centroid_radius
        lo = [max(0, int(p) - r) for p in peak_index]
        hi = [min(int(s), int(p) + r + 1) for p, s in zip(peak_index, surface.shape)]

        window = surface[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        weights = window - window.min()
        total = float(weights.sum())

        if total <= 0.0:
            return np.zeros(3, dtype=np.float64)

        grids = np.meshgrid(
            *[np.arange(l, h, dtype=np.float64) for l, h in zip(lo, hi)],
            indexing="ij",
        )
        centroid = np.asarray([float((g * weights).sum() / total) for g in grids])

        return centroid - np.asarray(peak_index, dtype=np.float64)

    def quadratic_offset(self, surface, peak_index):
        """Refine the peak with the shared quadratic peak fitter."""
        refiner = DifferenceOfGaussian(0.0, 1.0, 1.0, -np.inf, 0, np.eye(4))
        positions, _scores = refiner.refine_peaks(
            [np.asarray(peak_index, dtype=np.int64)], surface
        )

        if len(positions) == 0:
            return None

        return np.asarray(positions[0], dtype=np.float64) - np.asarray(
            peak_index, dtype=np.float64
        )

    def _finish(self, surface, origin, quality, peak_index=None):
        """Score, filter, and refine the peak relative to the zero-shift index."""
        if peak_index is None:
            peak_index = np.unravel_index(int(np.argmax(surface)), surface.shape)
            quality["peak"] = float(surface[peak_index])
            quality["peak_ratio"] = self.peak_ratio(
                surface, peak_index, quality["peak"]
            )

        quality["edge_distance"] = int(
            min(min(int(p), int(s) - 1 - int(p))
                for p, s in zip(peak_index, surface.shape))
        )

        if quality["peak"] < self.min_peak:
            quality["reason"] = "peak below min_peak"
            return None, quality

        # Reject peaks that may be clipped by the search bounds.
        if quality["edge_distance"] < self.boundary_tolerance:
            quality["reason"] = (
                "peak on the edge of the search window; the true shift is probably "
                "outside it -- increase max_shift"
            )
            return None, quality

        if (quality["peak_ratio"] is not None
                and quality["peak_ratio"] < self.min_peak_ratio):
            quality["reason"] = "ambiguous peak, ratio below min_peak_ratio"
            return None, quality

        if self.peak_mode == "absolute":
            offset = np.zeros(3, dtype=np.float64)
        elif self.peak_mode == "centroid":
            offset = self.centroid_offset(surface, peak_index)
        elif self.peak_mode == "quadratic":
            offset = self.quadratic_offset(surface, peak_index)

            if offset is None:
                quality["reason"] = "quadratic refinement rejected the peak"
                return None, quality
        else:
            raise ValueError(
                f"unknown peak_mode {self.peak_mode!r}, expected "
                "'absolute', 'centroid' or 'quadratic'"
            )

        shift = np.asarray(peak_index, dtype=np.float64) + offset - np.asarray(
            origin, dtype=np.float64
        )

        if self.max_shift is not None and np.any(np.abs(shift) > self.max_shift):
            quality["reason"] = "shift exceeds max_shift"
            return None, quality

        quality["shift"] = shift.tolist()

        return shift, quality

    def correlate(self, volume_a, volume_b):
        """Return the ZYX lag m where a[i + m] aligns with b[i], plus diagnostics."""
        a = np.asarray(volume_a)
        b = np.asarray(volume_b)

        if a.shape != b.shape:
            raise ValueError(f"cutouts must have the same shape, got {a.shape} and {b.shape}")

        if a.ndim != 3:
            raise ValueError(f"expected 3D cutouts, got {a.ndim} dimensions")

        quality = {"method": self.method, "peak": 0.0, "peak_ratio": 0.0,
                   "edge_distance": -1, "reason": None}

        if a.std() <= 0.0 or b.std() <= 0.0:
            quality["reason"] = "flat cutout"
            return None, quality

        if self.method == "phase":
            return self.correlate_phase_candidates(a, b, quality)
        elif self.method == "ncc":
            half = (
                np.asarray(a.shape, dtype=np.int64) // 4
                if self.max_shift is None
                else self.max_shift
            )
            surface, center = self.ncc_surface(
                self.prepare(a, False), self.prepare(b, False), half
            )
        else:
            raise ValueError(f"unknown method {self.method!r}, expected 'phase' or 'ncc'")

        return self._finish(surface, center, quality)

    def correlate_phase_candidates(self, a, b, quality):
        """Locate candidate lags by FFT and select the best by overlap NCC."""
        surface, center = self.phase_surface(
            self.prepare(a, self.window), self.prepare(b, self.window)
        )
        surface, origin = self.crop_to_max_shift(surface, center)

        candidates = self.top_candidates(surface, self.candidate_count)

        if not candidates:
            quality["reason"] = "no phase peak inside max_shift"
            return None, quality

        # Score without the Hann taper to avoid biasing NCC.
        scoring_a = self.prepare(a, False)
        scoring_b = self.prepare(b, False)

        best_index = None
        best_score = -np.inf

        for index in candidates:
            lag = np.asarray(index, dtype=np.int64) - origin
            score = self.ncc_at_lag(scoring_a, scoring_b, lag)

            if score > best_score:
                best_score = score
                best_index = index

        quality["peak"] = float(best_score)
        quality["peak_ratio"] = None

        return self._finish(surface, origin, quality, peak_index=best_index)

    def correlate_template(self, window_volume, template_volume, origin):
        """Match a template in a window relative to its expected ZYX origin."""
        window = np.asarray(window_volume)
        template = np.asarray(template_volume)

        if window.ndim != 3 or template.ndim != 3:
            raise ValueError(
                f"expected 3D window and template volumes, got {window.ndim} and "
                f"{template.ndim} dimensions"
            )

        quality = {"method": "template", "peak": 0.0, "peak_ratio": 0.0,
                   "edge_distance": -1, "reason": None}

        if window.std() <= 0.0 or template.std() <= 0.0:
            quality["reason"] = "flat cutout"
            return None, quality

        surface = self.template_surface(
            self.prepare(window, False), self.prepare(template, False)
        )

        return self._finish(surface, origin, quality)
