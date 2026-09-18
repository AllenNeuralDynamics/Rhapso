from scipy import fft as scipy_fft
import numpy as np

from Rhapso.detection.difference_of_gaussian import DifferenceOfGaussian

"""
Phase Correlation measures the displacement between two equal-shaped 3D cutouts by FFT,
refines the correlation peak to sub-voxel precision, and scores the match so weak or
ambiguous correlations can be rejected before they become point correspondences.

Shift convention: the returned shift is the lag m for which a[i + m] ~= b[i]. This falls
out of the transform algebra -- IDFT(F_a * conj(F_b))[m] = sum_n a[n] b[n - m] -- so a
feature at cutout-relative index i in b sits at index i + m in a. With a perfect starting
layout the two cutouts already describe the same physical region and m is zero.

Turning that into a correspondence: if the cutouts were taken at tile-local origins a_lo
and b_lo, then b-local (b_lo + i) and a-local (a_lo + i + m) are the same physical point.

method="phase" locates but does not score. Its peak height collapses with shift
magnitude even when the shift is exactly right -- measured on 64^3 cutouts, 0.95 at a
2-voxel lag down to 0.02 at 24 -- because the Hann window is applied in each cutout's own
frame, so the two tapers do not co-move with the content and the achievable peak is
capped by the window's self-overlap at that lag (cubed, in 3D). Wrap-around leakage from
the circular FFT adds to it. None of that says anything about how well the tiles match,
so the peak is useless as a quality gate, while localisation stays exact out to ~24%
overlap. So phase correlation is used only as a candidate generator: its strongest few
distinct peaks are each scored by a real NCC over the true overlap (ncc_at_lag), and the
best of those wins. quality["peak"] is then an NCC coefficient on the same scale as
method="ncc", and min_peak means the same thing for both.

peak_ratio is deliberately not reported for method="phase". Among peaks drawn from a
phase surface the runner-up is either a shoulder of the true peak a few voxels over,
whose NCC is nearly identical (ratio ~1, rejecting a good match), or a noise-floor
artifact at an arbitrary lag, whose NCC is ~0 (ratio huge, gate vacuous). It fails in
both directions, so it is not a measure of ambiguity here and min_peak_ratio is skipped.
"""


class PhaseCorrelation:
    def __init__(self, method="phase", window=True, peak_mode="centroid", centroid_radius=2,
                 min_peak=0.0, min_peak_ratio=1.0, exclusion_radius=3, max_shift=None,
                 log_transform=False, boundary_tolerance=1, candidate_count=5):
        self.method = method
        # how many distinct phase peaks to score by NCC; only used by method="phase"
        self.candidate_count = int(candidate_count)
        self.log_transform = bool(log_transform)
        self.window = window
        self.peak_mode = peak_mode
        self.centroid_radius = int(centroid_radius)
        self.min_peak = float(min_peak)
        self.min_peak_ratio = float(min_peak_ratio)
        self.exclusion_radius = int(exclusion_radius)
        self.boundary_tolerance = int(boundary_tolerance)
        # max_shift is zyx, matching the array axes, or None for "no bound"
        self.max_shift = None if max_shift is None else np.asarray(max_shift, dtype=np.int64)

    # ------------------------------------------------------------------
    # preprocessing
    # ------------------------------------------------------------------
    def hann_window(self, shape):
        """
        Separable N-D Hann window, to suppress the wrap-around edge energy that would
        otherwise put a false ridge through lag zero.
        """
        w = np.ones(shape, dtype=np.float64)

        for axis, n in enumerate(shape):
            if n < 2:
                continue

            h = np.hanning(n)
            w *= h.reshape([-1 if i == axis else 1 for i in range(len(shape))])

        return w

    def prepare(self, volume, apply_window):
        """
        Cast to float64, replace non-finite voxels, optionally log-compress,
        mean-subtract, optionally window.
        """
        v = np.asarray(volume, dtype=np.float64)
        v = np.where(np.isfinite(v), v, 0.0)

        if self.log_transform:
            # compresses a heavy-tailed magnitude so a few bright voxels stop dominating
            # the correlation; PS-OCT amplitude spans ~3 decades with a 0.08 median
            v = np.log1p(np.maximum(v, 0.0))

        v = v - v.mean()

        if apply_window:
            v = v * self.hann_window(v.shape)

        return v

    # ------------------------------------------------------------------
    # correlation surfaces -- both return (surface, center_index) so that
    # lag = peak_position - center_index regardless of method
    # ------------------------------------------------------------------
    def phase_surface(self, a, b):
        """
        Inverse FFT of the unit-magnitude cross-power spectrum, fftshifted so lag zero
        sits at the array centre. Whitening the magnitude is what makes the peak a sharp
        delta and makes the result insensitive to brightness differences between tiles.
        """
        fa = scipy_fft.fftn(a)
        fb = scipy_fft.fftn(b)

        cross = fa * np.conj(fb)
        cross /= np.abs(cross) + 1e-12

        surface = np.real(scipy_fft.ifftn(cross))
        center = np.asarray([n // 2 for n in surface.shape], dtype=np.int64)

        return scipy_fft.fftshift(surface), center

    def ncc_surface(self, a, b, half):
        """
        Normalised cross-correlation over the true overlap at every lag in the +-half box.

        One FFT gives the numerator for all lags at once. The per-lag means and variances
        come from 3-D prefix sums; unlike template_surface's fixed-size sliding window,
        here the compared overlap shrinks as |lag| grows (span()/span_arrays()), so the
        box at each lag has a different size and the simple slice-and-subtract trick
        (sliding_box_sums) doesn't apply. Instead, every lag's box is gathered at once:
        since each axis's box boundaries depend only on that axis's own lag component,
        span_arrays() builds one boundary array per axis and gather_box_all() evaluates
        the 8-corner inclusion-exclusion formula for all (dz, dy, dx) simultaneously via
        broadcast fancy indexing -- no Python loop over lags. Normalising over the actual
        overlap is what keeps the score comparable between lags instead of rewarding
        whichever lag happens to compare fewer voxels.
        """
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

        # numerator index: lag m of sum_i a[i + m] b[i] lives at m + shape - 1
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
        """
        NCC over the true overlap at one lag. Expects a and b to have equal shapes.

        ncc_surface needs an FFT because it wants the cross term at every lag at once;
        at a single lag it is one dot product over the overlap -- ~140x cheaper at a 64^3
        cutout, and, unlike the surface, independent of the search bound, since the
        overlap only shrinks as |lag| grows. Returns -1.0 for a lag whose overlap is too
        small or either side of which is flat, matching ncc_surface's sentinel.
        """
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
        # einsum rather than (av * bv).sum(): no full-size temporary, and these are
        # non-contiguous views so ravel/dot would copy them first
        saa = np.einsum("ijk,ijk->", av, av)
        sbb = np.einsum("ijk,ijk->", bv, bv)
        sab = np.einsum("ijk,ijk->", av, bv)

        va = saa - sa * sa / n
        vb = sbb - sb * sb / n

        if va <= 0.0 or vb <= 0.0:
            return -1.0

        return float((sab - sa * sb / n) / np.sqrt(va * vb))

    def top_candidates(self, surface, count):
        """
        Up to `count` peak indices, taken strongest first with everything inside
        exclusion_radius suppressed after each pick, so the candidates are distinct
        alignments rather than several samples of one peak's shoulders.
        """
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
        """
        Restrict a full correlation surface to the lags max_shift allows, returning the
        cropped surface and the index within it that means "no shift".

        For method="ncc" the bound is structural -- ncc_surface only ever evaluates the
        +-half box. A phase surface covers every lag, so without cropping a noise peak
        far outside the plausible range can win the argmax and max_shift can only throw
        the cutout away afterwards, losing a measurement that was fine inside the bound.
        Cropping first makes the bound a search restriction, and makes edge_distance mean
        "how close to the bound" here too.
        """
        if self.max_shift is None:
            return surface, np.asarray(center, dtype=np.int64)

        center = np.asarray(center, dtype=np.int64)
        lo = np.maximum(0, center - self.max_shift)
        hi = np.minimum(np.asarray(surface.shape, dtype=np.int64),
                        center + self.max_shift + 1)

        return surface[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], center - lo

    def span_arrays(self, half, n):
        """
        Vectorised span(): the a/b overlap extents for every lag in -half..+half at once,
        one boundary array per side plus the lag values themselves.
        """
        d = np.arange(-half, half + 1, dtype=np.int64)
        a0 = np.maximum(d, 0)
        a1 = n + np.minimum(d, 0)
        b0 = np.maximum(-d, 0)
        b1 = n - np.maximum(d, 0)

        return a0, a1, b0, b1, d

    def gather_box_all(self, p, z0, z1, y0, y1, x0, x1):
        """
        box(), evaluated for every combination of the given per-axis boundary arrays at
        once. z0/z1, y0/y1 and x0/x1 need not have the same length -- they broadcast
        against each other, so the result has shape (len(z0), len(y0), len(x0)).
        """
        Z0, Z1 = z0[:, None, None], z1[:, None, None]
        Y0, Y1 = y0[None, :, None], y1[None, :, None]
        X0, X1 = x0[None, None, :], x1[None, None, :]

        return (
            p[Z1, Y1, X1] - p[Z0, Y1, X1] - p[Z1, Y0, X1] - p[Z1, Y1, X0]
            + p[Z0, Y0, X1] + p[Z0, Y1, X0] + p[Z1, Y0, X0] - p[Z0, Y0, X0]
        )

    def prefix_sums(self, v):
        """
        Padded 3-D prefix sums, so p[i, j, k] is the sum of v[:i, :j, :k].
        """
        p = np.zeros([s + 1 for s in v.shape], dtype=np.float64)
        p[1:, 1:, 1:] = v.cumsum(0).cumsum(1).cumsum(2)

        return p

    def sliding_box_sums(self, prefix, shape):
        """
        Sum over every box of `shape` fully contained in a prefix-summed volume, all at
        once -- valid only because the box has the same size at every position
        (template_surface's fixed template). ncc_surface's per-lag overlap size varies
        instead, so it uses gather_box_all() rather than this slice-and-subtract trick.
        """
        dz, dy, dx = shape

        return (
            prefix[dz:, dy:, dx:] - prefix[:-dz, dy:, dx:] - prefix[dz:, :-dy, dx:]
            - prefix[dz:, dy:, :-dx] + prefix[:-dz, :-dy, dx:] + prefix[:-dz, dy:, :-dx]
            + prefix[dz:, :-dy, :-dx] - prefix[:-dz, :-dy, :-dx]
        )

    def template_surface(self, window, template):
        """
        NCC of `template` at every position where it is fully contained inside `window`.

        Unlike ncc_surface, the compared voxel count (template.size) is the same at
        every position, so there is no partial-overlap bias to normalise away -- the
        "sliver" effect where a candidate shift near the search boundary is scored on a
        shrunken, unrepresentative slice of the data. Every position here compares the
        complete template against the region under it, which is exactly what
        OverlapCutouts.cutout_mode="window" sets up: a small template box and a larger
        window box, sized so the template stays fully contained anywhere within the
        configured search margin.

        No windowing is applied, and deliberately so: this is a valid (non-circular)
        correlation -- the only positions considered are ones with no wrap-around -- so
        there is no edge energy to suppress, and a taper would only distort the
        normalisation term instead of protecting it from anything.
        """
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
        # valid-correlation slice: position p's numerator is full[p + template_shape - 1]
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

    # ------------------------------------------------------------------
    # peak handling
    # ------------------------------------------------------------------
    def peak_ratio(self, surface, peak_index, peak_value):
        """
        Peak height over the height of the best competing peak outside an exclusion ball.

        This is the "more than one strong correlation" test: a genuine match has one
        dominant peak, while a periodic or featureless overlap produces several of
        comparable height and should be thrown away rather than picked between.
        """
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
        """
        Intensity-weighted centroid in a window around the peak, as a sub-voxel offset.

        Weights are the surface minus the window floor so that only the peak's own mass
        contributes; a plain weighted mean over signed correlation values would be pulled
        around by negative lobes.
        """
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
        """
        Newton step on the local quadratic, reusing the detection stage's refiner.

        DifferenceOfGaussian.refine_peaks already does the second-order central-difference
        gradient and Hessian, the negative-definite check that the point really is a
        maximum, the condition-number cap and the boundary rejection. threshold is set to
        -inf here because the accept/reject decision belongs to the quality gate below,
        not to the refiner.
        """
        refiner = DifferenceOfGaussian(0.0, 1.0, 1.0, -np.inf, 0, np.eye(4))
        positions, _scores = refiner.refine_peaks(
            [np.asarray(peak_index, dtype=np.int64)], surface
        )

        if len(positions) == 0:
            return None

        return np.asarray(positions[0], dtype=np.float64) - np.asarray(
            peak_index, dtype=np.float64
        )

    # ------------------------------------------------------------------
    def _finish(self, surface, origin, quality, peak_index=None):
        """
        Shared tail for every correlation method: locate the peak, gate it, refine it,
        and turn it into a shift relative to `origin` -- the surface index that means
        "no shift". `origin` is `center` for phase_surface/ncc_surface (the middle of a
        symmetric +-half search) and the window-local predicted template position for
        template_surface; the arithmetic here does not care which.

        peak_index defaults to the surface's own argmax, scored by its surface value --
        right wherever the surface is itself the quality measure (ncc_surface,
        template_surface). The phase path instead picks among candidates by a separate
        NCC score, so it passes its winner in with quality["peak"] already set and
        quality["peak_ratio"] left None, which skips the ratio gate.
        """
        if peak_index is None:
            peak_index = np.unravel_index(int(np.argmax(surface)), surface.shape)
            quality["peak"] = float(surface[peak_index])
            quality["peak_ratio"] = self.peak_ratio(
                surface, peak_index, quality["peak"]
            )

        # How far the peak sits from the edge of the searched region. For ncc/template
        # that region IS the search bound (max_shift, or the window minus the template),
        # so a peak on its face means the true displacement is probably outside the
        # search and the reported value is just wherever the surface got cut off.
        quality["edge_distance"] = int(
            min(min(int(p), int(s) - 1 - int(p))
                for p, s in zip(peak_index, surface.shape))
        )

        if quality["peak"] < self.min_peak:
            quality["reason"] = "peak below min_peak"
            return None, quality

        # Checked after min_peak so that noise is called noise rather than blamed on the
        # window. This is the failure that otherwise passes silently: a broad peak
        # clipped by the search bound still scores high, so min_peak lets a boundary lag
        # through as if it were a measurement.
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
        """
        Measure the shift between two equal-shaped cutouts.

        Returns (shift_zyx, quality) with shift the lag m for which a[i + m] ~= b[i].
        shift is None when the match is rejected, and quality always carries the numbers
        so a caller can log why.
        """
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
        """
        The method="phase" path: locate by phase correlation, score by NCC.

        Phase correlation contributes candidate lags -- it is sharp, amplitude-invariant
        and localises correctly far past the point where its own peak height has decayed
        into the noise floor -- and a true-overlap NCC decides between them and supplies
        the number the quality gate acts on. See the module docstring for why the phase
        peak cannot be that number, and why no peak_ratio is reported.

        Cheaper than method="ncc" despite the extra pass, because one FFT covers every
        lag and only a handful get normalised: ~5.8 ms against 23 ms at a 64^3 cutout
        with max_shift 20, and the gap widens with the bound, since the candidate scoring
        cost does not depend on it at all.
        """
        surface, center = self.phase_surface(
            self.prepare(a, self.window), self.prepare(b, self.window)
        )
        surface, origin = self.crop_to_max_shift(surface, center)

        candidates = self.top_candidates(surface, self.candidate_count)

        if not candidates:
            quality["reason"] = "no phase peak inside max_shift"
            return None, quality

        # scored on unwindowed data: the taper would bias the NCC normalisation, the
        # same reason method="ncc" never windows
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
        """
        Locate `template_volume` inside `window_volume` -- the bias-free counterpart to
        correlate()'s method="ncc", for use with OverlapCutouts.cutout_mode="window".

        Same peak handling, quality gates and sub-voxel refinement as correlate(), via
        the shared _finish tail; the only real difference is how the surface is built
        (template_surface instead of ncc_surface/phase_surface), since the template is
        always fully contained in the window rather than the two cutouts sliding past
        each other with a shrinking overlap.

        `origin` is the window-local index (one float per axis) where the template's
        lower corner would land if the current layout were already exactly correct --
        the "zero shift" reference that ncc_surface computes internally as `half`, but
        which here depends on where each box actually landed after being clipped to its
        own tile's bounds, so the caller (OverlapCutouts.window_and_template) supplies
        it rather than this method reconstructing it from the volumes alone.
        """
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

        # windowing is a symptom of the same non-issue template_surface's own docstring
        # explains: a valid correlation has no wrap-around to suppress
        surface = self.template_surface(
            self.prepare(window, False), self.prepare(template, False)
        )

        return self._finish(surface, origin, quality)
