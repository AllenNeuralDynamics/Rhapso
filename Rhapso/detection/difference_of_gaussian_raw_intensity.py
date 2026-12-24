from scipy.ndimage import gaussian_filter 
from scipy.ndimage import map_coordinates
from scipy.ndimage import median_filter
from scipy.ndimage import maximum_filter
import numpy as np

"""
Detects 3D interest points using raw-intensity DoG, raw and filtered thresholds,
and integer-voxel peak localization. Collects peak intensities, DoG scores,
and 11×11×11 image contexts.
"""

class DifferenceOfGaussianRawIntensity:
    def __init__(self, min_intensity, max_intensity, sigma, median_filter, mip_map_downsample, background,
                 sigma_ratio, min_distance, raw_threshold, filtered_threshold):
        self.min_intensity = min_intensity
        self.max_intensity = max_intensity
        self.sigma = sigma
        self.median_filter = median_filter
        self.mip_map_downsample = mip_map_downsample
        self.background = background
        self.sigma_ratio = sigma_ratio
        self.min_distance = min_distance
        self.raw_threshold = raw_threshold
        self.filtered_threshold = filtered_threshold

    def apply_offset(self, peaks, offset):
        if peaks is None or peaks.size == 0:
            return peaks

        peaks = np.asarray(peaks, dtype=np.float32).copy()
        peaks += np.asarray(offset, dtype=np.float32)

        return peaks

    def upsample_coordinates(self, points):
        """
        Map 3D points from downsampled (mipmap) space back to full-res
        """
        P = np.asarray(points, dtype=np.float32)        
        T = np.asarray(self.mip_map_downsample, dtype=np.float32)

        R = T[:3, :3]
        t = T[:3, 3]

        return (P @ R.T) + t
    
    def apply_lower_bounds(self, peaks, lower_bounds):
        """
        Updates points with lower bounds 
        """
        if peaks is None or peaks.size == 0:
            return peaks

        peaks = np.asarray(peaks, dtype=np.float32).copy()
        bounds_xyz = np.array(lower_bounds, dtype=np.float32)
        peaks += bounds_xyz

        return peaks
    
    def gaussian_3d(self, xyz, amplitude, zo, yo, xo, sigma_x, sigma_y, sigma_z, offset):
        """
        Computes the 3D Gaussian value for given coordinates and Gaussian parameters.
        """
        x, y, z = xyz
        g = offset + amplitude * np.exp(
            -(((x - xo) ** 2) / (2 * sigma_x ** 2) +
            ((y - yo) ** 2) / (2 * sigma_y ** 2) +
            ((z - zo) ** 2) / (2 * sigma_z ** 2)))
        
        return g.ravel()

    def quadratic_fit(self, image, position):
        """
        Compute the gradient vector (g) and Hessian matrix (H) at an integer voxel using second-order central
        """
        n = len(position)
        g = np.zeros(n, dtype=np.float64)
        H = np.zeros((n, n), dtype=np.float64)

        a1 = float(image[tuple(position)])  # center value

        for d in range(n):
            pos = list(position)
            pos[d] -= 1
            a0 = float(image[tuple(pos)])
            pos[d] += 2
            a2 = float(image[tuple(pos)])

            # g(d) = (a2 - a0)/2
            g[d] = 0.5 * (a2 - a0)

            # H(dd) = a2 - 2*a1 + a0
            H[d, d] = a2 - 2.0 * a1 + a0

            # Off-diagonals: ( +1,+1 ), ( -1,+1 ), ( +1,-1 ), ( -1,-1 )
            for e in range(d + 1, n):
                vals = []
                for off_d, off_e in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                    pos = list(position)
                    pos[d] += off_d
                    pos[e] += off_e
                    vals.append(float(image[tuple(pos)]))
                v = (vals[0] - vals[1] - vals[2] + vals[3]) * 0.25
                H[d, e] = H[e, d] = v

        return g, H, a1
    
    def find_peaks(self, dog, min_initial_peak_value):
        """
        Find 3D peak candidates as strict local maxima (26-neighborhood)
        """
        L = np.asarray(dog, dtype=np.float32)

        # skip outer 1-voxel border 
        interior = np.zeros_like(L, dtype=bool)
        interior[1:-1, 1:-1, 1:-1] = True

        # strict local maxima vs 26 neighbors (exclude center)
        fp = np.ones((3, 3, 3), dtype=bool)
        fp[1, 1, 1] = False
        neigh_max = maximum_filter(L, footprint=fp, mode="reflect")
        strict_max = L > neigh_max

        strong = L >= float(min_initial_peak_value)
        cand = interior & strict_max & strong
        
        if not cand.any():
            return np.empty((0, 3), dtype=np.int32)

        peaks = np.column_stack(np.nonzero(cand)).astype(np.int32)
        
        return peaks

    def apply_gaussian_blur(self, img, sigma):
        """
        Apply an N-D Gaussian blur with per-axis sigmas using reflect padding at the borders
        """
        sigma = tuple(float(s) for s in sigma)
        blurred_image = gaussian_filter(img, sigma=sigma, mode='reflect')
        
        return blurred_image
    
    def compute_sigma(self, steps, k, initial_sigma):
        """
        Computes a series of sigma values for Gaussian blurring.
        Each subsequent sigma is derived by multiplying the previous one by the factor k.
        """
        sigma = np.zeros(steps + 1)
        sigma[0] = initial_sigma

        for i in range(1, steps + 1):
            sigma[i] = sigma[i - 1] * k

        return sigma

    def compute_sigma_difference(self, sigma, image_sigma):
        """
        Computes the difference in sigma values required to achieve a desired level of blurring,
        accounting for the existing blur (image_sigma) in an image.
        """
        steps = len(sigma) - 1
        sigma_diff = np.zeros(steps + 1)
        sigma_diff[0] = np.sqrt(sigma[0]**2 - image_sigma**2)

        for i in range(1, steps + 1):
            sigma_diff[i] = np.sqrt(sigma[i]**2 - image_sigma**2)

        return sigma_diff
    
    def compute_sigmas(self, initial_sigma, shape, k):
        """
        Generates sigma values for Gaussian blurring across specified dimensions.
        Calculates the sigma differences required for sequential filtering steps.
        """
        steps = 3
        sigma = np.zeros((2, shape))

        for i in range(shape):
            sigma_steps_x = self.compute_sigma(steps, k, initial_sigma)
            sigma_steps_diff_x = self.compute_sigma_difference(sigma_steps_x, 0.5)
            sigma[0][i] = sigma_steps_diff_x[0]  
            sigma[1][i] = sigma_steps_diff_x[1]
        
        return sigma
    
    def normalize_image(self, image):
        """
        Normalizes an image to the [0, n] range using predefined minimum and maximum intensities.
        """
        normalized_image = (image - self.min_intensity) / (self.max_intensity - self.min_intensity)
        return normalized_image
    
    def compute_difference_of_gaussian(self, image):
        """
        R2R DoG spot detection.
        """
        arr = np.asarray(image, dtype=np.float32)
        arr = np.maximum(self.background, arr)

        dog = gaussian_filter(arr, self.sigma)
        dog -= gaussian_filter(arr, self.sigma * self.sigma_ratio)

        local_max = (dog == maximum_filter(dog, self.min_distance))
        keep = (local_max & (dog > self.filtered_threshold) & (arr > self.raw_threshold))

        if not np.any(keep):
            return (np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.float32))

        peaks = np.column_stack(np.nonzero(keep)).astype(np.float32)
        peak_scores = dog[tuple(peaks.astype(np.int64).T)].astype(np.float32)

        return peaks, peak_scores

    def background_subtract_xy(self, image_chunk):
        """
        Remove slow-varying background in XY by subtracting a medianfilter
        """
        r = int(self.median_filter or 0)
        img = image_chunk.astype(np.float32, copy=False)
        if r <= 0:
            return img

        k = 2 * r + 1

        # 1) Add XY border (reflect), no padding in Z
        pad = ((r, r), (r, r), (0, 0))
        img_pad = np.pad(img, pad, mode='reflect')

        # 2) Median background on padded image (XY-only)
        bg = median_filter(img_pad, size=(k, k, 1), mode='reflect')

        # 3) Subtract and crop back to original core
        sub = img_pad - bg
        
        return sub[r:-r, r:-r, :]
    
    def extract_contexts(self, image_chunk, peaks):
        radius = 5
        size = 2 * radius + 1

        centers = np.rint(peaks).astype(np.int64)
        shape = np.asarray(image_chunk.shape)

        keep = np.all(
            (centers - radius >= 0) &
            (centers + radius < shape),
            axis=1,
        )

        peaks = peaks[keep]
        centers = centers[keep]

        contexts = np.empty((len(peaks), size ** 3), dtype=np.float32)

        for i, center in enumerate(centers):
            contexts[i] = image_chunk[
                tuple(slice(x - radius, x + radius + 1) for x in center)
            ].ravel()

        return peaks, contexts, keep

    def run(self, image_chunk, offset, lb):
        """
        Execute detection.
        """
        peaks, peak_scores = self.compute_difference_of_gaussian(image_chunk)

        if peaks.size == 0:
            intensities = np.empty((0,), dtype=image_chunk.dtype)
            final_peaks = peaks
            contexts = np.empty((0, 1331), dtype=np.float32)
        else:
            peaks, contexts, keep = self.extract_contexts(
                image_chunk,
                peaks,
            )
            peak_scores = peak_scores[keep]
            intensities = map_coordinates(
                image_chunk,
                peaks.T,
                order=1,
                mode="reflect",
            )

            final_peaks = self.apply_lower_bounds(peaks, lb)
            final_peaks = self.apply_offset(final_peaks, offset)
            final_peaks = self.upsample_coordinates(final_peaks)

        return {
            "interest_points": final_peaks,
            "intensities": intensities,
            "peak_scores": peak_scores,
            "contexts": contexts,
        }
