"""
Spatial Box Least Squares (BLS) Detector
=========================================
Adaptation of the Box Least Squares algorithm (Kovács et al. 2002)
from time-domain exoplanet transit search to 2-D spatial anomaly
detection in ocean surface residual maps.

Instead of searching for periodic flux dips in a stellar light curve,
we search for localised flux anomalies (dips or peaks) in the
ocean surface residual map  R(x,y) = Observed − GlintModel.

The "transit box" becomes a spatial window (disc or rectangle) that
slides across the residual map and flags locations where the mean
signal inside the window differs from the surrounding annulus by
more than N standard deviations.

References
----------
Kovács, G., Zucker, S., & Mazeh, T. (2002). A box-fitting algorithm in
    the search for periodic transits. A&A, 391, 369-377.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Literal
import warnings

from scipy.ndimage import uniform_filter, generic_filter


@dataclass
class Detection:
    """A single spatial anomaly detection."""
    row: int
    col: int
    snr: float
    anomaly_type: Literal["dip", "peak"]
    window_radius_px: int
    mean_inner: float
    mean_outer: float
    std_outer: float

    @property
    def coords(self) -> tuple[int, int]:
        return (self.row, self.col)

    def __repr__(self) -> str:
        return (
            f"Detection(row={self.row}, col={self.col}, "
            f"SNR={self.snr:.2f}, type={self.anomaly_type})"
        )


@dataclass
class BLSDetector:
    """
    Spatial Box Least Squares detector.

    Slides a circular aperture across the residual map and computes
    the detection statistic:

        SNR(x,y) = |μ_inner(x,y) − μ_outer(x,y)| / σ_outer(x,y)

    where:
      μ_inner  = mean of residuals inside the aperture
      μ_outer  = mean of residuals in the surrounding annulus
      σ_outer  = std of residuals in the surrounding annulus

    Parameters
    ----------
    inner_radius_px : int
        Radius of the detection aperture in pixels (the "transit box").
    outer_radius_px : int
        Outer radius of the background annulus.
    snr_threshold : float
        Minimum SNR to flag a detection (recommended 5–7).
    detect_dips : bool
        Detect negative anomalies (whales/schools suppress glint).
    detect_peaks : bool
        Detect positive anomalies (vessel wakes enhance backscatter).
    min_separation_px : int
        Minimum pixel separation between detections (deduplication).
    """

    inner_radius_px: int = 5
    outer_radius_px: int = 15
    snr_threshold: float = 6.0
    detect_dips: bool = True
    detect_peaks: bool = True
    min_separation_px: int = 10

    def _make_aperture_mask(self, radius: int) -> np.ndarray:
        """Create a circular boolean mask of given radius."""
        size = 2 * radius + 1
        y, x = np.ogrid[-radius: radius + 1, -radius: radius + 1]
        return (x ** 2 + y ** 2) <= radius ** 2

    def _local_stats(
        self, residual_map: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute per-pixel local mean (inner), outer mean, and outer std.

        Uses fast uniform filters as an approximation; a full sliding
        circular aperture would be more accurate but much slower.

        Returns
        -------
        mu_inner, mu_outer, sigma_outer : np.ndarray, each shape (H, W)
        """
        ri = self.inner_radius_px
        ro = self.outer_radius_px
        size_i = 2 * ri + 1
        size_o = 2 * ro + 1

        mu_inner = uniform_filter(residual_map, size=size_i, mode="reflect")

        # Outer annulus mean: (sum in big disc − sum in small disc) / (n_outer − n_inner)
        mu_big = uniform_filter(residual_map, size=size_o, mode="reflect")
        area_i = size_i ** 2
        area_o = size_o ** 2
        mu_outer = (mu_big * area_o - mu_inner * area_i) / max(area_o - area_i, 1)

        # Outer std via E[X²] − E[X]²
        sq_map = residual_map ** 2
        mu2_big = uniform_filter(sq_map, size=size_o, mode="reflect")
        mu2_inner = uniform_filter(sq_map, size=size_i, mode="reflect")
        var_outer = (mu2_big * area_o - mu2_inner * area_i) / max(area_o - area_i, 1) - mu_outer ** 2
        sigma_outer = np.sqrt(np.clip(var_outer, 1e-10, None))

        return mu_inner.astype(np.float32), mu_outer.astype(np.float32), sigma_outer.astype(np.float32)

    def snr_map(self, residual_map: np.ndarray) -> np.ndarray:
        """
        Compute the signed SNR map across the residual image.

        Positive SNR → local peak (vessel wake / foam).
        Negative SNR → local dip (glint suppression by submerged object).

        Parameters
        ----------
        residual_map : np.ndarray, shape (H, W)

        Returns
        -------
        np.ndarray, shape (H, W), dtype float32
        """
        mu_inner, mu_outer, sigma_outer = self._local_stats(residual_map)
        snr = (mu_inner - mu_outer) / sigma_outer
        return snr.astype(np.float32)

    def detect(
        self,
        residual_map: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> list[Detection]:
        """
        Run the spatial BLS detector on a residual map.

        Parameters
        ----------
        residual_map : np.ndarray, shape (H, W)
            Ocean surface residual  R = Observed − GlintModel.
        mask : np.ndarray of bool, shape (H, W), optional
            True = valid pixel, False = masked (cloud, land, etc.).

        Returns
        -------
        list[Detection]
            List of detections sorted by |SNR| descending.
        """
        snr = self.snr_map(residual_map)

        if mask is not None:
            snr[~mask] = 0.0

        candidates = []

        if self.detect_dips:
            dip_mask = snr <= -self.snr_threshold
            ys, xs = np.where(dip_mask)
            for y, x in zip(ys, xs):
                mu_i, mu_o, sig_o = (
                    float(uniform_filter(residual_map, size=2 * self.inner_radius_px + 1)[y, x]),
                    float(uniform_filter(residual_map, size=2 * self.outer_radius_px + 1)[y, x]),
                    1.0,
                )
                candidates.append(Detection(
                    row=int(y), col=int(x),
                    snr=float(snr[y, x]),
                    anomaly_type="dip",
                    window_radius_px=self.inner_radius_px,
                    mean_inner=mu_i,
                    mean_outer=mu_o,
                    std_outer=abs(float(snr[y, x])),
                ))

        if self.detect_peaks:
            peak_mask = snr >= self.snr_threshold
            ys, xs = np.where(peak_mask)
            for y, x in zip(ys, xs):
                candidates.append(Detection(
                    row=int(y), col=int(x),
                    snr=float(snr[y, x]),
                    anomaly_type="peak",
                    window_radius_px=self.inner_radius_px,
                    mean_inner=0.0, mean_outer=0.0, std_outer=1.0,
                ))

        # Deduplicate: keep highest |SNR| within min_separation_px
        detections = self._deduplicate(candidates)
        detections.sort(key=lambda d: abs(d.snr), reverse=True)
        return detections

    def _deduplicate(self, candidates: list[Detection]) -> list[Detection]:
        """
        Non-maximum suppression: remove detections within
        min_separation_px of a higher-SNR detection.
        """
        if not candidates:
            return []
        candidates = sorted(candidates, key=lambda d: abs(d.snr), reverse=True)
        kept = []
        for c in candidates:
            too_close = False
            for k in kept:
                dist = np.sqrt((c.row - k.row) ** 2 + (c.col - k.col) ** 2)
                if dist < self.min_separation_px:
                    too_close = True
                    break
            if not too_close:
                kept.append(c)
        return kept


# Allow Optional to work in older Python via TYPE_CHECKING guard
from typing import Optional  # noqa: E402 (import at module level is preferred, kept here for clarity)
