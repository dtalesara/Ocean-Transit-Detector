"""
Injection-Recovery Harness
===========================
Synthetic object injection into real ocean surface residual maps,
followed by recovery attempts using the BLS detector.

This is the direct analogue of the injection-recovery completeness tests
run on Kepler/TESS light curves: inject fake transit signals of known
depth and duration, run the pipeline, measure what fraction is recovered
as a function of signal parameters.

Here we inject:
  - Glint-suppression discs (whale / fish school analog)
  - Point-source peaks (vessel wake analog)

and measure recovery rate as a function of:
  - Object size (radius in pixels / metres)
  - Anomaly depth / contrast (Δ in units of σ_background)
  - Background noise level

The result is a 2-D completeness map: P_recover(size, contrast).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
import logging

from ocean_transit_detector.detection.bls_detector import BLSDetector, Detection

logger = logging.getLogger(__name__)


@dataclass
class InjectedObject:
    """Parameters of a single injected synthetic object."""
    row: float
    col: float
    radius_px: float
    contrast_sigma: float        # Depth in units of background σ
    object_type: str             # "dip" or "peak"
    recovered: bool = False
    recovered_snr: float = 0.0
    distance_to_nearest_detection_px: float = np.inf


@dataclass
class InjectionRecoveryResult:
    """Results from a full injection-recovery run."""
    n_injected: int
    n_recovered: int
    objects: list[InjectedObject]

    @property
    def recovery_rate(self) -> float:
        return self.n_recovered / max(self.n_injected, 1)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to a pandas DataFrame for analysis."""
        return pd.DataFrame([
            {
                "row": o.row,
                "col": o.col,
                "radius_px": o.radius_px,
                "contrast_sigma": o.contrast_sigma,
                "object_type": o.object_type,
                "recovered": o.recovered,
                "recovered_snr": o.recovered_snr,
                "distance_px": o.distance_to_nearest_detection_px,
            }
            for o in self.objects
        ])

    def completeness_grid(
        self,
        radius_bins: Optional[np.ndarray] = None,
        contrast_bins: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute completeness (recovery rate) on a 2-D grid.

        Returns
        -------
        radius_edges, contrast_edges, completeness_grid
        """
        df = self.to_dataframe()
        if radius_bins is None:
            radius_bins = np.logspace(0, 2, 10)   # 1 to 100 px
        if contrast_bins is None:
            contrast_bins = np.linspace(1, 10, 10)  # 1σ to 10σ

        grid = np.zeros((len(radius_bins) - 1, len(contrast_bins) - 1))
        for i in range(len(radius_bins) - 1):
            for j in range(len(contrast_bins) - 1):
                mask = (
                    (df["radius_px"] >= radius_bins[i]) &
                    (df["radius_px"] < radius_bins[i + 1]) &
                    (df["contrast_sigma"] >= contrast_bins[j]) &
                    (df["contrast_sigma"] < contrast_bins[j + 1])
                )
                sub = df[mask]
                if len(sub) > 0:
                    grid[i, j] = sub["recovered"].mean()

        return radius_bins, contrast_bins, grid


class InjectionRecoveryHarness:
    """
    Inject synthetic objects into a residual map and measure BLS recovery.

    Parameters
    ----------
    detector : BLSDetector
        Configured detector instance to test.
    recovery_radius_px : float
        A detection is considered a recovery if it falls within this
        radius of the injected position (analogous to centroid tolerance
        in Kepler pipeline).
    random_seed : int, optional
        Seed for reproducibility.
    """

    def __init__(
        self,
        detector: BLSDetector,
        recovery_radius_px: float = 10.0,
        random_seed: Optional[int] = 42,
    ):
        self.detector = detector
        self.recovery_radius_px = recovery_radius_px
        self.rng = np.random.default_rng(random_seed)

    def _inject_disc(
        self,
        residual_map: np.ndarray,
        row: float,
        col: float,
        radius_px: float,
        contrast_sigma: float,
        object_type: str,
        background_std: float,
    ) -> np.ndarray:
        """
        Inject a synthetic circular anomaly into the residual map.
        Returns a *copy* with the object injected (original untouched).
        """
        injected = residual_map.copy()
        H, W = injected.shape

        # Create coordinate grids
        rows = np.arange(H)
        cols = np.arange(W)
        cc, rr = np.meshgrid(cols, rows)

        dist = np.sqrt((rr - row) ** 2 + (cc - col) ** 2)
        aperture = dist <= radius_px

        amplitude = contrast_sigma * background_std
        if object_type == "dip":
            injected[aperture] -= amplitude
        else:
            injected[aperture] += amplitude

        return injected

    def run(
        self,
        residual_map: np.ndarray,
        n_injections: int = 500,
        radius_range_px: tuple[float, float] = (2.0, 50.0),
        contrast_range_sigma: tuple[float, float] = (1.0, 12.0),
        object_types: tuple[str, ...] = ("dip", "peak"),
        border_px: int = 50,
        mask: Optional[np.ndarray] = None,
    ) -> InjectionRecoveryResult:
        """
        Run the full injection-recovery test.

        Parameters
        ----------
        residual_map : np.ndarray, shape (H, W)
        n_injections : int
            Number of synthetic objects to inject (one at a time).
        radius_range_px : tuple
            (min, max) object radius in pixels.
        contrast_range_sigma : tuple
            (min, max) anomaly depth in units of background σ.
        object_types : tuple
            Object types to inject.
        border_px : int
            Avoid injecting near image borders.
        mask : np.ndarray of bool, optional
            Valid pixel mask.

        Returns
        -------
        InjectionRecoveryResult
        """
        H, W = residual_map.shape
        background_std = float(np.nanstd(residual_map))

        objects = []

        for i in range(n_injections):
            # Sample random injection parameters (log-uniform in radius)
            radius = float(np.exp(self.rng.uniform(
                np.log(radius_range_px[0]),
                np.log(radius_range_px[1])
            )))
            contrast = float(self.rng.uniform(*contrast_range_sigma))
            obj_type = self.rng.choice(list(object_types))

            # Random position (avoid borders and masked pixels)
            for _ in range(100):  # Max attempts
                row = self.rng.integers(border_px, H - border_px)
                col = self.rng.integers(border_px, W - border_px)
                if mask is None or mask[row, col]:
                    break
            else:
                logger.warning(f"Injection {i}: could not find valid position, skipping.")
                continue

            # Inject
            injected_map = self._inject_disc(
                residual_map, row, col, radius, contrast, obj_type, background_std
            )

            # Run detector
            detections = self.detector.detect(injected_map, mask=mask)

            # Check recovery
            obj = InjectedObject(
                row=float(row), col=float(col),
                radius_px=radius,
                contrast_sigma=contrast,
                object_type=obj_type,
            )

            if detections:
                dists = [
                    np.sqrt((d.row - row) ** 2 + (d.col - col) ** 2)
                    for d in detections
                    if d.anomaly_type == obj_type
                ]
                if dists:
                    nearest_dist = min(dists)
                    obj.distance_to_nearest_detection_px = nearest_dist
                    if nearest_dist <= self.recovery_radius_px:
                        obj.recovered = True
                        nearest_det = min(
                            [d for d in detections if d.anomaly_type == obj_type],
                            key=lambda d: np.sqrt((d.row - row) ** 2 + (d.col - col) ** 2)
                        )
                        obj.recovered_snr = abs(nearest_det.snr)

            objects.append(obj)

            if (i + 1) % 50 == 0:
                n_rec = sum(o.recovered for o in objects)
                logger.info(
                    f"Injection-recovery: {i+1}/{n_injections} done, "
                    f"recovery rate so far: {n_rec/(i+1):.1%}"
                )

        n_recovered = sum(o.recovered for o in objects)
        logger.info(
            f"Injection-recovery complete: {n_recovered}/{len(objects)} recovered "
            f"({n_recovered/max(len(objects),1):.1%})"
        )

        return InjectionRecoveryResult(
            n_injected=len(objects),
            n_recovered=n_recovered,
            objects=objects,
        )
