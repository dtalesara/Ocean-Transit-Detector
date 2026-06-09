"""
End-to-End Ocean Transit Detection Pipeline
============================================
Orchestrates the full detection workflow:

  1. Load satellite imagery
  2. Atmospheric correction (optional, if L1C input)
  3. Build ocean mask (land, clouds, ice)
  4. Compute sun-glint model baseline
  5. Compute residual map  R = Observed − Model
  6. Run spatial BLS detector
  7. (Optional) AIS cross-match
  8. Export results

This is the "transit pipeline" equivalent of the Kepler/TESS
data reduction pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from ocean_transit_detector.detection.glint_model import SunGlintModel
from ocean_transit_detector.detection.bls_detector import BLSDetector, Detection
from ocean_transit_detector.detection.injection_recovery import (
    InjectionRecoveryHarness,
    InjectionRecoveryResult,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the detection pipeline."""

    # Glint model
    refractive_index: float = 1.34

    # BLS detector
    inner_radius_px: int = 5
    outer_radius_px: int = 15
    snr_threshold: float = 6.0
    detect_dips: bool = True
    detect_peaks: bool = True
    min_separation_px: int = 10

    # Wind fallback (used if ERA5 not available)
    default_wind_speed_ms: float = 6.0

    # AIS matching
    run_ais_matching: bool = False
    gfw_api_token: str = ""
    ais_search_radius_m: float = 500.0
    ais_search_window_minutes: int = 30


@dataclass
class SceneMetadata:
    """Metadata for a satellite scene."""
    scene_id: str
    sensor: str                    # e.g. "Sentinel-2", "Planet", "Worldview-3"
    overpass_time: datetime
    solar_zenith_deg: float
    solar_azimuth_deg: float
    sensor_zenith_deg: float
    sensor_azimuth_deg: float
    pixel_size_m: float
    # Affine transform for pixel→latlon
    origin_lat: float = 0.0
    origin_lon: float = 0.0
    pixel_size_deg: float = 0.0001


@dataclass
class PipelineResult:
    """Results from the detection pipeline."""
    scene: SceneMetadata
    residual_map: np.ndarray
    snr_map: np.ndarray
    detections: list[Detection]
    n_detections: int = field(init=False)

    def __post_init__(self):
        self.n_detections = len(self.detections)

    def dark_vessel_detections(self) -> list[Detection]:
        return [d for d in self.detections if d.anomaly_type == "peak"]

    def biological_detections(self) -> list[Detection]:
        return [d for d in self.detections if d.anomaly_type == "dip"]


class OceanTransitPipeline:
    """
    Full ocean transit detection pipeline.

    Parameters
    ----------
    config : PipelineConfig
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.detector = BLSDetector(
            inner_radius_px=self.config.inner_radius_px,
            outer_radius_px=self.config.outer_radius_px,
            snr_threshold=self.config.snr_threshold,
            detect_dips=self.config.detect_dips,
            detect_peaks=self.config.detect_peaks,
            min_separation_px=self.config.min_separation_px,
        )

    def compute_residual(
        self,
        observed: np.ndarray,
        scene: SceneMetadata,
        wind_speed_map: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute residual map R = Observed − GlintModel.

        Parameters
        ----------
        observed : np.ndarray, shape (H, W)
            Atmospherically corrected surface reflectance (glint channel).
        scene : SceneMetadata
        wind_speed_map : np.ndarray, shape (H, W), optional
            Per-pixel ERA5 wind speed. Falls back to config default if None.

        Returns
        -------
        residual_map, glint_model_map : np.ndarray, shape (H, W)
        """
        H, W = observed.shape
        cfg = self.config

        if wind_speed_map is None:
            logger.info(
                f"No wind map provided — using constant wind speed "
                f"{cfg.default_wind_speed_ms} m/s"
            )
            wind_speed_map = np.full((H, W), cfg.default_wind_speed_ms, dtype=np.float32)

        # Build per-pixel angle maps (constant for nadir sensors; vary for off-nadir)
        solar_zenith_map = np.full((H, W), scene.solar_zenith_deg, dtype=np.float32)
        sensor_zenith_map = np.full((H, W), scene.sensor_zenith_deg, dtype=np.float32)
        rel_azimuth = abs(scene.solar_azimuth_deg - scene.sensor_azimuth_deg) % 360
        relative_azimuth_map = np.full((H, W), rel_azimuth, dtype=np.float32)

        # Instantiate glint model and compute scene-wide prediction
        glint_model = SunGlintModel(
            wind_speed=cfg.default_wind_speed_ms,
            solar_zenith=scene.solar_zenith_deg,
            sensor_zenith=scene.sensor_zenith_deg,
            relative_azimuth=rel_azimuth,
            refractive_index=cfg.refractive_index,
        )
        glint_map = glint_model.glint_image(
            wind_speed_map, solar_zenith_map, sensor_zenith_map, relative_azimuth_map
        )

        # Normalise glint model to observed scale (linear regression)
        valid = np.isfinite(observed) & np.isfinite(glint_map) & (glint_map > 0)
        if valid.sum() > 100:
            obs_vals = observed[valid].ravel()
            glint_vals = glint_map[valid].ravel()
            scale = np.dot(obs_vals, glint_vals) / np.dot(glint_vals, glint_vals)
            glint_map *= scale
            logger.debug(f"Glint model scale factor: {scale:.4f}")

        residual = (observed - glint_map).astype(np.float32)
        return residual, glint_map

    def run(
        self,
        observed: np.ndarray,
        scene: SceneMetadata,
        wind_speed_map: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> PipelineResult:
        """
        Run the full detection pipeline.

        Parameters
        ----------
        observed : np.ndarray, shape (H, W)
            Atmospherically corrected reflectance image (use near-IR or
            sun-glint channel — typically B8 or B11 for Sentinel-2).
        scene : SceneMetadata
        wind_speed_map : np.ndarray, optional
        mask : np.ndarray of bool, optional
            True = valid ocean pixel. Cloud and land pixels should be False.

        Returns
        -------
        PipelineResult
        """
        logger.info(f"Running pipeline on scene {scene.scene_id} ({scene.sensor})")

        # Step 1: Residual map
        residual, glint_map = self.compute_residual(observed, scene, wind_speed_map)
        logger.info(
            f"Residual map computed — mean={residual.mean():.4f}, std={residual.std():.4f}"
        )

        # Step 2: SNR map + detections
        snr = self.detector.snr_map(residual)
        detections = self.detector.detect(residual, mask=mask)
        logger.info(f"Detected {len(detections)} anomalies above {self.config.snr_threshold}σ")

        return PipelineResult(
            scene=scene,
            residual_map=residual,
            snr_map=snr,
            detections=detections,
        )

    def calibrate(
        self,
        observed: np.ndarray,
        scene: SceneMetadata,
        n_injections: int = 500,
        wind_speed_map: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> InjectionRecoveryResult:
        """
        Run injection-recovery completeness calibration.

        Parameters
        ----------
        observed : np.ndarray, shape (H, W)
        scene : SceneMetadata
        n_injections : int
        wind_speed_map : np.ndarray, optional
        mask : np.ndarray of bool, optional

        Returns
        -------
        InjectionRecoveryResult
        """
        logger.info(f"Running injection-recovery with {n_injections} injections")
        residual, _ = self.compute_residual(observed, scene, wind_speed_map)

        harness = InjectionRecoveryHarness(
            detector=self.detector,
            recovery_radius_px=float(self.config.inner_radius_px * 2),
        )
        return harness.run(residual, n_injections=n_injections, mask=mask)
