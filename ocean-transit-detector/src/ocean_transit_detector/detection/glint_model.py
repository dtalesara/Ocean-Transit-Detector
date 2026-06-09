"""
Sun-Glint Model
===============
Cox-Munk wave-slope distribution model for predicting expected
sun-glint radiance over the ocean surface.

This is the "stellar flux baseline" in our transit analogy — a physical
model of what a clean ocean surface should look like, against which
anomalies (whales, fish schools, vessels) are detected.

References
----------
Cox, C., & Munk, W. (1954). Measurement of the roughness of the sea surface
    from photographs of the sun's glitter. JOSA, 44(11), 838-850.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SunGlintModel:
    """
    Cox-Munk sun-glint radiance model.

    Models the bidirectional reflectance distribution function (BRDF)
    of the wind-roughened ocean surface under sun-glint geometry.

    Parameters
    ----------
    wind_speed : float
        Surface wind speed in m/s (from ERA5 or ASCAT).
    solar_zenith : float
        Solar zenith angle in degrees.
    sensor_zenith : float
        Sensor/view zenith angle in degrees.
    relative_azimuth : float
        Relative azimuth angle between sun and sensor in degrees.
    refractive_index : float
        Refractive index of seawater (default 1.34 at 550 nm).
    """

    wind_speed: float
    solar_zenith: float
    sensor_zenith: float
    relative_azimuth: float
    refractive_index: float = 1.34

    # Cox-Munk empirical coefficients
    _cm_a: float = field(default=0.003, init=False, repr=False)
    _cm_b: float = field(default=0.00512, init=False, repr=False)

    @property
    def wave_slope_variance(self) -> float:
        """
        Total mean square wave slope (Cox-Munk 1954, eq. 4).
        σ² = 0.003 + 0.00512 * U  where U is wind speed in m/s.
        """
        return self._cm_a + self._cm_b * self.wind_speed

    def _angles_to_radians(self) -> tuple[float, float, float]:
        """Convert degree inputs to radians."""
        sza = np.radians(self.solar_zenith)
        vza = np.radians(self.sensor_zenith)
        raa = np.radians(self.relative_azimuth)
        return sza, vza, raa

    def facet_tilt_angle(self) -> float:
        """
        Compute the tilt angle β of mirror facets that would specularly
        reflect sunlight toward the sensor.

        Returns
        -------
        float
            Facet tilt angle in radians.
        """
        sza, vza, raa = self._angles_to_radians()
        cos_beta = (np.cos(sza) + np.cos(vza)) / (
            2.0 * np.sqrt(
                (np.cos(sza) + np.cos(vza)) ** 2 / 4.0
                + (np.sin(sza) * np.sin(vza) * np.cos(raa)) / 2.0
                + (np.sin(sza) ** 2 + np.sin(vza) ** 2) / 4.0
            )
        )
        return np.arccos(np.clip(cos_beta, -1.0, 1.0))

    def slope_pdf(self, beta: Optional[float] = None) -> float:
        """
        Gaussian probability density of wave slopes at tilt angle β.
        Isotropic Cox-Munk approximation.

        Parameters
        ----------
        beta : float, optional
            Facet tilt angle in radians. Computed from geometry if None.
        """
        if beta is None:
            beta = self.facet_tilt_angle()
        sigma2 = self.wave_slope_variance
        tan_beta = np.tan(beta)
        return (1.0 / (np.pi * sigma2)) * np.exp(-(tan_beta ** 2) / sigma2)

    def fresnel_reflectance(self) -> float:
        """
        Fresnel reflectance at the specular angle for unpolarised light.

        Returns
        -------
        float
            Fresnel reflectance coefficient (0–1).
        """
        sza, vza, _ = self._angles_to_radians()
        # Angle of incidence on the tilted facet
        cos_incidence = (np.cos(sza) + np.cos(vza)) / 2.0
        incidence = np.arccos(np.clip(cos_incidence, 0.0, 1.0))
        n = self.refractive_index
        cos_i = np.cos(incidence)
        sin_i = np.sin(incidence)
        cos_t = np.sqrt(1.0 - (sin_i / n) ** 2)
        # Fresnel equations for s and p polarisation
        rs = ((cos_i - n * cos_t) / (cos_i + n * cos_t)) ** 2
        rp = ((n * cos_i - cos_t) / (n * cos_i + cos_t)) ** 2
        return 0.5 * (rs + rp)

    def glint_radiance(self, solar_irradiance: float = 1.0) -> float:
        """
        Predicted sun-glint radiance at the sensor.

        Parameters
        ----------
        solar_irradiance : float
            Normalised solar irradiance (default 1.0 for relative comparison).

        Returns
        -------
        float
            Predicted glint radiance (same units as solar_irradiance / sr).
        """
        sza, vza, _ = self._angles_to_radians()
        p = self.slope_pdf()
        r = self.fresnel_reflectance()
        cos4_beta = np.cos(self.facet_tilt_angle()) ** 4
        cos_vza = np.cos(vza)

        # Avoid division by zero in extreme geometries
        if cos4_beta < 1e-10 or cos_vza < 1e-6:
            return 0.0

        glint = (np.pi * solar_irradiance * r * p) / (4.0 * np.cos(sza) * cos4_beta * cos_vza)
        return float(glint)

    def glint_image(
        self,
        wind_speed_map: np.ndarray,
        solar_zenith_map: np.ndarray,
        sensor_zenith_map: np.ndarray,
        relative_azimuth_map: np.ndarray,
    ) -> np.ndarray:
        """
        Compute per-pixel glint radiance for an entire scene.

        Parameters
        ----------
        wind_speed_map : np.ndarray, shape (H, W)
        solar_zenith_map : np.ndarray, shape (H, W)
        sensor_zenith_map : np.ndarray, shape (H, W)
        relative_azimuth_map : np.ndarray, shape (H, W)

        Returns
        -------
        np.ndarray, shape (H, W)
            Predicted glint radiance map.
        """
        H, W = wind_speed_map.shape
        glint_map = np.zeros((H, W), dtype=np.float32)

        # Vectorised computation
        sigma2 = 0.003 + 0.00512 * wind_speed_map
        sza = np.radians(solar_zenith_map)
        vza = np.radians(sensor_zenith_map)
        raa = np.radians(relative_azimuth_map)

        cos_sza = np.cos(sza)
        cos_vza = np.cos(vza)

        # Facet tilt
        num = cos_sza + cos_vza
        denom = 2.0 * np.sqrt(
            num ** 2 / 4.0
            + np.sin(sza) * np.sin(vza) * np.cos(raa) / 2.0
            + (np.sin(sza) ** 2 + np.sin(vza) ** 2) / 4.0
        )
        cos_beta = np.clip(num / np.where(denom > 1e-10, denom, 1e-10), -1.0, 1.0)
        beta = np.arccos(cos_beta)
        tan_beta = np.tan(beta)
        cos4_beta = cos_beta ** 4

        # Slope PDF
        p = np.exp(-(tan_beta ** 2) / np.where(sigma2 > 1e-10, sigma2, 1e-10)) / (
            np.pi * np.where(sigma2 > 1e-10, sigma2, 1e-10)
        )

        # Fresnel (simplified isotropic)
        cos_incidence = np.clip((cos_sza + cos_vza) / 2.0, 0.0, 1.0)
        incidence = np.arccos(cos_incidence)
        n = self.refractive_index
        sin_i = np.sin(incidence)
        cos_i = cos_incidence
        cos_t = np.sqrt(np.clip(1.0 - (sin_i / n) ** 2, 0.0, 1.0))
        rs = ((cos_i - n * cos_t) / np.where(cos_i + n * cos_t > 1e-10, cos_i + n * cos_t, 1e-10)) ** 2
        rp = ((n * cos_i - cos_t) / np.where(n * cos_i + cos_t > 1e-10, n * cos_i + cos_t, 1e-10)) ** 2
        r = 0.5 * (rs + rp)

        # Glint radiance
        valid = (cos4_beta > 1e-10) & (cos_vza > 1e-6) & (cos_sza > 1e-6)
        glint_map[valid] = (np.pi * r * p / (4.0 * cos_sza * cos4_beta * cos_vza))[valid]

        return glint_map.astype(np.float32)
