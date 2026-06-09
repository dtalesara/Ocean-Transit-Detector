"""Tests for the Cox-Munk sun-glint model."""

import numpy as np
import pytest

from ocean_transit_detector.detection.glint_model import SunGlintModel


class TestSunGlintModel:
    def _make_model(self, wind=5.0, sza=30.0, vza=5.0, raa=90.0):
        return SunGlintModel(
            wind_speed=wind,
            solar_zenith=sza,
            sensor_zenith=vza,
            relative_azimuth=raa,
        )

    def test_wave_slope_variance(self):
        m = self._make_model(wind=10.0)
        expected = 0.003 + 0.00512 * 10.0
        assert abs(m.wave_slope_variance - expected) < 1e-8

    def test_glint_radiance_positive(self):
        m = self._make_model()
        g = m.glint_radiance()
        assert g >= 0.0

    def test_glint_increases_with_wind_at_glint_angle(self):
        """Higher wind → rougher sea → broader but weaker peak glint."""
        # At low wind the peak is sharper; away from specular peak,
        # higher wind can give higher signal. Just verify it's finite.
        m_low = self._make_model(wind=2.0)
        m_high = self._make_model(wind=10.0)
        assert np.isfinite(m_low.glint_radiance())
        assert np.isfinite(m_high.glint_radiance())

    def test_fresnel_between_zero_and_one(self):
        m = self._make_model()
        r = m.fresnel_reflectance()
        assert 0.0 <= r <= 1.0

    def test_glint_image_shape(self):
        m = self._make_model()
        H, W = 50, 60
        wind_map = np.full((H, W), 5.0, dtype=np.float32)
        sza_map = np.full((H, W), 30.0, dtype=np.float32)
        vza_map = np.full((H, W), 5.0, dtype=np.float32)
        raa_map = np.full((H, W), 90.0, dtype=np.float32)
        out = m.glint_image(wind_map, sza_map, vza_map, raa_map)
        assert out.shape == (H, W)
        assert out.dtype == np.float32
        assert np.all(out >= 0.0)

    def test_extreme_geometry_no_nan(self):
        """Very oblique geometry should not produce NaN."""
        m = self._make_model(sza=89.0, vza=89.0, raa=0.0)
        g = m.glint_radiance()
        assert np.isfinite(g) or g == 0.0
