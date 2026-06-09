"""Integration tests for the end-to-end pipeline."""

import numpy as np
import pytest
from datetime import datetime, timezone

from ocean_transit_detector.pipeline.pipeline import (
    OceanTransitPipeline,
    PipelineConfig,
    SceneMetadata,
)


@pytest.fixture
def synthetic_scene():
    """200×200 synthetic ocean scene with two injected objects."""
    rng = np.random.default_rng(0)
    scene = rng.normal(0.05, 0.005, (200, 200)).astype(np.float32)
    # Inject a dip (whale analog) at (60, 80) — amplitude = 20× noise std
    rr, cc = np.ogrid[:200, :200]
    scene[(rr - 60) ** 2 + (cc - 80) ** 2 <= 5 ** 2] -= 0.12
    # Inject a peak (vessel analog) at (140, 130)
    scene[(rr - 140) ** 2 + (cc - 130) ** 2 <= 5 ** 2] += 0.12
    return scene


@pytest.fixture
def meta():
    return SceneMetadata(
        scene_id="test_scene",
        sensor="Synthetic",
        overpass_time=datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc),
        solar_zenith_deg=30.0,
        solar_azimuth_deg=180.0,
        sensor_zenith_deg=5.0,
        sensor_azimuth_deg=270.0,
        pixel_size_m=10.0,
    )


class TestPipelineIntegration:
    def test_pipeline_runs(self, synthetic_scene, meta):
        pipeline = OceanTransitPipeline(PipelineConfig(snr_threshold=4.0))
        result = pipeline.run(synthetic_scene, meta)
        assert result.residual_map.shape == synthetic_scene.shape
        assert result.snr_map.shape == synthetic_scene.shape

    def test_pipeline_detects_injections(self, synthetic_scene, meta):
        pipeline = OceanTransitPipeline(PipelineConfig(snr_threshold=4.0))
        result = pipeline.run(synthetic_scene, meta)
        assert result.n_detections >= 1

    def test_residual_near_zero_mean(self, meta):
        """On a flat scene the residual should have near-zero mean."""
        rng = np.random.default_rng(1)
        flat = rng.normal(0.05, 0.005, (100, 100)).astype(np.float32)
        pipeline = OceanTransitPipeline()
        residual, _ = pipeline.compute_residual(flat, meta)
        assert abs(residual.mean()) < 0.05  # Should be small after scaling

    def test_calibrate_returns_result(self, synthetic_scene, meta):
        pipeline = OceanTransitPipeline(PipelineConfig(snr_threshold=4.0))
        result = pipeline.calibrate(
            synthetic_scene, meta, n_injections=20
        )
        assert result.n_injected == 20
        assert 0.0 <= result.recovery_rate <= 1.0
        df = result.to_dataframe()
        assert len(df) == 20
        assert "recovered" in df.columns
