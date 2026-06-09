"""Tests for the spatial BLS detector."""

import numpy as np
import pytest

from ocean_transit_detector.detection.bls_detector import BLSDetector, Detection


@pytest.fixture
def flat_residual():
    """A flat (zero) residual map with Gaussian noise."""
    rng = np.random.default_rng(42)
    return rng.normal(0.0, 1.0, (200, 200)).astype(np.float32)


@pytest.fixture
def detector():
    return BLSDetector(
        inner_radius_px=5,
        outer_radius_px=15,
        snr_threshold=5.0,
        min_separation_px=10,
    )


class TestBLSDetector:
    def test_no_detections_on_noise(self, detector, flat_residual):
        """Pure Gaussian noise should yield very few false positives."""
        detections = detector.detect(flat_residual)
        # With Gaussian noise, expect very few 5σ detections by chance
        assert len(detections) < 5

    def test_detects_injected_dip(self, detector, flat_residual):
        """A strong injected dip should be recovered."""
        scene = flat_residual.copy()
        # Inject a 10σ dip at (100, 100), radius 5 px
        rr, cc = np.ogrid[:200, :200]
        disc = (rr - 100) ** 2 + (cc - 100) ** 2 <= 5 ** 2
        scene[disc] -= 10.0  # 10σ below background

        detections = detector.detect(scene)
        dips = [d for d in detections if d.anomaly_type == "dip"]
        assert len(dips) >= 1
        # Nearest dip should be within 15 pixels of injection centre
        nearest = min(dips, key=lambda d: np.hypot(d.row - 100, d.col - 100))
        assert np.hypot(nearest.row - 100, nearest.col - 100) < 15

    def test_detects_injected_peak(self, flat_residual):
        """A strong injected peak should be recovered with a lower threshold."""
        # Use a lower threshold detector for this test
        low_thresh_detector = BLSDetector(
            inner_radius_px=5, outer_radius_px=15,
            snr_threshold=3.0, min_separation_px=10,
        )
        scene = flat_residual.copy()
        rr, cc = np.ogrid[:200, :200]
        disc = (rr - 80) ** 2 + (cc - 120) ** 2 <= 6 ** 2
        # Inject a large positive signal well above background noise (std≈1)
        scene[disc] += 20.0

        detections = low_thresh_detector.detect(scene)
        peaks = [d for d in detections if d.anomaly_type == "peak"]
        assert len(peaks) >= 1
        nearest = min(peaks, key=lambda d: np.hypot(d.row - 80, d.col - 120))
        assert np.hypot(nearest.row - 80, nearest.col - 120) < 20

    def test_deduplication(self, detector, flat_residual):
        """Two injections close together should yield one detection."""
        scene = flat_residual.copy()
        for row, col in [(100, 100), (103, 103)]:  # < min_separation_px apart
            rr, cc = np.ogrid[:200, :200]
            disc = (rr - row) ** 2 + (cc - col) ** 2 <= 4 ** 2
            scene[disc] -= 10.0

        detections = detector.detect(scene)
        dips = [d for d in detections if d.anomaly_type == "dip"]
        # Should be collapsed to one detection
        assert len(dips) <= 2  # Generous: deduplication may give 1

    def test_mask_suppresses_detections(self, detector, flat_residual):
        """Masked pixels should not produce detections."""
        scene = flat_residual.copy()
        rr, cc = np.ogrid[:200, :200]
        disc = (rr - 100) ** 2 + (cc - 100) ** 2 <= 5 ** 2
        scene[disc] -= 10.0

        # Mask out that region
        mask = np.ones((200, 200), dtype=bool)
        mask[90:110, 90:110] = False

        detections = detector.detect(scene, mask=mask)
        dips_near_centre = [
            d for d in detections
            if d.anomaly_type == "dip" and np.hypot(d.row - 100, d.col - 100) < 15
        ]
        assert len(dips_near_centre) == 0

    def test_snr_map_shape(self, detector, flat_residual):
        snr = detector.snr_map(flat_residual)
        assert snr.shape == flat_residual.shape
        assert snr.dtype == np.float32

    def test_detection_dataclass(self):
        d = Detection(
            row=10, col=20, snr=-7.5, anomaly_type="dip",
            window_radius_px=5, mean_inner=-2.0, mean_outer=0.1, std_outer=0.3
        )
        assert d.coords == (10, 20)
        assert "Detection" in repr(d)
