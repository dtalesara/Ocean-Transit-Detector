"""End-to-end pipeline orchestration."""
from ocean_transit_detector.pipeline.pipeline import (
    OceanTransitPipeline,
    PipelineConfig,
    PipelineResult,
    SceneMetadata,
)

__all__ = [
    "OceanTransitPipeline",
    "PipelineConfig",
    "PipelineResult",
    "SceneMetadata",
]
