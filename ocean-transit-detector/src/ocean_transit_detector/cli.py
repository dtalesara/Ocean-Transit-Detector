"""
Command-Line Interface
======================
ocean-transit detect   — run detection on a satellite scene
ocean-transit calibrate — run injection-recovery completeness test
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import click
import numpy as np
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from ocean_transit_detector.__version__ import __version__
from ocean_transit_detector.pipeline.pipeline import (
    OceanTransitPipeline,
    PipelineConfig,
    SceneMetadata,
)

console = Console()

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(console=console, rich_tracebacks=True)],
)
logger = logging.getLogger("ocean_transit_detector")


def _load_scene_numpy(path: Path) -> np.ndarray:
    """
    Load a satellite scene as a numpy array.
    Supports .npy, .npz (key 'band'), and TIFF via rasterio.
    """
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix == ".npz":
        data = np.load(path)
        key = "band" if "band" in data else list(data.keys())[0]
        return data[key].astype(np.float32)
    try:
        import rasterio
        with rasterio.open(path) as src:
            return src.read(1).astype(np.float32)
    except ImportError:
        raise click.ClickException(
            "rasterio is required to read GeoTIFF files. "
            "Install with: pip install rasterio"
        )


@click.group()
@click.version_option(__version__, prog_name="ocean-transit")
def main():
    """
    Ocean Transit Detector — marine conservation via satellite.

    Applies exoplanet transit photometry to detect whales, fish schools,
    and dark fishing vessels in satellite imagery.
    """


@main.command()
@click.option("--scene", required=True, type=click.Path(exists=True, path_type=Path),
              help="Path to satellite scene file (.npy, .npz, or GeoTIFF).")
@click.option("--wind-speed", default=6.0, type=float, show_default=True,
              help="Surface wind speed in m/s (used if no ERA5 wind map provided).")
@click.option("--threshold", default=6.0, type=float, show_default=True,
              help="Detection SNR threshold (σ). Recommended 5–7.")
@click.option("--inner-radius", default=5, type=int, show_default=True,
              help="BLS aperture inner radius in pixels.")
@click.option("--outer-radius", default=15, type=int, show_default=True,
              help="BLS annulus outer radius in pixels.")
@click.option("--solar-zenith", default=30.0, type=float, show_default=True,
              help="Solar zenith angle (degrees).")
@click.option("--sensor-zenith", default=5.0, type=float, show_default=True,
              help="Sensor zenith angle (degrees).")
@click.option("--relative-azimuth", default=90.0, type=float, show_default=True,
              help="Relative sun-sensor azimuth (degrees).")
@click.option("--output", default="results", type=click.Path(path_type=Path),
              show_default=True, help="Output directory.")
@click.option("--verbose", is_flag=True, help="Enable debug logging.")
def detect(
    scene, wind_speed, threshold, inner_radius, outer_radius,
    solar_zenith, sensor_zenith, relative_azimuth, output, verbose
):
    """Run the transit detection pipeline on a satellite scene."""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    output.mkdir(parents=True, exist_ok=True)

    console.rule("[bold blue]Ocean Transit Detector")
    console.print(f"  Scene   : {scene}")
    console.print(f"  Threshold: {threshold}σ")
    console.print(f"  Wind    : {wind_speed} m/s")

    # Load data
    console.print("\n[cyan]Loading scene...[/cyan]")
    observed = _load_scene_numpy(scene)
    console.print(f"  Shape: {observed.shape}, dtype: {observed.dtype}")

    # Configure pipeline
    config = PipelineConfig(
        default_wind_speed_ms=wind_speed,
        snr_threshold=threshold,
        inner_radius_px=inner_radius,
        outer_radius_px=outer_radius,
    )
    pipeline = OceanTransitPipeline(config)

    # Build scene metadata
    meta = SceneMetadata(
        scene_id=scene.stem,
        sensor="Unknown",
        overpass_time=datetime.now(timezone.utc),
        solar_zenith_deg=solar_zenith,
        solar_azimuth_deg=180.0,
        sensor_zenith_deg=sensor_zenith,
        sensor_azimuth_deg=270.0,
        pixel_size_m=10.0,
    )

    # Run pipeline
    console.print("\n[cyan]Running detection pipeline...[/cyan]")
    result = pipeline.run(observed, meta)

    # Display results
    console.print(f"\n[bold green]✓ Detection complete[/bold green]")
    console.print(f"  Total detections : {result.n_detections}")
    console.print(f"  Biological (dips) : {len(result.biological_detections())}")
    console.print(f"  Vessel (peaks)    : {len(result.dark_vessel_detections())}")

    if result.detections:
        table = Table(title="Top Detections", show_lines=True)
        table.add_column("Rank", style="dim")
        table.add_column("Row")
        table.add_column("Col")
        table.add_column("SNR", style="bold")
        table.add_column("Type")

        for i, det in enumerate(result.detections[:20], 1):
            table.add_row(
                str(i),
                str(det.row), str(det.col),
                f"{det.snr:+.2f}",
                "[red]dark vessel[/red]" if det.anomaly_type == "peak"
                else "[blue]biological[/blue]",
            )
        console.print(table)

    # Save outputs
    residual_out = output / f"{scene.stem}_residual.npy"
    snr_out = output / f"{scene.stem}_snr.npy"
    np.save(residual_out, result.residual_map)
    np.save(snr_out, result.snr_map)

    # Save CSV
    import pandas as pd
    if result.detections:
        df = pd.DataFrame([
            {"row": d.row, "col": d.col, "snr": d.snr, "type": d.anomaly_type}
            for d in result.detections
        ])
        csv_out = output / f"{scene.stem}_detections.csv"
        df.to_csv(csv_out, index=False)
        console.print(f"\n[dim]Results saved to {output}/[/dim]")


@main.command()
@click.option("--scene", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--n-injections", default=500, type=int, show_default=True)
@click.option("--wind-speed", default=6.0, type=float, show_default=True)
@click.option("--threshold", default=6.0, type=float, show_default=True)
@click.option("--output", default="results", type=click.Path(path_type=Path))
def calibrate(scene, n_injections, wind_speed, threshold, output):
    """Run injection-recovery completeness calibration."""
    output.mkdir(parents=True, exist_ok=True)

    console.rule("[bold blue]Injection-Recovery Calibration")
    console.print(f"  Scene       : {scene}")
    console.print(f"  Injections  : {n_injections}")
    console.print(f"  Threshold   : {threshold}σ")

    observed = _load_scene_numpy(scene)
    config = PipelineConfig(
        default_wind_speed_ms=wind_speed,
        snr_threshold=threshold,
    )
    pipeline = OceanTransitPipeline(config)
    meta = SceneMetadata(
        scene_id=scene.stem,
        sensor="Unknown",
        overpass_time=datetime.now(timezone.utc),
        solar_zenith_deg=30.0,
        solar_azimuth_deg=180.0,
        sensor_zenith_deg=5.0,
        sensor_azimuth_deg=270.0,
        pixel_size_m=10.0,
    )

    console.print("\n[cyan]Running injection-recovery...[/cyan]")
    ir_result = pipeline.calibrate(observed, meta, n_injections=n_injections)

    console.print(f"\n[bold green]✓ Calibration complete[/bold green]")
    console.print(f"  Recovery rate: {ir_result.recovery_rate:.1%}")
    console.print(f"  Recovered    : {ir_result.n_recovered}/{ir_result.n_injected}")

    csv_out = output / f"{scene.stem}_completeness.csv"
    ir_result.to_dataframe().to_csv(csv_out, index=False)
    console.print(f"  Saved to     : {csv_out}")


if __name__ == "__main__":
    main()
