"""
AIS Dark Vessel Cross-Matcher
==============================
Cross-matches spatial detections against AIS (Automatic Identification
System) vessel registry data from Global Fishing Watch.

A detection is "dark" (potentially illegal / unreported) if no AIS-
transmitting vessel was within the detection's search radius at the
time of the satellite overpass.

Global Fishing Watch API: https://globalfishingwatch.org/api-docs/
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import requests

from ocean_transit_detector.detection.bls_detector import Detection

logger = logging.getLogger(__name__)

GFW_API_BASE = "https://gateway.api.globalfishingwatch.org/v3"


@dataclass
class AISVessel:
    """AIS vessel record near a detection."""
    mmsi: str
    vessel_name: str
    flag: str
    vessel_type: str
    latitude: float
    longitude: float
    speed_knots: float
    timestamp: datetime
    distance_to_detection_m: float


@dataclass
class CrossMatchResult:
    """Result of AIS cross-matching for a single detection."""
    detection: Detection
    detection_lat: float
    detection_lon: float
    is_dark: bool                   # True = no AIS match → potential illegal vessel
    nearby_vessels: list[AISVessel]
    search_radius_m: float
    search_window_minutes: int


class AISDarkVesselMatcher:
    """
    Cross-match detections against Global Fishing Watch AIS.

    Parameters
    ----------
    gfw_api_token : str
        Global Fishing Watch API token (free for research at
        https://globalfishingwatch.org/article/api/).
    search_radius_m : float
        Spatial search radius around detection centre (default 500 m).
    search_window_minutes : int
        Temporal search window around satellite overpass (default 30 min).
    vessel_types : list of str, optional
        Filter to specific vessel types (e.g. ["fishing", "cargo"]).
        None = all vessel types.
    """

    def __init__(
        self,
        gfw_api_token: str,
        search_radius_m: float = 500.0,
        search_window_minutes: int = 30,
        vessel_types: Optional[list[str]] = None,
    ):
        self.token = gfw_api_token
        self.search_radius_m = search_radius_m
        self.search_window_minutes = search_window_minutes
        self.vessel_types = vessel_types
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        })

    def _pixel_to_latlon(
        self,
        row: int,
        col: int,
        transform: tuple,  # (origin_lat, origin_lon, pixel_size_deg)
    ) -> tuple[float, float]:
        """Convert pixel coordinates to lat/lon using affine transform."""
        origin_lat, origin_lon, pixel_size_deg = transform
        lat = origin_lat - row * pixel_size_deg
        lon = origin_lon + col * pixel_size_deg
        return lat, lon

    def _query_gfw_vessels(
        self,
        lat: float,
        lon: float,
        overpass_time: datetime,
    ) -> list[dict]:
        """Query GFW API for vessels near a point at a given time."""
        dt = timedelta(minutes=self.search_window_minutes)
        start = (overpass_time - dt).strftime("%Y-%m-%dT%H:%M:%SZ")
        end = (overpass_time + dt).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Convert radius to approximate degree offset
        lat_offset = self.search_radius_m / 111_000
        lon_offset = self.search_radius_m / (111_000 * np.cos(np.radians(lat)))

        params = {
            "datasets[0]": "public-global-vessel-presence:latest",
            "filters[0]": (
                f"lat >= {lat - lat_offset} AND lat <= {lat + lat_offset} "
                f"AND lon >= {lon - lon_offset} AND lon <= {lon + lon_offset}"
            ),
            "start-date": start,
            "end-date": end,
            "limit": 50,
        }

        try:
            resp = self._session.get(
                f"{GFW_API_BASE}/events",
                params=params,
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json().get("entries", [])
        except requests.RequestException as e:
            logger.warning(f"GFW API request failed: {e}")
            return []

    def _haversine_m(
        self, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> float:
        """Great-circle distance in metres between two lat/lon points."""
        R = 6_371_000.0
        phi1, phi2 = np.radians(lat1), np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlambda = np.radians(lon2 - lon1)
        a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
        return 2 * R * np.arcsin(np.sqrt(a))

    def match(
        self,
        detections: list[Detection],
        overpass_time: datetime,
        image_transform: tuple,   # (origin_lat, origin_lon, pixel_size_deg)
    ) -> list[CrossMatchResult]:
        """
        Cross-match a list of detections against AIS.

        Parameters
        ----------
        detections : list[Detection]
        overpass_time : datetime
            UTC time of satellite overpass.
        image_transform : tuple
            (origin_lat, origin_lon, pixel_size_deg) for pixel→latlon.

        Returns
        -------
        list[CrossMatchResult]
        """
        results = []
        for det in detections:
            lat, lon = self._pixel_to_latlon(det.row, det.col, image_transform)
            raw_vessels = self._query_gfw_vessels(lat, lon, overpass_time)

            nearby = []
            for v in raw_vessels:
                vessel_lat = v.get("position", {}).get("lat", 0.0)
                vessel_lon = v.get("position", {}).get("lon", 0.0)
                dist = self._haversine_m(lat, lon, vessel_lat, vessel_lon)
                if dist <= self.search_radius_m:
                    nearby.append(AISVessel(
                        mmsi=v.get("vessel", {}).get("mmsi", "UNKNOWN"),
                        vessel_name=v.get("vessel", {}).get("name", "UNKNOWN"),
                        flag=v.get("vessel", {}).get("flag", ""),
                        vessel_type=v.get("vessel", {}).get("type", ""),
                        latitude=vessel_lat,
                        longitude=vessel_lon,
                        speed_knots=v.get("vessel", {}).get("speed", 0.0),
                        timestamp=overpass_time,
                        distance_to_detection_m=dist,
                    ))

            # Filter by vessel type if requested
            if self.vessel_types:
                nearby = [v for v in nearby if v.vessel_type in self.vessel_types]

            is_dark = (len(nearby) == 0) and (det.anomaly_type == "peak")

            results.append(CrossMatchResult(
                detection=det,
                detection_lat=lat,
                detection_lon=lon,
                is_dark=is_dark,
                nearby_vessels=nearby,
                search_radius_m=self.search_radius_m,
                search_window_minutes=self.search_window_minutes,
            ))

            logger.debug(
                f"Detection ({det.row},{det.col}) → lat={lat:.4f}, lon={lon:.4f}, "
                f"{'DARK' if is_dark else f'{len(nearby)} AIS vessels'}"
            )

        n_dark = sum(r.is_dark for r in results)
        logger.info(f"AIS cross-match: {n_dark}/{len(results)} detections flagged as dark vessels")
        return results
