[README-3.md](https://github.com/user-attachments/files/30266652/README-3.md)
# 🐳 Ocean Transit Detector

**Applying exoplanet transit photometry to marine conservation via satellite imagery.**

Detects whales, fish schools, and illegal (dark) fishing vessels by analyzing how they perturb the ocean's surface spectral signal — directly adapted from the Box Least Squares (BLS) transit detection algorithm used in Kepler/TESS exoplanet surveys.

---

## The Analogy

| Exoplanet Transit | Ocean Surface |
|---|---|
| Stellar baseline flux | Ocean sun-glint / spectral baseline |
| Transit dip | Surface anomaly (whale, school, vessel) |
| Limb darkening model | Cox-Munk sun-glint BRDF correction |
| BLS period search | Spatial / temporal anomaly search |
| SNR threshold | Detection confidence threshold |
| Injection-recovery test | Synthetic object completeness calibration |

---

## Pipeline Overview

```
Raw satellite imagery (Sentinel-2, Planet, Worldview, Sentinel-1 SAR)
        ↓
1. Atmospheric correction (ACOLITE / 6SV)
        ↓
2. Sun-glint modelling (Cox-Munk + ERA5 wind)
        ↓
3. Residual map  R(x,y,t) = Observed − GlintModel      ← "the light curve"
        ↓
4. Spatial BLS anomaly detection                        ← "the transit search"
        ↓
5. Injection-recovery calibration                       ← "completeness"
        ↓
6. Feature extraction on flagged detections
        ↓
7. Classifier  (whale / school / dark vessel / FP)
        ↓
8. AIS cross-match (Global Fishing Watch)  →  Alert / export
```

---

## Features

- **Sun-glint baseline model** using Cox-Munk wave-slope distribution + ERA5 wind speed
- **Spatial BLS detector** — sliding-window anomaly search with configurable σ threshold
- **Temporal BLS detector** — time-series transit search across revisit stack
- **Injection-recovery harness** — synthetic object injection for completeness characterisation
- **Multi-class classifier** — gradient-boosted trees + optional CNN on image patches
- **AIS dark-vessel cross-matcher** — flags detections absent from Global Fishing Watch
- **Sentinel-2, Planet, Worldview, Sentinel-1 SAR** data loaders
- Full CLI + Python API

---

## Quick Start

```bash
pip install -e ".[dev]"

# Run the full pipeline on a Sentinel-2 scene
ocean-transit detect \
  --scene data/raw/S2A_MSIL2A_20240601.SAFE \
  --wind-speed 6.5 \
  --threshold 6.0 \
  --output results/

# Run injection-recovery completeness test
ocean-transit calibrate \
  --scene data/raw/S2A_MSIL2A_20240601.SAFE \
  --n-injections 500 \
  --output results/completeness.csv
```

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/ocean-transit-detector.git
cd ocean-transit-detector
pip install -e ".[dev]"
```

### Optional: ACOLITE atmospheric correction
```bash
git clone https://github.com/acolite/acolite.git
export ACOLITE_PATH=/path/to/acolite
```

---

## Data Sources

| Source | Use | Access |
|---|---|---|
| Sentinel-2 L1C/L2A | Primary optical (10m) | ESA Copernicus Open Access |
| Planet SuperDove | High-cadence optical (3m) | Planet Education/Research |
| Worldview-3 | Whale detection (0.3m) | DigitalGlobe |
| Sentinel-1 SAR | Dark vessel detection | ESA Copernicus Open Access |
| ERA5 | Wind speed for glint model | Copernicus CDS |
| Global Fishing Watch | AIS vessel registry | GFW API (free academic) |

---

## Project Structure

```
ocean-transit-detector/
├── src/
│   ├── pipeline/          # End-to-end orchestration
│   ├── detection/         # BLS detector, glint model, residuals
│   ├── classification/    # Feature extraction, classifiers
│   └── utils/             # I/O, AIS matching, visualisation
├── data/
│   ├── raw/               # Input satellite scenes
│   ├── processed/         # Corrected imagery, residual maps
│   └── models/            # Trained classifier weights
├── notebooks/             # Exploratory analysis and tutorials
├── tests/                 # Unit + integration tests
├── configs/               # YAML configuration files
└── docs/                  # Extended documentation
```

---

## Scientific Background

- **Cox & Munk (1954)** — Sun-glint wave-slope model
- **Kovács et al. (2002)** — Box Least Squares algorithm
- **Kay et al. (2011)** — Whale detection in WorldView-2
- **Kroodsma et al. (2018)** — Global Fishing Watch (AIS)
- **Jenkins et al. (2022)** — Satellite whale surveys from space

---

## Contributing

Pull requests welcome. Please run `pytest` and `ruff check src/` before submitting.

---

## License

MIT License — see [LICENSE](LICENSE).
