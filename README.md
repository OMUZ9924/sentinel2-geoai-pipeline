# 🛰️ Sentinel-2 GeoAI Pipeline

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> End-to-end pipeline for Sentinel-2 satellite imagery analysis: download → preprocessing → segmentation → evaluation → visualization.

Built during my research internship at the **Algerian Space Agency (ASAL)**.

---

## Pipeline

```mermaid
graph LR
    A[🌐 Copernicus API] --> B[📥 Download]
    B --> C[☁️ Cloud Masking]
    C --> D[📐 Tiling]
    D --> E[📊 Feature Engineering]
    E --> F[🧠 Model Training]
    F --> G[📈 Evaluation]
    G --> H[🗺️ Visualization]
```

## Features

- 🌐 Automated Sentinel-2 L2A download via Copernicus Data Space
- ☁️ Scene Classification Layer (SCL) cloud masking
- 📐 Configurable tiling with overlap support
- 📊 Spectral indices: NDVI, NDWI, NDBI, EVI, SAVI
- 🧠 CNN segmentation (U-Net, DeepLabv3+)
- 📈 Comprehensive metrics: accuracy, F1, IoU, confusion matrix
- 🗺️ GeoTIFF export with proper CRS for QGIS/ArcGIS

## Quick Start

```bash
git clone https://github.com/OMUZ9924/sentinel2-geoai-pipeline.git
cd sentinel2-geoai-pipeline
pip install -r requirements.txt

# Download sample data
python -m src.download --aoi configs/algiers.geojson --start 2024-01-01 --end 2024-06-30

# Preprocess
python -m src.preprocess --input data/raw/ --output data/processed/

# Train
python -m src.train --config configs/unet.yaml

# Evaluate
python -m src.evaluate --checkpoint checkpoints/best.pt --test-dir data/processed/test/
```

## Project Structure

```
sentinel2-geoai-pipeline/
├── configs/
│   ├── algiers.geojson     # Area of interest
│   └── unet.yaml           # Training config
├── src/
│   ├── download.py         # Copernicus data download
│   ├── preprocess.py       # Cloud masking, tiling, indices
│   ├── dataset.py          # PyTorch dataset class
│   ├── models/
│   │   ├── unet.py         # U-Net architecture
│   │   └── deeplabv3.py    # DeepLabv3+ wrapper
│   ├── train.py            # Training loop
│   ├── evaluate.py         # Metrics and evaluation
│   └── visualize.py        # Map generation and plotting
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_results.ipynb
├── tests/
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Built With

- **PyTorch** — Deep learning framework
- **rasterio / GDAL** — Geospatial raster I/O
- **GeoPandas** — Vector data handling
- **scikit-image** — Image processing
- **Matplotlib / Seaborn** — Visualization

## License

MIT — see [LICENSE](LICENSE) for details.
