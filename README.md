# Uncertainty-Aware GeoAI for Soil Moisture Estimation

### Multimodal Earth Observation Data Fusion & Spatial Conformal Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GeoAI](https://img.shields.io/badge/GeoAI-Spatial%20CQR-orange.svg)]()

## Overview

A reproducible GeoAI framework for estimating volumetric surface soil moisture (SSM) using multimodal Earth Observation (EO) data.

The project combines microwave and optical remote sensing observations with machine learning, spatial validation, and uncertainty quantification to improve prediction accuracy and cross-regional generalization.

## Key Features

- **Multimodal EO Fusion:** Integration of active/passive microwave and optical features.
- **Spatial Validation:** Spatial Block Cross-Validation to reduce spatial data leakage.
- **Uncertainty Quantification:** Distance-Weighted Conformalized Quantile Regression (Spatial CQR).
- **Cross-Regional Transfer:** Few-shot adaptation between Iowa and Manitoba.
- **Hydrological Assessment:** Evaluation of saturated soil moisture conditions.
- **Spatial Mapping:** Generation of calibrated soil moisture prediction products.

## Study Areas

| Region | Role | Ground Observations |
|---|---|---:|
| Iowa, USA | Source Domain | 55,045 |
| Manitoba, Canada | Target Domain | 9,899 |

**Dataset:** NASA/USDA SMAPVEX16 field campaigns and airborne PALS observations.

## Methodology

1. Data preprocessing and temporal synchronization.
2. Spatial feature engineering and block partitioning.
3. Machine learning model training and benchmarking.
4. Quantile regression and spatial conformal calibration.
5. Few-shot cross-regional adaptation.
6. Spatial prediction, uncertainty mapping, and evaluation.

## Repository Structure

```text
geoai-soil-moisture/
├── data/           # Raw and processed datasets
├── reports/        # Results, figures, and spatial products
├── src/
│   ├── analysis/
│   ├── data/
│   ├── experiments/
│   ├── features/
│   ├── inference/
│   ├── models/
│   ├── uncertainty/
│   ├── utils/
│   └── visualization/
├── tests/
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/rezakhodadoost/geoai-soil-moisture.git

cd geoai-soil-moisture

python -m venv .venv

.venv\Scripts\activate

pip install -r requirements.txt
```

## Evaluation Metrics

**Regression:** RMSE, MAE, ubRMSE, KGE, RPD.

**Uncertainty:** PICP, MPIW, and empirical coverage.

**Saturated Regime:** IoU, CSI, POD, and FAR.

## Results and Visualizations

The repository includes model benchmarks, spatial uncertainty analysis, cross-regional transfer experiments, saturated regime evaluation, and calibrated soil moisture maps.

See [`reports/`](reports/) for experimental outputs and figures.

## License

This project is released under the [MIT License](LICENSE).

---

**Author:** Reza Khodadoost

**GitHub:** [rezakhodadoost](https://github.com/rezakhodadoost)

*Advancing reliable soil moisture estimation through uncertainty-aware spatial GeoAI.*