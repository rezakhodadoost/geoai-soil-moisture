# Uncertainty-Aware GeoAI for Soil Moisture Estimation
### Multimodal Earth Observation Data Fusion and Spatial Conformal Prediction

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
  <img src="https://img.shields.io/badge/Code%20Style-Black-black.svg" alt="Black">
  <img src="https://img.shields.io/badge/GeoAI-Spatial%20CQR-orange.svg" alt="Spatial CQR">
</p>

A reproducible GeoAI framework for regional and cross-regional volumetric surface soil moisture (SSM) estimation using multimodal Earth Observation (EO) data fusion.

The framework integrates active and passive microwave observations with optical remote sensing features, spatially explicit validation, and distribution-free uncertainty quantification through **Distance-Weighted Conformalized Quantile Regression (Spatial CQR)**.

It is designed to improve prediction reliability, spatial generalization, and uncertainty awareness in soil moisture retrieval applications.

---

## Table of Contents

1. [Scientific Background](#1-scientific-background)
2. [Datasets and Field Campaigns](#2-datasets-and-field-campaigns)
3. [Methodology](#3-methodology)
   - [3.1 Spatial Block Cross-Validation](#31-spatial-block-cross-validation)
   - [3.2 Multi-Quantile LightGBM](#32-multi-quantile-lightgbm-regressor)
   - [3.3 Distance-Weighted Spatial CQR](#33-distance-weighted-spatial-cqr)
   - [3.4 Few-Shot Cross-Regional Adaptation](#34-few-shot-cross-regional-adaptation)
4. [Repository Structure](#4-repository-structure)
5. [Installation](#5-installation)
6. [Execution Pipeline](#6-execution-pipeline)
7. [Benchmark Results and Visualizations](#7-benchmark-results-and-visualizations)
8. [Evaluation Metrics](#8-evaluation-metrics)
9. [Testing and Code Quality](#9-testing-and-code-quality)
10. [Citation](#10-citation)
11. [License and Contact](#11-license-and-contact)

---

## 1. Scientific Background

Accurate estimation of volumetric surface soil moisture (SSM), expressed in cm³/cm³, from remote sensing observations remains challenging due to several fundamental issues:

1. **Spatial Autocorrelation:** Geographic proximity introduces strong dependencies between observations. Conventional random cross-validation can therefore cause spatial information leakage and overly optimistic performance estimates.

2. **Environmental Domain Shift:** Differences in soil texture, vegetation structure, surface roughness, topography, and precipitation regimes can substantially reduce model transferability between geographical regions.

3. **Prediction Uncertainty:** Conventional machine learning models typically provide point predictions without statistically calibrated prediction intervals, limiting their reliability in operational hydrological applications.

### Key Contributions

- **Spatial Leakage Mitigation:** Spatial block partitioning with geographically separated validation regions to reduce spatial information leakage.
- **Uncertainty Quantification:** Distance-weighted Conformalized Quantile Regression for spatially adaptive prediction intervals.
- **Cross-Regional Adaptation:** Few-shot calibration experiments to evaluate the transferability of models trained in Iowa and adapted to Manitoba.
- **Hydrological Regime Assessment:** Evaluation of model performance under extreme soil moisture conditions, particularly saturated regimes.
- **Reproducible GeoAI Pipeline:** Modular implementation of preprocessing, feature engineering, model training, calibration, evaluation, and spatial visualization.

---

## 2. Datasets and Field Campaigns

This study integrates ground-based observations and airborne remote sensing products from the NASA/USDA **SMAPVEX16 (Soil Moisture Active Passive Validation Experiment 2016)** campaigns.

### Study Areas

| Dataset | Iowa (Source Domain) | Manitoba (Target Domain) |
|---|---|---|
| Geographic Region | South Fork Watershed, Iowa, USA | Red River Valley, Manitoba, Canada |
| Land Cover | Corn and soybean croplands | Cereals and canola |
| Climate | Humid continental | Continental |
| Ground Truth Records | 55,045 | 9,899 |
| In-Situ Dataset | `SMAPVEX16_IA_PermNet_v0.csv` | `manitoba_ground_truth.csv` |
| Remote Sensing Assets | Airborne PALS | Airborne and passive microwave observations |

### Spatial Ground Truth Product

The study additionally uses the high-resolution airborne PALS soil moisture product:

`SV16I_PLTBSM_PALS_VSM_SFhi_M500_v033_v064_20160814_both.txt`

This product provides an airborne soil moisture reference grid at approximately 500 m spatial resolution for spatial evaluation and mapping.

---

## 3. Methodology

The proposed framework consists of four main methodological components.

### 3.1 Spatial Block Cross-Validation

To reduce spatial leakage, observation locations are partitioned into five geographically distinct clusters.

Let the complete spatial dataset be:

\[
\mathcal{S}=\{s_1,s_2,\ldots,s_n\}
\]

The spatial folds are defined as:

\[
\text{Fold}_k =
\{s_i \in \mathcal{S}:
\text{Cluster}(s_i)=k\}
\]

For each iteration, four spatial blocks are used for training and the remaining block is reserved for validation.

This strategy provides a more realistic assessment of spatial generalization than conventional random K-fold validation.

### 3.2 Multi-Quantile LightGBM Regressor

The primary predictive model is a LightGBM gradient boosting regressor trained using quantile regression.

Three quantiles are estimated:

- Lower quantile: 0.05
- Median quantile: 0.50
- Upper quantile: 0.95

The quantile regression objective is the pinball loss:

\[
\mathcal{L}_{\tau}(y,\hat{q}_{\tau}) =
\max\left[
\tau(y-\hat{q}_{\tau}),
(\tau-1)(y-\hat{q}_{\tau})
\right]
\]

The resulting predictions provide an initial estimate of the conditional soil moisture distribution and serve as inputs to the conformal calibration procedure.

### 3.3 Distance-Weighted Spatial CQR

The uncertainty quantification component extends Conformalized Quantile Regression (CQR) by incorporating spatial proximity into calibration.

For a calibration observation \(i\), the non-conformity score is:

\[
E_i =
\max\left(
\hat{q}_{\alpha/2}(x_i)-y_i,
y_i-\hat{q}_{1-\alpha/2}(x_i)
\right)
\]

At a test location \(x_0\), spatial weights are calculated using an exponential distance kernel:

\[
w_i(x_0)=
\exp\left(-\frac{d(x_0,x_i)}{\lambda}\right)
\]

where:

- \(d(x_0,x_i)\) represents geographical distance.
- \(\lambda\) controls the spatial decay rate.

The normalized weights are:

\[
\tilde{w}_i(x_0)=
\frac{w_i(x_0)}
{1+\sum_{j=1}^{n_{\mathrm{cal}}}w_j(x_0)}
\]

The weighted conformal correction is obtained from the corresponding weighted quantile of calibration scores:

\[
Q_{1-\alpha}(E;\tilde{w}(x_0))
\]

The final prediction interval is:

\[
L(x_0)=
\hat{q}_{\alpha/2}(x_0)-Q_{1-\alpha}
\]

\[
U(x_0)=
\hat{q}_{1-\alpha/2}(x_0)+Q_{1-\alpha}
\]

The nominal target coverage is:

\[
1-\alpha=0.90
\]

**Note:** Spatial weighting introduces a localized calibration strategy, but does not automatically guarantee finite-sample conditional coverage under arbitrary spatial dependence or distribution shift. Coverage must be assessed empirically under the chosen spatial sampling and calibration design.

### 3.4 Few-Shot Cross-Regional Adaptation

Cross-regional transferability is evaluated by training the source model on Iowa and calibrating it using a limited number of labeled observations from Manitoba.

The source model is represented as:

\[
\mathcal{M}_{\mathrm{Iowa}}
\]

The target calibration budget is:

\[
k \in \{20,50,100,150,200\}
\]

The target calibration dataset is sampled as:

\[
\mathcal{D}_{\mathrm{cal}}^{\mathrm{target}}
\subseteq
\mathcal{D}_{\mathrm{Manitoba}}
\]

The experiments investigate the relationship between calibration sample size, prediction accuracy, uncertainty calibration, and cross-regional generalization.

A calibration budget of 100 observations is investigated as a candidate operational setting.

---

## 4. Repository Structure

```text
geoai-soil-moisture/
│
├── data/
│   ├── raw/
│   │   ├── iowa/
│   │   │   ├── SMAPVEX16_IA_PermNet_v0.csv
│   │   │   └── SV16I_PLTBSM_PALS_VSM_SFhi_M500_v033_v064_20160814_both.txt
│   │   │
│   │   └── manitoba/
│   │       └── manitoba_ground_truth.csv
│   │
│   └── processed/
│       ├── iowa_ground_truth.csv
│       ├── manitoba_ground_truth.csv
│       └── iowa_pals_cleaned.csv
│
├── reports/
│   ├── figures/
│   │   ├── fig1_model_benchmark.png
│   │   ├── fig2_spatial_cqr_improvement.png
│   │   ├── fig3_cross_regional_adaptation.png
│   │   ├── fig4_spatial_cqr_comparison.png
│   │   ├── fig5_continuous_metrics_benchmark.png
│   │   ├── fig6_regime_classification_metrics.png
│   │   ├── fig7_domain_transfer_rpd_gain.png
│   │   └── fig8_saturated_regime_analysis.png
│   │
│   ├── products/
│   │   └── spatial_product_calibrated_map.png
│   │
│   └── transfer_timeline_summary.csv
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── extract_timeline.py
│   │   └── preprocess_pals.py
│   │
│   ├── features/
│   │   ├── spatial_split.py
│   │   └── build_features.py
│   │
│   ├── models/
│   │   ├── base_models.py
│   │   ├── spatial_cqr.py
│   │   └── domain_transfer.py
│   │
│   └── visualization/
│       ├── plot_benchmark.py
│       ├── plot_timeline.py
│       └── generate_spatial_maps.py
│
├── tests/
│   ├── test_spatial_split.py
│   └── test_cqr_coverage.py
│
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 5. Installation

### 5.1 Local Python Environment

**Requirements:**

- Python 3.10 or later
- pip
- Git

Clone the repository:

```bash
git clone https://github.com/USERNAME/geoai-soil-moisture.git

cd geoai-soil-moisture
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Linux / macOS:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

### 5.2 Docker Setup (Optional)

A Docker-based environment can be used to improve reproducibility across different systems.

```bash
docker build -t geoai-soil-moisture .
```

Run the container:

```bash
docker run --rm -it geoai-soil-moisture
```

*Note: Docker execution requires the corresponding Dockerfile to be included in the repository.*

---

## 6. Execution Pipeline

The recommended workflow consists of the following stages:

| Stage | Module | Description |
|---|---|---|
| 1 | `extract_timeline.py` | Temporal synchronization and data auditing |
| 2 | `preprocess_pals.py` | PALS data parsing and preprocessing |
| 3 | `spatial_split.py` | Spatial block partitioning |
| 4 | `build_features.py` | Feature engineering and transformation |
| 5 | `base_models.py` | Training and benchmarking predictive models |
| 6 | `spatial_cqr.py` | Spatial conformal uncertainty calibration |
| 7 | `domain_transfer.py` | Few-shot cross-regional adaptation |
| 8 | `plot_benchmark.py` | Benchmark visualization |
| 9 | `generate_spatial_maps.py` | Spatial prediction and uncertainty mapping |

Execute the individual modules using:

```bash
python -m src.data.extract_timeline

python -m src.data.preprocess_pals

python -m src.features.spatial_split

python -m src.features.build_features

python -m src.models.base_models

python -m src.models.spatial_cqr

python -m src.models.domain_transfer
```

Generate visualizations:

```bash
python -m src.visualization.plot_benchmark

python -m src.visualization.plot_timeline

python -m src.visualization.generate_spatial_maps
```

*Note: These commands assume that the corresponding modules expose executable entry points. The actual execution order and configuration should follow the implemented pipeline.*

---

## 7. Benchmark Results and Visualizations

The framework includes eight visualization outputs designed to assess predictive performance, uncertainty calibration, spatial behavior, and cross-regional transferability.

| Figure | Visualization | Purpose |
|---|---|---|
| Fig. 1 | Model Benchmark | Comparison of predictive models |
| Fig. 2 | Spatial CQR Improvement | Assessment of uncertainty calibration |
| Fig. 3 | Cross-Regional Adaptation | Few-shot transfer performance |
| Fig. 4 | Spatial CQR Comparison | Comparison of calibration strategies |
| Fig. 5 | Continuous Metrics | Regression performance evaluation |
| Fig. 6 | Regime Classification | Saturated soil detection performance |
| Fig. 7 | Domain Transfer RPD | Cross-regional transfer analysis |
| Fig. 8 | Saturated Regime Analysis | Performance under high-moisture conditions |

### Selected Visualizations

**Model Benchmark**

![Model Benchmark](reports/figures/fig1_model_benchmark.png)

**Spatial CQR Improvement**

![Spatial CQR Improvement](reports/figures/fig2_spatial_cqr_improvement.png)

**Cross-Regional Adaptation**

![Cross-Regional Adaptation](reports/figures/fig3_cross_regional_adaptation.png)

**Calibrated Spatial Soil Moisture Product**

![Spatial Soil Moisture Map](reports/products/spatial_product_calibrated_map.png)

*Figures will render automatically on GitHub when the corresponding image files are available in the repository.*

---

## 8. Evaluation Metrics

The framework evaluates both continuous soil moisture estimation and high-moisture regime detection.

### 8.1 Continuous Regression Metrics

- **RMSE:** Root Mean Squared Error.
- **MAE:** Mean Absolute Error.
- **ubRMSE:** Unbiased Root Mean Squared Error.
- **KGE:** Kling-Gupta Efficiency.
- **RPD:** Ratio of Performance to Deviation.

### 8.2 Uncertainty Quantification Metrics

- Prediction Interval Coverage Probability (PICP).
- Mean Prediction Interval Width (MPIW).
- Coverage deviation from the nominal confidence level.
- Calibration performance across spatial regions.

### 8.3 Hydrological Regime Metrics

Extreme soil moisture conditions are identified using the upper quartile threshold:

\[
y \geq Q_{75}
\]

Classification performance is evaluated using:

- Intersection over Union (IoU).
- Critical Success Index (CSI).
- Probability of Detection (POD).
- False Alarm Ratio (FAR).

These metrics provide complementary information about model behavior under saturated soil conditions.

---

## 9. Testing and Code Quality

The project includes unit tests for spatial validation and conformal uncertainty calibration.

Run all tests:

```bash
pytest tests/ -v
```

Check code formatting:

```bash
black --check src/ tests/
```

Apply formatting:

```bash
black src/ tests/
```

The test suite focuses on:

- Spatial separation between training and validation folds.
- Reproducibility of spatial partitioning.
- Correct computation of non-conformity scores.
- Prediction interval construction.
- Empirical coverage assessment.

---

## 10. Citation

If you use this framework in academic research, please cite the repository and the associated research publication when available.

**BibTeX:**

```bibtex
@software{geoai_soil_moisture,
  title = {
    Uncertainty-Aware GeoAI for Soil Moisture Estimation
    via Multimodal EO Data Fusion and Spatial Conformal Prediction
  },
  author = {Author Name},
  year = {2026},
  version = {1.0.0},
  license = {MIT},
  url = {https://github.com/USERNAME/geoai-soil-moisture}
}
```

### Methodological References

1. Romano, Y., Patterson, E., and Candès, E. J. (2019). Conformalized Quantile Regression. *Advances in Neural Information Processing Systems (NeurIPS)*.
2. Lundberg, S. M., and Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS)*.
3. Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*.

---

## 11. License and Contact

This project is distributed under the **MIT License**.

See the [LICENSE](LICENSE) file for details.

For questions, collaborations, or research inquiries, please contact:

- **Author:** Author Name
- **Email:** your.email@example.com
- **GitHub:** https://github.com/USERNAME

---

<p align="center">
  <b>Uncertainty-Aware GeoAI for Reliable Soil Moisture Estimation</b>
  <br>
  Multimodal Earth Observation · Spatial Machine Learning · Conformal Prediction
</p>
