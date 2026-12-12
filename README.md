# Uncertainty-Aware GeoAI for Soil Moisture Estimation

An end-to-end GeoAI framework for high-resolution volumetric soil moisture estimation (m³/m³), combining multimodal Earth Observation features with conformalized uncertainty quantification and spatial cross-validation.

---

## 📌 Project Overview

Accurate soil moisture estimation is critical for hydrologic modeling, precision agriculture, and drought monitoring.

Traditional machine learning approaches face two major challenges:

1. **Spatial Autocorrelation & Data Leakage:** Random train/test splits can produce overly optimistic performance metrics.
2. **Deterministic Overconfidence:** Conventional point predictions lack calibrated uncertainty intervals.

This framework addresses these challenges through:

- Benchmarking Linear Regression, Random Forest, XGBoost, and LightGBM.
- Conformalized Quantile Regression (CQR) for uncertainty quantification.
- Spatial Cross-Validation to reduce spatial data leakage.
- Cross-domain evaluation using SMAPVEX16-Iowa and SMAPVEX16-Manitoba datasets.

---

## 🗂️ Repository Structure

```text
geoai-soil-moisture/
├── src/
│   ├── data/
│   │   └── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── ml_regressors.py
│   │   ├── boosting_regressors.py
│   │   ├── uncertainty.py
│   │   └── conformal.py
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py
│       └── feature_attribution.py
├── spatial_split.py
├── test_models.py
├── test_boosting.py
├── test_uncertainty.py
├── test_conformal.py
├── test_feature_attribution.py
├── test_spatial_split.py
├── requirements.txt
└── README.md
```

---

## 🔬 Scientific & Methodological Workflow

```text
[ Multimodal Earth Observation Data ]
                  |
                  v
[ Spatial Block Split ]
                  |
                  v
[ Base Regressors ]
 LightGBM / XGBoost / Random Forest
                  |
          +-------+--------+
          |                |
          v                v
[ Point Prediction ] [ Quantile Regression ]
                           |
                           v
                  [ CQR Calibration ]
                           |
                           v
                  [ Calibrated Prediction
                    Intervals ]
```

### 1. Soil Moisture Metrics

- **RMSE:** Root Mean Square Error.
- **ubRMSE:** Unbiased Root Mean Square Error.

\[
ubRMSE = \sqrt{RMSE^2 - Bias^2}
\]

- **Pearson's r:** Measures correlation between predictions and in-situ observations.

### 2. Uncertainty Quantification (CQR)

Conformalized Quantile Regression calibrates lower and upper prediction quantiles using an independent calibration dataset.

\[
E_i = \max(\hat q_{\alpha/2}(x_i)-y_i,\ y_i-\hat q_{1-\alpha/2}(x_i))
\]

Evaluation metrics:

- **PICP:** Prediction Interval Coverage Probability.
- **MPIW:** Mean Prediction Interval Width.

Target coverage:

\[
1-\alpha=0.90
\]

---

## 📊 Benchmark Results

> **Important:** The following results are based on synthetic proof-of-concept verification tests, not real SMAPVEX16 field campaign results.

### 1. Regression Performance

| Model | RMSE | Pearson r | ubRMSE |
|---|---:|---:|---:|
| Linear Regression | 0.0681 | 0.5961 | 0.0678 |
| Random Forest | 0.0543 | 0.7579 | 0.0541 |
| XGBoost | 0.0588 | 0.7080 | 0.0587 |
| LightGBM | **0.0477** | **0.8244** | **0.0472** |

All error values are in m³/m³.

### 2. Conformal Calibration

| Metric | Result |
|---|---:|
| Target Coverage | 90% |
| Empirical PICP | 95.00% |
| MPIW | 0.1804 |
| Calibration Correction Factor | 0.0333 |

### 3. Feature Attribution (LightGBM)

| Feature | Gain | Split |
|---|---:|---:|
| VV_sigma0 | 964.03 | 708 |
| VH_sigma0 | 328.62 | 683 |

VV and VH backscatter were identified as the leading features in the synthetic verification experiment.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Windows or Linux
- Virtual environment (venv or conda)

### Installation

Clone the repository:

```bash
git clone https://github.com/your-username/geoai-soil-moisture.git
cd geoai-soil-moisture
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For Windows environments, configure thread limits if necessary:

```powershell
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
```

### Running Verification Tests

```bash
# Baseline models
python test_models.py

# Gradient boosting models
python test_boosting.py

# Uncertainty quantification
python test_uncertainty.py

# Conformal calibration
python test_conformal.py

# Feature attribution
python test_feature_attribution.py

# Spatial split validation
python test_spatial_split.py
```

---

## 🗺️ Project Roadmap

- [x] Baseline regression models.
- [x] Random Forest implementation.
- [x] XGBoost and LightGBM integration.
- [x] Multi-quantile estimation.
- [x] Non-crossing quantile sorting.
- [x] Conformalized Quantile Regression.
- [x] Feature attribution (Gain and Split).
- [ ] Spatial split validation and integration.
- [ ] SMAPVEX16-Iowa data ingestion.
- [ ] SMAPVEX16-Manitoba data ingestion.
- [ ] Cross-domain spatial transfer evaluation.

---

## 📄 License

This project is licensed under the MIT License. See the LICENSE file for details.
