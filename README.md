# PredictAI
### Explainable Predictive Maintenance & Remaining Useful Life Estimation

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-green)
![Tests](https://img.shields.io/badge/API%20Tests-12%2F12%20Passed-brightgreen)

## Project Overview

PredictAI is an end-to-end predictive maintenance system that
estimates the Remaining Useful Life (RUL) of turbofan engines,
predicts approaching failures, detects abnormal sensor behaviour,
quantifies predictive uncertainty, and supports cost-aware
maintenance decisions.

The project combines statistical analysis, machine learning,
deep learning, explainable AI, uncertainty quantification,
maintenance optimization, and application development using
the NASA C-MAPSS FD001 dataset.

## Key Results

| Metric | Result |
|---|---:|
| Independent test engines | 100 |
| PredictAI-Net Ensemble RMSE | 15.2115 cycles |
| Best standalone regression RMSE (ANN) | 14.3567 cycles |
| Ensemble R² | 0.8660 |
| Near-failure RMSE | 4.2264 cycles |
| Endpoint classification accuracy | 95.00% |
| Endpoint classification recall | 93.75% |
| Endpoint ROC-AUC | 0.9896 |
| Endpoint Average Precision | 0.9532 |
| Nominal 90% endpoint interval coverage | 95.00% |
| Critical-stage test anomaly alarm rate | 100% |
| Simulated validation maintenance savings | 85.05% |
| Automated API tests | 12/12 passed |

## Key Features

- Remaining Useful Life regression
- Failure-within-20-cycle classification
- Custom multitask deep learning architecture
- Three-member deep ensemble
- Platt probability calibration
- Adaptive RUL prediction intervals
- Isolation Forest anomaly detection
- SHAP and Integrated Gradients explanations
- Temporal attention analysis
- Maintenance cost optimization
- Interactive Streamlit dashboard
- FastAPI REST API
- Automated API validation and inference testing

## System Architecture

```mermaid
flowchart TD
    A[Engine Sensor Data] --> B[Causal Preprocessing]
    B --> C[30-Cycle Input Sequences]
    B --> D[Isolation Forest]
    C --> E[PredictAI-Net Ensemble]
    E --> F[RUL Regression]
    E --> G[Failure Classification]
    F --> H[Adaptive Prediction Intervals]
    G --> I[Platt Probability Calibration]
    G --> J[Hybrid Maintenance Policy]
    H --> J
    F --> K[Shared Inference Engine]
    I --> K
    H --> K
    D --> K
    J --> K
    K --> L[Streamlit Dashboard]
    K --> M[FastAPI Backend]
```

## Dataset

NASA C-MAPSS FD001 contains simulated turbofan engine
degradation trajectories under a single operating condition
and a single fault mode.

Dataset source:
[NASA C-MAPSS Dataset Archive](https://zenodo.org/records/15346912)

| Dataset Split | Engines | Observations |
|---|---:|---:|
| Training | 80 | 16,561 |
| Validation | 20 | 4,070 |
| Official Test | 100 | 13,096 |

### Data Processing

- Engine-disjoint training and validation splitting
- Removal of seven constant input variables
- Retention of 18 original input features
- Selection of 15 informative sensor channels
- Generation of 120 engineered features
- Rolling statistics, lag features and temporal features
- Training-only feature scaling
- Causal 30-cycle input sequences
- Deep learning training target capped at 125 cycles
- Evaluation against uncapped ground-truth RUL

The official test set was not used for model fitting,
hyperparameter optimization, calibration or threshold selection.

## Machine Learning Experiments

The classical machine learning experiments include:

- Dummy Regressor
- Linear Regression
- Ridge Regression
- Random Forest
- XGBoost
- LightGBM

Optuna was used for hyperparameter optimization with
engine-grouped cross-validation.

Feature ablation experiments compared original features,
rolling statistics, temporal features and their combination.

## Deep Learning Experiments

The following architectures were implemented:

- Artificial Neural Network (ANN)
- One-Dimensional CNN
- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)
- CNN-LSTM
- Transformer
- Custom PredictAI-Net

## PredictAI-Net: Custom Architecture

PredictAI-Net combines temporal feature extraction,
attention-based sequence representation and a direct
feedforward feature branch.

```mermaid
flowchart TD
    A[Input: 30 x 18] --> B[1D CNN]
    A --> C[Flatten and ANN Branch]
    B --> D[LSTM]
    D --> E[Temporal Attention]
    D --> F[Final Hidden Representation]
    E --> G[Feature Fusion]
    F --> G
    C --> G
    G --> H[RUL Regression Head]
    G --> I[Failure Classification Head]
```

### Architecture Highlights

- 143,907 trainable parameters per full model
- CNN-based local temporal feature extraction
- LSTM-based sequential representation
- Learnable temporal attention
- Direct feedforward representation branch
- Feature fusion
- Separate regression and classification heads
- Joint multitask training

The training objective combines normalized RUL regression
loss and weighted binary cross-entropy classification loss.

Six architecture and loss-weight configurations were
evaluated across three random seeds, resulting in
18 ablation experiments.

The selected A6 configuration uses a classification
loss weight of 0.30.

### Deep Ensemble

Three independently trained A6 models are combined
using equal-weight averaging.

Random seeds: 42, 123 and 2026.

The ensemble provides RUL predictions, failure scores,
and model disagreement estimates.

## Official Test Results

The following regression results use the final observed
cycle of each of the 100 official FD001 test engines.

| Model | MAE | RMSE | R² | NASA Score |
|---|---:|---:|---:|---:|
| ANN | 10.6155 | 14.3567 | 0.8806 | 346.6870 |
| Transformer | 10.7599 | 15.0283 | 0.8692 | 355.1582 |
| PredictAI-Net Ensemble | 11.2117 | 15.2115 | 0.8660 | 463.0034 |
| A6 Seed 42 | 11.2071 | 15.3676 | 0.8632 | 466.0030 |
| GRU | 11.0953 | 15.7121 | 0.8570 | 438.5628 |
| A6 Seed 123 | 11.7023 | 15.8241 | 0.8550 | 504.0524 |
| A6 Seed 2026 | 11.8927 | 16.0268 | 0.8513 | 589.8811 |
| LSTM | 12.4987 | 16.9297 | 0.8340 | 489.5185 |
| LightGBM | 12.7766 | 17.4657 | 0.8234 | 522.2329 |
| CNN1D | 12.8164 | 18.0286 | 0.8118 | 585.1734 |
| CNN-LSTM | 12.7637 | 18.0580 | 0.8112 | 883.0299 |

![Official Model Comparison](results/figures/FD001_official_model_comparison.png)

ANN achieved the best standalone RUL regression performance.

PredictAI-Net was retained as the primary integrated system,
as selected before official testing, because it jointly
supports RUL regression, failure classification,
explainability and uncertainty estimation.

The ensemble achieved approximately 12.91% lower
endpoint RMSE than the selected LightGBM model.

![Actual vs Predicted RUL](results/figures/FD001_official_actual_vs_predicted.png)

## Failure Classification

The classification component predicts engine failure
within the next 20 operating cycles.

Results at the default raw-score threshold of 0.5:

| Metric | Endpoints | All Observed Cycles |
|---|---:|---:|
| Accuracy | 95.00% | 99.46% |
| Precision | 78.95% | 63.83% |
| Recall | 93.75% | 97.56% |
| F1 Score | 0.8571 | 0.7717 |
| ROC-AUC | 0.9896 | 0.9989 |
| Average Precision | 0.9532 | 0.9150 |

The official test data is highly imbalanced.
Accuracy should therefore be interpreted alongside
precision, recall and Average Precision.

## Explainable AI

Three complementary explanation techniques were implemented.

### SHAP

Tree-based SHAP explanations identify important sensor
features contributing to LightGBM predictions.

### Integrated Gradients

Integrated Gradients provides sensor-level and temporal
attributions for the deep learning regression and
classification outputs.

### Temporal Attention

Attention analysis investigates how temporal emphasis
changes across engine degradation stages.

| Health Stage | Attention Mass in Last 5 Cycles |
|---|---:|
| Healthy | 11.24% |
| Degrading | 19.69% |
| Critical | 43.09% |

These explanations are based on validation experiments.
Feature attribution and attention do not establish causality.

## Probability Calibration

Grouped out-of-fold predictions were generated using
80 training engines, three folds and three random seeds.

Platt scaling and isotonic regression were compared.
Platt scaling was selected as the primary calibrator.

Official endpoint calibration results:

| Metric | Uncalibrated | Platt Scaling |
|---|---:|---:|
| Brier Score | 0.037572 | 0.031178 |
| Log Loss | 0.120834 | 0.105779 |
| Expected Calibration Error | 0.039734 | 0.032219 |

Platt scaling improved all three calibration metrics
on the independent official test endpoints.

## Uncertainty Quantification

Adaptive empirical prediction intervals are constructed
using grouped out-of-fold residual quantiles.

Intervals are conditioned on predicted RUL ranges rather
than unavailable ground-truth RUL values.

| Nominal Coverage | Endpoint Coverage | Near-Failure Coverage | All Cycles |
|---|---:|---:|---:|
| 80% | 90.00% | 94.58% | 55.22% |
| 90% | 95.00% | 96.99% | 68.26% |
| 95% | 97.00% | 99.10% | 78.18% |

![Prediction Intervals](results/figures/FD001_official_prediction_intervals.png)

These are empirical prediction intervals, not guaranteed
conformal prediction intervals.

## Anomaly Detection

Three healthy-reference anomaly detection methods
were implemented:

- Isolation Forest
- PCA reconstruction error
- Deep learning autoencoder

| Model | Validation ROC-AUC | Critical Alarm Rate |
|---|---:|---:|
| Isolation Forest | 0.999999 | 100% |
| PCA | 0.561958 | 8% |
| Autoencoder | 0.891199 | 61% |

Isolation Forest was selected as the primary detector.

Official test alarm rates:

| Health Stage | Alarm Rate |
|---|---:|
| Healthy | 5.96% |
| Degrading | 33.52% |
| Critical | 100.00% |

The detector flagged all 123 observed critical test cycles.

Health stages are RUL-derived proxy labels rather than
independently annotated anomalies.

## Maintenance Cost Optimization

Twelve maintenance policies were evaluated under four
hypothetical operating-cost scenarios.

The selected policy, Hybrid Uncertainty K3, triggers
maintenance when both conditions hold for three
consecutive operating cycles:

- Raw ensemble failure score >= 0.5
- Lower bound of the nominal 90% RUL interval <= 10 cycles

Under the base scenario, maintenance is scheduled after
a five-cycle preparation period.

| Policy | Validation Mean Cost | Simulated Savings |
|---|---:|---:|
| Run-to-Failure | 10,000.00 | 0% |
| Fixed-Age Maintenance | 4,377.50 | 56.23% |
| Standard K5 | 1,685.00 | 83.15% |
| RUL K3 | 1,595.00 | 84.05% |
| Hybrid Uncertainty K3 | 1,495.00 | 85.05% |

The selected policy prevented all 20 validation failures
under the base simulation assumptions.

Total simulated validation cost decreased from
200,000 to 29,900 cost units.

All costs and intervention outcomes are hypothetical.
Complete lifecycle savings cannot be established from
truncated official test trajectories.

## Interactive Dashboard

The Streamlit application provides seven sections:

1. Project Overview
2. Engine Health Monitoring
3. Live CSV Prediction
4. Model Performance
5. Explainable AI
6. Anomaly Detection
7. Maintenance Optimization

The dashboard supports interactive trajectory visualization,
CSV uploads, prediction intervals, anomaly alerts,
maintenance recommendations and downloadable predictions.

## REST API

The FastAPI backend exposes the shared inference engine.

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Project information |
| GET | /health | Model availability |
| GET | /schema | Required input features |
| POST | /predict | Engine predictions |
| GET | /docs | Interactive Swagger documentation |
| GET | /redoc | API reference documentation |

### Software Testing

All 12 automated API tests passed, including:

- Latest and full-trajectory predictions
- Direct inference consistency
- Missing feature validation
- Duplicate cycle validation
- Non-consecutive cycle validation
- Empty input validation
- Non-numeric sensor validation
- API documentation verification

The shared inference engine also passed prediction
parity checks and a causal prefix invariance test.

## Project Structure

```text
predictive_maintenance/
├── app/
│   ├── api.py
│   └── dashboard.py
├── configs/
├── docs/
├── models/
├── results/
│   ├── figures/
│   └── metrics/
├── src/
│   ├── data/
│   ├── eda/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   ├── explainability/
│   ├── uncertainty/
│   ├── anomaly_detection/
│   ├── optimization/
│   └── inference/
├── tests/
├── .streamlit/
├── requirements.txt
├── requirements-runtime.txt
└── README.md
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/deependrasoni17/PredictAI.git
cd PredictAI
```

### 2. Create a Python Environment

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

For CPU inference:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-runtime.txt
python -m pip check
```

The original CUDA-enabled experimental environment is
recorded in requirements.txt.

The CPU installation configuration is provided for
portability but has not yet been independently verified
in a fresh environment.

### 4. Prepare the Dataset

Download CMAPSSData.zip from:

https://zenodo.org/records/15346912

Extract the following files into data/raw/:

```text
data/raw/
├── train_FD001.txt
├── test_FD001.txt
└── RUL_FD001.txt
```

Generate processed data:

```bash
mkdir -p data/processed
python -m src.data.preprocess
python -m src.features.feature_engineering
```

Raw datasets and large intermediate data files are excluded
from the repository.

Processed test inputs are required for the sample CSV
download, inference verification and API tests.

Selected trained model artifacts are included, so additional
model training is not required for application inference.

### 5. Launch the Streamlit Dashboard

```bash
python -m streamlit run app/dashboard.py
```

Open:

http://localhost:8501

### 6. Launch the FastAPI Backend

```bash
python -m uvicorn app.api:app --host 127.0.0.1 --port 8002
```

Open interactive documentation:

http://localhost:8002/docs

### 7. Run Automated API Tests

```bash
PYTHONPATH=. python tests/test_api.py
```

### 8. Verify the Inference Engine

```bash
python -m src.inference.predictor
```

### 9. Independent Model Evaluation

```bash
python -m src.evaluation.official_test
```

Use trusted local model artifacts only. The application
loads serialized PyTorch and joblib models.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | NumPy, Pandas, SciPy |
| Statistical Analysis | Statsmodels |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Deep Learning | PyTorch |
| Optimization | Optuna |
| Explainability | SHAP, Integrated Gradients |
| Visualization | Matplotlib, Seaborn, Plotly |
| Frontend | Streamlit |
| Backend | FastAPI, Uvicorn |
| Testing | FastAPI TestClient |
| Development | VS Code, Linux, Git |

## Experimental Limitations

- Experiments use the simulated FD001 subset only.
- Generalization to other operating conditions and
  fault modes has not been established.
- Capped RUL training can underestimate early-life RUL.
- Full observed trajectory RMSE is 55.3477 cycles.
- Nominal 90% intervals achieved only 68.26% coverage
  across all observed official test cycles.
- Anomaly detection uses RUL-derived proxy labels.
- Maintenance savings depend on hypothetical costs.
- Official test trajectories are truncated.
- Explainability does not establish causality.
- The API does not implement production authentication
  or rate limiting.

This project is a research and portfolio demonstration,
not a certified industrial or aviation maintenance system.

## Future Work

- Extend experiments to FD002, FD003 and FD004
- Improve early-life RUL estimation
- Investigate distribution-shift-aware uncertainty
- Add live explanation generation
- Docker-based deployment
- Real-world industrial sensor validation

## Author

**Deependra Soni**

M.Sc.–M.Tech Dual Degree

Mathematics and Data & Computational Science

Indian Institute of Technology Jodhpur

[GitHub Profile](https://github.com/deependrasoni17)

## Acknowledgements

NASA Prognostics Center of Excellence for the
C-MAPSS turbofan engine degradation simulation dataset.

---

## Application Screenshots

### Project Overview

![PredictAI Overview](docs/screenshots/01_project_overview.png)

### Engine Health Monitoring

Real-time-style monitoring of observed engine histories,
including RUL estimation, calibrated failure probability,
uncertainty intervals and simulated maintenance recommendations.

![Engine Health Monitoring](docs/screenshots/02b_engine_monitoring.png)

### Failure Probability and Anomaly Detection

![Risk and Anomaly Analysis](docs/screenshots/02c_risk_anomaly.png)

### Live CSV Prediction

![Live Prediction](docs/screenshots/03a_live_prediction_summary.png)

### Model Performance

![Model Comparison](docs/screenshots/04a_model_comparison.png)

### Explainable AI

#### SHAP Feature Attribution

![SHAP Analysis](docs/screenshots/05a_shap_global.png)

#### Integrated Gradients

![Integrated Gradients](docs/screenshots/05c_integrated_gradients_local.png)

#### Temporal Attention

![Temporal Attention](docs/screenshots/05e_temporal_attention_global.png)

### Anomaly Detection

![Anomaly Detection](docs/screenshots/06a_anomaly_comparison.png)

### Maintenance Cost Optimization

![Maintenance Optimization](docs/screenshots/07a_maintenance_overview.png)

### FastAPI REST API

![FastAPI Documentation](docs/screenshots/08a_fastapi_swagger.png)

![API Health Verification](docs/screenshots/08b_fastapi_health.png)

### Complete Screenshot Gallery

Explore all 24 application screenshots in the
[documentation gallery](docs/screenshots/).

