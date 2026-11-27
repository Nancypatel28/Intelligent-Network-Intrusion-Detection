# 🛡️ Intelligent Network Intrusion Detection Using Machine Learning

> A production-grade ML-based Network Intrusion Detection System (NIDS) that classifies network traffic as **Normal** or one of four **attack types** using classical, ensemble, and deep learning algorithms — with a **dark SOC-style Streamlit dashboard GUI** inspired by the Figma Network Traffic Dashboard design.

---

## 📌 Project Overview

| Item | Detail |
|------|--------|
| **Project Title** | Intelligent Network Intrusion Detection Using Machine Learning |
| **Dataset** | NSL-KDD (`KDDTrain+.txt` / `KDDTest+.txt`) & CICIDS-2017 (Kaggle CSVs) |
| **Task Type** | Multi-class Classification (Normal, DoS, Probe, R2L, U2R) |
| **ML Models** | Logistic Regression, Decision Tree, Random Forest, SVM, KNN, XGBoost, AdaBoost, Gradient Boosting, LSTM, MLP |
| **GUI** | Streamlit dark SOC dashboard (8 pages, Plotly charts) |
| **Evaluation** | Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, DR, FAR |
| **Deployment** | Flask REST API + Docker |

---

## 📁 Project Structure

```
NIDS_ML_Project/
│
├── 🖥️  gui_app.py                   ← Streamlit dark SOC dashboard (8 pages)
├── ⚙️  main.py                       ← CLI pipeline runner
├── 📋  requirements.txt              ← All Python dependencies
├── 📄  README.md
├── 🔒  .env.example
├── 🚫  .gitignore
│
├── 📁 data/
│   ├── raw/                          ← PUT DATASET HERE ⬅
│   │   ├── KDDTrain+.txt
│   │   └── KDDTest+.txt
│   ├── processed/                    ← Auto-generated cleaned data
│   └── sample/                       ← Small subsets for quick testing
│
├── 📓 notebooks/
│   ├── 01_EDA.ipynb                  ← Exploratory Data Analysis
│   ├── 02_Preprocessing.ipynb        ← Cleaning & feature engineering
│   ├── 03_Model_Training.ipynb       ← Train all ML models
│   ├── 04_Evaluation.ipynb           ← Compare & evaluate results
│   └── 05_Deep_Learning.ipynb        ← LSTM & MLP neural networks
│
├── 📁 src/
│   ├── preprocessing/
│   │   ├── data_loader.py            ← Load & label-map NSL-KDD dataset
│   │   ├── preprocessor.py           ← NIDSPreprocessor (encode+scale+SMOTE)
│   │   └── feature_engineering.py    ← FeatureSelector (RF, MI, PCA, chi2)
│   ├── models/
│   │   ├── classical_models.py       ← LR, Decision Tree, RF, SVM, KNN
│   │   ├── ensemble_models.py        ← XGBoost, AdaBoost, Gradient Boosting
│   │   └── deep_learning.py          ← LSTM + MLP (TensorFlow / Keras)
│   ├── evaluation/
│   │   └── evaluator.py              ← All metrics, confusion matrix, ROC
│   ├── visualization/
│   │   └── plotter.py                ← Matplotlib / Seaborn chart helpers
│   └── utils/
│       ├── config.py                 ← Global settings & hyperparameters
│       └── helpers.py                ← Logging, timer, save utilities
│
├── 📁 models/
│   └── saved/                        ← Trained .pkl / .h5 model files
│
├── 📁 reports/
│   ├── figures/                      ← Confusion matrices, ROC curves (PNG)
│   └── results/                      ← CSV / JSON metric comparison tables
│
├── 📁 deployment/
│   ├── api/
│   │   └── app.py                    ← Flask REST API (/predict, /predict/batch)
│   └── docker/
│       ├── Dockerfile
│       └── docker-compose.yml
│
├── 📁 tests/
│   ├── test_preprocessing.py
│   └── test_models.py
│
└── 📁 docs/
    └── dataset_description.md        ← NSL-KDD feature reference
```

---

## 🚀 Quick Start

### Step 1 — Clone & Setup Environment
```bash
git clone https://github.com/Nancypatel28/Intelligent-Network-Intrusion-Detection.git
cd Intelligent-Network-Intrusion-Detection

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

### Step 2 — Download Datasets
- **NSL-KDD** *(already included in `data/raw/`)*: `KDDTrain+.txt` and `KDDTest+.txt`
- **CICIDS-2017 (Optional / Modern Dataset)** — Download CSVs from either Kaggle link and place them in `data/raw/cicids2017/`:
  - https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset
  - https://www.kaggle.com/datasets/bertvankeulen/cicids-2017

### Step 3 — Launch the GUI Dashboard ✨ (Recommended)
```powershell
python -m streamlit run gui_app.py
```
> 🌐 Opens automatically at **http://localhost:8501**

### Step 3 (alt) — Run CLI Pipeline
```powershell
python main.py --no-dl                                # NSL-KDD (fast, no TensorFlow)
python main.py --dataset cicids2017 --sample-frac 0.2 --no-dl   # CICIDS-2017 (20% sample)
python main.py --mode binary --no-dl                  # Binary: Normal vs Attack
python main.py --balance smote --no-dl                # Handle class imbalance
python main.py --models random_forest xgboost --no-dl # Specific models only
```

### Step 4 — Jupyter Notebooks (optional)
```bash
jupyter notebook notebooks/
```

### Step 5 — Launch REST API (after training)
```bash
python deployment/api/app.py
# → API at http://localhost:5000
```

### Step 6 — Run Tests
```bash
pytest tests/ -v
```

---

## 🖥️ GUI Dashboard — 8 Pages

The Streamlit dashboard (`gui_app.py`) is styled as a **dark SOC monitoring interface** (inspired by the Figma Network Traffic Dashboard design — dark navy `#0D1117`, cyan `#00C9FF` / purple `#7B61FF` accents).

| Page | Icon | Description |
|------|------|-------------|
| **Dashboard** | 🏠 | 5 KPI cards, traffic area chart, protocol donut, geo threat map, top IPs table, app bandwidth chart, threat alert feed, network health gauge, live traffic logs |
| **Traffic Analysis** | 📊 | 72h inbound/outbound chart, hourly bar, 48h stacked attack distribution, NSL-KDD class pie |
| **Threats & Alerts** | 🛡️ | CRITICAL/WARNING/INFO/OK alert feed, alert timeline bar chart, attack type breakdown |
| **Geo Map** | 🌐 | Full-width choropleth world map with pulsing attack origin dots + country rankings |
| **Traffic Logs** | 📋 | Filterable full-width log table (protocol, action, search IP) with ALLOW/BLOCK/MONITOR badges |
| **Train Models** | 🤖 | GUI-based model training — select models, mode, imbalance handling, view results live |
| **Live Predict** | 🔍 | Enter 41 NSL-KDD features → instant classification + confidence bar chart |
| **Settings** | ⚙️ | Paths, refresh rates, model list, dashboard preferences |

### Dashboard Widgets
- **5 KPI Metric Cards** — Total Traffic, Active Connections, Threats Blocked, Bandwidth %, Packet Loss
- **Multi-line Area Chart** — Inbound (cyan) vs Outbound (purple) with time toggle
- **Donut Chart** — Protocol distribution (HTTPS / TCP / UDP / ICMP / Other)
- **Choropleth + Scatter Geo Map** — Global attack origins with intensity heatmap
- **Top Talkers Table** — IP, country, protocol, volume mini-bar, SAFE/SUSPICIOUS/BLOCKED badge
- **Horizontal Bar Chart** — Top apps by bandwidth (gradient cyan→purple)
- **Live Threat Alert Feed** — Color-coded severity with pulsing LIVE indicator
- **Network Health Gauge** — Circular gauge (green ≥ 75% / orange ≥ 50% / red < 50%)
- **Traffic Logs Table** — Monospace IPs, action badges, alternating rows

---

## 🤖 ML Models Implemented

| # | Model | Type | Expected Accuracy |
|---|-------|------|:-----------------:|
| 1 | Logistic Regression | Classical | ~90–92% |
| 2 | Decision Tree | Classical | ~95–97% |
| 3 | **Random Forest** | Ensemble | **~98–99%** |
| 4 | Support Vector Machine | Classical | ~96–98% |
| 5 | K-Nearest Neighbors | Classical | ~95–97% |
| 6 | **XGBoost** | Gradient Boosting | **~98–99%** |
| 7 | AdaBoost | Ensemble | ~94–96% |
| 8 | Gradient Boosting | Ensemble | ~97–98% |
| 9 | MLP Neural Network | Deep Learning | ~97–98% |
| 10 | **LSTM** | Deep Learning | **~98–99%** |

---

## 📊 NSL-KDD Attack Categories

| Class | Label | Attack Examples |
|-------|-------|----------------|
| 🟢 Normal | `Normal` | Benign network traffic |
| 🔴 DoS | `DoS` | neptune, smurf, teardrop, back, land, pod, mailbomb |
| 🟠 Probe | `Probe` | ipsweep, nmap, portsweep, satan, mscan, saint |
| 🟡 R2L | `R2L` | ftp_write, guess_passwd, imap, spy, warezclient, httptunnel |
| 🟣 U2R | `U2R` | buffer_overflow, loadmodule, perl, rootkit, sqlattack, xterm |

---

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Accuracy** | Correct predictions / total samples |
| **Precision** | TP / (TP + FP) |
| **Recall (DR)** | TP / (TP + FN) — Detection Rate |
| **F1-Score** | Harmonic mean of Precision & Recall |
| **FAR** | False Alarm Rate = 1 − Precision (macro) |
| **ROC-AUC** | Multi-class One-vs-Rest AUC score |
| **Confusion Matrix** | Per-class prediction heatmap |

---

## 🗃️ Dataset — NSL-KDD

| Property | Value |
|----------|-------|
| Training samples | 125,973 |
| Test samples | 22,544 |
| Total features | 41 |
| Classes (multiclass) | 5 — Normal, DoS, Probe, R2L, U2R |
| Classes (binary) | 2 — Normal, Attack |
| Source | University of New Brunswick (UNB) |

> ⚠️ Dataset files are **NOT included**. Download from https://www.unb.ca/cic/datasets/nsl.html

> 💡 U2R and R2L classes are severely under-represented. Use `--balance smote` (CLI) or select **SMOTE** in the GUI Train page to handle this.

---

## 🌐 REST API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check & model status |
| `/predict` | POST | Classify a single network flow |
| `/predict/batch` | POST | Classify multiple flows |

### Example Request
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "protocol_type": "tcp",
    "service": "http",
    "flag": "SF",
    "src_bytes": 215,
    "dst_bytes": 45076,
    "duration": 0
  }'
```

### Example Response
```json
{
  "prediction": "Normal",
  "confidence": 0.9823,
  "probabilities": {
    "Normal": 0.9823,
    "DoS":    0.0102,
    "Probe":  0.0050,
    "R2L":    0.0020,
    "U2R":    0.0005
  },
  "timestamp": "2026-11-27T15:00:00"
}
```

---

## 🔧 Configuration (`src/utils/config.py`)

| Setting | Default | Description |
|---------|---------|-------------|
| `CLASSIFICATION_MODE` | `multiclass` | `binary` or `multiclass` |
| `TEST_SIZE` | `0.2` | Train/test split ratio |
| `CV_FOLDS` | `5` | Cross-validation folds |
| `RANDOM_STATE` | `42` | Reproducibility seed |

---

## 📤 Expected Outputs

After running the pipeline (`python main.py` or via GUI), the following are auto-generated:

| Output | Location |
|--------|----------|
| Confusion matrix PNGs | `reports/figures/cm_*.png` |
| ROC curve PNGs | `reports/figures/roc_*.png` |
| Feature importance chart | `reports/figures/feature_importance.png` |
| Model comparison bar chart | `reports/figures/model_comparison_bar.png` |
| Metrics comparison CSV | `reports/results/model_comparison.csv` |
| Results JSON (timestamped) | `reports/results/results_YYYYMMDD_HHMMSS.json` |
| Saved ML models | `models/saved/*.pkl` |
| Saved DL models | `models/saved/*.h5` |
| Preprocessor | `models/saved/preprocessor.pkl` |

---

## 🏗️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Language** | Python 3.9+ |
| **Data** | pandas, numpy |
| **ML** | scikit-learn, XGBoost |
| **Deep Learning** | TensorFlow 2.x, Keras |
| **Imbalance** | imbalanced-learn (SMOTE) |
| **GUI** | Streamlit + Plotly |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **REST API** | Flask |
| **Deployment** | Docker + Docker Compose |
| **Testing** | pytest |

---

## 🐳 Docker Deployment

```bash
# Build & run with Docker Compose
cd deployment/docker
docker-compose up --build

# API available at http://localhost:5000
```

---

## 📄 License
MIT License — Free for academic and research use.

---

<div align="center">

**🛡️ NIDS · Intelligent Network Intrusion Detection Using Machine Learning**

*Built with Streamlit · scikit-learn · TensorFlow · Plotly*

</div>
