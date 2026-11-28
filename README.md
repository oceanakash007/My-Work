<a id="top"></a>

<div align="center">

<img src="assets/banner.svg" alt="My Work — AI, Data Science and Robotics projects" width="100%"/>

### Real projects, real data, honest results. Clone it, open a notebook, and see how each model was built.

<p>
  <a href="#-quick-start"><b>Quick Start</b></a> ·
  <a href="#%EF%B8%8F-project-catalog"><b>Project Catalog</b></a> ·
  <a href="#%EF%B8%8F-gallery"><b>Gallery</b></a> ·
  <a href="#-how-every-project-is-built"><b>How it works</b></a> ·
  <a href="CONTRIBUTING.md"><b>Contribute</b></a>
</p>

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white">
  <img alt="R" src="https://img.shields.io/badge/R-lpSolve-276DC3?logo=r&logoColor=white">
  <img alt="MATLAB" src="https://img.shields.io/badge/MATLAB-robotics-0076A8?logo=mathworks&logoColor=white">
  <img alt="Azure AI" src="https://img.shields.io/badge/Azure-AI%20services-0078D4?logo=microsoftazure&logoColor=white">
  <br/>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-22c55e"></a>
  <img alt="Projects" src="https://img.shields.io/badge/projects-27-a78bfa">
  <a href="https://github.com/oceanakash007/My-Work/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/oceanakash007/My-Work?color=38bdf8"></a>
  <img alt="Repo size" src="https://img.shields.io/github/repo-size/oceanakash007/My-Work?color=f472b6">
  <a href="https://github.com/oceanakash007/My-Work/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/oceanakash007/My-Work/actions/workflows/ci.yml/badge.svg"></a>
</p>

<a href="https://codespaces.new/oceanakash007/My-Work?quickstart=1"><img alt="Open in GitHub Codespaces" src="https://github.com/codespaces/badge.svg"></a>

<br/><br/>

<img src="assets/preview.gif" alt="Animated tour of project results: car detection, data-leakage study, PCA, RRT planning, decision trees, Dubins path, housing model, EKF localisation" width="85%"/>

</div>

---

## 💡 Why this repo exists

Most project folders end up as a pile of `Untitled.ipynb`, hard-coded `C:\Users\...` paths and screenshots. This repo is the opposite. Every project is **clean, documented and reproducible**, so you can see *how* a result was produced, not just the final number.

| | 😩 Typical project folder | ✅ This repo |
|---|---|---|
| **Finding things** | `final_v3_REAL.ipynb`, `New folder (2)` | One numbered folder per project, each with a README |
| **Running it** | Breaks on another machine (absolute paths) | Relative `data/` paths, one `requirements.txt`, Codespaces / Docker |
| **Understanding it** | No context on what the problem was | `TOPICS.md` + per-project README: topic, techniques, data, results |
| **Trusting it** | "98% accuracy!" with no checks | Cross-validation, leakage checks and significance tests where it matters |
| **Safety** | API keys pasted into cells | Keys read from environment variables ([`.env.example`](.env.example)), plus a CI privacy guard |

---

## ⚡ Quick Start

**Option 1: zero install.** Click **[Open in Codespaces](https://codespaces.new/oceanakash007/My-Work?quickstart=1)**. You get a ready-made Python and Jupyter environment in your browser.

**Option 2: local Python** (3.10+):

```bash
git clone https://github.com/oceanakash007/My-Work.git && cd My-Work
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

**Option 3: Docker** (nothing to install except Docker):

```bash
docker compose up        # then open http://localhost:8888
```

**Try one in 30 seconds.** This project needs **no dataset download**:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  Data-Science-Projects/data-wrangling/06-imbalanced-classification-evaluation/imbalanced_evaluation.ipynb
```

```text
Dataset Generation Verification:
============================================================
IR=  5 | Majority:  2492 | Minority: 508 | Actual IR: 4.91
IR= 10 | Majority:  4969 | Minority: 531 | Actual IR: 9.36
IR=100 | Majority: 49745 | Minority: 755 | Actual IR: 65.89
...  → RF baseline vs ROS / RUS / SMOTE / Borderline-SMOTE / Balanced-RF / EasyEnsemble
```

For every other project, its README names the public dataset. Download it into a `data/` folder next to the notebook and run all cells.

### What runs where

| Project type | 🖥️ Local / Docker | ☁️ Codespaces | 📦 Needs dataset | 🔑 Needs API key |
|---|:---:|:---:|:---:|:---:|
| Python notebooks (ML, data wrangling) | ✅ | ✅ | most (see tags below) | — |
| [Sydney housing Streamlit app](Data-Science-Projects/machine-learning/08-sydney-housing-price-app/) | ✅ `streamlit run app.py` | ✅ port 8501 | ✅ | — |
| [Azure AI notebooks](Data-Science-Projects/applied-ai-azure/) | ✅ | ✅ | — | ✅ [`.env.example`](.env.example) |
| [R optimisation scripts](Data-Science-Projects/optimisation-and-analytics/) | ✅ with R | — | 1 of 2 | — |
| [MATLAB robotics](Robotics-Projects/) | ✅ with MATLAB | — | 1 of 3 | — |

<sub>Projects tagged <code>[no download]</code> in the catalog run without fetching any data.</sub>

---

## 🗂️ Project Catalog

> Format: **Language** · *Project*, with a one-line topic. Every link opens a folder with its own README.

### 🤖 AI & Machine Learning · [`AI-ML-Projects/`](AI-ML-Projects/)

- **Python** · [*Telecom Customer Churn Prediction*](AI-ML-Projects/01-telecom-churn-ensemble/): XGBoost plus an automated model-selection workflow
- **Python** · [*Mobile Phone Recommendation System*](AI-ML-Projects/02-phone-review-recommender/): popularity-based recommendations and collaborative filtering (SVD/KNN) on about 1M ratings
- **Python** · [*Plant Seedling Classification*](AI-ML-Projects/03-plant-seedling-classification/): SVM vs DNN vs CNN on 12 species (CNN ≈ 87%)
- **Python** · [*Face Detection & Recognition*](AI-ML-Projects/04-face-detection-recognition/): mask segmentation, Haar detection, VGG-Face + PCA + SVM
- **Python** · [*Car Detection Capstone*](AI-ML-Projects/05-car-detection-capstone/) `[flagship]`: 196 car classes with CNN, transfer learning, R-CNN and YOLO

### 📊 Data Science · [`Data-Science-Projects/`](Data-Science-Projects/)

<details open>
<summary><b>Machine learning (9)</b></summary>

- **Python** · [*Melbourne Microclimate EDA*](Data-Science-Projects/machine-learning/01-microclimate-sensor-eda/): imputation, circular encoding, scaling
- **Python** · [*Clustering & PCA*](Data-Science-Projects/machine-learning/02-clustering-and-pca/): K-Means++, DBSCAN, PCA on gene expression
- **Python** · [*Automobile Regression*](Data-Science-Projects/machine-learning/03-automobile-regression-classification/): linear/logistic regression, Ridge/Lasso
- **Python** · [*Phishing URL Detection*](Data-Science-Projects/machine-learning/04-phishing-url-detection/): about 235k URLs, SMOTE, split robustness
- **Python** · [*Bank Marketing SVM*](Data-Science-Projects/machine-learning/05-bank-marketing-svm/): kernels, C sensitivity, imbalance
- **Python** · [*Car Evaluation Trees*](Data-Science-Projects/machine-learning/06-car-evaluation-trees-ensembles/): Gini by hand, bagging vs boosting
- **Python** · [*Fashion-MNIST MLP*](Data-Science-Projects/machine-learning/07-fashion-mnist-mlp/): depth vs width study
- **Python** · [*Sydney Housing App*](Data-Science-Projects/machine-learning/08-sydney-housing-price-app/) `[app]`: self-collected data and a Streamlit decision-support tool
- **Python** · [*Heart-Disease Study Reproduction*](Data-Science-Projects/machine-learning/09-heart-disease-stacking-reproduction/) `[flagship]`: exposed leakage behind a published 98.5% result

</details>

<details>
<summary><b>Data wrangling (6)</b></summary>

- **Python** · [*Salary & Tax Simulation*](Data-Science-Projects/data-wrangling/01-salary-tax-simulation/) `[no download]`
- **Python** · [*Bitcoin 2023 with NumPy*](Data-Science-Projects/data-wrangling/02-bitcoin-price-numpy/)
- **Python** · [*NHANES BMI Matrices*](Data-Science-Projects/data-wrangling/03-nhanes-bmi-matrices/)
- **Python** · [*NYC Airport Weather (pandas)*](Data-Science-Projects/data-wrangling/04-nyc-airport-weather-pandas/)
- **Python** · [*StackExchange Text Mining*](Data-Science-Projects/data-wrangling/05-stackexchange-text-mining/): LDA, sentiment, choropleth
- **Python** · [*Imbalanced-Data Evaluation*](Data-Science-Projects/data-wrangling/06-imbalanced-classification-evaluation/) `[no download]`

</details>

<details>
<summary><b>Optimisation & analytics (2) · Applied AI on Azure (2)</b></summary>

- **R** · [*Aggregation Functions on Energy Data*](Data-Science-Projects/optimisation-and-analytics/01-aggregation-functions-energy-data/): WAM, WPM, OWA, Choquet
- **R** · [*Linear Programming & Game Theory*](Data-Science-Projects/optimisation-and-analytics/02-linear-programming-and-game-theory/) `[no download]`
- **Python** · [*Object Detection & Tracking*](Data-Science-Projects/applied-ai-azure/01-object-detection-tracking/): Azure AI Vision + OpenCV
- **Python** · [*Multimodal Recommendation Bot*](Data-Science-Projects/applied-ai-azure/02-multimodal-recommendation-bot/): GPT-4o + Speech + Vision

</details>

### 🦾 Robotics · [`Robotics-Projects/`](Robotics-Projects/)

- **MATLAB** · [*Robot Localisation with Kalman Filters*](Robotics-Projects/01-robot-localisation-kalman-filters/): EKF, UKF, bicycle model
- **MATLAB** · [*Dubins Path & Carrot Chasing*](Robotics-Projects/02-dubins-path-and-carrot-chasing/) `[no download]`
- **MATLAB** · [*RRT Path Planning*](Robotics-Projects/03-rrt-path-planning/) `[no download]`

---

## 🖼️ Gallery

<table>
  <tr>
    <td align="center" width="33%"><a href="AI-ML-Projects/05-car-detection-capstone/"><img src="AI-ML-Projects/05-car-detection-capstone/images/2.2.d_yolo.png" alt="YOLO car detection"/></a><br/><sub><b>Car detection (YOLO)</b></sub></td>
    <td align="center" width="33%"><a href="Data-Science-Projects/machine-learning/09-heart-disease-stacking-reproduction/"><img src="Data-Science-Projects/machine-learning/09-heart-disease-stacking-reproduction/images/fig1_leakage.png" alt="Data leakage effect"/></a><br/><sub><b>Leakage inflates accuracy</b></sub></td>
    <td align="center" width="33%"><a href="Robotics-Projects/03-rrt-path-planning/"><img src="Robotics-Projects/03-rrt-path-planning/images/RRT1.png" alt="RRT path"/></a><br/><sub><b>RRT path planning</b></sub></td>
  </tr>
  <tr>
    <td align="center"><a href="Data-Science-Projects/machine-learning/02-clustering-and-pca/"><img src="Data-Science-Projects/machine-learning/02-clustering-and-pca/images/fig6_pca3d.png" alt="PCA 3D"/></a><br/><sub><b>PCA on gene expression</b></sub></td>
    <td align="center"><a href="Data-Science-Projects/machine-learning/08-sydney-housing-price-app/"><img src="Data-Science-Projects/machine-learning/08-sydney-housing-price-app/images/fig5_predictions.png" alt="Housing predictions"/></a><br/><sub><b>Housing price model</b></sub></td>
    <td align="center"><a href="Robotics-Projects/01-robot-localisation-kalman-filters/"><img src="Robotics-Projects/01-robot-localisation-kalman-filters/images/EKF.png" alt="EKF localisation"/></a><br/><sub><b>EKF localisation</b></sub></td>
  </tr>
</table>

---

## 🧭 How every project is built

Every project follows the same pipeline, so once you've read one you can navigate all 27.

```mermaid
flowchart LR
    A[("Public dataset<br/>UCI · Kaggle · Open Data")] -->|download to data/| B["Clean & explore<br/>(EDA)"]
    B --> C[Feature engineering]
    C --> D{Model family}
    D --> D1["Classical ML<br/>scikit-learn · XGBoost"]
    D --> D2["Deep learning<br/>Keras CNN · MLP"]
    D --> D3["Optimisation<br/>R lpSolve · MATLAB"]
    D --> D4["Cloud AI<br/>Azure Vision · Speech · OpenAI"]
    D1 & D2 & D3 & D4 --> E["Evaluate honestly<br/>CV · leakage checks · significance"]
    E --> F[["images/ result figures"]]
    E --> G[["README + TOPICS.md"]]
    E --> H["App / simulation<br/>Streamlit · MATLAB plots"]
```

<details>
<summary><b>Repository map</b> (click to expand)</summary>

```text
My-Work/
├── AI-ML-Projects/                 # 5 projects · deep learning, recommenders, CV
│   ├── 05-car-detection-capstone/  #   ⭐ flagship: CNN → R-CNN → YOLO
│   ├── README.md                   #   section catalog
│   └── TOPICS.md                   #   one line per project
├── Data-Science-Projects/
│   ├── machine-learning/           # 9 projects · ⭐ 09 = leakage study
│   ├── data-wrangling/             # 6 projects · NumPy / pandas / text mining
│   ├── optimisation-and-analytics/ # 2 projects · R
│   └── applied-ai-azure/           # 2 projects · keys come from .env
├── Robotics-Projects/              # 3 projects · MATLAB
├── assets/                         # banner + preview GIF for this README
├── scripts/privacy_guard.py        # CI check: no secrets / personal paths
├── .devcontainer/ Dockerfile docker-compose.yml   # zero-install setups
└── .github/                        # CI workflows, issue & PR templates
```

Every project folder contains: `README.md` (topic, techniques, data, how to run), the code (`*.ipynb` / `*.py` / `*.R` / `*.m`) and an optional `images/` folder of results.

</details>

---

## 🧰 Tech stack

| Area | Tools |
|---|---|
| Data | NumPy · pandas · SciPy |
| Machine learning | scikit-learn · XGBoost · imbalanced-learn · scikit-surprise |
| Deep learning & vision | TensorFlow / Keras · OpenCV |
| Visualisation & apps | matplotlib · seaborn · Plotly · Streamlit |
| Cloud AI | Azure AI Vision · Azure Speech · Azure OpenAI |
| Optimisation | R (`lpSolve`) |
| Robotics | MATLAB (EKF/UKF, Dubins, RRT) |

---

## 📦 Data policy

Datasets are **not stored here**: many are large, and all are public with their own licences. Each project README names its source (UCI, Kaggle, city open-data portals, etc.). Put the downloaded files in a `data/` folder next to the notebook; `data/` is git-ignored.

## 🤝 Contributing

Found a bug, a broken link, or a better way to do something? Open an [issue](https://github.com/oceanakash007/My-Work/issues/new/choose) or a PR. See [CONTRIBUTING.md](CONTRIBUTING.md). AI coding agents should read [AGENTS.md](AGENTS.md) first.

## 📄 License

Code is released under the [MIT License](LICENSE). Datasets referenced in this repo keep their original licences.

<div align="center">

If something here helped you, a ⭐ helps others find it.

<a href="#top">⬆ Back to top</a>

</div>
