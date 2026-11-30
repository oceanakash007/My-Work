<a id="top"></a>

<div align="center">

<img src="assets/banner.svg" alt="My Work — AI, Data Science, RAG, FDE, Robotics and hackathon projects" width="100%"/>

### Real projects, real data, honest results. Clone it, open a notebook, and see how each model was built.

<p>
  <a href="#-quick-start"><b>Quick Start</b></a> ·
  <a href="#%EF%B8%8F-project-catalog"><b>Project Catalog</b></a> ·
  <a href="#%EF%B8%8F-gallery"><b>Gallery</b></a> ·
  <a href="#-featured-projects"><b>Featured</b></a> ·
  <a href="#-how-every-project-is-built"><b>How it works</b></a> ·
  <a href="CONTRIBUTING.md"><b>Contribute</b></a>
</p>

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white">
  <img alt="R" src="https://img.shields.io/badge/R-lpSolve-276DC3?logo=r&logoColor=white">
  <img alt="MATLAB" src="https://img.shields.io/badge/MATLAB-robotics-0076A8?logo=mathworks&logoColor=white">
  <img alt="Azure AI" src="https://img.shields.io/badge/Azure-AI%20services-0078D4?logo=microsoftazure&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-services-009688?logo=fastapi&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-agents-1C3C3C?logo=langchain&logoColor=white">
  <img alt="Next.js" src="https://img.shields.io/badge/Next.js-apps-000000?logo=nextdotjs&logoColor=white">
  <br/>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-22c55e"></a>
  <img alt="Projects" src="https://img.shields.io/badge/projects-195-a78bfa">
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
| [FDE services](FDE-Projects/) (FastAPI) | ✅ `python dataset_generator.py && python app.py` | ✅ port 8000 | — (generated locally) | — |
| [RAG & LLM projects](RAG-Projects/) | ✅ `pip install -e ".[dev]" && pytest` | ✅ | small samples included | optional (`.env.example`) |
| [Applied-statistics studies](Data-Science-Projects/applied-statistics/) | ✅ `make install && make all` | ✅ | fetched from public source | — |
| [ML pipelines](Data-Science-Projects/ml-pipelines/) | ✅ `make sample && make run` | ✅ | `make sample` builds one | — |
| [Hackathon apps](Hackathon-Projects/) (Node / Next.js) | ✅ `npm install && npm start` | ✅ | — | ✅ PayPal / YouCam sandbox keys |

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

<details>
<summary><b>Applied statistics & econometrics (89) · End-to-end ML pipelines (4)</b></summary>

- **Python** · [*89 applied-statistics studies*](Data-Science-Projects/applied-statistics/): survival analysis, causal inference (IV, RDD, DiD), count and ordinal models, forecasting, insurance pricing, each with tests, a LaTeX paper and a report
- **Python** · [*Fraud detection (PaySim)*](Data-Science-Projects/ml-pipelines/fraud-detection-paysim/): leakage-aware, cost-sensitive scoring API
- **Python** · [*Amazon "customers also bought" recommender*](Data-Science-Projects/ml-pipelines/recsys-amazon-reviews/)
- **Python** · [*Walmart M5 retail forecasting*](Data-Science-Projects/ml-pipelines/retail-forecasting-m5/)
- **Python** · [*NYC taxi demand forecasting + dashboard*](Data-Science-Projects/ml-pipelines/taxi-demand-nyc/)

</details>

### 🧠 RAG & LLM Engineering · [`RAG-Projects/`](RAG-Projects/)

- **Python** · [*RAG from scratch*](RAG-Projects/01-rag-from-scratch/): no frameworks, hybrid BM25 + vector retrieval, evaluation `[flagship]`
- **Python** · [*Enterprise RAG platform*](RAG-Projects/02-enterprise-rag-platform/): multi-tenant, ACL-enforcing retrieval, audit
- **Python** · [*GraphRAG*](RAG-Projects/03-graphrag/): knowledge graph (Neo4j / in-memory), Leiden communities, local and global search
- **Python** · [*Multi-doc RAG*](RAG-Projects/04-multidoc-rag/) · [*Agentic RAG*](RAG-Projects/05-agentic-rag/) · [*Live RAG*](RAG-Projects/06-live-rag/) · [*Research agent*](RAG-Projects/07-research-agent/)
- **Python** · [*Multimodal RAG*](RAG-Projects/08-multimodal-rag/) · [*LangGraph agent*](RAG-Projects/09-langchain-agent/) · [*Document intelligence*](RAG-Projects/10-document-analysis/)
- **Python** · [*Feature store*](RAG-Projects/11-feature-store/) · [*Model gateway*](RAG-Projects/12-model-gateway/) · [*Labelling pipeline*](RAG-Projects/13-labelling-pipeline/)

### 🏗️ FDE: Forward-Deployed Engineering · [`FDE-Projects/`](FDE-Projects/)

> 60 FastAPI + Pydantic v2 microservices for real operational problems, each with a synthetic-data generator. [Full table →](FDE-Projects/)

<details>
<summary><b>Show all 60</b></summary>

- **Python** · [*Grocery Budgeting & Receipt Parsing Assistant (Enterprise Edition)*](FDE-Projects/01-grocery-budget-engine/)
- **Python** · [*Bluetooth Device Volume Fatigue Utility*](FDE-Projects/02-bluetooth-volume-utility/)
- **Python** · [*Visual Pill Recognition & Medication Adherence Verification Platform*](FDE-Projects/03-medication-adherence-platform/)
- **Python** · [*Automated Lease Document Parsing & Notification Management Pipeline*](FDE-Projects/04-lease-oversight-pipeline/)
- **Python** · [*Physical Asset Tracking Core*](FDE-Projects/05-asset-tracking-core/)
- **Python** · [*Geofenced Workplace Reservation & Automatic Release Architecture*](FDE-Projects/06-workplace-reservation-release/)
- **Python** · [*Urban Food Surplus Redistribution Marketplace*](FDE-Projects/07-food-surplus-marketplace/)
- **Python** · [*Deadhead-Reduction Logistics Network*](FDE-Projects/08-freight-deadhead-network/)
- **Python** · [*Household Utility Bill Anomaly & Leak Detector*](FDE-Projects/09-utility-bill-anomaly-detector/)
- **Python** · [*Subscription Leak Tracker*](FDE-Projects/10-subscription-leak-tracker/)
- **Python** · [*Smart Parking Availability & Dynamic Pricing*](FDE-Projects/11-smart-parking-pricing/)
- **Python** · [*Pantry Expiry & Meal Planner*](FDE-Projects/12-pantry-expiry-meal-planner/)
- **Python** · [*Invoice Three-Way Match & Fraud Screening*](FDE-Projects/13-invoice-three-way-match/)
- **Python** · [*Field Service Technician Dispatch & SLA*](FDE-Projects/14-field-service-dispatch/)
- **Python** · [*Retail Stockout Risk & Replenishment*](FDE-Projects/15-retail-replenishment/)
- **Python** · [*Employee Expense Policy Compliance*](FDE-Projects/16-expense-policy-compliance/)
- **Python** · [*Fleet Predictive Maintenance*](FDE-Projects/17-fleet-predictive-maintenance/)
- **Python** · [*Precision Irrigation Scheduling (FAO-56)*](FDE-Projects/18-precision-irrigation/)
- **Python** · [*Livestock Health & Heat Detection*](FDE-Projects/19-livestock-health-heat/)
- **Python** · [*Community P2P Solar Energy Trading*](FDE-Projects/20-p2p-solar-energy-trading/)
- **Python** · [*Smart Waste Bin Fill Prediction & Routing*](FDE-Projects/21-smart-waste-routing/)
- **Python** · [*Urban Air Quality (EPA AQI) Exposure Alerts*](FDE-Projects/22-air-quality-exposure/)
- **Python** · [*Pharma Cold-Chain Excursion Monitoring (MKT)*](FDE-Projects/23-cold-chain-mkt/)
- **Python** · [*Emergency Department Triage & Bed Flow*](FDE-Projects/24-ed-triage-bed-flow/)
- **Python** · [*Clinical Trial Patient Matching*](FDE-Projects/25-clinical-trial-matching/)
- **Python** · [*P&C Insurance Claims Triage*](FDE-Projects/26-insurance-claims-triage/)
- **Python** · [*Consumer Loan & Mortgage Underwriting*](FDE-Projects/27-loan-underwriting/)
- **Python** · [*Restaurant Kitchen Order Orchestration*](FDE-Projects/28-kitchen-display-orders/)
- **Python** · [*Hospital Blood Bank Inventory & Crossmatch*](FDE-Projects/29-blood-bank-inventory/)
- **Python** · [*Airline Disruption Re-accommodation*](FDE-Projects/30-airline-reaccommodation/)
- **Python** · [*Bus Arrival Prediction & Headway Control*](FDE-Projects/31-transit-headway-control/)
- **Python** · [*EV Charging Load Management*](FDE-Projects/32-ev-charging-load-mgmt/)
- **Python** · [*Payroll Calculation & Multi-State Withholding*](FDE-Projects/33-payroll-withholding/)
- **Python** · [*Card Chargeback Dispute Lifecycle*](FDE-Projects/34-chargeback-disputes/)
- **Python** · [*Tax-Loss Harvesting & Wash-Sale Compliance*](FDE-Projects/35-tax-loss-harvesting/)
- **Python** · [*Operating Room Scheduling & Turnover*](FDE-Projects/36-or-scheduling/)
- **Python** · [*Medication Safety: Renal Dosing & Interaction Screening*](FDE-Projects/37-medication-safety-dosing/)
- **Python** · [*Container Terminal Yard Planning & Crane Sequencing*](FDE-Projects/38-container-terminal-yard/)
- **Python** · [*Drone Delivery Flight Planning*](FDE-Projects/39-drone-delivery-planning/)
- **Python** · [*Wind Farm Performance & Curtailment*](FDE-Projects/40-wind-farm-performance/)
- **Python** · [*Water Loss & District Metered Area Balance*](FDE-Projects/41-water-loss-dma/)
- **Python** · [*Factory OEE & Changeover Sequencing*](FDE-Projects/42-factory-oee-scheduling/)
- **Python** · [*Corporate GHG Accounting & Target Tracking*](FDE-Projects/43-ghg-carbon-accounting/)
- **Python** · [*Building Permit Zoning & Plan Review*](FDE-Projects/44-building-permit-zoning/)
- **Python** · [*Property Assessment Equity & Appeals*](FDE-Projects/45-property-assessment-equity/)
- **Python** · [*Election Precinct Resourcing & Queue Modelling*](FDE-Projects/46-election-precinct-resourcing/)
- **Python** · [*Cloud Cost Anomaly Detection & Rightsizing*](FDE-Projects/47-cloud-cost-rightsizing/)
- **Python** · [*SLO Error Budgets & Incident Escalation*](FDE-Projects/48-slo-error-budget/)
- **Python** · [*Post-Quantum Cryptography Migration & Crypto-Agility*](FDE-Projects/49-pqc-migration/)
- **Python** · [*LLM Inference Serving Capacity & GPU Fleet Economics*](FDE-Projects/50-llm-inference-capacity/)
- **Python** · [*Differential Privacy Budget & Federated Learning Accounting*](FDE-Projects/51-privacy-budget-accounting/)
- **Python** · [*Satellite Constellation Link Budgets, Interference Coordination & Pass Scheduling*](FDE-Projects/52-satellite-link-spectrum/)
- **Python** · [*Clinical Laboratory Analytical Quality, QC Design & Measurement Uncertainty*](FDE-Projects/53-lab-quality-sigma/)
- **Python** · [*Maritime Decarbonisation Compliance: IMO Carbon Intensity, FuelEU Maritime & EU ETS*](FDE-Projects/54-maritime-decarbonisation/)
- **Python** · [*Airport Slot Coordination: Declared Capacity, Historic Precedence & Seasonal Allocation*](FDE-Projects/55-airport-slot-coordination/)
- **Python** · [*Airside Capacity: Wake Turbulence Separation, Departure Sequencing & Stand Allocation*](FDE-Projects/56-airside-wake-sequencing/)
- **Python** · [*Electricity Imbalance Settlement: Balancing Actions, the Single Price Stack & Party Cashflows*](FDE-Projects/57-imbalance-settlement/)
- **Python** · [*Water Network Leakage: the IWA Water Balance, District Night Flow & an Economic Reduction Programme*](FDE-Projects/58-water-leakage/)
- **Python** · [*Customs Tariff: Valuation, Rules of Origin, Tariff-Rate Quotas & Duty Assessment*](FDE-Projects/59-customs-tariff/)
- **Python** · [*Collaborative Robot Cell Safety: ISO/TS 15066 Contact Limits, Separation Monitoring & Performance Levels*](FDE-Projects/60-cobot-cell-safety/)

</details>

### 🏆 Hackathons · [`Hackathon-Projects/`](Hackathon-Projects/)

- **TypeScript / Next.js** · [*Dunning Agent*](Hackathon-Projects/01-paypal-dunning-agent/): AI invoicing and payment chasing on the PayPal Invoicing API `[app]`
- **JavaScript / Node** · [*SkinVerdict*](Hackathon-Projects/02-youcam-skinverdict/): selfie skin analysis (YouCam API) and ingredient fit, as a PWA, five versions `[app]`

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
  <tr>
    <td align="center"><a href="Hackathon-Projects/01-paypal-dunning-agent/"><img src="Hackathon-Projects/01-paypal-dunning-agent/Screenshots/1.png" alt="Dunning Agent dashboard"/></a><br/><sub><b>Dunning Agent (hackathon)</b></sub></td>
    <td align="center"><a href="Hackathon-Projects/02-youcam-skinverdict/"><img src="Hackathon-Projects/02-youcam-skinverdict/images/report.png" alt="SkinVerdict report" height="220"/></a><br/><sub><b>SkinVerdict (hackathon)</b></sub></td>
    <td align="center"><a href="RAG-Projects/10-document-analysis/"><img src="RAG-Projects/10-document-analysis/examples/liability-cap-highlighted.png" alt="Clause highlighted in a contract" height="220"/></a><br/><sub><b>Document analysis (RAG)</b></sub></td>
  </tr>
  <tr>
    <td align="center"><a href="FDE-Projects/10-subscription-leak-tracker/"><img src="FDE-Projects/10-subscription-leak-tracker/images/live-api-response.png" alt="Subscription tracker API response"/></a><br/><sub><b>Subscription tracker API (FDE)</b></sub></td>
    <td align="center"><a href="FDE-Projects/30-airline-reaccommodation/"><img src="FDE-Projects/30-airline-reaccommodation/images/live-api-response.png" alt="Airline re-accommodation API response"/></a><br/><sub><b>Airline re-accommodation API (FDE)</b></sub></td>
    <td align="center"><a href="RAG-Projects/08-multimodal-rag/"><img src="RAG-Projects/08-multimodal-rag/docs/examples/figure-2-levelised-cost.png" alt="Chart retrieved by multimodal RAG"/></a><br/><sub><b>Multimodal RAG: chart retrieval</b></sub></td>
  </tr>
</table>

---

## ⭐ Featured projects

The six I would open first.

| Project | What it is | Stack |
|---|---|---|
| [**Dunning Agent**](Hackathon-Projects/01-paypal-dunning-agent/) | Turns a messy message or photo into a real PayPal invoice, then an AI agent chases late payments. | Next.js · PayPal API · LLM agent |
| [**SkinVerdict**](Hackathon-Projects/02-youcam-skinverdict/) | Analyses a face photo and scores how well skincare products fit that skin. Five versions, v0 to v4. | Node PWA · YouCam API |
| [**Heart-disease study reproduction**](Data-Science-Projects/machine-learning/09-heart-disease-stacking-reproduction/) | Shows a published 98.5% accuracy is leakage from duplicate records (≈0.83 on unique patients). | scikit-learn · stacking · CV |
| [**Retail forecasting (M5)**](Data-Science-Projects/ml-pipelines/retail-forecasting-m5/) | Config-driven forecasting pipeline with leakage-aware evaluation and tests. | LightGBM · pandas |
| [**Enterprise RAG platform**](RAG-Projects/02-enterprise-rag-platform/) | From a framework-free RAG system to GraphRAG, agentic RAG and an evaluation harness. | LangGraph · Qdrant · FastAPI |
| [**EKF robot localisation**](Robotics-Projects/01-robot-localisation-kalman-filters/) | Extended and unscented Kalman filters on a bicycle-model robot. | MATLAB |

---

## 🧗 The hardest parts, and how I handled them

- **Trusting a number.** A published heart-attack model reported 98.5% accuracy. Reproducing it, I found duplicated patient records leaking into the test set; on the 303 unique patients accuracy fell to about 0.83. I rebuilt the evaluation with repeated cross-validation and a significance test, so the improvement I report is one I can defend. Details: [`09-heart-disease-stacking-reproduction`](Data-Science-Projects/machine-learning/09-heart-disease-stacking-reproduction/).
- **Reproducible without shipping data.** Most datasets are large or carry their own licences. Instead of committing them, every project uses relative `data/` paths and names its public source, and each applied-statistics study records it in a `data/MANIFEST.json` so the data downloads on first run.
- **Keeping 195 projects safe to publish.** Notebooks had hard-coded paths and cloud keys. I moved keys to environment variables ([`.env.example`](.env.example)) and added a CI privacy guard ([`scripts/privacy_guard.py`](scripts/privacy_guard.py)) that fails the build if a secret or local path slips in.

---

## 🧭 How every project is built

Every project follows the same pipeline, so once you've read one you can navigate all 195.

```mermaid
flowchart LR
    A[("Public dataset<br/>UCI · Kaggle · Open Data")] -->|download to data/| B["Clean & explore<br/>(EDA)"]
    B --> C[Feature engineering]
    C --> D{Model family}
    D --> D1["Classical ML<br/>scikit-learn · XGBoost"]
    D --> D2["Deep learning<br/>Keras CNN · MLP"]
    D --> D3["Optimisation<br/>R lpSolve · MATLAB"]
    D --> D4["Cloud AI<br/>Azure Vision · Speech · OpenAI"]
    D --> D5["LLM & RAG<br/>retrieval · graphs · agents"]
    D --> D6["Services & apps<br/>FastAPI · Next.js · Flutter"]
    D1 & D2 & D3 & D4 & D5 & D6 --> E["Evaluate honestly<br/>CV · leakage checks · significance"]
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
│   ├── applied-ai-azure/           # 2 projects · keys come from .env
│   ├── applied-statistics/         # 89 studies + shared core/ library
│   └── ml-pipelines/               # 4 end-to-end pipelines
├── RAG-Projects/                   # 13 projects · RAG, agents, LLM platform
├── FDE-Projects/                   # 60 FastAPI microservices
├── Hackathon-Projects/             # 2 apps · PayPal, YouCam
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
| LLM & RAG | LangChain / LangGraph · OpenAI · Anthropic · Qdrant · Chroma · Neo4j · Redis |
| Statistics | statsmodels · lifelines · LightGBM · LaTeX papers |
| Services & apps | FastAPI · Pydantic v2 · OpenTelemetry · Prometheus · Docker · Next.js · Node · Flutter / Kotlin / Swift |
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
