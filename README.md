# My Work

Portfolio of my projects in **AI / machine learning**, **data science** and **robotics**.
Each project folder has its own README with an overview, the techniques used, where the data comes from and how to run it.

| Section | What's inside |
|---|---|
| [AI-ML-Projects](AI-ML-Projects/) | Ensemble learning, recommender systems, image classification, face recognition, car detection (CNN / R-CNN / YOLO) |
| [Data-Science-Projects](Data-Science-Projects/) | Supervised and unsupervised ML, data wrangling with NumPy/pandas, text mining, R optimisation, Azure AI services |
| [Robotics-Projects](Robotics-Projects/) | Kalman-filter localisation (EKF/UKF), Dubins paths, carrot-chasing guidance, RRT path planning (MATLAB) |

## Highlights

- **Heart-disease study reproduction**: found that a published 98.5% accuracy came from duplicated records, and proposed a leakage-aware stacking method ([link](Data-Science-Projects/machine-learning/09-heart-disease-stacking-reproduction/)).
- **Sydney housing price app**: self-collected data, regression models and a Streamlit decision-support app ([link](Data-Science-Projects/machine-learning/08-sydney-housing-price-app/)).
- **Car detection capstone**: classification and detection over 196 car classes with CNN, R-CNN and YOLO ([link](AI-ML-Projects/05-car-detection-capstone/)).
- **Robot localisation**: EKF and UKF pose estimation from odometry and landmark measurements ([link](Robotics-Projects/01-robot-localisation-kalman-filters/)).

## Tech stack

Python (NumPy, pandas, scikit-learn, XGBoost, TensorFlow/Keras, OpenCV, scikit-surprise, Plotly, Streamlit), R (lpSolve), MATLAB, Azure AI (Vision, Speech, OpenAI).

## Data

Datasets are **not** included in this repository: many are large, and all come from their original public sources.
Each project README names its data source. To run a notebook, download the data and place it in a `data/` folder next to the notebook.

## Topics

Each section has a `TOPICS.md` that briefly describes the problem behind every project.
