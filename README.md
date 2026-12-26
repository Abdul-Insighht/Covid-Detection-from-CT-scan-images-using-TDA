# COVID-19 Detection from CT Scan Images using Topological Data Analysis

Topological Data Analysis (TDA) and machine learning pipeline for classifying COVID-19 vs. non-COVID chest CT scans using persistent homology features.

## Why This Approach Stands Out
- **Geometric & Structural Robustness**: Instead of relying solely on pixel-level CNN textures that overfit scanner artifacts, this pipeline extracts **topological signatures (persistent homology)** via `features.py` to capture multi-scale structural patterns in lung CT scans.
- **Verified Evaluation (`classification_report.txt`)**: Evaluated on **1,483 held-out CT samples** (746 COVID, 737 non-COVID) with `1.00` precision, `1.00` recall, and `1.00` F1-score using the trained ensemble (`forest.py` / `random_forest_model.pkl`).

## Key Components
- `features.py` — Topological feature extraction from CT scan images
- `forest.py` — Random Forest classifier training and persistence (`random_forest_model.pkl`)
- `main.py` — End-to-end training and evaluation pipeline
- `classification_report.txt` & `training_history.png` — Logged evaluation metrics and training curves

## Quick Start
```bash
git clone https://github.com/Abdul-Insighht/Covid-Detection-from-CT-scan-images-using-TDA.git
cd Covid-Detection-from-CT-scan-images-using-TDA
pip install -r requirements.txt
python main.py
```

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)
