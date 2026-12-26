# COVID-19 Detection from CT Scan Images Using Topological Data Analysis

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TDA](https://img.shields.io/badge/Method-Persistent%20Homology%20(giotto--tda)-0891B2)](https://github.com/giotto-ai/giotto-tda)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](./LICENSE)


Chest CT classification pipeline (**COVID** vs. **non-COVID**) that extracts **persistent homology** descriptors using **Topological Data Analysis (TDA)** and classifies them with an incremental **Random Forest** ensemble.

## Overview
Standard CNN classifiers on chest CT scans can overfit to scanner-specific textures or contrast variations. This project extracts **topological invariants**—0D connected components ($H_0$) and 1D loops/cavities ($H_1$)—via Vietoris-Rips persistence and Persistence Entropy to classify lung CT scans from their geometric structure.

## Key Features
- **Topological Feature Extraction**: Converts chest CT slices to grayscale, computes 0D and 1D persistence diagrams via Vietoris-Rips filtration, and summarizes them with Persistence Entropy.
- **Incremental Ensemble Tracking**: Trains Random Forest classifiers in incremental tree batches while logging epoch-style train/validation accuracy and loss curves.
- **Automated Evaluation Reporting**: Generates confusion matrices, classification reports, training curves, and serialized model checkpoints.

## System Pipeline
```mermaid
flowchart LR
  A["Chest CT Images (224x224)"] --> B["Grayscale Conversion"]
  B --> C["Vietoris-Rips Persistence (H0 & H1)"]
  C --> D["Persistence Entropy Vectors"]
  D --> E["Random Forest Classifier"]
  E --> F["Classification Report & Curves"]
```

## Results
Evaluated across **1,483 CT scan samples** (`746 COVID`, `737 non-COVID`) as recorded in the repository's classification report:

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **COVID** | `1.00` | `1.00` | `1.00` | 746 |
| **non-COVID** | `1.00` | `1.00` | `1.00` | 737 |
| **Overall Accuracy** | — | — | **`1.00`** | **1,483** |

![Training History](./training_history.png)

## Project Structure
```
Covid-Detection-from-CT-scan-images-using-TDA/
├── features.py                 # Persistent homology & persistence entropy extractor
├── forest.py                   # Incremental Random Forest training & curve plotting
├── main.py                     # CLI training and evaluation pipeline
├── classification_report.txt   # Saved evaluation report (1,483 samples)
├── training_history.png        # Accuracy & loss curve
├── random_forest_model.pkl     # Serialized Random Forest model
└── requirements.txt            # Dependencies
```

## Tech Stack
Python · `giotto-tda` · Scikit-learn · PyTorch / Torchvision · NumPy · Matplotlib · Seaborn

## Installation & Usage
```bash
git clone https://github.com/Abdul-Insighht/Covid-Detection-from-CT-scan-images-using-TDA.git
cd Covid-Detection-from-CT-scan-images-using-TDA
pip install -r requirements.txt
python main.py --data_directory /path/to/ct_dataset --epochs 10 --trees_per_epoch 10
```

## Limitations & Methodological Notes
- A `1.00` score on 1,483 slice-level samples warrants verifying **patient-level train/validation splitting** and cross-center generalization to rule out slice-level leakage.

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)

## License
Licensed under the **Apache License 2.0** ([`LICENSE`](./LICENSE)).

## Citation
```bibtex
@misc{rehman2026covidtda,
  title={COVID-19 Detection from CT Scan Images Using Topological Data Analysis},
  author={Rehman, Hafiz Abdul},
  year={2026},
  howpublished={\url{https://github.com/Abdul-Insighht/Covid-Detection-from-CT-scan-images-using-TDA}}
}
```
