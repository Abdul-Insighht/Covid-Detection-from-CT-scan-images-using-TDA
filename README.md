# COVID-19 Detection from CT Scan Images using Topological Data Analysis (TDA)

Chest CT scan classification pipeline (**COVID** vs. **non-COVID**) that extracts **persistent homology** features using **Topological Data Analysis (`giotto-tda`)** and classifies them with a **Random Forest** ensemble (`features.py`, `forest.py`, `main.py`).

## Overview
Deep CNNs trained on chest CT scans can overfit to scanner-specific textures or contrast artifacts. This project investigates **topological invariants** (connected components $H_0$ and loops/cavities $H_1$) computed via Vietoris-Rips persistence and Persistence Entropy as compact, structure-aware descriptors for COVID-19 CT classification.

## Key Features
- **Topological Feature Extraction (`features.py`)**: Converts RGB CT slices to grayscale, computes 0D and 1D persistence diagrams via `VietorisRipsPersistence(homology_dimensions=[0, 1])`, and summarizes them using `PersistenceEntropy()`.
- **Incremental Tree-Batch Training (`forest.py`)**: Trains `RandomForestClassifier(n_jobs=-1)` in incremental tree batches (`trees_per_epoch`, default `10`), logging train/validation accuracy, `1 - accuracy` loss, and progress plots.
- **Automated Evaluation Artifacts (`main.py`)**: Generates `classification_report.txt`, confusion matrix heatmaps, `training_history.png`, and saves the trained classifier to `random_forest_model.pkl`.

## Pipeline Architecture
```mermaid
flowchart LR
  A["CT Scan ImageFolder (train/val, 224x224)"] --> B["features.py (Grayscale -> VietorisRipsPersistence H0/H1 -> PersistenceEntropy)"]
  B --> C["forest.py (Incremental RandomForestClassifier)"]
  C --> D["random_forest_model.pkl + classification_report.txt + training_history.png"]
```

## Results (`classification_report.txt`)
Logged evaluation output from [`./classification_report.txt`](./classification_report.txt) across **1,483 validation/test CT images** (`746 COVID`, `737 non-COVID`):

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **COVID** | `1.00` | `1.00` | `1.00` | 746 |
| **non-COVID** | `1.00` | `1.00` | `1.00` | 737 |
| **Overall Accuracy** | — | — | **`1.00`** | **1,483** |

![Training History](./training_history.png)

## Project Structure
```
Covid-Detection-from-CT-scan-images-using-TDA/
├── features.py                 # Persistent homology & persistence entropy extractor (giotto-tda)
├── forest.py                   # Random Forest training, incremental logging & visualization
├── main.py                     # CLI entrypoint (--data_directory, --epochs, --trees_per_epoch)
├── classification_report.txt   # Saved scikit-learn classification report (1,483 samples)
├── training_history.png        # Accuracy/loss curve across tree batches
├── random_forest_model.pkl     # Serialized Random Forest model
└── requirements.txt            # Dependencies
```

## Tech Stack
Python · `giotto-tda` · Scikit-learn · PyTorch / Torchvision · NumPy · Matplotlib · Seaborn · Joblib

## Installation & Usage
```bash
git clone https://github.com/Abdul-Insighht/Covid-Detection-from-CT-scan-images-using-TDA.git
cd Covid-Detection-from-CT-scan-images-using-TDA
pip install -r requirements.txt
python main.py --data_directory /path/to/ct_dataset --epochs 10 --trees_per_epoch 10
```

## Limitations & Methodological Notes
- A `1.00` accuracy across 1,483 slice images warrants verifying **patient-level train/validation splitting** (preventing multiple CT slices from the same patient appearing in both splits) and testing on an external multi-center CT cohort.
- Persistent homology computation on full `224x224` images is CPU-intensive; `main.py` batches extraction (`batch_size=8`).

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)

## License
Licensed under the **Apache License 2.0** ([`LICENSE`](./LICENSE)).
