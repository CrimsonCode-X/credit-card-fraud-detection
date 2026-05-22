# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using Random Forest classifiers on a highly imbalanced dataset (~0.17% fraud).

## Problem

Standard classifiers fail on imbalanced datasets — they achieve 99.9% accuracy by simply predicting everything as "not fraud." This project demonstrates how techniques like **SMOTE** and **class weighting** improve fraud detection.

## Results

| Model | Fraud Precision | Fraud Recall | Fraud F1 |
|---|---|---|---|
| Baseline RF | 0.00 | 0.00 | 0.00 |
| Weighted RF | 1.00 | 0.06 | 0.11 |
| **SMOTE + RF** | **0.78** | **0.41** | **0.54** |

## Project Structure

```
credit-card-fraud/
├── generate_data.py          # Generates synthetic transaction dataset
├── train.py                  # Trains and evaluates models
├── data/
│   └── transactions.csv      # Generated dataset (50k transactions)
└── results/
    ├── metrics.txt            # Classification reports
    └── precision_recall_curve.png  # PR curve comparison plot
```

## Setup

```bash
pip install pandas scikit-learn matplotlib imbalanced-learn
```

## Usage

```bash
# Step 1: Generate synthetic dataset
python generate_data.py

# Step 2: Train models and evaluate
python train.py
```

Results will be saved in the `results/` folder.

## Tech Stack

- Python 3
- scikit-learn
- imbalanced-learn (SMOTE)
- pandas
- matplotlib
