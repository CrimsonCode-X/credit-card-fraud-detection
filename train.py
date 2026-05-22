import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc
from imblearn.over_sampling import SMOTE

def train_and_evaluate():
    print("Loading dataset...")
    csv_path = "data/transactions.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Please run generate_data.py first.")
        
    df = pd.read_csv(csv_path)
    
    # Preprocessing: Scale Time and Amount
    print("Preprocessing data...")
    scaler = StandardScaler()
    df["scaled_time"] = scaler.fit_transform(df["Time"].values.reshape(-1, 1))
    df["scaled_amount"] = scaler.fit_transform(df["Amount"].values.reshape(-1, 1))
    
    # Drop raw Time and Amount columns
    X = df.drop(["Time", "Amount", "Class"], axis=1)
    y = df["Class"]
    
    # Stratified Train-Test Split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {len(X_train)} (Fraud: {y_train.sum()}, Normal: {len(X_train) - y_train.sum()})")
    print(f"Testing set size: {len(X_test)} (Fraud: {y_test.sum()}, Normal: {len(X_test) - y_test.sum()})")
    
    # Create results directory
    os.makedirs("results", exist_ok=True)
    
    # 1. Train Model 1: Baseline Random Forest (unweighted)
    print("\nTraining Model 1: Baseline Random Forest...")
    rf_baseline = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_baseline.fit(X_train, y_train)
    
    # 2. Train Model 2: Weighted Random Forest
    print("Training Model 2: Weighted Random Forest...")
    rf_weighted = RandomForestClassifier(
        n_estimators=100, 
        class_weight="balanced", 
        random_state=42, 
        n_jobs=-1
    )
    rf_weighted.fit(X_train, y_train)
    
    # 3. Apply SMOTE and Train Model 3: SMOTE + Random Forest
    print("Applying SMOTE oversampling to training data...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"Resampled training set size: {len(X_train_res)} (Fraud: {y_train_res.sum()}, Normal: {len(X_train_res) - y_train_res.sum()})")
    
    print("Training Model 3: SMOTE + Random Forest...")
    rf_smote = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_smote.fit(X_train_res, y_train_res)
    
    # Evaluate Models
    print("\nEvaluating models...")
    
    # Predictions & Probabilities
    y_pred_base = rf_baseline.predict(X_test)
    y_probs_base = rf_baseline.predict_proba(X_test)[:, 1]
    
    y_pred_weight = rf_weighted.predict(X_test)
    y_probs_weight = rf_weighted.predict_proba(X_test)[:, 1]
    
    y_pred_smote = rf_smote.predict(X_test)
    y_probs_smote = rf_smote.predict_proba(X_test)[:, 1]
    
    # Print results to console
    print("\n" + "="*45)
    print("RESULTS: BASELINE RANDOM FOREST")
    print("="*45)
    base_report = classification_report(y_test, y_pred_base, zero_division=0)
    base_cm = confusion_matrix(y_test, y_pred_base)
    print(base_report)
    print("Confusion Matrix:")
    print(base_cm)
    
    print("\n" + "="*45)
    print("RESULTS: WEIGHTED RANDOM FOREST")
    print("="*45)
    weight_report = classification_report(y_test, y_pred_weight, zero_division=0)
    weight_cm = confusion_matrix(y_test, y_pred_weight)
    print(weight_report)
    print("Confusion Matrix:")
    print(weight_cm)
    
    print("\n" + "="*45)
    print("RESULTS: SMOTE + RANDOM FOREST")
    print("="*45)
    smote_report = classification_report(y_test, y_pred_smote, zero_division=0)
    smote_cm = confusion_matrix(y_test, y_pred_smote)
    print(smote_report)
    print("Confusion Matrix:")
    print(smote_cm)
    
    # Save metrics to text file
    metrics_path = "results/metrics.txt"
    with open(metrics_path, "w") as f:
        f.write("=== BASELINE RANDOM FOREST ===\n")
        f.write(base_report)
        f.write(f"\nConfusion Matrix:\n{base_cm}\n\n")
        f.write("=== WEIGHTED RANDOM FOREST ===\n")
        f.write(weight_report)
        f.write(f"\nConfusion Matrix:\n{weight_cm}\n\n")
        f.write("=== SMOTE + RANDOM FOREST ===\n")
        f.write(smote_report)
        f.write(f"\nConfusion Matrix:\n{smote_cm}\n")
    print(f"\nMetrics report saved to {metrics_path}")
    
    # Plot Precision-Recall Curves
    print("Plotting Precision-Recall Curves...")
    
    # Baseline PR Curve
    precision_b, recall_b, _ = precision_recall_curve(y_test, y_probs_base)
    auc_b = auc(recall_b, precision_b)
    
    # Weighted PR Curve
    precision_w, recall_w, _ = precision_recall_curve(y_test, y_probs_weight)
    auc_w = auc(recall_w, precision_w)
    
    # SMOTE PR Curve
    precision_s, recall_s, _ = precision_recall_curve(y_test, y_probs_smote)
    auc_s = auc(recall_s, precision_s)
    
    plt.figure(figsize=(9, 7))
    plt.plot(recall_b, precision_b, label=f"Baseline RF (AUC = {auc_b:.3f})", color="blue", linewidth=2)
    plt.plot(recall_w, precision_w, label=f"Weighted RF (AUC = {auc_w:.3f})", color="orange", linewidth=2)
    plt.plot(recall_s, precision_s, label=f"SMOTE + RF (AUC = {auc_s:.3f})", color="green", linewidth=2)
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curve Comparison", fontsize=14)
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.7)
    
    plot_path = "results/precision_recall_curve.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Precision-Recall Curve plot saved to {plot_path}")

if __name__ == "__main__":
    train_and_evaluate()
