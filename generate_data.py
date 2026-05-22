import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

def generate_synthetic_transactions():
    print("Generating synthetic credit card transaction data...")
    
    # 50,000 total transactions
    n_samples = 50000
    # Imbalance ratio: ~0.17% fraud (roughly 85 fraud cases in 50k transactions)
    fraud_ratio = 0.0017
    
    # Generate PCA-like features V1 to V28 using make_classification.
    # Set class_sep=2.0 to make fraud patterns detectable, as in real datasets.
    X, y = make_classification(
        n_samples=n_samples,
        n_features=28,
        n_informative=24,
        n_redundant=4,
        n_repeated=0,
        n_classes=2,
        weights=[1 - fraud_ratio, fraud_ratio],
        flip_y=0.0,
        class_sep=2.0,  # Increased class separation for better model performance
        random_state=42
    )
    
    # Create DataFrame for V1 to V28
    col_names = [f"V{i}" for i in range(1, 29)]
    df = pd.DataFrame(X, columns=col_names)
    
    # Generate Time feature: monotonically increasing seconds
    np.random.seed(42)
    time_steps = np.random.exponential(scale=2.0, size=n_samples).cumsum()
    df["Time"] = time_steps
    
    # Generate Amount feature: skewed log-normal distribution
    amounts = np.zeros(n_samples)
    
    # Normal amounts (log-normal, mean around $30)
    normal_idx = np.where(y == 0)[0]
    amounts[normal_idx] = np.random.lognormal(mean=3.0, sigma=1.0, size=len(normal_idx))
    
    # Fraud amounts (higher mean, different distribution)
    fraud_idx = np.where(y == 1)[0]
    amounts[fraud_idx] = np.random.lognormal(mean=4.5, sigma=1.2, size=len(fraud_idx))
    
    df["Amount"] = np.round(amounts, 2)
    df["Class"] = y
    
    # Reorder columns to match standard Kaggle structure: Time, V1...V28, Amount, Class
    cols = ["Time"] + col_names + ["Amount", "Class"]
    df = df[cols]
    
    # Create data/ directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    
    # Save to CSV
    csv_path = "data/transactions.csv"
    df.to_csv(csv_path, index=False)
    
    print(f"Dataset saved to {csv_path}")
    print(f"Total Transactions: {len(df)}")
    print(f"Normal Transactions (Class 0): {len(df[df['Class'] == 0])}")
    print(f"Fraud Transactions (Class 1): {len(df[df['Class'] == 1])} ({fraud_ratio*100:.3f}%)")

if __name__ == "__main__":
    generate_synthetic_transactions()
