import pandas as pd
import numpy as np

def preprocess_traffic_features(filepath):
    df = pd.read_csv(filepath)
    # Standard normalization and missing value imputation
    df.fillna(0, inplace=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = (df[numeric_cols] - df[numeric_cols].mean()) / (df[numeric_cols].std() + 1e-8)
    return df
