import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_clean_data(filepath, columns_to_drop, target_column):
    df = pd.read_csv(filepath)
    df = df.drop(columns_to_drop, axis=1)
    
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    
    return X, y


def split_data(X, y, test_size=0.25, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def get_feature_types(X):
    num_features = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
    cat_features = X.select_dtypes(include=['object']).columns.tolist()
    return num_features, cat_features


def log_transform_target(y):
    return np.log1p(y)


def inverse_log_transform(y_log):
    return np.expm1(y_log)