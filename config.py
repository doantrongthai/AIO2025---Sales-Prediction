import numpy as np

DATA_PATH = "data/train-house-prices-advanced-regression-techniques.csv"

COLUMNS_TO_DROP = ["Id", "Alley", "PoolQC", "Fence", "MiscFeature"]

TARGET_COLUMN = "SalePrice"

RANDOM_STATE = 42
TEST_SIZE = 0.25

VARIANCE_THRESHOLD = 0

POLYNOMIAL_DEGREES = [1, 2, 3]

ELASTIC_NET_PARAMS = {
    'alphas': np.logspace(-4, 3, 20),
    'l1_ratios': np.linspace(0, 1, 10)
}

CV_SPLITS = 5

N_BOOTSTRAPS = 1000