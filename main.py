import numpy as np
import warnings

from config import *
from utils import (
    load_and_clean_data,
    split_data,
    get_feature_types,
    log_transform_target
)
from preprocessing import get_preprocessor
from models import (
    get_base_models,
    get_robust_models,
    evaluate_models,
    polynomial_feature_experiment,
    tune_elasticnet
)

warnings.filterwarnings("ignore")


def main():
    print("Loading and preprocessing data...")
    X, y = load_and_clean_data(DATA_PATH, COLUMNS_TO_DROP, TARGET_COLUMN)
    
    x_train, x_val, y_train, y_val = split_data(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )
    
    num_features, cat_features = get_feature_types(X)
    preprocessor = get_preprocessor(num_features, cat_features, VARIANCE_THRESHOLD)
    
    y_train_log = log_transform_target(y_train)
    
    print("\n" + "="*60)
    print("Evaluating Base Models")
    print("="*60)
    
    base_models = get_base_models()
    base_results = evaluate_models(
        base_models,
        preprocessor,
        x_train,
        y_train_log,
        x_val,
        y_val
    )
    print(base_results)
    
    print("\n" + "="*60)
    print("Polynomial Feature Experiments")
    print("="*60)
    
    poly_results = polynomial_feature_experiment(
        preprocessor,
        x_train,
        y_train_log,
        POLYNOMIAL_DEGREES,
        CV_SPLITS
    )
    print(poly_results)
    
    print("\n" + "="*60)
    print("Tuning ElasticNet")
    print("="*60)
    
    best_params, best_score = tune_elasticnet(
        preprocessor,
        x_train,
        y_train_log,
        ELASTIC_NET_PARAMS['alphas'],
        ELASTIC_NET_PARAMS['l1_ratios'],
        CV_SPLITS
    )
    print(f"Best params: {best_params}")
    print(f"Best CV R²: {best_score:.4f}")
    
    print("\n" + "="*60)
    print("Evaluating Robust Models")
    print("="*60)
    
    elastic_params = {
        'alpha': best_params['model__alpha'],
        'l1_ratio': best_params['model__l1_ratio']
    }
    
    robust_models = get_robust_models(elastic_params)
    robust_results = evaluate_models(
        robust_models,
        preprocessor,
        x_train,
        y_train_log,
        x_val,
        y_val
    )
    print(robust_results)


if __name__ == "__main__":
    main()