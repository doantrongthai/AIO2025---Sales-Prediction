import numpy as np
import warnings

from config import *
from utils import load_and_clean_data, split_data
from preprocessing import preprocess_with_onehot, create_polynomial_features
from models import get_base_models, evaluate_with_cv_bootstrap
from visualization import plot_shap_summary, print_cv_bootstrap_results

warnings.filterwarnings("ignore")


def main():
    print("Loading data...")
    X, y = load_and_clean_data(DATA_PATH, COLUMNS_TO_DROP, TARGET_COLUMN)
    
    x_train, x_val, y_train, y_val = split_data(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )
    
    print("Preprocessing with one-hot encoding...")
    (train_num_df, test_num_df,
     train_cat_df, test_cat_df,
     num_cols, encoded_cols) = preprocess_with_onehot(x_train, x_val)
    
    print("Creating polynomial features...")
    train_poly, test_poly, poly_features = create_polynomial_features(
        train_num_df,
        test_num_df,
        degree=2,
        interaction_only=True
    )
    
    X_train_poly = np.hstack([train_poly, train_cat_df.values])
    X_test_poly = np.hstack([test_poly, test_cat_df.values])
    
    feature_names = list(poly_features.get_feature_names_out(num_cols)) + encoded_cols
    
    print("\n" + "="*60)
    print("Cross-Validation with Bootstrapping")
    print("="*60)
    
    models = get_base_models()
    model_results = {}
    
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        model_results[name] = evaluate_with_cv_bootstrap(
            model,
            X_train_poly,
            y_train,
            n_splits=CV_SPLITS,
            n_bootstraps=N_BOOTSTRAPS
        )
    
    print_cv_bootstrap_results(model_results)
    
    print("\n" + "="*60)
    print("Generating SHAP Analysis")
    print("="*60)
    
    for name, model in models.items():
        print(f"\nGenerating SHAP plot for {name}...")
        model.fit(X_train_poly, y_train)
        plot_shap_summary(model, X_train_poly, X_test_poly, feature_names, name)


if __name__ == "__main__":
    main()