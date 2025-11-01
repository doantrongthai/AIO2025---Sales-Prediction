import numpy as np
import pandas as pd
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    HuberRegressor,
    QuantileRegressor,
    RANSACRegressor
)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


def get_base_models():
    return {
        'linear_regression': LinearRegression(),
        'ridge': Ridge(),
        'lasso': Lasso()
    }


def get_robust_models(elastic_params=None):
    models = {
        'ridge': Ridge(),
        'lasso': Lasso(),
        'huber': HuberRegressor(),
        'quantile': QuantileRegressor(quantile=0.5, alpha=0),
        'ransac': RANSACRegressor()
    }
    
    if elastic_params:
        models['elasticnet'] = ElasticNet(
            alpha=elastic_params.get('alpha', 1.0),
            l1_ratio=elastic_params.get('l1_ratio', 0.5)
        )
    else:
        models['elasticnet'] = ElasticNet()
    
    return models


def evaluate_models(models, preprocessor, x_train, y_train_log, x_val, y_val):
    results = []
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])
        
        pipeline.fit(x_train, y_train_log)
        
        y_val_pred_log = pipeline.predict(x_val)
        y_val_pred = np.expm1(y_val_pred_log)
        
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        val_r2 = r2_score(y_val, y_val_pred)
        
        results.append({
            'model': name,
            'rmse': val_rmse,
            'r2': val_r2
        })
    
    return pd.DataFrame(results).sort_values(by='r2', ascending=False)


def polynomial_feature_experiment(preprocessor, x_train, y_train_log, degrees, cv_splits=5):
    modes = [('full', False), ('interaction_only', True)]
    results = []
    
    for mode_name, interaction_only in modes:
        for d in degrees:
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('poly', PolynomialFeatures(
                    degree=d,
                    interaction_only=interaction_only,
                    include_bias=False
                )),
                ('regularizer', Ridge(alpha=1.0))
            ])
            
            cv = KFold(n_splits=cv_splits, shuffle=True, random_state=42)
            scores = cross_val_score(
                pipeline,
                x_train,
                y_train_log,
                cv=cv,
                scoring='r2'
            )
            
            results.append({
                'type': mode_name,
                'degree': d,
                'mean_r2': np.mean(scores),
                'std_r2': np.std(scores)
            })
    
    return pd.DataFrame(results)


def tune_elasticnet(preprocessor, x_train, y_train_log, alphas, l1_ratios, cv_splits=5):
    param_grid = {
        'model__alpha': alphas,
        'model__l1_ratio': l1_ratios
    }
    
    elastic_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', ElasticNet(max_iter=10000))
    ])
    
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        estimator=elastic_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring='r2',
        n_jobs=-1
    )
    
    grid_search.fit(x_train, y_train_log)
    
    return grid_search.best_params_, grid_search.best_score_


def evaluate_with_cv_bootstrap(model, X, y, n_splits=5, n_bootstraps=1000):
    # Convert y to numpy array if it's a Pandas Series
    if isinstance(y, pd.Series):
        y = y.values
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    all_rmse_scores = []
    all_mae_scores = []
    all_r2_scores = []
    
    for train_index, test_index in kf.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        fold_rmse_scores = []
        fold_mae_scores = []
        fold_r2_scores = []
        test_indices = np.arange(len(y_test))
        
        for _ in range(n_bootstraps):
            bootstrap_indices = np.random.choice(
                test_indices,
                size=len(test_indices),
                replace=True
            )
            y_test_bootstrapped = y_test[bootstrap_indices]
            y_pred_bootstrapped = y_pred[bootstrap_indices]
            
            fold_rmse_scores.append(
                np.sqrt(mean_squared_error(y_test_bootstrapped, y_pred_bootstrapped))
            )
            fold_mae_scores.append(
                mean_absolute_error(y_test_bootstrapped, y_pred_bootstrapped)
            )
            fold_r2_scores.append(
                r2_score(y_test_bootstrapped, y_pred_bootstrapped)
            )
        
        all_rmse_scores.extend(fold_rmse_scores)
        all_mae_scores.extend(fold_mae_scores)
        all_r2_scores.extend(fold_r2_scores)
    
    return {
        "mean_rmse": np.mean(all_rmse_scores),
        "ci_rmse": np.percentile(all_rmse_scores, [2.5, 97.5]),
        "mean_mae": np.mean(all_mae_scores),
        "ci_mae": np.percentile(all_mae_scores, [2.5, 97.5]),
        "mean_r2": np.mean(all_r2_scores),
        "ci_r2": np.percentile(all_r2_scores, [2.5, 97.5])
    }