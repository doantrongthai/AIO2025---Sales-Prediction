import shap
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt


def plot_shap_summary(model, X_train, X_test, feature_names, model_name):
    explainer = shap.Explainer(model, X_train)
    shap_values = explainer(X_test)
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=feature_names,
        show=False
    )
    plt.title(f"SHAP Summary Plot - {model_name}")
    plt.tight_layout()
    
    # Save figure instead of showing
    filename = f"shap_summary_{model_name}.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Saved: {filename}")
    plt.close()


def generate_shap_plots(models, X_train, X_test, feature_names):
    for name, model in models.items():
        print(f"Generating SHAP plot for {name}...")
        model.fit(X_train, y_train)
        plot_shap_summary(model, X_train, X_test, feature_names, name)


def print_cv_bootstrap_results(model_results):
    for name, results in model_results.items():
        print(f"\n{'='*60}")
        print(f"Results for {name}")
        print(f"{'='*60}")
        print(f"Mean RMSE: {results['mean_rmse']:.2f} "
              f"(95% CI: {results['ci_rmse'][0]:.2f} - {results['ci_rmse'][1]:.2f})")
        print(f"Mean MAE: {results['mean_mae']:.2f} "
              f"(95% CI: {results['ci_mae'][0]:.2f} - {results['ci_mae'][1]:.2f})")
        print(f"Mean R²: {results['mean_r2']:.4f} "
              f"(95% CI: {results['ci_r2'][0]:.4f} - {results['ci_r2'][1]:.4f})")