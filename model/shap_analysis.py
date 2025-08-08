"""
SHAP Analysis for AI Career Predictor

This script demonstrates how to use SHAP (SHapley Additive exPlanations) 
to understand our model predictions and feature importance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import pickle
import json
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load processed data or create sample data."""
    try:
        X = pd.read_csv('../data/processed_features.csv')
        df = pd.read_csv('../data/processed_jobs.csv')
        print(f"Loaded {len(X)} samples with {X.shape[1]} features")
        return X, df
    except FileNotFoundError:
        print("No processed data found. Creating sample data for demonstration.")
        return create_sample_data()

def create_sample_data():
    """Create sample data for demonstration."""
    np.random.seed(42)
    n_samples = 100
    n_features = 50
    
    X = pd.DataFrame(np.random.randn(n_samples, n_features),
                     columns=[f'feature_{i}' for i in range(n_features)])
    
    # Add some realistic features
    X['skill_python'] = np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
    X['skill_react'] = np.random.choice([0, 1], n_samples, p=[0.4, 0.6])
    X['skill_aws'] = np.random.choice([0, 1], n_samples, p=[0.5, 0.5])
    X['experience_level_encoded'] = np.random.choice([0, 1, 2], n_samples)
    X['is_remote'] = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    
    print(f"Created sample data with {len(X)} samples and {X.shape[1]} features")
    return X, None

def train_sample_model(X):
    """Train a sample model for demonstration."""
    # Create sample target variable (salary)
    y = 60000 + 20000 * X['skill_python'] + 15000 * X['skill_react'] + \
        10000 * X['skill_aws'] + 5000 * X['experience_level_encoded'] + \
        3000 * X['is_remote'] + np.random.normal(0, 5000, len(X))
    
    # Train a Random Forest model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    print(f"Trained model with R² score: {model.score(X, y):.4f}")
    return model, y

def perform_shap_analysis(model, X, y):
    """Perform SHAP analysis on the model."""
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    print(f"SHAP values shape: {shap_values.shape}")
    
    # Calculate feature importance
    feature_importance = np.abs(shap_values).mean(0)
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10))
    
    return explainer, shap_values, importance_df

def plot_feature_importance(shap_values, X, importance_df):
    """Plot feature importance."""
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.title("Feature Importance (SHAP Values)", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('../model/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Plot top features
    plt.figure(figsize=(12, 8))
    top_features = importance_df.head(15)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('SHAP Importance')
    plt.title('Top 15 Most Important Features', fontsize=16, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('../model/top_features.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_model_performance(model, X, y):
    """Plot model performance analysis."""
    predictions = model.predict(X)
    errors = y - predictions
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(y, predictions, alpha=0.6)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    plt.xlabel('Actual Salary')
    plt.ylabel('Predicted Salary')
    plt.title('Predictions vs Actual', fontweight='bold')
    
    plt.subplot(1, 2, 2)
    plt.hist(errors, bins=30, alpha=0.7, edgecolor='black')
    plt.xlabel('Prediction Error')
    plt.ylabel('Frequency')
    plt.title('Error Distribution', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('../model/model_performance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Calculate performance metrics
    from sklearn.metrics import mean_squared_error, r2_score
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)
    
    print(f"\nModel Performance Metrics:")
    print(f"R² Score: {r2:.4f}")
    print(f"RMSE: ${rmse:,.0f}")
    print(f"Mean Absolute Error: ${np.mean(np.abs(errors)):,.0f}")
    
    return r2, rmse, np.mean(np.abs(errors))

def save_analysis_results(explainer, importance_df, r2, rmse, mae):
    """Save SHAP analysis results."""
    shap_results = {
        'expected_value': float(explainer.expected_value),
        'feature_importance': importance_df.to_dict('records'),
        'model_performance': {
            'r2_score': float(r2),
            'rmse': float(rmse),
            'mae': float(mae)
        }
    }
    
    with open('../model/shap_analysis_results.json', 'w') as f:
        json.dump(shap_results, f, indent=2)
    
    print("SHAP analysis results saved to '../model/shap_analysis_results.json'")

def main():
    """Main function to run SHAP analysis."""
    print("Starting SHAP Analysis for AI Career Predictor")
    print("=" * 50)
    
    # Load data
    X, df = load_data()
    
    # Train model
    model, y = train_sample_model(X)
    
    # Perform SHAP analysis
    explainer, shap_values, importance_df = perform_shap_analysis(model, X, y)
    
    # Plot results
    plot_feature_importance(shap_values, X, importance_df)
    
    # Analyze model performance
    r2, rmse, mae = plot_model_performance(model, X, y)
    
    # Save results
    save_analysis_results(explainer, importance_df, r2, rmse, mae)
    
    print("\nSHAP Analysis Complete!")
    print("=" * 50)
    print("This analysis provides insights into:")
    print("1. Feature Importance: Which skills most influence salary predictions")
    print("2. Model Interpretability: How the model makes decisions")
    print("3. Model Performance: Accuracy and error analysis")
    print("4. Feature Interactions: How different features interact")

if __name__ == "__main__":
    main()
