import pandas as pd
import numpy as np
import pickle
import json
import logging
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import VotingRegressor, VotingClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CareerPredictor:
    def __init__(self):
        """Initialize the career predictor with multiple models."""
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        self.model_performance = {}
        self.shap_explainers = {}
        
    def load_data(self, features_path, jobs_path):
        """Load processed features and job data."""
        try:
            X = pd.read_csv(features_path)
            df = pd.read_csv(jobs_path)
            logger.info(f"Loaded {len(X)} samples with {X.shape[1]} features")
            return X, df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return None, None
    
    def prepare_targets(self, df):
        """Prepare target variables for different prediction tasks."""
        targets = {}
        
        # Salary prediction (regression)
        targets['salary'] = df['avg_salary'].fillna(df['avg_salary'].median())
        
        # Job category classification
        targets['job_category'] = df['job_category']
        
        # Experience level classification
        targets['experience_level'] = df['experience_level']
        
        # Remote work prediction
        targets['is_remote'] = df['is_remote']
        
        # Skills prediction (multi-label)
        skill_columns = [col for col in df.columns if col.startswith('skill_')]
        if skill_columns:
            targets['skills'] = df[skill_columns]
        
        logger.info(f"Prepared {len(targets)} target variables")
        return targets
    
    def train_salary_model(self, X, y, test_size=0.2):
        """Train models for salary prediction."""
        logger.info("Training salary prediction models...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Initialize models
        models = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'xgboost': xgb.XGBRegressor(random_state=42),
            'lightgbm': lgb.LGBMRegressor(random_state=42),
            'svr': SVR(kernel='rbf'),
            'linear': LinearRegression()
        }
        
        # Train and evaluate each model
        best_model = None
        best_score = -np.inf
        
        for name, model in models.items():
            logger.info(f"Training {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predict and evaluate
            y_pred = model.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            # Store performance
            self.model_performance[f'salary_{name}'] = {
                'r2_score': r2,
                'rmse': rmse,
                'model': model
            }
            
            # Track best model
            if r2 > best_score:
                best_score = r2
                best_model = model
            
            logger.info(f"{name} - R²: {r2:.4f}, RMSE: {rmse:.2f}")
        
        # Create ensemble model
        ensemble = VotingRegressor([
            ('rf', models['random_forest']),
            ('xgb', models['xgboost']),
            ('lgb', models['lightgbm'])
        ])
        ensemble.fit(X_train, y_train)
        
        y_pred_ensemble = ensemble.predict(X_test)
        r2_ensemble = r2_score(y_test, y_pred_ensemble)
        rmse_ensemble = np.sqrt(mean_squared_error(y_test, y_pred_ensemble))
        
        self.model_performance['salary_ensemble'] = {
            'r2_score': r2_ensemble,
            'rmse': rmse_ensemble,
            'model': ensemble
        }
        
        self.models['salary'] = ensemble
        logger.info(f"Ensemble - R²: {r2_ensemble:.4f}, RMSE: {rmse_ensemble:.2f}")
        
        return ensemble
    
    def train_classification_model(self, X, y, task_name, test_size=0.2):
        """Train models for classification tasks."""
        logger.info(f"Training {task_name} classification models...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Initialize models
        models = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'xgboost': xgb.XGBClassifier(random_state=42),
            'lightgbm': lgb.LGBMClassifier(random_state=42),
            'svc': SVC(probability=True, random_state=42),
            'logistic': LogisticRegression(random_state=42, max_iter=1000)
        }
        
        # Train and evaluate each model
        best_model = None
        best_score = -np.inf
        
        for name, model in models.items():
            logger.info(f"Training {name} for {task_name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predict and evaluate
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Store performance
            self.model_performance[f'{task_name}_{name}'] = {
                'accuracy': accuracy,
                'classification_report': classification_report(y_test, y_pred),
                'model': model
            }
            
            # Track best model
            if accuracy > best_score:
                best_score = accuracy
                best_model = model
            
            logger.info(f"{name} - Accuracy: {accuracy:.4f}")
        
        # Create ensemble model
        ensemble = VotingClassifier([
            ('rf', models['random_forest']),
            ('xgb', models['xgboost']),
            ('lgb', models['lightgbm'])
        ], voting='soft')
        ensemble.fit(X_train, y_train)
        
        y_pred_ensemble = ensemble.predict(X_test)
        accuracy_ensemble = accuracy_score(y_test, y_pred_ensemble)
        
        self.model_performance[f'{task_name}_ensemble'] = {
            'accuracy': accuracy_ensemble,
            'classification_report': classification_report(y_test, y_pred_ensemble),
            'model': ensemble
        }
        
        self.models[task_name] = ensemble
        logger.info(f"Ensemble - Accuracy: {accuracy_ensemble:.4f}")
        
        return ensemble
    
    def create_shap_explainer(self, X, model, task_name):
        """Create SHAP explainer for model interpretability."""
        try:
            # Use TreeExplainer for tree-based models
            if hasattr(model, 'estimators_'):
                # For ensemble models, use the first estimator
                explainer = shap.TreeExplainer(model.estimators_[0][1])
            else:
                explainer = shap.TreeExplainer(model)
            
            # Calculate SHAP values
            shap_values = explainer.shap_values(X)
            
            self.shap_explainers[task_name] = {
                'explainer': explainer,
                'shap_values': shap_values
            }
            
            logger.info(f"Created SHAP explainer for {task_name}")
            
        except Exception as e:
            logger.warning(f"Could not create SHAP explainer for {task_name}: {e}")
    
    def get_feature_importance(self, model, feature_names, task_name):
        """Extract feature importance from trained model."""
        try:
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
            elif hasattr(model, 'estimators_'):
                # For ensemble models, average the feature importances
                importance = np.mean([est[1].feature_importances_ for est in model.estimators_], axis=0)
            else:
                importance = None
            
            if importance is not None:
                feature_importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importance
                }).sort_values('importance', ascending=False)
                
                self.feature_importance[task_name] = feature_importance_df
                logger.info(f"Extracted feature importance for {task_name}")
                
        except Exception as e:
            logger.warning(f"Could not extract feature importance for {task_name}: {e}")
    
    def train_all_models(self, X, df):
        """Train all prediction models."""
        logger.info("Starting model training for all tasks...")
        
        # Prepare targets
        targets = self.prepare_targets(df)
        
        # Train salary prediction model
        if 'salary' in targets:
            salary_model = self.train_salary_model(X, targets['salary'])
            self.create_shap_explainer(X, salary_model, 'salary')
            self.get_feature_importance(salary_model, X.columns, 'salary')
        
        # Train job category classification
        if 'job_category' in targets:
            category_model = self.train_classification_model(X, targets['job_category'], 'job_category')
            self.create_shap_explainer(X, category_model, 'job_category')
            self.get_feature_importance(category_model, X.columns, 'job_category')
        
        # Train experience level classification
        if 'experience_level' in targets:
            exp_model = self.train_classification_model(X, targets['experience_level'], 'experience_level')
            self.create_shap_explainer(X, exp_model, 'experience_level')
            self.get_feature_importance(exp_model, X.columns, 'experience_level')
        
        # Train remote work prediction
        if 'is_remote' in targets:
            remote_model = self.train_classification_model(X, targets['is_remote'], 'remote_work')
            self.create_shap_explainer(X, remote_model, 'remote_work')
            self.get_feature_importance(remote_model, X.columns, 'remote_work')
        
        logger.info("Model training completed for all tasks")
    
    def save_models(self, model_dir='model/'):
        """Save all trained models and metadata."""
        import os
        os.makedirs(model_dir, exist_ok=True)
        
        # Save models
        for task_name, model in self.models.items():
            model_path = f"{model_dir}{task_name}_model.pkl"
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            logger.info(f"Saved {task_name} model to {model_path}")
        
        # Save model performance
        performance_path = f"{model_dir}model_performance.json"
        # Convert numpy arrays to lists for JSON serialization
        performance_dict = {}
        for key, value in self.model_performance.items():
            if isinstance(value, dict):
                performance_dict[key] = {}
                for k, v in value.items():
                    if isinstance(v, np.ndarray):
                        performance_dict[key][k] = v.tolist()
                    else:
                        performance_dict[key][k] = v
        
        with open(performance_path, 'w') as f:
            json.dump(performance_dict, f, indent=2)
        logger.info(f"Saved model performance to {performance_path}")
        
        # Save feature importance
        importance_path = f"{model_dir}feature_importance.json"
        importance_dict = {}
        for task_name, df in self.feature_importance.items():
            importance_dict[task_name] = df.to_dict('records')
        
        with open(importance_path, 'w') as f:
            json.dump(importance_dict, f, indent=2)
        logger.info(f"Saved feature importance to {importance_path}")
    
    def load_models(self, model_dir='model/'):
        """Load trained models and metadata."""
        import os
        
        # Load models
        for task_name in ['salary', 'job_category', 'experience_level', 'remote_work']:
            model_path = f"{model_dir}{task_name}_model.pkl"
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.models[task_name] = pickle.load(f)
                logger.info(f"Loaded {task_name} model from {model_path}")
        
        # Load model performance
        performance_path = f"{model_dir}model_performance.json"
        if os.path.exists(performance_path):
            with open(performance_path, 'r') as f:
                self.model_performance = json.load(f)
            logger.info(f"Loaded model performance from {performance_path}")
        
        # Load feature importance
        importance_path = f"{model_dir}feature_importance.json"
        if os.path.exists(importance_path):
            with open(importance_path, 'r') as f:
                importance_dict = json.load(f)
                self.feature_importance = {
                    task_name: pd.DataFrame(records) 
                    for task_name, records in importance_dict.items()
                }
            logger.info(f"Loaded feature importance from {importance_path}")
    
    def predict_salary(self, features):
        """Predict salary for given features."""
        if 'salary' in self.models:
            return self.models['salary'].predict(features)
        else:
            raise ValueError("Salary model not trained")
    
    def predict_job_category(self, features):
        """Predict job category for given features."""
        if 'job_category' in self.models:
            return self.models['job_category'].predict(features)
        else:
            raise ValueError("Job category model not trained")
    
    def predict_experience_level(self, features):
        """Predict experience level for given features."""
        if 'experience_level' in self.models:
            return self.models['experience_level'].predict(features)
        else:
            raise ValueError("Experience level model not trained")
    
    def predict_remote_work(self, features):
        """Predict remote work probability for given features."""
        if 'remote_work' in self.models:
            return self.models['remote_work'].predict_proba(features)[:, 1]
        else:
            raise ValueError("Remote work model not trained")

def main():
    """Main function to train all models."""
    # Initialize predictor
    predictor = CareerPredictor()
    
    # Load data
    X, df = predictor.load_data('data/processed_features.csv', 'data/processed_jobs.csv')
    
    if X is not None and df is not None:
        # Train all models
        predictor.train_all_models(X, df)
        
        # Save models
        predictor.save_models()
        
        logger.info("Model training and saving completed successfully")
    else:
        logger.error("No data available for training")

if __name__ == "__main__":
    main()
