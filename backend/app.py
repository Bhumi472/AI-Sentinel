from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import json
import uuid

from scipy import stats
from sklearn.metrics import mutual_info_score
from datetime import datetime, timedelta
from werkzeug.utils import secure_filename
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
import joblib
import threading
import time
import logging
import zipfile
import io
import shutil

# Set up logging to reduce noise
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)

# Configure CORS properly for file uploads
CORS(app, resources={
    r"/api/*": {
        "origins": ["http://localhost:3000", "http://127.0.0.1:3000", "*"],
        "methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization", "Accept"],
        "supports_credentials": True
    }
})

# Basic configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MODELS_FOLDER'] = 'models'
app.config['DEPLOYMENTS_FOLDER'] = 'deployments'
app.config['REPORTS_FOLDER'] = 'reports'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Configure file storage
app.config['FILE_STORAGE_FOLDER'] = 'file_storage'
app.config['DATASETS_FOLDER'] = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'datasets')
app.config['MODELS_UPLOAD_FOLDER'] = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'uploaded_models')
app.config['ALLOWED_DATASET_EXTENSIONS'] = {'csv', 'json', 'xlsx', 'xls', 'txt', 'tsv'}
app.config['ALLOWED_MODEL_EXTENSIONS'] = {'pkl', 'h5', 'pt', 'onnx', 'joblib', 'pb', 'tflite'}

# Data drift configuration
app.config['DATA_DRIFT_FOLDER'] = 'data_drift'
app.config['DRIFT_ANALYSES_FOLDER'] = os.path.join(app.config['DATA_DRIFT_FOLDER'], 'analyses')
app.config['DRIFT_HISTORY_FILE'] = os.path.join(app.config['DATA_DRIFT_FOLDER'], 'drift_history.json')
app.config['AUTO_ANALYSIS_INTERVAL'] = 300  # 5 minutes in seconds

# Add this configuration after the other configurations
app.config['EXPLAINABILITY_FOLDER'] = 'explainability'
app.config['EXPLAINABILITY_ANALYSES_FOLDER'] = os.path.join(app.config['EXPLAINABILITY_FOLDER'], 'analyses')

# FAIRNESS ANALYSIS CONFIGURATION
# ============================================================================

app.config['FAIRNESS_FOLDER'] = 'fairness'
app.config['FAIRNESS_ANALYSES_FOLDER'] = os.path.join(app.config['FAIRNESS_FOLDER'], 'analyses')
app.config['FAIRNESS_HISTORY_FILE'] = os.path.join(app.config['FAIRNESS_FOLDER'], 'fairness_history.json')
app.config['AUTO_FAIRNESS_INTERVAL'] = 3600  # 60 minutes in seconds
# Disable Flask auto-reloader for virtual environment files
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 31536000

# Gen AI Configuration
app.config['GEN_AI_API_KEY'] = os.getenv('GEN_AI_API_KEY', 'demo-key')
app.config['GEN_AI_BASE_URL'] = os.getenv('GEN_AI_BASE_URL', 'https://api.openai.com/v1')

# Global storage for pipeline status and deployments
advanced_pipeline_status = {}
model_deployments = {}
monitoring_data = {}

# Add this class after the other analyzer classes
class ExplainabilityAnalyzer:
    """SHAP and LIME explainability analysis"""
    
    def __init__(self):
        self.analysis_history = []
        
    def analyze_shap(self, model_path, dataset_path, target_column):
        """Perform SHAP analysis on model and dataset"""
        try:
            # Load model and dataset
            model = joblib.load(model_path)
            df = self.load_dataset(dataset_path)
            
            if df is None:
                raise Exception("Could not load dataset")
                
            # Prepare features
            X = df.drop(columns=[target_column])
            y = df[target_column]
            
            # Handle categorical features
            categorical_cols = X.select_dtypes(include=['object']).columns
            if len(categorical_cols) > 0:
                for col in categorical_cols:
                    X[col] = LabelEncoder().fit_transform(X[col].astype(str))
            
            # Handle missing values
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                imputer = SimpleImputer(strategy='median')
                X[numeric_cols] = imputer.fit_transform(X[numeric_cols])
            
            # Calculate feature importance using model's built-in method or permutation importance
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            else:
                # Fallback: use permutation importance
                from sklearn.inspection import permutation_importance
                result = permutation_importance(model, X, y, n_repeats=10, random_state=42)
                importances = result.importances_mean
            
            # Create feature importance data
            feature_importance = []
            for i, feature in enumerate(X.columns):
                feature_importance.append({
                    'feature': feature,
                    'importance': float(importances[i]) if i < len(importances) else 0.0,
                    'rank': i + 1
                })
            
            # Sort by importance
            feature_importance.sort(key=lambda x: x['importance'], reverse=True)
            
            result = {
                'success': True,
                'type': 'shap',
                'feature_importance': feature_importance[:20],  # Top 20 features
                'model_type': type(model).__name__,
                'base_value': float(np.mean(y)) if len(y) > 0 else 0.0,
                'note': 'Feature importance calculated using model intrinsic method'
            }
            
            return result
            
        except Exception as e:
            logger.error(f"SHAP analysis failed: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'type': 'shap'
            }
    
    def analyze_lime(self, model_path, dataset_path, target_column, instance_index=0):
        """Perform LIME analysis for a specific instance"""
        try:
            # Load model and dataset
            model = joblib.load(model_path)
            df = self.load_dataset(dataset_path)
            
            if df is None:
                raise Exception("Could not load dataset")
                
            # Prepare features
            X = df.drop(columns=[target_column])
            y = df[target_column]
            
            # Handle categorical features
            categorical_cols = X.select_dtypes(include=['object']).columns
            label_encoders = {}
            if len(categorical_cols) > 0:
                for col in categorical_cols:
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))
                    label_encoders[col] = le
            
            # Handle missing values
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                imputer = SimpleImputer(strategy='median')
                X[numeric_cols] = imputer.fit_transform(X[numeric_cols])
            
            # Ensure instance index is valid
            if instance_index >= len(X):
                instance_index = 0
                
            # Get instance to explain
            instance = X.iloc[instance_index:instance_index+1]
            
            # Get prediction
            prediction = model.predict(instance)[0]
            prediction_proba = None
            if hasattr(model, 'predict_proba'):
                prediction_proba = model.predict_proba(instance)[0]
            
            # Simple LIME-like explanation using feature contributions
            explanations = []
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                for i, feature in enumerate(X.columns):
                    if i < len(importances):
                        feature_value = instance.iloc[0][feature]
                        weight = importances[i] * feature_value
                        explanations.append({
                            'feature': feature,
                            'weight': float(weight),
                            'impact': 'positive' if weight > 0 else 'negative'
                        })
            
            # Sort by absolute weight
            explanations.sort(key=lambda x: abs(x['weight']), reverse=True)
            
            result = {
                'success': True,
                'type': 'lime',
                'instance_index': instance_index,
                'explanations': explanations[:10],  # Top 10 features
                'prediction': float(prediction),
                'prediction_proba': prediction_proba.tolist() if prediction_proba is not None else None,
                'actual_value': float(y.iloc[instance_index]) if instance_index < len(y) else None
            }
            
            return result
            
        except Exception as e:
            logger.error(f"LIME analysis failed: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'type': 'lime'
            }
    
    def compare_explanations(self, model_path, dataset_path, target_column):
        """Compare SHAP and LIME explanations"""
        try:
            shap_result = self.analyze_shap(model_path, dataset_path, target_column)
            lime_result = self.analyze_lime(model_path, dataset_path, target_column)
            
            return {
                'success': True,
                'shap': shap_result,
                'lime': lime_result,
                'comparison': {
                    'shap_features': len(shap_result.get('feature_importance', [])),
                    'lime_features': len(lime_result.get('explanations', [])),
                    'model_type': shap_result.get('model_type', 'Unknown')
                }
            }
            
        except Exception as e:
            logger.error(f"Explanation comparison failed: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def load_dataset(self, filepath):
        """Load dataset from file path"""
        try:
            if not os.path.exists(filepath):
                return None
            
            if filepath.endswith('.csv'):
                return pd.read_csv(filepath)
            elif filepath.endswith(('.xlsx', '.xls')):
                return pd.read_excel(filepath)
            elif filepath.endswith('.json'):
                return pd.read_json(filepath)
            else:
                return pd.read_csv(filepath)
        except Exception as e:
            logger.error(f"Error loading dataset {filepath}: {str(e)}")
            return None

# Initialize explainability analyzer
explainability_analyzer = ExplainabilityAnalyzer()


class FairnessAnalyzer:
    """Advanced fairness analysis system"""
    
    def __init__(self):
        self.fairness_threshold = 0.8
        self.warning_threshold = 0.7
        self.history_limit = 50
        
    def calculate_demographic_parity(self, predictions, sensitive_attributes, privileged_group):
        """Calculate demographic parity difference"""
        try:
            privileged_indices = sensitive_attributes == privileged_group
            unprivileged_indices = ~privileged_indices
            
            privileged_positive_rate = np.mean(predictions[privileged_indices])
            unprivileged_positive_rate = np.mean(predictions[unprivileged_indices])
            
            return abs(privileged_positive_rate - unprivileged_positive_rate)
        except:
            return 1.0
    
    def calculate_equalized_odds(self, predictions, actuals, sensitive_attributes, privileged_group):
        """Calculate equalized odds difference"""
        try:
            privileged_indices = sensitive_attributes == privileged_group
            unprivileged_indices = ~privileged_indices
            
            # True positive rate difference
            privileged_tpr = np.mean(predictions[(actuals == 1) & privileged_indices])
            unprivileged_tpr = np.mean(predictions[(actuals == 1) & unprivileged_indices])
            tpr_diff = abs(privileged_tpr - unprivileged_tpr)
            
            # False positive rate difference
            privileged_fpr = np.mean(predictions[(actuals == 0) & privileged_indices])
            unprivileged_fpr = np.mean(predictions[(actuals == 0) & unprivileged_indices])
            fpr_diff = abs(privileged_fpr - unprivileged_fpr)
            
            return max(tpr_diff, fpr_diff)
        except:
            return 1.0
    
    def calculate_disparate_impact(self, predictions, sensitive_attributes, privileged_group):
        """Calculate disparate impact ratio"""
        try:
            privileged_indices = sensitive_attributes == privileged_group
            unprivileged_indices = ~privileged_indices
            
            privileged_positive_rate = np.mean(predictions[privileged_indices])
            unprivileged_positive_rate = np.mean(predictions[unprivileged_indices])
            
            if unprivileged_positive_rate == 0:
                return 0.0
            return min(privileged_positive_rate / unprivileged_positive_rate, 
                      unprivileged_positive_rate / privileged_positive_rate)
        except:
            return 0.0
    
    def calculate_accuracy_equality(self, predictions, actuals, sensitive_attributes, privileged_group):
        """Calculate accuracy equality difference"""
        try:
            privileged_indices = sensitive_attributes == privileged_group
            unprivileged_indices = ~privileged_indices
            
            privileged_accuracy = np.mean(predictions[privileged_indices] == actuals[privileged_indices])
            unprivileged_accuracy = np.mean(predictions[unprivileged_indices] == actuals[unprivileged_indices])
            
            return abs(privileged_accuracy - unprivileged_accuracy)
        except:
            return 1.0
    
    def analyze_fairness(self, dataset_path, model_path, sensitive_features, target_column, privileged_groups):
        """Complete fairness analysis"""
        try:
            # Load dataset
            df = self.load_dataset(dataset_path)
            if df is None:
                raise Exception("Could not load dataset")
            
            # Load model
            model = joblib.load(model_path)
            
            # Prepare features and target
            X = df.drop(columns=[target_column])
            y = df[target_column]
            
            # Get predictions
            predictions = model.predict(X)
            prediction_proba = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else predictions
            
            results = {
                'analysis_id': f"fairness_analysis_{int(time.time())}",
                'timestamp': datetime.utcnow().isoformat(),
                'dataset_path': dataset_path,
                'model_path': model_path,
                'sensitive_features': sensitive_features,
                'target_column': target_column,
                'privileged_groups': privileged_groups,
                'overall_fairness_score': 0,
                'overall_status': 'fair',
                'metrics': {},
                'feature_analyses': [],
                'dataset_info': {
                    'rows': len(df),
                    'columns': len(df.columns),
                    'sensitive_features_stats': {}
                }
            }
            
            total_fairness_score = 0
            metric_count = 0
            
            # Analyze each sensitive feature
            for feature in sensitive_features:
                if feature not in df.columns:
                    continue
                    
                feature_analysis = self.analyze_sensitive_feature(
                    df, feature, predictions, y, privileged_groups.get(feature, {})
                )
                results['feature_analyses'].append(feature_analysis)
                total_fairness_score += feature_analysis['fairness_score']
                metric_count += 1
                
                # Store feature statistics
                results['dataset_info']['sensitive_features_stats'][feature] = {
                    'unique_values': df[feature].nunique(),
                    'value_counts': df[feature].value_counts().to_dict(),
                    'data_type': str(df[feature].dtype)
                }
            
            # Calculate overall fairness score
            if metric_count > 0:
                results['overall_fairness_score'] = total_fairness_score / metric_count
                results['overall_status'] = self.get_fairness_status(results['overall_fairness_score'])
            
            # Calculate overall metrics
            results['metrics'] = self.calculate_overall_metrics(predictions, y)
            
            return results
            
        except Exception as e:
            logger.error(f"Fairness analysis failed: {str(e)}")
            raise e
    
    def analyze_sensitive_feature(self, df, feature, predictions, actuals, privileged_info):
        """Analyze fairness for a specific sensitive feature"""
        feature_analysis = {
            'feature': feature,
            'fairness_score': 0,
            'status': 'fair',
            'metrics': {},
            'subgroup_analysis': []
        }
        
        try:
            # Get unique values for this feature
            unique_values = df[feature].unique()
            privileged_value = privileged_info.get('privileged')
            
            if privileged_value is None:
                # Auto-detect privileged group (largest group)
                value_counts = df[feature].value_counts()
                privileged_value = value_counts.index[0] if len(value_counts) > 0 else unique_values[0]
            
            # Calculate fairness metrics
            demographic_parity = self.calculate_demographic_parity(
                predictions, df[feature], privileged_value
            )
            equalized_odds = self.calculate_equalized_odds(
                predictions, actuals, df[feature], privileged_value
            )
            disparate_impact = self.calculate_disparate_impact(
                predictions, df[feature], privileged_value
            )
            accuracy_equality = self.calculate_accuracy_equality(
                predictions, actuals, df[feature], privileged_value
            )
            
            # Store metrics
            feature_analysis['metrics'] = {
                'demographic_parity': float(demographic_parity),
                'equalized_odds': float(equalized_odds),
                'disparate_impact': float(disparate_impact),
                'accuracy_equality': float(accuracy_equality)
            }
            
            # Calculate overall fairness score for this feature
            fairness_score = (
                (1 - demographic_parity) * 0.3 +
                (1 - equalized_odds) * 0.3 +
                disparate_impact * 0.2 +
                (1 - accuracy_equality) * 0.2
            )
            feature_analysis['fairness_score'] = max(0, min(1, fairness_score))
            feature_analysis['status'] = self.get_fairness_status(feature_analysis['fairness_score'])
            
            # Analyze subgroups
            for value in unique_values:
                subgroup_mask = df[feature] == value
                subgroup_analysis = {
                    'subgroup': str(value),
                    'size': int(subgroup_mask.sum()),
                    'positive_rate': float(np.mean(predictions[subgroup_mask])),
                    'accuracy': float(np.mean(predictions[subgroup_mask] == actuals[subgroup_mask])),
                    'is_privileged': value == privileged_value
                }
                feature_analysis['subgroup_analysis'].append(subgroup_analysis)
                
        except Exception as e:
            logger.warning(f"Error analyzing feature {feature}: {str(e)}")
            feature_analysis['error'] = str(e)
        
        return feature_analysis
    
    def calculate_overall_metrics(self, predictions, actuals):
        """Calculate overall model performance metrics"""
        try:
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            
            return {
                'accuracy': float(accuracy_score(actuals, predictions)),
                'precision': float(precision_score(actuals, predictions, average='weighted', zero_division=0)),
                'recall': float(recall_score(actuals, predictions, average='weighted', zero_division=0)),
                'f1_score': float(f1_score(actuals, predictions, average='weighted', zero_division=0))
            }
        except:
            return {}
    
    def get_fairness_status(self, score):
        """Determine fairness status based on score"""
        if score >= self.fairness_threshold:
            return 'fair'
        elif score >= self.warning_threshold:
            return 'warning'
        else:
            return 'biased'
    
    def load_dataset(self, filepath):
        """Load dataset from file path"""
        try:
            if not os.path.exists(filepath):
                return None
            
            if filepath.endswith('.csv'):
                return pd.read_csv(filepath)
            elif filepath.endswith(('.xlsx', '.xls')):
                return pd.read_excel(filepath)
            elif filepath.endswith('.json'):
                return pd.read_json(filepath)
            else:
                return pd.read_csv(filepath)
        except Exception as e:
            logger.error(f"Error loading dataset {filepath}: {str(e)}")
            return None
    
    def save_analysis(self, analysis_result):
        """Save analysis result to file"""
        try:
            analysis_id = analysis_result['analysis_id']
            filename = os.path.join(app.config['FAIRNESS_ANALYSES_FOLDER'], f"{analysis_id}.json")
            
            with open(filename, 'w') as f:
                json.dump(analysis_result, f, indent=2)
            
            # Update history
            self.update_fairness_history(analysis_result)
            
            return filename
        except Exception as e:
            logger.error(f"Error saving analysis: {str(e)}")
            return None
    
    def update_fairness_history(self, analysis_result):
        """Update fairness analysis history"""
        try:
            history = self.load_fairness_history()
            
            # Add new analysis
            history.insert(0, {
                'analysis_id': analysis_result['analysis_id'],
                'timestamp': analysis_result['timestamp'],
                'overall_fairness_score': analysis_result['overall_fairness_score'],
                'overall_status': analysis_result['overall_status'],
                'dataset_path': analysis_result['dataset_path'],
                'model_path': analysis_result['model_path'],
                'sensitive_features': analysis_result['sensitive_features']
            })
            
            # Keep only recent history
            history = history[:self.history_limit]
            
            # Save history
            with open(app.config['FAIRNESS_HISTORY_FILE'], 'w') as f:
                json.dump(history, f, indent=2)
                
        except Exception as e:
            logger.error(f"Error updating history: {str(e)}")
    
    def load_fairness_history(self):
        """Load fairness analysis history"""
        try:
            if os.path.exists(app.config['FAIRNESS_HISTORY_FILE']):
                with open(app.config['FAIRNESS_HISTORY_FILE'], 'r') as f:
                    return json.load(f)
            return []
        except:
            return []
    
    def find_files_for_fairness_analysis(self):
        """Find the latest dataset and model files for auto-analysis"""
        try:
            files_db_path = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'files.json')
            
            if not os.path.exists(files_db_path):
                return None, None
            
            with open(files_db_path, 'r') as f:
                files_data = json.load(f)
            
            # Get latest dataset and model
            dataset_files = [f for f in files_data if f.get('type') == 'dataset']
            model_files = [f for f in files_data if f.get('type') == 'model']
            
            if not dataset_files or not model_files:
                return None, None
            
            # Use the newest dataset and model
            dataset_files.sort(key=lambda x: x.get('uploadedAt', ''), reverse=True)
            model_files.sort(key=lambda x: x.get('uploadedAt', ''), reverse=True)
            
            dataset_file = dataset_files[0].get('filepath')
            model_file = model_files[0].get('filepath')
            
            # Verify files exist
            if not os.path.exists(dataset_file) or not os.path.exists(model_file):
                return None, None
            
            return dataset_file, model_file
            
        except Exception as e:
            logger.error(f"Error finding files for fairness analysis: {str(e)}")
            return None, None

# Initialize fairness analyzer
fairness_analyzer = FairnessAnalyzer()

class DataDriftDetector:
    """Advanced data drift detection system"""
    
    def __init__(self):
        self.psi_threshold = 0.1
        self.warning_threshold = 0.05
        self.history_limit = 100
        
    def calculate_psi(self, expected, actual, bucket_type='bins', buckets=10):
        """Calculate Population Stability Index (PSI)"""
        try:
            # Handle NaN values
            expected = np.array(expected)
            actual = np.array(actual)
            expected = expected[~np.isnan(expected)]
            actual = actual[~np.isnan(actual)]
            
            if len(expected) == 0 or len(actual) == 0:
                return 1.0  # High drift if data is empty
            
            # Create buckets based on expected data
            if bucket_type == 'bins':
                breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
            else:
                breakpoints = np.linspace(min(expected), max(expected), buckets + 1)
            
            # Calculate expected distribution
            expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
            actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)
            
            # Replace zeros with small value to avoid division by zero
            expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
            actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)
            
            # Calculate PSI
            psi = np.sum((expected_percents - actual_percents) * np.log(expected_percents / actual_percents))
            return max(0, psi)  # PSI should be non-negative
            
        except Exception as e:
            logger.error(f"PSI calculation error: {str(e)}")
            return 1.0
    
    def calculate_kl_divergence(self, p, q):
        """Calculate Kullback-Leibler divergence"""
        try:
            p = np.array(p)
            q = np.array(q)
            
            # Normalize to probabilities
            p = p / np.sum(p)
            q = q / np.sum(q)
            
            # Avoid zeros
            p = np.where(p == 0, 1e-10, p)
            q = np.where(q == 0, 1e-10, q)
            
            return np.sum(p * np.log(p / q))
        except:
            return float('inf')
    
    def calculate_js_divergence(self, p, q):
        """Calculate Jensen-Shannon divergence"""
        try:
            p = np.array(p)
            q = np.array(q)
            
            # Normalize
            p = p / np.sum(p)
            q = q / np.sum(q)
            
            m = 0.5 * (p + q)
            return 0.5 * (self.calculate_kl_divergence(p, m) + self.calculate_kl_divergence(q, m))
        except:
            return 1.0
    
    def detect_drift_features(self, reference_data, current_data):
        """Detect drift for each feature"""
        drift_features = []
        
        for column in reference_data.columns:
            if column not in current_data.columns:
                continue
                
            try:
                ref_col = reference_data[column].dropna()
                curr_col = current_data[column].dropna()
                
                if len(ref_col) == 0 or len(curr_col) == 0:
                    continue
                
                # Determine if numeric or categorical
                if pd.api.types.is_numeric_dtype(ref_col):
                    # For numeric features
                    psi_score = self.calculate_psi(ref_col, curr_col)
                    
                    # Statistical tests
                    try:
                        ks_stat, ks_pvalue = stats.ks_2samp(ref_col, curr_col)
                    except:
                        ks_stat, ks_pvalue = 0, 1
                    
                    # Distribution comparison
                    ref_hist, _ = np.histogram(ref_col, bins=10, density=True)
                    curr_hist, _ = np.histogram(curr_col, bins=10, density=True)
                    js_div = self.calculate_js_divergence(ref_hist, curr_hist)
                    
                else:
                    # For categorical features
                    ref_counts = ref_col.value_counts(normalize=True).sort_index()
                    curr_counts = curr_col.value_counts(normalize=True).sort_index()
                    
                    # Align categories
                    all_categories = list(set(ref_counts.index) | set(curr_counts.index))
                    ref_probs = [ref_counts.get(cat, 1e-10) for cat in all_categories]
                    curr_probs = [curr_counts.get(cat, 1e-10) for cat in all_categories]
                    
                    psi_score = self.calculate_psi(ref_probs, curr_probs)
                    js_div = self.calculate_js_divergence(ref_probs, curr_probs)
                    ks_stat, ks_pvalue = 0, 1  # Not applicable for categorical
                
                # Determine drift status
                if psi_score > self.psi_threshold:
                    status = "drift"
                elif psi_score > self.warning_threshold:
                    status = "warning"
                else:
                    status = "stable"
                
                drift_features.append({
                    'feature': column,
                    'psi': float(psi_score),
                    'js_divergence': float(js_div),
                    'ks_statistic': float(ks_stat),
                    'ks_pvalue': float(ks_pvalue),
                    'status': status,
                    'data_type': 'numeric' if pd.api.types.is_numeric_dtype(ref_col) else 'categorical',
                    'reference_stats': {
                        'mean': float(ref_col.mean()) if pd.api.types.is_numeric_dtype(ref_col) else None,
                        'std': float(ref_col.std()) if pd.api.types.is_numeric_dtype(ref_col) else None,
                        'unique_count': int(ref_col.nunique())
                    },
                    'current_stats': {
                        'mean': float(curr_col.mean()) if pd.api.types.is_numeric_dtype(ref_col) else None,
                        'std': float(curr_col.std()) if pd.api.types.is_numeric_dtype(ref_col) else None,
                        'unique_count': int(curr_col.nunique())
                    }
                })
                
            except Exception as e:
                logger.warning(f"Error analyzing feature {column}: {str(e)}")
                continue
        
        return drift_features
    
    def analyze_data_drift(self, reference_file, current_file, model_file=None):
        """Complete data drift analysis"""
        try:
            # Load datasets
            ref_data = self.load_dataset(reference_file)
            curr_data = self.load_dataset(current_file)
            
            if ref_data is None or curr_data is None:
                raise Exception("Could not load datasets")
            
            # Align columns
            common_columns = list(set(ref_data.columns) & set(curr_data.columns))
            if not common_columns:
                raise Exception("No common columns between datasets")
            
            ref_data = ref_data[common_columns]
            curr_data = curr_data[common_columns]
            
            # Detect drift features
            drift_features = self.detect_drift_features(ref_data, curr_data)
            
            # Calculate overall metrics
            total_features = len(drift_features)
            drift_detected = len([f for f in drift_features if f['status'] == 'drift'])
            warnings = len([f for f in drift_features if f['status'] == 'warning'])
            stable = len([f for f in drift_features if f['status'] == 'stable'])
            
            # Overall PSI (average of feature PSI scores)
            overall_psi = np.mean([f['psi'] for f in drift_features]) if drift_features else 0
            
            # Determine overall status
            if drift_detected > 0:
                overall_status = "drift"
            elif warnings > 0:
                overall_status = "warning"
            else:
                overall_status = "stable"
            
            # Load model info if available
            model_info = None
            if model_file and os.path.exists(model_file):
                try:
                    model = joblib.load(model_file)
                    model_info = {
                        'model_type': type(model).__name__,
                        'features_used': getattr(model, 'feature_names_in_', common_columns),
                        'n_features': getattr(model, 'n_features_in_', len(common_columns))
                    }
                except:
                    model_info = {'error': 'Could not load model'}
            
            analysis_result = {
                'analysis_id': f"drift_analysis_{int(time.time())}",
                'timestamp': datetime.utcnow().isoformat(),
                'reference_file': reference_file,
                'current_file': current_file,
                'model_file': model_file,
                'overall_psi': float(overall_psi),
                'overall_status': overall_status,
                'summary': {
                    'total_features': total_features,
                    'drift_detected': drift_detected,
                    'warnings': warnings,
                    'stable': stable
                },
                'drift_features': drift_features,
                'model_info': model_info,
                'dataset_info': {
                    'reference_rows': len(ref_data),
                    'reference_columns': len(ref_data.columns),
                    'current_rows': len(curr_data),
                    'current_columns': len(curr_data.columns),
                    'common_features': common_columns
                }
            }
            
            return analysis_result
            
        except Exception as e:
            logger.error(f"Drift analysis failed: {str(e)}")
            raise e
    
    def load_dataset(self, filepath):
        """Load dataset from file path"""
        try:
            if not os.path.exists(filepath):
                return None
            
            if filepath.endswith('.csv'):
                return pd.read_csv(filepath)
            elif filepath.endswith(('.xlsx', '.xls')):
                return pd.read_excel(filepath)
            elif filepath.endswith('.json'):
                return pd.read_json(filepath)
            else:
                # Try CSV as default
                return pd.read_csv(filepath)
        except Exception as e:
            logger.error(f"Error loading dataset {filepath}: {str(e)}")
            return None
    
    def save_analysis(self, analysis_result):
        """Save analysis result to file"""
        try:
            analysis_id = analysis_result['analysis_id']
            filename = os.path.join(app.config['DRIFT_ANALYSES_FOLDER'], f"{analysis_id}.json")
            
            with open(filename, 'w') as f:
                json.dump(analysis_result, f, indent=2)
            
            # Update history
            self.update_drift_history(analysis_result)
            
            return filename
        except Exception as e:
            logger.error(f"Error saving analysis: {str(e)}")
            return None
    
    def update_drift_history(self, analysis_result):
        """Update drift analysis history"""
        try:
            history = self.load_drift_history()
            
            # Add new analysis
            history.insert(0, {
                'analysis_id': analysis_result['analysis_id'],
                'timestamp': analysis_result['timestamp'],
                'overall_psi': analysis_result['overall_psi'],
                'overall_status': analysis_result['overall_status'],
                'reference_file': analysis_result['reference_file'],
                'current_file': analysis_result['current_file'],
                'model_file': analysis_result.get('model_file')
            })
            
            # Keep only recent history
            history = history[:self.history_limit]
            
            # Save history
            with open(app.config['DRIFT_HISTORY_FILE'], 'w') as f:
                json.dump(history, f, indent=2)
                
        except Exception as e:
            logger.error(f"Error updating history: {str(e)}")
    
    def load_drift_history(self):
        """Load drift analysis history"""
        try:
            if os.path.exists(app.config['DRIFT_HISTORY_FILE']):
                with open(app.config['DRIFT_HISTORY_FILE'], 'r') as f:
                    return json.load(f)
            return []
        except:
            return []
    
    def find_latest_files_for_analysis(self):
        """Find the latest reference and current files for auto-analysis"""
        try:
            files_db_path = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'files.json')
            
            if not os.path.exists(files_db_path):
                return None, None, None
            
            with open(files_db_path, 'r') as f:
                files_data = json.load(f)
            
            # Get dataset files sorted by upload date (newest first)
            dataset_files = [f for f in files_data if f.get('type') == 'dataset']
            dataset_files.sort(key=lambda x: x.get('uploadedAt', ''), reverse=True)
            
            if len(dataset_files) < 2:
                return None, None, None
            
            # Use the second newest as reference, newest as current
            reference_file = dataset_files[1].get('filepath')
            current_file = dataset_files[0].get('filepath')
            
            # Try to find a model file
            model_files = [f for f in files_data if f.get('type') == 'model']
            model_file = model_files[0].get('filepath') if model_files else None
            
            # Verify files exist
            if not os.path.exists(reference_file) or not os.path.exists(current_file):
                return None, None, None
            
            return reference_file, current_file, model_file
            
        except Exception as e:
            logger.error(f"Error finding files for analysis: {str(e)}")
            return None, None, None

# Initialize drift detector
drift_detector = DataDriftDetector()

class GenAIAssistant:
    """Gen AI Assistant for enhanced AutoML decisions"""
    
    def __init__(self, api_key: str, base_url: str):
        self.api_key = api_key
        self.base_url = base_url
        self.enabled = api_key and api_key != 'demo-key'
    
    def analyze_dataset_with_genai(self, df: pd.DataFrame, target_col: str) -> dict:
        """Use Gen AI to analyze dataset and provide insights"""
        try:
            if not self.enabled:
                return self._get_fallback_analysis(df, target_col)
                
            return self._get_smart_analysis(df, target_col)
            
        except Exception as e:
            logger.warning(f"Gen AI analysis failed: {str(e)}")
            return self._get_fallback_analysis(df, target_col)
    
    def explain_model_with_genai(self, model_results: dict, problem_type: str) -> str:
        """Gen AI explanation of model performance"""
        try:
            if not self.enabled:
                return self._get_smart_explanation(model_results, problem_type)
                
            return self._get_smart_explanation(model_results, problem_type)
            
        except Exception as e:
            return "AI analysis completed. Model selected based on performance metrics."

    def _get_smart_analysis(self, df: pd.DataFrame, target_col: str) -> dict:
        """Smart analysis without external API"""
        unique_vals = df[target_col].nunique()
        n_samples, n_features = df.shape
        
        if unique_vals < 20 or df[target_col].dtype == 'object':
            problem_type = 'classification'
            models = ['Random Forest', 'Gradient Boosting', 'Logistic Regression']
        else:
            problem_type = 'regression'
            models = ['Random Forest', 'Gradient Boosting', 'Linear Regression']
        
        missing_ratio = df.isnull().sum().sum() / (n_samples * n_features)
        
        issues = []
        if missing_ratio > 0.1:
            issues.append('High missing values detected')
        if n_features > n_samples:
            issues.append('High dimensional data - consider feature selection')
        if n_samples < 1000:
            issues.append('Small dataset - simple models recommended')
            
        return {
            'problem_type': problem_type,
            'data_quality_issues': issues if issues else ['Dataset looks good for ML'],
            'preprocessing_recommendations': [
                'Handle missing values with median/mode imputation',
                'Scale numerical features',
                'Encode categorical variables'
            ],
            'feature_suggestions': [
                'Check for feature correlations',
                'Consider polynomial features for non-linear relationships',
                'Remove low-variance features'
            ],
            'model_recommendations': models,
            'expected_performance': f'Expected {problem_type} performance: Good with {n_samples} samples and {n_features} features'
        }
    
    def _get_smart_explanation(self, model_results: dict, problem_type: str) -> str:
        """Smart model explanation"""
        best_model = model_results.get('best_model', 'Unknown')
        metrics = model_results.get('metrics', {})
        
        if problem_type == 'classification':
            accuracy = metrics.get('accuracy', 0)
            explanation = f"The {best_model} model was selected as the best performer with {accuracy*100:.1f}% accuracy. "
            
            if 'random_forest' in best_model.lower():
                explanation += "Random Forest provides good balance between accuracy and interpretability, handling mixed data types well."
            elif 'gradient_boosting' in best_model.lower():
                explanation += "Gradient Boosting excels at capturing complex patterns and often provides superior predictive performance."
            elif 'logistic' in best_model.lower():
                explanation += "Logistic Regression offers excellent interpretability and works well for linear relationships."
                
        else:
            r2_score = metrics.get('r2_score', 0)
            explanation = f"The {best_model} model achieved an R² score of {r2_score:.3f}. "
            
            if r2_score > 0.8:
                explanation += "This indicates excellent predictive performance."
            elif r2_score > 0.6:
                explanation += "This shows good predictive performance."
            else:
                explanation += "Consider feature engineering or more complex models for better performance."
        
        return explanation
    
    def _get_fallback_analysis(self, df: pd.DataFrame, target_col: str) -> dict:
        """Fallback analysis when Gen AI is unavailable"""
        unique_vals = df[target_col].nunique()
        return {
            'problem_type': 'classification' if unique_vals < 20 or df[target_col].dtype == 'object' else 'regression',
            'data_quality_issues': ['Basic analysis performed'],
            'preprocessing_recommendations': ['Handle missing values', 'Scale features'],
            'feature_suggestions': ['Create interaction terms', 'Generate polynomial features'],
            'model_recommendations': ['Random Forest', 'Gradient Boosting', 'Logistic Regression'],
            'expected_performance': 'Good performance expected with proper preprocessing'
        }

class DeploymentManager:
    """Manage model deployments and monitoring"""
    
    def __init__(self):
        self.deployments = {}
        self.monitoring_data = {}
    
    def deploy_model(self, pipeline_id: str, model_path: str, model_info: dict) -> dict:
        """Deploy a model for monitoring"""
        deployment_id = f"deployment_{pipeline_id}_{int(time.time())}"
        
        deployment_info = {
            'deployment_id': deployment_id,
            'pipeline_id': pipeline_id,
            'model_path': model_path,
            'model_info': model_info,
            'status': 'deployed',
            'deployed_at': datetime.utcnow().isoformat(),
            'monitoring_enabled': True,
            'performance_metrics': [],
            'predictions_count': 0,
            'last_prediction': None,
            'health_status': 'healthy'
        }
        
        self.deployments[deployment_id] = deployment_info
        self.monitoring_data[deployment_id] = []
        
        return deployment_info
    
    def log_prediction(self, deployment_id: str, prediction_data: dict):
        """Log prediction for monitoring"""
        if deployment_id not in self.monitoring_data:
            self.monitoring_data[deployment_id] = []
        
        prediction_record = {
            'timestamp': datetime.utcnow().isoformat(),
            'prediction': prediction_data.get('prediction'),
            'confidence': prediction_data.get('confidence'),
            'input_data': prediction_data.get('input_data'),
            'actual_outcome': prediction_data.get('actual_outcome')
        }
        
        self.monitoring_data[deployment_id].append(prediction_record)
        
        # Update deployment stats
        if deployment_id in self.deployments:
            self.deployments[deployment_id]['predictions_count'] += 1
            self.deployments[deployment_id]['last_prediction'] = datetime.utcnow().isoformat()
    
    def get_deployment_stats(self, deployment_id: str) -> dict:
        """Get deployment statistics"""
        if deployment_id not in self.deployments:
            return None
        
        deployment = self.deployments[deployment_id]
        predictions = self.monitoring_data.get(deployment_id, [])
        
        # Calculate basic stats
        if predictions:
            confidences = [p['confidence'] for p in predictions if p.get('confidence') is not None]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        else:
            avg_confidence = 0
        
        return {
            'deployment_id': deployment_id,
            'status': deployment['status'],
            'predictions_count': deployment['predictions_count'],
            'deployed_at': deployment['deployed_at'],
            'last_prediction': deployment['last_prediction'],
            'average_confidence': round(avg_confidence, 3),
            'monitoring_enabled': deployment['monitoring_enabled'],
            'health_status': deployment.get('health_status', 'healthy')
        }

class ReportGenerator:
    """Generate comprehensive reports"""
    
    def generate_pipeline_report(self, pipeline_results: dict) -> dict:
        """Generate a comprehensive pipeline report"""
        report = {
            'report_id': f"report_{int(time.time())}",
            'generated_at': datetime.utcnow().isoformat(),
            'pipeline_summary': {
                'pipeline_id': pipeline_results.get('pipeline_id'),
                'status': pipeline_results.get('status'),
                'problem_type': pipeline_results.get('problem_type'),
                'best_model': pipeline_results.get('best_model'),
                'genai_explanation': pipeline_results.get('genai_explanation')
            },
            'model_performance': pipeline_results.get('model_metrics', {}),
            'dataset_info': pipeline_results.get('dataset_info', {}),
            'all_models_comparison': pipeline_results.get('all_models_results', {}),
            'recommendations': self._generate_recommendations(pipeline_results)
        }
        
        return report
    
    def _generate_recommendations(self, pipeline_results: dict) -> list:
        """Generate recommendations based on pipeline results"""
        recommendations = []
        metrics = pipeline_results.get('model_metrics', {})
        problem_type = pipeline_results.get('problem_type')
        
        if problem_type == 'classification':
            accuracy = metrics.get('accuracy', 0)
            if accuracy < 0.7:
                recommendations.append("Consider feature engineering to improve model performance")
                recommendations.append("Try ensemble methods or neural networks")
            else:
                recommendations.append("Model performance is good - ready for production")
        
        recommendations.append("Monitor model performance regularly in production")
        recommendations.append("Set up alerting for performance degradation")
        
        return recommendations

# Enhanced AutoML Engine with Gen AI
class AdvancedAutoMLEngine:
    def __init__(self, gen_ai_api_key: str = None, gen_ai_base_url: str = None):
        self.gen_ai = GenAIAssistant(gen_ai_api_key or 'demo-key', gen_ai_base_url or '')
        self.deployment_manager = DeploymentManager()
        self.report_generator = ReportGenerator()
            
        self.models = {
            'classification': {
                'random_forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
                'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
                'gradient_boosting': GradientBoostingClassifier(random_state=42),
                'decision_tree': DecisionTreeClassifier(random_state=42),
                'svm': SVC(probability=True, random_state=42),
                'knn': KNeighborsClassifier(),
                'naive_bayes': GaussianNB()
            },
            'regression': {
                'random_forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
                'linear_regression': LinearRegression(),
                'gradient_boosting': GradientBoostingRegressor(random_state=42),
                'decision_tree': DecisionTreeRegressor(random_state=42),
                'svm': SVR(),
                'knn': KNeighborsRegressor()
            }
        }
    
    def detect_problem_type(self, target_column):
        """Auto-detect if classification or regression"""
        unique_values = target_column.nunique()
        if unique_values < 20 or target_column.dtype == 'object':
            return 'classification'
        else:
            return 'regression'
    
    def advanced_preprocessing(self, data, target_col):
        """Advanced preprocessing with automatic feature engineering"""
        try:
            df = data.copy()
            X = df.drop(columns=[target_col])
            y = df[target_col]
            
            # Gen AI analysis if available
            genai_insights = {}
            if self.gen_ai:
                try:
                    genai_insights = self.gen_ai.analyze_dataset_with_genai(df, target_col)
                    problem_type = genai_insights.get('problem_type', self.detect_problem_type(y))
                except:
                    problem_type = self.detect_problem_type(y)
            else:
                problem_type = self.detect_problem_type(y)
            
            # Handle missing values
            numeric_imputer = SimpleImputer(strategy='median')
            categorical_imputer = SimpleImputer(strategy='most_frequent')
            
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            categorical_cols = X.select_dtypes(include=['object']).columns
            
            if len(numeric_cols) > 0:
                X[numeric_cols] = numeric_imputer.fit_transform(X[numeric_cols])
            if len(categorical_cols) > 0:
                X[categorical_cols] = categorical_imputer.fit_transform(X[categorical_cols])
            
            # Encode categorical variables
            label_encoders = {}
            for col in categorical_cols:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                label_encoders[col] = le
            
            # Encode target for classification
            target_encoder = None
            if problem_type == 'classification' and y.dtype == 'object':
                target_encoder = LabelEncoder()
                y = target_encoder.fit_transform(y)
            
            # Feature scaling
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            return X_scaled, y, {
                'problem_type': problem_type,
                'scaler': scaler,
                'label_encoders': label_encoders,
                'target_encoder': target_encoder,
                'genai_insights': genai_insights
            }
            
        except Exception as e:
            raise Exception(f"Preprocessing failed: {str(e)}")
    
    def intelligent_model_selection(self, X, y, problem_type, genai_insights=None):
        """AI-powered model selection"""
        n_samples, n_features = X.shape
        
        if genai_insights and 'model_recommendations' in genai_insights:
            recommended = genai_insights['model_recommendations']
            available = list(self.models[problem_type].keys())
            selected = [model.lower().replace(' ', '_') for model in recommended if model.lower().replace(' ', '_') in available]
            if selected:
                return selected[:4]
        
        # Fallback selection
        if problem_type == 'classification':
            if n_samples < 1000:
                return ['logistic_regression', 'decision_tree', 'naive_bayes']
            elif n_samples > 10000 and n_features > 50:
                return ['random_forest', 'gradient_boosting', 'svm']
            else:
                return ['random_forest', 'gradient_boosting', 'logistic_regression']
        else:
            if n_samples < 1000:
                return ['linear_regression', 'decision_tree', 'knn']
            else:
                return ['random_forest', 'gradient_boosting', 'linear_regression']
    
    def train_and_evaluate_models(self, X, y, problem_type, selected_models):
        """Train multiple models and evaluate them"""
        results = {}
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        for model_name in selected_models:
            try:
                model = self.models[problem_type][model_name]
                start_time = time.time()
                model.fit(X_train, y_train)
                training_time = time.time() - start_time
                
                y_pred = model.predict(X_test)
                
                if problem_type == 'classification':
                    accuracy = accuracy_score(y_test, y_pred)
                    f1 = f1_score(y_test, y_pred, average='weighted')
                    precision = precision_score(y_test, y_pred, average='weighted')
                    recall = recall_score(y_test, y_pred, average='weighted')
                    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
                    
                    results[model_name] = {
                        'model': model,
                        'accuracy': accuracy,
                        'f1_score': f1,
                        'precision': precision,
                        'recall': recall,
                        'cv_score': cv_scores.mean(),
                        'training_time': training_time
                    }
                else:
                    mse = mean_squared_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
                    
                    results[model_name] = {
                        'model': model,
                        'mse': mse,
                        'r2_score': r2,
                        'cv_score': cv_scores.mean(),
                        'training_time': training_time
                    }
                    
            except Exception as e:
                logger.warning(f"Model {model_name} failed: {str(e)}")
                continue
        
        return results
    
    def select_best_model(self, results, problem_type):
        """Select the best model based on evaluation metrics"""
        if not results:
            return None, None, ""
            
        best_model = None
        best_score = -1
        
        for model_name, metrics in results.items():
            if problem_type == 'classification':
                score = (metrics['accuracy'] * 0.3 + metrics['f1_score'] * 0.3 + metrics['cv_score'] * 0.4)
            else:
                score = metrics['r2_score'] * 0.6 + metrics['cv_score'] * 0.4
            
            if score > best_score:
                best_score = score
                best_model = model_name
        
        # Gen AI explanation
        genai_explanation = ""
        if self.gen_ai and best_model:
            try:
                genai_explanation = self.gen_ai.explain_model_with_genai({
                    'best_model': best_model,
                    'metrics': results[best_model],
                    'all_models': list(results.keys())
                }, problem_type)
            except:
                genai_explanation = "Model selected based on cross-validation performance."
        
        return best_model, results[best_model] if best_model else None, genai_explanation

# Global AutoML engine
automl_engine = AdvancedAutoMLEngine(
    app.config.get('GEN_AI_API_KEY'),
    app.config.get('GEN_AI_BASE_URL')
)

def execute_advanced_automl_pipeline(pipeline_id, dataset_path, user_id):
    """Execute the complete AutoML pipeline in background"""
    try:
        # Update pipeline status
        advanced_pipeline_status[pipeline_id] = {
            'status': 'running',
            'progress': 10,
            'current_step': 'Loading and analyzing data',
            'steps': [
                'Data loading and analysis',
                'Data preprocessing',
                'Feature engineering',
                'Model selection',
                'Model training',
                'Model evaluation',
                'Final model selection'
            ],
            'start_time': datetime.utcnow().isoformat(),
            'gen_ai_enhanced': automl_engine.gen_ai.enabled
        }
        
        # Load dataset
        try:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], dataset_path)
            if os.path.exists(file_path):
                if file_path.endswith('.csv'):
                    df = pd.read_csv(file_path)
                elif file_path.endswith(('.xlsx', '.xls')):
                    df = pd.read_excel(file_path)
                else:
                    # Try to read anyway
                    try:
                        df = pd.read_csv(file_path)
                    except:
                        df = pd.read_excel(file_path)
            else:
                # Use sample data if file not found
                raise Exception("File not found, using sample data")
        except Exception as e:
            print(f"File loading failed, using sample dataset: {str(e)}")
            # Use a reliable sample dataset
            from sklearn.datasets import load_iris, load_diabetes
            problem_type = advanced_pipeline_status[pipeline_id].get('problem_type', 'classification')
            
            if problem_type == 'regression':
                dataset = load_diabetes()
                df = pd.DataFrame(data=dataset.data, columns=dataset.feature_names)
                df['target'] = dataset.target
            else:
                dataset = load_iris()
                df = pd.DataFrame(data=dataset.data, columns=dataset.feature_names)
                df['target'] = dataset.target
        
        print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        
        advanced_pipeline_status[pipeline_id].update({
            'progress': 30,
            'current_step': 'Data preprocessing',
            'dataset_info': {
                'rows': df.shape[0],
                'columns': df.shape[1],
                'features': list(df.columns)
            }
        })
        
        # Preprocessing
        try:
            target_col = df.columns[-1]  # Use last column as target
            X_processed, y, preprocessing_info = automl_engine.advanced_preprocessing(df, target_col)
            print("Preprocessing completed successfully")
        except Exception as e:
            print(f"Preprocessing failed: {str(e)}")
            # Fallback: use simple preprocessing
            from sklearn.preprocessing import StandardScaler, LabelEncoder
            from sklearn.impute import SimpleImputer
            
            df_clean = df.dropna()
            target_col = df_clean.columns[-1]
            X = df_clean.drop(columns=[target_col])
            y = df_clean[target_col]
            
            # Simple preprocessing
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                imputer = SimpleImputer(strategy='median')
                X[numeric_cols] = imputer.fit_transform(X[numeric_cols])
                scaler = StandardScaler()
                X_processed = scaler.fit_transform(X[numeric_cols])
            else:
                X_processed = X.values
                
            # Encode target if needed
            if y.dtype == 'object':
                le = LabelEncoder()
                y = le.fit_transform(y)
                
            preprocessing_info = {
                'problem_type': 'classification' if len(np.unique(y)) < 20 else 'regression',
                'scaler': scaler if 'scaler' in locals() else None,
                'label_encoders': {},
                'target_encoder': le if 'le' in locals() else None,
                'genai_insights': {}
            }
        
        advanced_pipeline_status[pipeline_id].update({
            'progress': 50,
            'current_step': 'AI model selection',
            'problem_type': preprocessing_info['problem_type']
        })
        
        # Model selection
        problem_type = preprocessing_info['problem_type']
        selected_models = automl_engine.intelligent_model_selection(
            X_processed, y, problem_type, preprocessing_info.get('genai_insights')
        )
        
        print(f"Selected models: {selected_models}")
        
        advanced_pipeline_status[pipeline_id].update({
            'progress': 70,
            'current_step': 'Model training',
            'selected_models': selected_models
        })
        
        # Train models
        try:
            results = automl_engine.train_and_evaluate_models(X_processed, y, problem_type, selected_models)
            print(f"Models trained: {list(results.keys())}")
        except Exception as e:
            print(f"Model training failed: {str(e)}")
            # Fallback: train just one simple model
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import accuracy_score, r2_score
            
            X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
            
            if problem_type == 'classification':
                model = RandomForestClassifier(n_estimators=50, random_state=42)
            else:
                model = RandomForestRegressor(n_estimators=50, random_state=42)
                
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            if problem_type == 'classification':
                score = accuracy_score(y_test, y_pred)
                results = {'random_forest': {'model': model, 'accuracy': score, 'training_time': 1.0}}
            else:
                score = r2_score(y_test, y_pred)
                results = {'random_forest': {'model': model, 'r2_score': score, 'training_time': 1.0}}
        
        advanced_pipeline_status[pipeline_id].update({
            'progress': 90,
            'current_step': 'Model evaluation'
        })
        
        # Select best model
        best_model_name, best_model_metrics, genai_explanation = automl_engine.select_best_model(results, problem_type)
        
        print(f"Best model: {best_model_name}")
        
        # Save model
        models_dir = 'models'
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, f"{pipeline_id}_best_model.pkl")
        
        if best_model_name and best_model_name in results:
            joblib.dump(results[best_model_name]['model'], model_path)
            print(f"Model saved to: {model_path}")
        
        # Final results
        advanced_pipeline_status[pipeline_id].update({
            'status': 'completed',
            'progress': 100,
            'current_step': 'Pipeline completed',
            'best_model': best_model_name,
            'model_metrics': best_model_metrics,
            'all_models_results': results,
            'problem_type': problem_type,
            'genai_explanation': genai_explanation,
            'model_path': model_path,
            'end_time': datetime.utcnow().isoformat()
        })
        
        print(f"Pipeline {pipeline_id} completed successfully!")
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        error_msg = f"Pipeline failed: {str(e)}"
        print(error_msg)
        advanced_pipeline_status[pipeline_id].update({
            'status': 'failed',
            'error': error_msg,
            'end_time': datetime.utcnow().isoformat()
        })

def allowed_file(filename, file_type):
    """Check if file extension is allowed"""
    if '.' not in filename:
        return False
    
    ext = filename.rsplit('.', 1)[1].lower()
    
    if file_type == 'dataset':
        return ext in app.config['ALLOWED_DATASET_EXTENSIONS']
    elif file_type == 'model':
        return ext in app.config['ALLOWED_MODEL_EXTENSIONS']
    return False

def get_file_info(filepath):
    """Get file information including size and type"""
    try:
        file_stats = os.stat(filepath)
        size_bytes = file_stats.st_size
        size_mb = round(size_bytes / (1024 * 1024), 2)
        
        return {
            'size_bytes': size_bytes,
            'size_mb': size_mb,
            'size_display': f"{size_mb} MB",
            'created_at': datetime.fromtimestamp(file_stats.st_ctime).isoformat(),
            'modified_at': datetime.fromtimestamp(file_stats.st_mtime).isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting file info: {str(e)}")
        return None

# ============================================================================
# DATA DRIFT ENDPOINTS
# ============================================================================

# ============================================================================
# FAIRNESS ANALYSIS ENDPOINTS
# ============================================================================
# ============================================================================
# EXPLAINABILITY ENDPOINTS
# ============================================================================

@app.route('/api/v1/explainability/shap', methods=['POST'])
def analyze_shap():
    """Perform SHAP analysis"""
    try:
        data = request.get_json()
        
        model_path = data.get('model_path')
        dataset_path = data.get('dataset_path')
        target_column = data.get('target_column')
        
        if not model_path or not dataset_path or not target_column:
            return jsonify({'error': 'Model path, dataset path, and target column are required'}), 400
        
        # Verify files exist
        if not os.path.exists(model_path):
            return jsonify({'error': f'Model file not found: {model_path}'}), 404
        
        if not os.path.exists(dataset_path):
            return jsonify({'error': f'Dataset file not found: {dataset_path}'}), 404
        
        # Perform SHAP analysis
        result = explainability_analyzer.analyze_shap(model_path, dataset_path, target_column)
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"SHAP analysis endpoint error: {str(e)}")
        return jsonify({'error': f'SHAP analysis failed: {str(e)}'}), 500

@app.route('/api/v1/explainability/lime', methods=['POST'])
def analyze_lime():
    """Perform LIME analysis"""
    try:
        data = request.get_json()
        
        model_path = data.get('model_path')
        dataset_path = data.get('dataset_path')
        target_column = data.get('target_column')
        instance_index = data.get('instance_index', 0)
        
        if not model_path or not dataset_path or not target_column:
            return jsonify({'error': 'Model path, dataset path, and target column are required'}), 400
        
        # Verify files exist
        if not os.path.exists(model_path):
            return jsonify({'error': f'Model file not found: {model_path}'}), 404
        
        if not os.path.exists(dataset_path):
            return jsonify({'error': f'Dataset file not found: {dataset_path}'}), 404
        
        # Perform LIME analysis
        result = explainability_analyzer.analyze_lime(model_path, dataset_path, target_column, instance_index)
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"LIME analysis endpoint error: {str(e)}")
        return jsonify({'error': f'LIME analysis failed: {str(e)}'}), 500

@app.route('/api/v1/explainability/compare', methods=['POST'])
def compare_explanations():
    """Compare SHAP and LIME explanations"""
    try:
        data = request.get_json()
        
        model_path = data.get('model_path')
        dataset_path = data.get('dataset_path')
        target_column = data.get('target_column')
        
        if not model_path or not dataset_path or not target_column:
            return jsonify({'error': 'Model path, dataset path, and target column are required'}), 400
        
        # Verify files exist
        if not os.path.exists(model_path):
            return jsonify({'error': f'Model file not found: {model_path}'}), 404
        
        if not os.path.exists(dataset_path):
            return jsonify({'error': f'Dataset file not found: {dataset_path}'}), 404
        
        # Perform comparison
        result = explainability_analyzer.compare_explanations(model_path, dataset_path, target_column)
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Explanation comparison endpoint error: {str(e)}")
        return jsonify({'error': f'Explanation comparison failed: {str(e)}'}), 500
    
@app.route('/api/v1/fairness/analyze', methods=['POST'])
def analyze_fairness_endpoint():
    """Manual fairness analysis"""
    try:
        data = request.get_json()
        
        dataset_path = data.get('dataset_path')
        model_path = data.get('model_path')
        sensitive_features = data.get('sensitive_features', [])
        target_column = data.get('target_column')
        privileged_groups = data.get('privileged_groups', {})
        
        if not dataset_path or not model_path or not sensitive_features or not target_column:
            return jsonify({'error': 'Dataset path, model path, sensitive features, and target column are required'}), 400
        
        # Verify files exist
        if not os.path.exists(dataset_path):
            return jsonify({'error': f'Dataset file not found: {dataset_path}'}), 404
        
        if not os.path.exists(model_path):
            return jsonify({'error': f'Model file not found: {model_path}'}), 404
        
        # Perform analysis
        analysis_result = fairness_analyzer.analyze_fairness(
            dataset_path, model_path, sensitive_features, target_column, privileged_groups
        )
        
        # Save analysis
        fairness_analyzer.save_analysis(analysis_result)
        
        return jsonify({
            'success': True,
            'message': 'Fairness analysis completed successfully',
            **analysis_result
        })
        
    except Exception as e:
        logger.error(f"Fairness analysis endpoint error: {str(e)}")
        return jsonify({'error': f'Fairness analysis failed: {str(e)}'}), 500

@app.route('/api/v1/fairness/auto-analyze', methods=['POST'])
def auto_analyze_fairness():
    """Automatic fairness analysis using latest files"""
    try:
        # Find latest files for analysis
        dataset_file, model_file = fairness_analyzer.find_files_for_fairness_analysis()
        
        if not dataset_file or not model_file:
            return jsonify({
                'success': True,
                'message': 'No suitable files found for auto-analysis (need both dataset and model)',
                'analysis_performed': False
            })
        
        # For auto-analysis, we need to detect sensitive features and target column
        df = fairness_analyzer.load_dataset(dataset_file)
        if df is None:
            return jsonify({'error': 'Could not load dataset for auto-analysis'}), 400
        
        # Auto-detect potential sensitive features (categorical columns with few unique values)
        sensitive_features = []
        for col in df.columns:
            if df[col].dtype == 'object' or df[col].nunique() <= 10:
                sensitive_features.append(col)
        
        # Use last column as target (common convention)
        target_column = df.columns[-1]
        
        # Auto-detect privileged groups (most frequent value)
        privileged_groups = {}
        for feature in sensitive_features[:3]:  # Limit to 3 features for auto-analysis
            value_counts = df[feature].value_counts()
            if len(value_counts) > 0:
                privileged_groups[feature] = {'privileged': value_counts.index[0]}
        
        if not sensitive_features:
            return jsonify({
                'success': True,
                'message': 'No suitable sensitive features found for auto-analysis',
                'analysis_performed': False
            })
        
        # Check if we recently analyzed these files
        history = fairness_analyzer.load_fairness_history()
        recent_analysis = None
        
        if history:
            latest = history[0]
            time_diff = datetime.utcnow() - datetime.fromisoformat(latest['timestamp'].replace('Z', '+00:00'))
            if (latest['dataset_path'] == dataset_file and 
                latest['model_path'] == model_file and 
                time_diff.total_seconds() < app.config['AUTO_FAIRNESS_INTERVAL']):
                recent_analysis = latest
        
        if recent_analysis:
            # Load full analysis result
            analysis_file = os.path.join(
                app.config['FAIRNESS_ANALYSES_FOLDER'], 
                f"{recent_analysis['analysis_id']}.json"
            )
            
            if os.path.exists(analysis_file):
                with open(analysis_file, 'r') as f:
                    analysis_result = json.load(f)
                
                return jsonify({
                    'success': True,
                    'message': 'Using recent analysis results',
                    'analysis_performed': False,
                    'analysis': analysis_result
                })
        
        # Perform new analysis
        analysis_result = fairness_analyzer.analyze_fairness(
            dataset_file, model_file, sensitive_features[:3], target_column, privileged_groups
        )
        fairness_analyzer.save_analysis(analysis_result)
        
        return jsonify({
            'success': True,
            'message': 'Auto-analysis completed successfully',
            'analysis_performed': True,
            'analysis': analysis_result
        })
        
    except Exception as e:
        logger.error(f"Auto-analysis error: {str(e)}")
        return jsonify({'error': f'Auto-analysis failed: {str(e)}'}), 500

@app.route('/api/v1/fairness/latest', methods=['GET'])
def get_latest_fairness_analysis():
    """Get the latest fairness analysis results"""
    try:
        history = fairness_analyzer.load_fairness_history()
        
        if not history:
            return jsonify({
                'success': True,
                'analysis': None,
                'message': 'No fairness analyses available'
            })
        
        latest_analysis_id = history[0]['analysis_id']
        analysis_file = os.path.join(app.config['FAIRNESS_ANALYSES_FOLDER'], f"{latest_analysis_id}.json")
        
        if os.path.exists(analysis_file):
            with open(analysis_file, 'r') as f:
                analysis_result = json.load(f)
            
            return jsonify({
                'success': True,
                'analysis': analysis_result
            })
        else:
            return jsonify({
                'success': True,
                'analysis': None,
                'message': 'Analysis file not found'
            })
            
    except Exception as e:
        logger.error(f"Error getting latest analysis: {str(e)}")
        return jsonify({'error': f'Failed to get latest analysis: {str(e)}'}), 500

@app.route('/api/v1/fairness/history', methods=['GET'])
def get_fairness_history_endpoint():
    """Get fairness analysis history"""
    try:
        history = fairness_analyzer.load_fairness_history()
        
        return jsonify({
            'success': True,
            'history': history,
            'total_analyses': len(history)
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get history: {str(e)}'}), 500

@app.route('/api/v1/fairness/automated/history', methods=['GET'])
def get_automated_fairness_history():
    """Get automated fairness analysis history for the frontend"""
    try:
        history = fairness_analyzer.load_fairness_history()
        
        # Format for frontend
        automated_analyses = []
        for analysis in history[:10]:  # Last 10 analyses
            automated_analyses.append({
                'analysis_id': analysis['analysis_id'],
                'timestamp': analysis['timestamp'],
                'dataset_file': os.path.basename(analysis['dataset_path']),
                'model_file': os.path.basename(analysis['model_path']),
                'sensitive_features': analysis['sensitive_features'],
                'overall_fairness_score': analysis['overall_fairness_score'],
                'overall_status': analysis['overall_status']
            })
        
        return jsonify({
            'success': True,
            'automated_analyses': automated_analyses
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get automated history: {str(e)}'}), 500

@app.route('/api/v1/fairness/analysis/<string:analysis_id>', methods=['GET'])
def get_fairness_analysis(analysis_id):
    """Get specific fairness analysis by ID"""
    try:
        analysis_file = os.path.join(app.config['FAIRNESS_ANALYSES_FOLDER'], f"{analysis_id}.json")
        
        if not os.path.exists(analysis_file):
            return jsonify({'error': 'Analysis not found'}), 404
        
        with open(analysis_file, 'r') as f:
            analysis_result = json.load(f)
        
        return jsonify({
            'success': True,
            'analysis': analysis_result
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get analysis: {str(e)}'}), 500

@app.route('/api/v1/fairness/report/<string:analysis_id>', methods=['GET'])
def download_fairness_report(analysis_id):
    """Download fairness analysis report"""
    try:
        analysis_file = os.path.join(app.config['FAIRNESS_ANALYSES_FOLDER'], f"{analysis_id}.json")
        
        if not os.path.exists(analysis_file):
            return jsonify({'error': 'Analysis not found'}), 404
        
        return send_file(
            analysis_file,
            as_attachment=True,
            download_name=f"fairness_report_{analysis_id}.json",
            mimetype='application/json'
        )
        
    except Exception as e:
        return jsonify({'error': f'Failed to download report: {str(e)}'}), 500

@app.route('/api/v1/fairness/files/list', methods=['GET'])
def list_files_for_fairness():
    """List files available for fairness analysis"""
    try:
        files_db_path = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'files.json')
        
        if not os.path.exists(files_db_path):
            return jsonify({'files': []})
        
        with open(files_db_path, 'r') as f:
            files_data = json.load(f)
        
        # Format files for frontend
        formatted_files = []
        for file_record in files_data:
            # Check if file still exists
            file_exists = os.path.exists(file_record.get('filepath', ''))
            
            formatted_files.append({
                'name': file_record.get('original_filename', file_record.get('name', '')),
                'type': file_record.get('type', 'dataset'),
                'size': file_record.get('size_bytes', 0),
                'uploaded_at': file_record.get('uploadedAt', ''),
                'path': file_record.get('filepath', ''),
                'analysis_status': 'analyzed' if file_exists else 'missing',
                'last_analyzed': file_record.get('last_analyzed', '')
            })
        
        return jsonify({
            'success': True,
            'files': formatted_files
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to list files: {str(e)}'}), 500

@app.route('/api/v1/fairness/config', methods=['GET'])
def get_fairness_config():
    """Get fairness analysis configuration"""
    try:
        config = {
            'fairness_threshold': fairness_analyzer.fairness_threshold,
            'warning_threshold': fairness_analyzer.warning_threshold,
            'auto_analysis_interval': app.config['AUTO_FAIRNESS_INTERVAL'],
            'history_limit': fairness_analyzer.history_limit
        }
        
        return jsonify({
            'success': True,
            'config': config
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get config: {str(e)}'}), 500


@app.route('/api/v1/data-drift/analyze', methods=['POST'])
def analyze_data_drift_endpoint():
    """Manual data drift analysis"""
    try:
        data = request.get_json()
        
        reference_file = data.get('reference_file')
        current_file = data.get('current_file')
        model_file = data.get('model_file')
        
        if not reference_file or not current_file:
            return jsonify({'error': 'Reference and current files are required'}), 400
        
        # Verify files exist
        if not os.path.exists(reference_file):
            return jsonify({'error': f'Reference file not found: {reference_file}'}), 404
        
        if not os.path.exists(current_file):
            return jsonify({'error': f'Current file not found: {current_file}'}), 404
        
        if model_file and not os.path.exists(model_file):
            return jsonify({'error': f'Model file not found: {model_file}'}), 404
        
        # Perform analysis
        analysis_result = drift_detector.analyze_data_drift(reference_file, current_file, model_file)
        
        # Save analysis
        drift_detector.save_analysis(analysis_result)
        
        return jsonify({
            'success': True,
            'message': 'Drift analysis completed successfully',
            **analysis_result
        })
        
    except Exception as e:
        logger.error(f"Drift analysis endpoint error: {str(e)}")
        return jsonify({'error': f'Drift analysis failed: {str(e)}'}), 500

@app.route('/api/v1/data-drift/auto-analyze', methods=['POST'])
def auto_analyze_data_drift():
    """Automatic data drift analysis using latest files"""
    try:
        # Find latest files for analysis
        reference_file, current_file, model_file = drift_detector.find_latest_files_for_analysis()
        
        if not reference_file or not current_file:
            return jsonify({
                'success': True,
                'message': 'No suitable files found for auto-analysis (need at least 2 datasets)',
                'analysis_performed': False
            })
        
        # Check if we recently analyzed these files
        history = drift_detector.load_drift_history()
        recent_analysis = None
        
        if history:
            latest = history[0]
            time_diff = datetime.utcnow() - datetime.fromisoformat(latest['timestamp'].replace('Z', '+00:00'))
            if (latest['reference_file'] == reference_file and 
                latest['current_file'] == current_file and 
                time_diff.total_seconds() < app.config['AUTO_ANALYSIS_INTERVAL']):
                recent_analysis = latest
        
        if recent_analysis:
            # Load full analysis result
            analysis_file = os.path.join(
                app.config['DRIFT_ANALYSES_FOLDER'], 
                f"{recent_analysis['analysis_id']}.json"
            )
            
            if os.path.exists(analysis_file):
                with open(analysis_file, 'r') as f:
                    analysis_result = json.load(f)
                
                return jsonify({
                    'success': True,
                    'message': 'Using recent analysis results',
                    'analysis_performed': False,
                    'analysis': analysis_result
                })
        
        # Perform new analysis
        analysis_result = drift_detector.analyze_data_drift(reference_file, current_file, model_file)
        drift_detector.save_analysis(analysis_result)
        
        return jsonify({
            'success': True,
            'message': 'Auto-analysis completed successfully',
            'analysis_performed': True,
            'analysis': analysis_result
        })
        
    except Exception as e:
        logger.error(f"Auto-analysis error: {str(e)}")
        return jsonify({'error': f'Auto-analysis failed: {str(e)}'}), 500

@app.route('/api/v1/data-drift/latest', methods=['GET'])
def get_latest_drift_analysis():
    """Get the latest drift analysis results"""
    try:
        history = drift_detector.load_drift_history()
        
        if not history:
            return jsonify({
                'success': True,
                'analysis': None,
                'message': 'No drift analyses available'
            })
        
        latest_analysis_id = history[0]['analysis_id']
        analysis_file = os.path.join(app.config['DRIFT_ANALYSES_FOLDER'], f"{latest_analysis_id}.json")
        
        if os.path.exists(analysis_file):
            with open(analysis_file, 'r') as f:
                analysis_result = json.load(f)
            
            return jsonify({
                'success': True,
                'analysis': analysis_result
            })
        else:
            return jsonify({
                'success': True,
                'analysis': None,
                'message': 'Analysis file not found'
            })
            
    except Exception as e:
        logger.error(f"Error getting latest analysis: {str(e)}")
        return jsonify({'error': f'Failed to get latest analysis: {str(e)}'}), 500

@app.route('/api/v1/data-drift/history', methods=['GET'])
def get_drift_history():
    """Get drift analysis history"""
    try:
        history = drift_detector.load_drift_history()
        
        return jsonify({
            'success': True,
            'history': history,
            'total_analyses': len(history)
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get history: {str(e)}'}), 500

@app.route('/api/v1/data-drift/automated/history', methods=['GET'])
def get_automated_drift_history():
    """Get automated drift analysis history for the frontend"""
    try:
        history = drift_detector.load_drift_history()
        
        # Format for frontend
        automated_analyses = []
        for analysis in history[:10]:  # Last 10 analyses
            automated_analyses.append({
                'analysis_id': analysis['analysis_id'],
                'timestamp': analysis['timestamp'],
                'reference_file': os.path.basename(analysis['reference_file']),
                'current_file': os.path.basename(analysis['current_file']),
                'model_file': os.path.basename(analysis['model_file']) if analysis.get('model_file') else None,
                'overall_psi': analysis['overall_psi'],
                'overall_status': analysis['overall_status']
            })
        
        return jsonify({
            'success': True,
            'automated_analyses': automated_analyses
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get automated history: {str(e)}'}), 500

@app.route('/api/v1/data-drift/analysis/<string:analysis_id>', methods=['GET'])
def get_drift_analysis(analysis_id):
    """Get specific drift analysis by ID"""
    try:
        analysis_file = os.path.join(app.config['DRIFT_ANALYSES_FOLDER'], f"{analysis_id}.json")
        
        if not os.path.exists(analysis_file):
            return jsonify({'error': 'Analysis not found'}), 404
        
        with open(analysis_file, 'r') as f:
            analysis_result = json.load(f)
        
        return jsonify({
            'success': True,
            'analysis': analysis_result
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get analysis: {str(e)}'}), 500

@app.route('/api/v1/data-drift/report/<string:analysis_id>', methods=['GET'])
def download_drift_report(analysis_id):
    """Download drift analysis report"""
    try:
        analysis_file = os.path.join(app.config['DRIFT_ANALYSES_FOLDER'], f"{analysis_id}.json")
        
        if not os.path.exists(analysis_file):
            return jsonify({'error': 'Analysis not found'}), 404
        
        return send_file(
            analysis_file,
            as_attachment=True,
            download_name=f"drift_report_{analysis_id}.json",
            mimetype='application/json'
        )
        
    except Exception as e:
        return jsonify({'error': f'Failed to download report: {str(e)}'}), 500

@app.route('/api/v1/data-drift/files/list', methods=['GET'])
def list_files_for_drift():
    """List files available for drift analysis"""
    try:
        files_db_path = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'files.json')
        
        if not os.path.exists(files_db_path):
            return jsonify({'files': []})
        
        with open(files_db_path, 'r') as f:
            files_data = json.load(f)
        
        # Format files for frontend
        formatted_files = []
        for file_record in files_data:
            # Check if file still exists
            file_exists = os.path.exists(file_record.get('filepath', ''))
            
            formatted_files.append({
                'name': file_record.get('original_filename', file_record.get('name', '')),
                'type': file_record.get('type', 'dataset'),
                'size': file_record.get('size_bytes', 0),
                'uploaded_at': file_record.get('uploadedAt', ''),
                'path': file_record.get('filepath', ''),
                'analysis_status': 'analyzed' if file_exists else 'missing',
                'last_analyzed': file_record.get('last_analyzed', '')
            })
        
        return jsonify({
            'success': True,
            'files': formatted_files
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to list files: {str(e)}'}), 500

@app.route('/api/v1/data-drift/config', methods=['GET'])
def get_drift_config():
    """Get data drift configuration"""
    try:
        config = {
            'psi_threshold': drift_detector.psi_threshold,
            'warning_threshold': drift_detector.warning_threshold,
            'auto_analysis_interval': app.config['AUTO_ANALYSIS_INTERVAL'],
            'history_limit': drift_detector.history_limit
        }
        
        return jsonify({
            'success': True,
            'config': config
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get config: {str(e)}'}), 500

# ============================================================================
# FILE MANAGEMENT ENDPOINTS
# ============================================================================

@app.route('/api/v1/files/upload', methods=['POST', 'OPTIONS'])
def upload_file():
    """Upload dataset or model files"""
    # Handle preflight OPTIONS request
    if request.method == 'OPTIONS':
        response = jsonify({'status': 'OK'})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
        response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
        return response
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
            
        file = request.files['file']
        file_type = request.form.get('type', 'dataset')  # 'dataset' or 'model'
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename, file_type):
            # Generate unique filename to avoid conflicts
            original_filename = secure_filename(file.filename)
            file_extension = original_filename.rsplit('.', 1)[1].lower()
            unique_filename = f"{uuid.uuid4().hex}.{file_extension}"
            
            # Determine storage folder
            if file_type == 'dataset':
                storage_folder = app.config['DATASETS_FOLDER']
            else:
                storage_folder = app.config['MODELS_UPLOAD_FOLDER']
            
            # Save file
            filepath = os.path.join(storage_folder, unique_filename)
            file.save(filepath)
            
            # Get file information
            file_info = get_file_info(filepath)
            if not file_info:
                return jsonify({'error': 'Could not read file information'}), 500
            
            # Create file record in database (for now, we'll use a simple JSON file)
            file_record = {
                'id': unique_filename.split('.')[0],  # Use UUID without extension as ID
                'name': original_filename,
                'type': file_type,
                'filename': unique_filename,
                'original_filename': original_filename,
                'extension': file_extension,
                'size_bytes': file_info['size_bytes'],
                'size': file_info['size_display'],
                'uploadedAt': datetime.utcnow().isoformat(),
                'filepath': filepath,
                'status': 'uploaded'
            }
            
            # Save file record to JSON file (in a real app, use a database)
            files_db_path = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'files.json')
            files_data = []
            
            if os.path.exists(files_db_path):
                with open(files_db_path, 'r') as f:
                    try:
                        files_data = json.load(f)
                    except:
                        files_data = []
            
            files_data.append(file_record)
            
            with open(files_db_path, 'w') as f:
                json.dump(files_data, f, indent=2)
            
            return jsonify({
                'success': True,
                'file': file_record,
                'message': f'File uploaded successfully'
            })
        else:
            allowed_extensions = (
                app.config['ALLOWED_DATASET_EXTENSIONS'] if file_type == 'dataset' 
                else app.config['ALLOWED_MODEL_EXTENSIONS']
            )
            return jsonify({
                'error': f'Invalid file type. Allowed extensions: {", ".join(allowed_extensions)}'
            }), 400
            
    except Exception as e:
        logger.error(f"File upload error: {str(e)}")
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

@app.route('/api/v1/files', methods=['GET'])
def get_all_files():
    """Get all uploaded files"""
    try:
        files_db_path = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'files.json')
        
        if not os.path.exists(files_db_path):
            return jsonify({'files': []})
        
        with open(files_db_path, 'r') as f:
            files_data = json.load(f)
        
        # Return files in reverse chronological order (newest first)
        files_data.sort(key=lambda x: x.get('uploadedAt', ''), reverse=True)
        
        return jsonify({
            'success': True,
            'files': files_data,
            'total': len(files_data),
            'datasets': len([f for f in files_data if f.get('type') == 'dataset']),
            'models': len([f for f in files_data if f.get('type') == 'model'])
        })
        
    except Exception as e:
        logger.error(f"Error reading files: {str(e)}")
        return jsonify({'error': f'Failed to get files: {str(e)}'}), 500

@app.route('/api/v1/files/<string:file_id>', methods=['GET'])
def get_file_info_endpoint(file_id):
    """Get specific file information"""
    try:
        files_db_path = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'files.json')
        
        if not os.path.exists(files_db_path):
            return jsonify({'error': 'File not found'}), 404
        
        with open(files_db_path, 'r') as f:
            files_data = json.load(f)
        
        file_record = next((f for f in files_data if f.get('id') == file_id), None)
        
        if not file_record:
            return jsonify({'error': 'File not found'}), 404
        
        # Check if file still exists on disk
        if not os.path.exists(file_record.get('filepath', '')):
            return jsonify({'error': 'File not found on disk'}), 404
        
        # Update file info
        current_info = get_file_info(file_record['filepath'])
        if current_info:
            file_record['size_bytes'] = current_info['size_bytes']
            file_record['size'] = current_info['size_display']
            file_record['modifiedAt'] = current_info['modified_at']
        
        return jsonify({
            'success': True,
            'file': file_record
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get file info: {str(e)}'}), 500

@app.route('/api/v1/files/<string:file_id>/download', methods=['GET'])
def download_file(file_id):
    """Download a specific file"""
    try:
        files_db_path = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'files.json')
        
        if not os.path.exists(files_db_path):
            return jsonify({'error': 'File not found'}), 404
        
        with open(files_db_path, 'r') as f:
            files_data = json.load(f)
        
        file_record = next((f for f in files_data if f.get('id') == file_id), None)
        
        if not file_record:
            return jsonify({'error': 'File not found'}), 404
        
        filepath = file_record.get('filepath')
        original_filename = file_record.get('original_filename')
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found on disk'}), 404
        
        return send_file(
            filepath,
            as_attachment=True,
            download_name=original_filename,
            mimetype='application/octet-stream'
        )
        
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

@app.route('/api/v1/files/<string:file_id>', methods=['DELETE'])
def delete_file(file_id):
    """Delete a specific file"""
    try:
        files_db_path = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'files.json')
        
        if not os.path.exists(files_db_path):
            return jsonify({'error': 'File not found'}), 404
        
        with open(files_db_path, 'r') as f:
            files_data = json.load(f)
        
        file_record = next((f for f in files_data if f.get('id') == file_id), None)
        
        if not file_record:
            return jsonify({'error': 'File not found'}), 404
        
        # Remove file from disk
        filepath = file_record.get('filepath')
        if os.path.exists(filepath):
            os.remove(filepath)
        
        # Remove from database
        files_data = [f for f in files_data if f.get('id') != file_id]
        
        with open(files_db_path, 'w') as f:
            json.dump(files_data, f, indent=2)
        
        return jsonify({
            'success': True,
            'message': 'File deleted successfully',
            'deleted_file': file_record['name']
        })
        
    except Exception as e:
        return jsonify({'error': f'Delete failed: {str(e)}'}), 500

@app.route('/api/v1/files/stats', methods=['GET'])
def get_files_stats():
    """Get file storage statistics"""
    try:
        files_db_path = os.path.join(app.config['FILE_STORAGE_FOLDER'], 'files.json')
        
        total_size_bytes = 0
        dataset_count = 0
        model_count = 0
        
        if os.path.exists(files_db_path):
            with open(files_db_path, 'r') as f:
                files_data = json.load(f)
            
            for file_record in files_data:
                total_size_bytes += file_record.get('size_bytes', 0)
                if file_record.get('type') == 'dataset':
                    dataset_count += 1
                elif file_record.get('type') == 'model':
                    model_count += 1
        
        total_size_mb = round(total_size_bytes / (1024 * 1024), 2)
        total_size_gb = round(total_size_mb / 1024, 2)
        
        return jsonify({
            'success': True,
            'stats': {
                'total_files': dataset_count + model_count,
                'datasets': dataset_count,
                'models': model_count,
                'total_size_bytes': total_size_bytes,
                'total_size_mb': total_size_mb,
                'total_size_gb': total_size_gb,
                'storage_path': app.config['FILE_STORAGE_FOLDER']
            }
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get stats: {str(e)}'}), 500

# ============================================================================
# DEPLOYMENT & DOWNLOAD ENDPOINTS
# ============================================================================

@app.route('/api/v1/deployments', methods=['GET'])
def get_all_deployments():
    """Get all deployments"""
    try:
        deployments_dict = automl_engine.deployment_manager.deployments
        
        # Convert to serializable format
        serializable_deployments = []
        for deployment_id, deployment_info in deployments_dict.items():
            # Create a safe copy for serialization
            safe_deployment = {}
            
            # Copy all simple fields
            for key, value in deployment_info.items():
                if isinstance(value, (str, int, float, bool, type(None))):
                    safe_deployment[key] = value
                elif isinstance(value, datetime):
                    safe_deployment[key] = value.isoformat()
                else:
                    # Convert complex objects to strings
                    safe_deployment[key] = str(value)
            
            # Handle model_info separately to avoid recursion
            if 'model_info' in deployment_info and isinstance(deployment_info['model_info'], dict):
                safe_model_info = {}
                for model_key, model_value in deployment_info['model_info'].items():
                    if isinstance(model_value, (str, int, float, bool, type(None))):
                        safe_model_info[model_key] = model_value
                    else:
                        safe_model_info[model_key] = str(model_value)
                safe_deployment['model_info'] = safe_model_info
            
            serializable_deployments.append(safe_deployment)
        
        return jsonify({
            'success': True,
            'deployments': serializable_deployments
        })
    except Exception as e:
        logger.error(f"Deployments endpoint error: {str(e)}")
        return jsonify({'error': f'Failed to get deployments: {str(e)}'}), 500

@app.route('/api/v1/deployments/deploy', methods=['POST'])
def deploy_model():
    """Deploy a trained model for monitoring"""
    try:
        data = request.get_json()
        pipeline_id = data.get('pipeline_id')
        
        if not pipeline_id:
            return jsonify({'error': 'pipeline_id is required'}), 400
        
        # Get pipeline results
        pipeline_results = advanced_pipeline_status.get(pipeline_id)
        if not pipeline_results or pipeline_results.get('status') != 'completed':
            return jsonify({'error': 'Pipeline not found or not completed'}), 400
        
        # Check if already deployed
        existing_deployment = None
        for dep_id, dep_info in automl_engine.deployment_manager.deployments.items():
            if dep_info.get('pipeline_id') == pipeline_id:
                existing_deployment = dep_info
                break
        
        if existing_deployment:
            return jsonify({
                'success': True,
                'deployment_id': existing_deployment['deployment_id'],
                'status': existing_deployment['status'],
                'deployed_at': existing_deployment['deployed_at'],
                'message': 'Model already deployed',
                'already_deployed': True
            })
        
        # Deploy model
        model_path = pipeline_results.get('model_path')
        if not model_path:
            model_path = f"models/{pipeline_id}_best_model.pkl"
        
        # Ensure model file exists
        if not os.path.exists(model_path):
            # Try alternative path
            alt_path = os.path.join('models', f"{pipeline_id}_best_model.pkl")
            if os.path.exists(alt_path):
                model_path = alt_path
            else:
                return jsonify({'error': 'Model file not found'}), 404
        
        model_info = {
            'best_model': pipeline_results.get('best_model'),
            'metrics': pipeline_results.get('model_metrics'),
            'problem_type': pipeline_results.get('problem_type')
        }
        
        deployment_info = automl_engine.deployment_manager.deploy_model(
            pipeline_id, model_path, model_info
        )
        
        return jsonify({
            'success': True,
            'deployment_id': deployment_info['deployment_id'],
            'status': deployment_info['status'],
            'deployed_at': deployment_info['deployed_at'],
            'message': 'Model deployed successfully for monitoring',
            'already_deployed': False
        })
        
    except Exception as e:
        return jsonify({'error': f'Deployment failed: {str(e)}'}), 500

@app.route('/api/v1/deployments/<string:deployment_id>/stats', methods=['GET'])
def get_deployment_stats_endpoint(deployment_id):
    """Get deployment statistics"""
    try:
        stats = automl_engine.deployment_manager.get_deployment_stats(deployment_id)
        if not stats:
            return jsonify({'error': 'Deployment not found'}), 404
        
        # Ensure stats are serializable
        safe_stats = {}
        for key, value in stats.items():
            if isinstance(value, (str, int, float, bool, type(None))):
                safe_stats[key] = value
            elif isinstance(value, datetime):
                safe_stats[key] = value.isoformat()
            else:
                safe_stats[key] = str(value)
        
        return jsonify({
            'success': True,
            'deployment_stats': safe_stats
        })
    except Exception as e:
        logger.error(f"Deployment stats error: {str(e)}")
        return jsonify({'error': f'Failed to get stats: {str(e)}'}), 500

@app.route('/api/v1/download/all/<string:pipeline_id>', methods=['GET'])
def download_all_artifacts(pipeline_id):
    """Download all pipeline artifacts as a zip file"""
    try:
        pipeline_results = advanced_pipeline_status.get(pipeline_id)
        if not pipeline_results or pipeline_results.get('status') != 'completed':
            return jsonify({'error': 'Pipeline not found or not completed'}), 404
        
        # Create zip file in memory
        zip_buffer = io.BytesIO()
        
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            # Add model file
            model_added = False
            possible_model_paths = [
                pipeline_results.get('model_path'),
                f"models/{pipeline_id}_best_model.pkl",
                os.path.join('models', f"{pipeline_id}_best_model.pkl"),
                f"./models/{pipeline_id}_best_model.pkl"
            ]
            
            for path in possible_model_paths:
                if path and os.path.exists(path):
                    try:
                        zip_file.write(path, f"model_{pipeline_id}.pkl")
                        model_added = True
                        break
                    except Exception as e:
                        continue
            
            if not model_added:
                zip_file.writestr(f"model_{pipeline_id}_info.txt", 
                                f"Model file not found for pipeline {pipeline_id}")
            
            # Add report
            try:
                report = automl_engine.report_generator.generate_pipeline_report(pipeline_results)
                # Ensure report is serializable
                def make_serializable(obj):
                    if isinstance(obj, (str, int, float, bool, type(None))):
                        return obj
                    elif isinstance(obj, dict):
                        return {k: make_serializable(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [make_serializable(item) for item in obj]
                    else:
                        return str(obj)
                
                safe_report = make_serializable(report)
                report_json = json.dumps(safe_report, indent=2)
                zip_file.writestr(f"pipeline_report_{pipeline_id}.json", report_json)
            except Exception as e:
                zip_file.writestr(f"report_error_{pipeline_id}.txt", 
                                f"Error generating report: {str(e)}")
            
            # Add README
            readme_content = f"""
AI Sentinel AutoML Pipeline Artifacts
Pipeline ID: {pipeline_id}
Generated on: {datetime.utcnow().isoformat()}

Best Model: {pipeline_results.get('best_model', 'N/A')}
Problem Type: {pipeline_results.get('problem_type', 'N/A')}
Model File: {'Included' if model_added else 'Not found'}

Files included:
1. model_{pipeline_id}.pkl - Trained machine learning model
2. pipeline_report_{pipeline_id}.json - Detailed pipeline report
            """
            zip_file.writestr("README.txt", readme_content.strip())
        
        zip_buffer.seek(0)
        
        return send_file(
            zip_buffer,
            as_attachment=True,
            download_name=f"pipeline_artifacts_{pipeline_id}.zip",
            mimetype='application/zip'
        )
        
    except Exception as e:
        logger.error(f"Download failed: {str(e)}")
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

# ============================================================================
# EXISTING ENDPOINTS

# ============================================================================
# EXISTING ENDPOINTS (keep all your existing endpoints)
# ============================================================================

@app.route("/")
def home():
    return "Welcome to AI Sentinel Gen AI AutoML Backend API!"

@app.route('/favicon.ico')
def favicon():
    return '', 204


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'version': '2.0.0',
        'gen_ai_enabled': automl_engine.gen_ai.enabled,
        'features': [
            'automl', 
            'monitoring', 
            'explainability', 
            'deployment', 
            'download',
            'file_management',
            'data_drift'  # Added data drift feature
        ] + (['gen_ai'] if automl_engine.gen_ai.enabled else [])
    })

@app.route('/api/test-connection', methods=['GET'])
def test_connection():
    return jsonify({
        'status': 'connected',
        'backend_version': '2.0.0',
        'services': {
            'gen_ai': automl_engine.gen_ai.enabled,
            'automl': True,
            'monitoring': True
        }
    })

# Upload test endpoint
@app.route('/api/test-upload', methods=['GET'])
def test_upload():
    return jsonify({
        'upload_endpoint': '/api/v1/datasets/upload',
        'methods_allowed': ['POST', 'OPTIONS'],
        'max_file_size': '100MB',
        'upload_folder': app.config['UPLOAD_FOLDER'],
        'cors_enabled': True,
        'gen_ai_enabled': automl_engine.gen_ai.enabled
    })

# Authentication endpoints
@app.route('/api/auth/login', methods=['POST'])
def login():
    try:
        data = request.get_json()
        email = data.get('email') if data else None
        password = data.get('password') if data else None
        
        # Mock authentication logic
        return jsonify({
            'success': True,
            'token': 'mock_jwt_token',
            'user': {
                'id': 1,
                'email': email,
                'name': 'AI Sentinel User'
            }
        })
    except Exception as e:
        return jsonify({'error': 'Authentication failed', 'message': str(e)}), 400

# Model monitoring endpoints
@app.route('/api/v1/models/monitor', methods=['POST'])
def monitor_model():
    """Submit model predictions for monitoring"""
    try:
        data = request.get_json()
        
        model_id = data.get('model_id') if data else None
        predictions = data.get('predictions') if data else []
        
        # Mock monitoring result
        monitoring_result = {
            'accuracy': 0.85,
            'drift_score': 0.12,
            'status': 'processed'
        }
        
        return jsonify({
            'success': True,
            'monitoring_id': 1,
            'metrics': monitoring_result
        })
    except Exception as e:
        return jsonify({'error': 'Monitoring failed', 'message': str(e)}), 400

@app.route('/api/v1/models/<int:model_id>/metrics', methods=['GET'])
def get_model_metrics(model_id):
    """Get model performance metrics"""
    try:
        metrics = {
            'accuracy': 0.87,
            'precision': 0.84,
            'recall': 0.89,
            'f1_score': 0.86,
            'auc': 0.91
        }
        
        return jsonify({
            'model_id': model_id,
            'metrics': metrics,
            'last_updated': datetime.utcnow().isoformat()
        })
    except Exception as e:
        return jsonify({'error': 'Failed to get metrics', 'message': str(e)}), 400

@app.route('/api/v1/models/<int:model_id>/drift', methods=['GET'])
def get_model_drift_analysis(model_id):
    """Get drift detection results"""
    try:
        drift_results = {
            'overall_drift_score': 0.15,
            'feature_drift': {
                'feature1': 0.12,
                'feature2': 0.18,
                'feature3': 0.09
            },
            'status': 'monitored'
        }
        
        return jsonify({
            'model_id': model_id,
            'drift_analysis': drift_results,
            'timestamp': datetime.utcnow().isoformat()
        })
    except Exception as e:
        return jsonify({'error': 'Drift analysis failed', 'message': str(e)}), 400

# Explainability endpoints
@app.route('/api/v1/explain/shap', methods=['POST'])
def generate_shap_explanation():
    """Generate SHAP explanations"""
    try:
        data = request.get_json()
        
        # Mock SHAP explanation
        shap_explanation = {
            'shap_values': [0.1, -0.2, 0.3, -0.1],
            'feature_names': ['feature1', 'feature2', 'feature3', 'feature4'],
            'base_value': 0.5,
            'prediction': 0.7
        }
        
        return jsonify({
            'explanation_id': 1,
            'shap_values': shap_explanation['shap_values'],
            'feature_names': shap_explanation['feature_names'],
            'base_value': shap_explanation['base_value'],
            'prediction': shap_explanation['prediction']
        })
    except Exception as e:
        return jsonify({'error': 'SHAP explanation failed', 'message': str(e)}), 400

@app.route('/api/v1/explain/lime', methods=['POST'])
def generate_lime_explanation():
    """Generate LIME explanations"""
    try:
        data = request.get_json()
        
        # Mock LIME explanation
        lime_explanation = {
            'explanations': [
                {'feature': 'feature1', 'value': 0.15},
                {'feature': 'feature2', 'value': -0.08},
                {'feature': 'feature3', 'value': 0.22}
            ],
            'prediction': 0.68
        }
        
        return jsonify({
            'explanation_id': 1,
            'lime_explanation': lime_explanation
        })
    except Exception as e:
        return jsonify({'error': 'LIME explanation failed', 'message': str(e)}), 400

# Trust scoring endpoints
@app.route('/api/v1/trust-score/compute', methods=['POST'])
def compute_trust_score():
    """Calculate trust scores"""
    try:
        data = request.get_json()
        
        # Mock trust score calculation
        trust_result = {
            'trust_score': 0.78,
            'confidence_score': 0.82,
            'reliability_score': 0.75,
            'components': {
                'model_stability': 0.8,
                'prediction_consistency': 0.76,
                'data_quality': 0.78
            }
        }
        
        return jsonify({
            'trust_score_id': 1,
            'trust_score': trust_result['trust_score'],
            'confidence_score': trust_result['confidence_score'],
            'reliability_score': trust_result['reliability_score'],
            'components': trust_result['components']
        })
    except Exception as e:
        return jsonify({'error': 'Trust score computation failed', 'message': str(e)}), 400

# Fairness analysis endpoints
@app.route('/api/v1/fairness/analyze', methods=['POST'])
def analyze_model_fairness():
    """Analyze model fairness"""
    try:
        data = request.get_json()
        
        # Mock fairness results
        fairness_results = {
            'demographic_parity': 0.85,
            'equalized_odds': 0.82,
            'statistical_parity': 0.87,
            'overall_fairness_score': 0.85
        }
        
        return jsonify({
            'fairness_id': 1,
            'fairness_metrics': fairness_results
        })
    except Exception as e:
        return jsonify({'error': 'Fairness analysis failed', 'message': str(e)}), 400

# Dataset upload endpoint
@app.route('/api/v1/datasets/upload', methods=['POST', 'OPTIONS'])
def upload_dataset():
    """Upload dataset for processing"""
    # Handle preflight OPTIONS request
    if request.method == 'OPTIONS':
        response = jsonify({'status': 'OK'})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
        response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
        return response
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
            
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file:
            # Secure the filename
            filename = secure_filename(file.filename)
            
            # Create upload directory if it doesn't exist
            upload_dir = app.config['UPLOAD_FOLDER']
            os.makedirs(upload_dir, exist_ok=True)
            
            # Save file
            filepath = os.path.join(upload_dir, filename)
            file.save(filepath)
            
            # Get file size
            file_size = os.path.getsize(filepath)
            file_size_mb = round(file_size / (1024 * 1024), 2)
            
            # Analyze uploaded file
            try:
                if filename.endswith('.csv'):
                    df_sample = pd.read_csv(filepath, nrows=10)
                    df_full = pd.read_csv(filepath)
                    rows_count = len(df_full)
                elif filename.endswith(('.xlsx', '.xls')):
                    df_sample = pd.read_excel(filepath, nrows=10)
                    df_full = pd.read_excel(filepath)
                    rows_count = len(df_full)
                else:
                    return jsonify({'error': 'Unsupported file format. Use CSV or Excel.'}), 400
                
                columns = list(df_sample.columns)
                
                # Convert data types to string to avoid serialization issues
                data_types = df_sample.dtypes.astype(str).to_dict()
                
                # Convert numpy types to native Python types for JSON serialization
                def convert_to_serializable(obj):
                    if hasattr(obj, 'item'):
                        return obj.item()  # Convert numpy types
                    elif isinstance(obj, (np.integer, np.floating)):
                        return float(obj)  # Convert numpy numbers to float
                    elif isinstance(obj, (list, tuple)):
                        return [convert_to_serializable(item) for item in obj]
                    elif isinstance(obj, dict):
                        return {key: convert_to_serializable(value) for key, value in obj.items()}
                    elif isinstance(obj, (pd.Timestamp, pd.Timedelta)):
                        return str(obj)
                    else:
                        return obj
                
                # Calculate missing values percentage with proper type conversion
                missing_values_percentage = {}
                for col in df_sample.columns:
                    missing_ratio = df_sample[col].isnull().sum() / len(df_sample)
                    missing_values_percentage[col] = convert_to_serializable(missing_ratio)
                
                # Enhanced analysis with proper type conversion
                duplicate_rows = convert_to_serializable(df_full.duplicated().sum())
                numeric_columns = convert_to_serializable(len(df_full.select_dtypes(include=[np.number]).columns))
                categorical_columns = convert_to_serializable(len(df_full.select_dtypes(include=['object']).columns))
                
                # Potential target columns
                potential_targets = []
                if len(columns) > 0:
                    potential_targets.append(columns[-1])  # Last column
                    for col in columns:
                        unique_count = df_full[col].nunique()
                        if 2 <= unique_count <= 20:
                            potential_targets.append(col)
                        if len(potential_targets) >= 3:
                            break
                
                dataset_info = {
                    'rows': convert_to_serializable(rows_count),
                    'columns': convert_to_serializable(len(columns)),
                    'column_names': columns,
                    'data_types': data_types,
                    'missing_values_percentage': missing_values_percentage,
                    'duplicate_rows': duplicate_rows,
                    'numeric_columns': numeric_columns,
                    'categorical_columns': categorical_columns,
                    'potential_targets': list(set(potential_targets))[:3],
                    'file_type': 'CSV' if filename.endswith('.csv') else 'Excel'
                }
                
            except Exception as analysis_error:
                logger.error(f"File analysis error: {analysis_error}")
                dataset_info = {
                    'rows': 'Unknown',
                    'columns': 'Unknown',
                    'column_names': ['Unable to analyze'],
                    'file_type': 'Unknown',
                    'analysis_error': str(analysis_error)
                }
            
            response_data = {
                'success': True,
                'filename': filename,
                'file_size': convert_to_serializable(file_size),
                'file_size_mb': convert_to_serializable(file_size_mb),
                'analysis': dataset_info,
                'message': f'Successfully uploaded and analyzed {filename}',
                'gen_ai_ready': automl_engine.gen_ai.enabled
            }
            
            return jsonify(response_data)
            
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        return jsonify({
            'error': 'Upload failed', 
            'message': str(e)
        }), 500

# Enhanced AutoML endpoints with Gen AI
@app.route('/api/v1/automl/advanced/full-pipeline', methods=['POST'])
def run_advanced_automl_pipeline():
    """Complete AutoML pipeline - from data to deployed model"""
    try:
        data = request.get_json()
        dataset_path = data.get('dataset_path')
        user_id = data.get('user_id', 1)
        
        if not dataset_path:
            return jsonify({'error': 'dataset_path is required'}), 400
        
        pipeline_id = f"advanced_pipeline_{user_id}_{int(time.time())}"
        
        # Start pipeline in background
        thread = threading.Thread(
            target=execute_advanced_automl_pipeline,
            args=(pipeline_id, dataset_path, user_id)
        )
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'pipeline_id': pipeline_id,
            'status': 'started',
            'message': 'Advanced AutoML pipeline started successfully',
            'estimated_time': '3-8 minutes based on dataset size',
            'gen_ai_enabled': automl_engine.gen_ai.enabled
        })
        
    except Exception as e:
        return jsonify({'error': f'Pipeline start failed: {str(e)}'}), 500

@app.route('/api/v1/automl/advanced/pipeline/<string:pipeline_id>/status', methods=['GET'])
def get_advanced_pipeline_status(pipeline_id):
    """Get Advanced AutoML pipeline status"""
    try:
        status = advanced_pipeline_status.get(pipeline_id)
        if not status:
            return jsonify({
                'status': 'not_found',
                'message': 'Pipeline ID not found',
                'pipeline_id': pipeline_id
            }), 404
        
        # Create a serializable copy of the status
        serializable_status = status.copy()
        
        # Remove non-serializable objects
        if 'all_models_results' in serializable_status:
            # Replace model objects with model names
            models_results = serializable_status['all_models_results']
            if models_results:
                serializable_models = {}
                for model_name, model_info in models_results.items():
                    if isinstance(model_info, dict):
                        serializable_model_info = model_info.copy()
                        # Remove the actual model object
                        if 'model' in serializable_model_info:
                            del serializable_model_info['model']
                        serializable_models[model_name] = serializable_model_info
                    else:
                        serializable_models[model_name] = str(model_info)
                serializable_status['all_models_results'] = serializable_models
        
        # Ensure other complex objects are serializable
        if 'model_metrics' in serializable_status and serializable_status['model_metrics']:
            metrics = serializable_status['model_metrics']
            if isinstance(metrics, dict):
                # Convert any non-serializable values to strings
                serializable_metrics = {}
                for key, value in metrics.items():
                    try:
                        json.dumps(value)  # Test if serializable
                        serializable_metrics[key] = value
                    except:
                        serializable_metrics[key] = str(value)
                serializable_status['model_metrics'] = serializable_metrics
        
        return jsonify(serializable_status)
        
    except Exception as e:
        print(f"Status endpoint error: {str(e)}")
        # Return basic status even if serialization fails
        basic_status = {
            'pipeline_id': pipeline_id,
            'status': advanced_pipeline_status.get(pipeline_id, {}).get('status', 'unknown'),
            'error': f'Serialization error: {str(e)}'
        }
        return jsonify(basic_status), 500

@app.route('/api/v1/automl/advanced/pipeline/<string:pipeline_id>/results', methods=['GET'])
def get_advanced_pipeline_results(pipeline_id):
    """Get final pipeline results"""
    try:
        status = advanced_pipeline_status.get(pipeline_id, {})
        
        if status.get('status') != 'completed':
            return jsonify({'error': 'Pipeline not completed'}), 400
        
        return jsonify({
            'pipeline_id': pipeline_id,
            'best_model': status.get('best_model'),
            'metrics': status.get('model_metrics'),
            'problem_type': status.get('problem_type'),
            'all_results': status.get('all_models_results'),
            'genai_explanation': status.get('genai_explanation', 'AI analysis completed'),
            'dataset_info': status.get('dataset_info', {})
        })
    except Exception as e:
        return jsonify({'error': f'Results retrieval failed: {str(e)}'}), 400

# Legacy AutoML endpoints (for compatibility)
@app.route('/api/v1/automl/pipeline/start', methods=['POST'])
def start_automl_pipeline():
    """Start AutoML pipeline"""
    try:
        data = request.get_json()
        
        # Mock pipeline result
        pipeline_result = {
            'pipeline_id': 'pipeline_123',
            'estimated_duration': '30 minutes'
        }
        
        return jsonify({
            'pipeline_id': pipeline_result['pipeline_id'],
            'status': 'started',
            'estimated_duration': pipeline_result['estimated_duration']
        })
    except Exception as e:
        return jsonify({'error': 'Pipeline start failed', 'message': str(e)}), 400

@app.route('/api/v1/automl/pipeline/<string:pipeline_id>/status', methods=['GET'])
def get_pipeline_status(pipeline_id):
    """Get AutoML pipeline status"""
    try:
        # Mock status info
        status_info = {
            'status': 'running',
            'progress': 45,
            'current_step': 'Model training',
            'steps': ['Data preprocessing', 'Feature engineering', 'Model training', 'Evaluation'],
            'models': ['Random Forest', 'XGBoost', 'Neural Network']
        }
        
        return jsonify({
            'pipeline_id': pipeline_id,
            'status': status_info['status'],
            'progress': status_info.get('progress', 0),
            'current_step': status_info.get('current_step'),
            'steps': status_info.get('steps', []),
            'models': status_info.get('models', [])
        })
    except Exception as e:
        return jsonify({'error': 'Pipeline status failed', 'message': str(e)}), 400

@app.route('/api/v1/automl/models/recommendations', methods=['POST'])
def get_model_recommendations():
    """Get AI-powered model recommendations"""
    try:
        data = request.get_json()
        
        # Mock recommendations
        recommendations = {
            'recommended_models': ['Random Forest', 'XGBoost', 'Logistic Regression'],
            'reasoning': 'Based on dataset size and problem type, tree-based models are recommended',
            'confidence': 0.85
        }
        
        return jsonify({
            'recommendations': recommendations,
            'reasoning': recommendations.get('reasoning', ''),
            'confidence': recommendations.get('confidence', 0.0)
        })
    except Exception as e:
        return jsonify({'error': 'Recommendations failed', 'message': str(e)}), 400


if __name__ == '__main__':
    # Ensure all directories exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['MODELS_FOLDER'], exist_ok=True)
    os.makedirs(app.config['DEPLOYMENTS_FOLDER'], exist_ok=True)
    os.makedirs(app.config['REPORTS_FOLDER'], exist_ok=True)
    os.makedirs(app.config['FILE_STORAGE_FOLDER'], exist_ok=True)
    os.makedirs(app.config['DATASETS_FOLDER'], exist_ok=True)
    os.makedirs(app.config['MODELS_UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['DATA_DRIFT_FOLDER'], exist_ok=True)
    os.makedirs(app.config['DRIFT_ANALYSES_FOLDER'], exist_ok=True)
    os.makedirs(app.config['FAIRNESS_FOLDER'], exist_ok=True)
    os.makedirs(app.config['FAIRNESS_ANALYSES_FOLDER'], exist_ok=True)
    os.makedirs(app.config['EXPLAINABILITY_FOLDER'], exist_ok=True)  # Add this line
    os.makedirs(app.config['EXPLAINABILITY_ANALYSES_FOLDER'], exist_ok=True)  # Add this line

    # Print startup information
    print("🚀 AI Sentinel Gen AI AutoML Backend Starting...")
    print(f"📊 Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"💾 File storage: {app.config['FILE_STORAGE_FOLDER']}")
    print(f"📈 Data drift: {app.config['DATA_DRIFT_FOLDER']}")
    print(f"⚖️  Fairness analysis: {app.config['FAIRNESS_FOLDER']}")
    print(f"🔍 Explainability: {app.config['EXPLAINABILITY_FOLDER']}")  # Add this line
    print(f"🧠 Gen AI Enabled: {automl_engine.gen_ai.enabled}")
    print("📈 Monitoring Features: Enabled")
    print("🔍 Explainability: Available")  # Add this line
    print("📦 Deployment & Download: Enabled")
    print("📁 File Management: Enabled")
    print("📊 Data Drift Detection: Enabled")
    print("⚖️  Fairness Analysis: Enabled")
    print("🌐 CORS enabled for: http://localhost:3000")

    if not automl_engine.gen_ai.enabled:
        print("⚠️  Gen AI not configured - using smart fallback analysis")
    
    # Run the app
    app.run(
        host="0.0.0.0", 
        port=5000, 
        debug=True,
        use_reloader=False
    )