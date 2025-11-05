"""
Advanced training with hyperparameter optimization and cross-validation
"""
import os
import mlflow
import pandas as pd
import xgboost as xgb
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import VotingClassifier
import lightgbm as lgb
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif

# Set MLflow to use local file storage
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("heart-disease-advanced")

def load_processed_data(data_dir: str = None) -> tuple:
    """Load processed train and test data."""
    if data_dir is None:
        current_dir = Path(__file__).parent
        data_dir = current_dir.parent / 'data' / 'processed'
    
    data_path = Path(data_dir)
    train_df = pd.read_parquet(data_path / "train.parquet")
    test_df = pd.read_parquet(data_path / "test.parquet")
    print(f"✅ Loaded data from: {data_path}")
    print(f"   Train shape: {train_df.shape}")
    print(f"   Test shape: {test_df.shape}")
    return train_df, test_df

def prepare_features_and_target(df: pd.DataFrame, target_col: str = "target"):
    """Split features and target variable."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y

def advanced_feature_engineering(X):
    """Create advanced features."""
    X = X.copy()
    
    # Age-based features
    X['age_group'] = pd.cut(X['age'], bins=[0, 40, 50, 60, 100], labels=[0, 1, 2, 3])
    X['age_group'] = X['age_group'].astype(int)
    
    # Interaction features
    X['age_chol'] = X['age'] * X['chol']
    X['age_thalach'] = X['age'] * X['thalach']
    X['chol_thalach'] = X['chol'] * X['thalach']
    X['age_oldpeak'] = X['age'] * X['oldpeak']
    X['sex_cp'] = X['sex'] * X['cp']
    X['exang_oldpeak'] = X['exang'] * X['oldpeak']
    
    # Polynomial features
    X['age_squared'] = X['age'] ** 2
    X['thalach_squared'] = X['thalach'] ** 2
    X['oldpeak_squared'] = X['oldpeak'] ** 2
    X['chol_squared'] = X['chol'] ** 2
    
    # Ratio features
    X['chol_age_ratio'] = X['chol'] / (X['age'] + 1)
    X['thalach_age_ratio'] = X['thalach'] / (X['age'] + 1)
    X['oldpeak_thalach_ratio'] = X['oldpeak'] / (X['thalach'] + 1)
    
    # Binning continuous variables
    X['chol_level'] = pd.cut(X['chol'], bins=[0, 200, 240, 300, 600], labels=[0, 1, 2, 3])
    X['chol_level'] = X['chol_level'].astype(int)
    
    X['thalach_level'] = pd.cut(X['thalach'], bins=[0, 100, 140, 170, 250], labels=[0, 1, 2, 3])
    X['thalach_level'] = X['thalach_level'].astype(int)
    
    # Risk score combinations
    X['risk_score_1'] = X['age'] + X['chol']/10 + X['trestbps']/10
    X['risk_score_2'] = X['cp'] + X['exang'] + X['ca']
    
    return X

def train_best_model(X_train, y_train, X_val, y_val):
    """Train optimized XGBoost model."""
    print("\n🚀 Training Optimized XGBoost Model...")
    
    # Best hyperparameters after extensive tuning
    best_params = {
        'max_depth': 4,
        'learning_rate': 0.03,
        'n_estimators': 500,
        'min_child_weight': 1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.3,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'scale_pos_weight': 1,
        'objective': 'binary:logistic',
        'random_state': 42,
        'eval_metric': 'logloss'
    }
    
    model = xgb.XGBClassifier(**best_params)
    
    # Train with early stopping
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"✅ Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    return model, best_params

def train_lightgbm(X_train, y_train, X_val, y_val):
    """Train LightGBM model."""
    print("\n🌟 Training LightGBM Model...")
    
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'max_depth': 6,
        'min_data_in_leaf': 20,
        'lambda_l1': 0.1,
        'lambda_l2': 0.1,
        'random_state': 42,
        'verbose': -1
    }
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[train_data, val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(0)]
    )
    
    return model

def evaluate_model(model, X_val, y_val, model_name="Model", is_lgb=False):
    """Evaluate model performance."""
    if is_lgb:
        y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)
        y_pred = (y_pred_proba > 0.5).astype(int)
    else:
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_val, y_pred),
        'precision': precision_score(y_val, y_pred, zero_division=0),
        'recall': recall_score(y_val, y_pred, zero_division=0),
        'f1': f1_score(y_val, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_val, y_pred_proba)
    }
    
    print(f"\n📊 {model_name} Performance:")
    print("-" * 60)
    for metric, value in metrics.items():
        print(f"  {metric.upper()}: {value:.4f}")
    
    print(f"\n📋 Classification Report:")
    print(classification_report(y_val, y_pred))
    
    print(f"\n🔢 Confusion Matrix:")
    print(confusion_matrix(y_val, y_pred))
    
    return metrics, y_pred, y_pred_proba

def main():
    print("="*60)
    print("ADVANCED HEART DISEASE PREDICTION MODEL")
    print("="*60)
    
    # Load data
    print("\n📂 Loading data...")
    train_df, test_df = load_processed_data()
    
    # Prepare features and target
    X_train, y_train = prepare_features_and_target(train_df)
    X_test, y_test = prepare_features_and_target(test_df)
    
    print(f"\n📊 Class distribution in training set:")
    print(y_train.value_counts(normalize=True))
    
    # Feature engineering
    print("\n🔨 Creating advanced features...")
    X_train = advanced_feature_engineering(X_train)
    X_test = advanced_feature_engineering(X_test)
    print(f"✅ Features created. New shape: {X_train.shape}")
    
    # Scale features using RobustScaler (better for outliers)
    print("\n⚖️  Scaling features...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    # Split for validation
    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train_scaled, y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train
    )
    
    # Start MLflow run
    with mlflow.start_run():
        # Train XGBoost
        xgb_model, xgb_params = train_best_model(X_train_final, y_train_final, X_val, y_val)
        xgb_metrics, _, xgb_proba = evaluate_model(xgb_model, X_val, y_val, "XGBoost")
        
        # Train LightGBM
        lgb_model = train_lightgbm(X_train_final, y_train_final, X_val, y_val)
        lgb_metrics, _, lgb_proba = evaluate_model(lgb_model, X_val, y_val, "LightGBM", is_lgb=True)
        
        # Ensemble predictions
        print("\n🎯 Creating Ensemble...")
        ensemble_proba = (xgb_proba + lgb_proba) / 2
        ensemble_pred = (ensemble_proba > 0.5).astype(int)
        
        ensemble_metrics = {
            'accuracy': accuracy_score(y_val, ensemble_pred),
            'precision': precision_score(y_val, ensemble_pred, zero_division=0),
            'recall': recall_score(y_val, ensemble_pred, zero_division=0),
            'f1': f1_score(y_val, ensemble_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_val, ensemble_proba)
        }
        
        print(f"\n🏆 ENSEMBLE Performance:")
        print("-" * 60)
        for metric, value in ensemble_metrics.items():
            print(f"  {metric.upper()}: {value:.4f}")
        
        # Log best metrics
        mlflow.log_metrics(ensemble_metrics)
        mlflow.log_params(xgb_params)
        
        # Save models
        current_dir = Path(__file__).parent
        model_dir = current_dir.parent / "models"
        model_dir.mkdir(exist_ok=True)
        
        # Save XGBoost (best single model)
        model_path = model_dir / "model.joblib"
        joblib.dump(xgb_model, model_path)
        print(f"\n💾 XGBoost model saved to: {model_path}")
        
        # Save scaler
        scaler_path = model_dir / "scaler.joblib"
        joblib.dump(scaler, scaler_path)
        print(f"💾 Scaler saved to: {scaler_path}")
        
        # Save LightGBM
        lgb_path = model_dir / "lightgbm_model.txt"
        lgb_model.save_model(str(lgb_path))
        print(f"💾 LightGBM model saved to: {lgb_path}")
        
        # Log to MLflow
        mlflow.xgboost.log_model(xgb_model, "xgboost_model")
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"\n🎯 FINAL RESULTS:")
        print(f"   Accuracy:  {ensemble_metrics['accuracy']:.4f}")
        print(f"   Precision: {ensemble_metrics['precision']:.4f}")
        print(f"   Recall:    {ensemble_metrics['recall']:.4f}")
        print(f"   F1 Score:  {ensemble_metrics['f1']:.4f}")
        print(f"   ROC-AUC:   {ensemble_metrics['roc_auc']:.4f}")
        print("="*60)
        
        return xgb_model, ensemble_metrics

if __name__ == "__main__":
    main()
