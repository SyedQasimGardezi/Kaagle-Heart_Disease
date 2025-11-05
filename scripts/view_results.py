"""
Script to view training results and MLflow logs
"""
import mlflow
from pathlib import Path

# Set MLflow tracking URI
mlflow.set_tracking_uri("file:./mlruns")

# Get the experiment
experiment = mlflow.get_experiment_by_name("heart-disease-prediction")

if experiment:
    print("=" * 60)
    print("HEART DISEASE PREDICTION - TRAINING RESULTS")
    print("=" * 60)
    
    # Get all runs for this experiment
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    
    if len(runs) > 0:
        latest_run = runs.iloc[0]
        
        print(f"\n📊 Latest Run ID: {latest_run['run_id']}")
        print(f"⏰ Start Time: {latest_run['start_time']}")
        print(f"⏱️  Duration: {latest_run['end_time'] - latest_run['start_time']}")
        
        print("\n🎯 Model Parameters:")
        print("-" * 60)
        for col in runs.columns:
            if col.startswith('params.'):
                param_name = col.replace('params.', '')
                print(f"  {param_name}: {latest_run[col]}")
        
        print("\n📈 Validation Metrics:")
        print("-" * 60)
        metrics = {}
        for col in runs.columns:
            if col.startswith('metrics.'):
                metric_name = col.replace('metrics.', '')
                value = latest_run[col]
                metrics[metric_name] = value
                print(f"  {metric_name}: {value:.4f}")
        
        print("\n💾 Model Location:")
        print("-" * 60)
        model_path = Path("models/model.joblib").resolve()
        print(f"  {model_path}")
        
        print("\n✅ Training completed successfully!")
        print("=" * 60)
    else:
        print("No runs found for this experiment.")
else:
    print("Experiment 'heart-disease-prediction' not found.")
    print("Please run the training script first: python src/train.py")
