import pandas as pd
from pathlib import Path
from datetime import datetime
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metrics import (
    ColumnDriftMetric,
    DatasetDriftMetric,
    DatasetMissingValuesMetric,
    ColumnQuantileMetric
)

def load_reference_data():
    """Load reference dataset for comparison."""
    return pd.read_parquet("../data/processed/train.parquet")

def load_current_data():
    """Load current dataset for comparison."""
    return pd.read_parquet("../data/processed/test.parquet")

def generate_drift_report():
    """Generate data drift report using Evidently."""
    # Load data
    reference_data = load_reference_data()
    current_data = load_current_data()
    
    # Define column mapping
    column_mapping = ColumnMapping()
    column_mapping.target = 'target'
    column_mapping.numerical_features = [
        'age', 'trestbps', 'chol', 'thalach', 'oldpeak'
    ]
    column_mapping.categorical_features = [
        'sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal'
    ]
    
    # Create and run report
    report = Report(metrics=[
        DatasetDriftMetric(),
        DatasetMissingValuesMetric(),
        ColumnDriftMetric(column_name='age'),
        ColumnDriftMetric(column_name='sex'),
        ColumnDriftMetric(column_name='cp'),
        ColumnDriftMetric(column_name='trestbps'),
        ColumnDriftMetric(column_name='chol'),
        ColumnDriftMetric(column_name='fbs'),
        ColumnDriftMetric(column_name='restecg'),
        ColumnDriftMetric(column_name='thalach'),
        ColumnDriftMetric(column_name='exang'),
        ColumnDriftMetric(column_name='oldpeak'),
        ColumnDriftMetric(column_name='slope'),
        ColumnDriftMetric(column_name='ca'),
        ColumnDriftMetric(column_name='thal'),
    ])
    
    report.run(
        reference_data=reference_data,
        current_data=current_data,
        column_mapping=column_mapping
    )
    
    # Create reports directory if it doesn't exist
    report_dir = Path("../reports")
    report_dir.mkdir(exist_ok=True)
    
    # Save report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"drift_report_{timestamp}.html"
    report.save_html(str(report_path))
    
    print(f"Drift report saved to {report_path}")
    return report_path

if __name__ == "__main__":
    generate_drift_report()
