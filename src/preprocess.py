import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

def load_data(data_path: str = "../data/raw/heart.csv") -> pd.DataFrame:
    """Load the heart disease dataset."""
    return pd.read_csv(data_path)

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the heart disease dataset."""
    # Make a copy of the dataframe
    df = df.copy()
    
    # Handle missing values (if any)
    if df.isnull().sum().sum() > 0:
        # Fill numerical columns with median
        num_cols = df.select_dtypes(include=np.number).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        
        # Fill categorical columns with mode
        cat_cols = df.select_dtypes(exclude=np.number).columns
        for col in cat_cols:
            df[col] = df[col].fillna(df[col].mode()[0])
    
    return df

def save_processed_data(df: pd.DataFrame, output_dir: str = "../data/processed"):
    """Save processed data as Parquet files."""
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save train and test sets
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    train_df.to_parquet(output_path / "train.parquet")
    test_df.to_parquet(output_path / "test.parquet")
    
    print(f"Processed data saved to {output_path}")

def main():
    # Load and preprocess data
    print("Loading data...")
    df = load_data()
    
    print("Preprocessing data...")
    df_processed = preprocess_data(df)
    
    # Save processed data
    print("Saving processed data...")
    save_processed_data(df_processed)
    print("Data preprocessing completed!")

if __name__ == "__main__":
    main()
