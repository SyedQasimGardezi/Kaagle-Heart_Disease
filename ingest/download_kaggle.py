import os
import json
import kaggle
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
import sys

def setup_kaggle_config() -> bool:
    """Set up Kaggle configuration using environment variables."""
    # Load environment variables
    env_path = find_dotenv()
    if not env_path:
        print("❌ Error: .env file not found")
        return False
    
    load_dotenv(env_path)
    
    # Get credentials
    kaggle_username = os.getenv('KAGGLE_USERNAME')
    kaggle_key = os.getenv('KAGGLE_KEY')
    
    if not all([kaggle_username, kaggle_key]):
        print("❌ Missing required environment variables")
        return False
    
    # Create .kaggle directory
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_dir.mkdir(exist_ok=True)
    
    # Create kaggle.json
    kaggle_json = {
        "username": kaggle_username,
        "key": kaggle_key
    }
    
    # Write to kaggle.json
    kaggle_json_path = kaggle_dir / 'kaggle.json'
    try:
        with open(kaggle_json_path, 'w') as f:
            json.dump(kaggle_json, f)
        # Set permissions (read/write for user only)
        os.chmod(kaggle_json_path, 0o600)
        return True
    except Exception as e:
        print(f"❌ Error creating kaggle.json: {e}")
        return False

def download_dataset() -> bool:
    """Download the heart disease dataset from Kaggle."""
    try:
        # Set up paths
        data_dir = Path("data/raw")
        data_dir.mkdir(parents=True, exist_ok=True)
        
        # Set environment variables for Kaggle
        os.environ['KAGGLE_USERNAME'] = os.getenv('KAGGLE_USERNAME')
        os.environ['KAGGLE_KEY'] = os.getenv('KAGGLE_KEY')
        
        # Download dataset
        print("Downloading dataset from Kaggle...")
        kaggle.api.authenticate()  # Explicitly authenticate
        
        # Using the new dataset
        dataset = 'mragpavank/heart-diseaseuci'
        print(f"Downloading dataset: {dataset}")
        
        kaggle.api.dataset_download_files(
            dataset,
            path=str(data_dir),
            unzip=True,
            quiet=False
        )
        
        print(f"✅ Dataset successfully downloaded to {data_dir.absolute()}")
        return True
        
    except Exception as e:
        print(f"❌ Error downloading dataset: {str(e)}")
        print("\nTroubleshooting steps:")
        print("1. Verify your Kaggle credentials in the .env file")
        print("2. Make sure you have accepted the competition rules at:")
        print("   https://www.kaggle.com/datasets/mragpavank/heart-diseaseuci")
        print("3. Check if you can access the dataset in your browser while logged in")
        return False

def main() -> None:
    """Main function to run the script."""
    print("Setting up Kaggle configuration...")
    if not setup_kaggle_config():
        sys.exit(1)
        
    print("Starting dataset download...")
    if not download_dataset():
        sys.exit(1)

if __name__ == "__main__":
    main()