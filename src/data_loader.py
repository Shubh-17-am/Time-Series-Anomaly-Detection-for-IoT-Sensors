import os
import pandas as pd
import numpy as np
from datetime import datetime

def load_data(data_dir, dataset='2nd_test'):
    """
    Loads the NASA Bearing Dataset.
    
    Args:
        data_dir (str): Path to the main data directory.
        dataset (str): The specific sub-dataset to load (e.g., '2nd_test').
        
    Returns:
        pd.DataFrame: A DataFrame where each row corresponds to a file (snapshot),
                      containing aggregated statistics for each bearing channel.
    """
    dataset_path = os.path.join(data_dir, dataset)
    
    # Check for nested directory (e.g., data/2nd_test/2nd_test)
    nested_path = os.path.join(dataset_path, dataset)
    if os.path.exists(nested_path) and os.path.isdir(nested_path):
        dataset_path = nested_path
        
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
    
    # The files are named by timestamp (YYYY.MM.DD.HH.MM.SS)
    files = sorted(os.listdir(dataset_path))
    files = [f for f in files if f != '.DS_Store' and not os.path.isdir(os.path.join(dataset_path, f))] # Ignore system files and directories
    
    data_list = []
    
    print(f"Loading {len(files)} files from {dataset_path}...")
    
    for filename in files:
        file_path = os.path.join(dataset_path, filename)
        
        # Read the file - tab separated, no header
        try:
            df_raw = pd.read_csv(file_path, sep='\t', header=None)
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            continue
            
        # 2nd_test has 4 columns (Bearing 1, 2, 3, 4)
        # 1st_test has 8 columns (Bearing 1x, 1y, 2x, 2y, etc.)
        # We'll assume 2nd_test structure for now as per plan, or adapt dynamically
        
        # Calculate statistics for this snapshot
        # This reduces the high-frequency data to a single row per time step
        stats = {}
        
        # Parse timestamp from filename
        try:
            timestamp = datetime.strptime(filename, '%Y.%m.%d.%H.%M.%S')
        except ValueError:
             # Try alternative format if needed, or skip
            print(f"Skipping file with invalid timestamp format: {filename}")
            continue

        stats['timestamp'] = timestamp
        
        for i, col in enumerate(df_raw.columns):
            col_name = f'bearing_{i+1}'
            data = df_raw[col]
            
            # Absolute mean
            stats[f'{col_name}_mean'] = np.mean(np.abs(data))
            # Standard deviation
            stats[f'{col_name}_std'] = np.std(data)
            # RMS (Root Mean Square)
            stats[f'{col_name}_rms'] = np.sqrt(np.mean(data**2))
            # Kurtosis
            stats[f'{col_name}_kurtosis'] = data.kurtosis()
            # Skewness
            stats[f'{col_name}_skew'] = data.skew()
            
        data_list.append(stats)
        
    df_aggregated = pd.DataFrame(data_list)
    df_aggregated.set_index('timestamp', inplace=True)
    df_aggregated.sort_index(inplace=True)
    
    print(f"Loaded data shape: {df_aggregated.shape}")
    return df_aggregated

if __name__ == "__main__":
    # Test the loader
    base_dir = "/Users/shubhamjadhav/Documents/Time Series for IOT/data"
    try:
        df = load_data(base_dir, dataset='2nd_test')
        print(df.head())
        print(df.describe())
    except Exception as e:
        print(f"Failed to load data: {e}")
