import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

def add_rolling_features(df, window_size=5):
    """
    Adds rolling statistics features to the DataFrame.
    
    Args:
        df (pd.DataFrame): Input DataFrame with time series data.
        window_size (int): Size of the rolling window.
        
    Returns:
        pd.DataFrame: DataFrame with added rolling features.
    """
    df_rolled = df.copy()
    
    # Columns to compute rolling stats on (all numeric columns)
    cols = df.select_dtypes(include=['float64', 'float32']).columns
    
    for col in cols:
        # Rolling Mean
        df_rolled[f'{col}_roll_mean'] = df[col].rolling(window=window_size).mean()
        # Rolling Std
        df_rolled[f'{col}_roll_std'] = df[col].rolling(window=window_size).std()
        
    # Drop NaN values created by the rolling window
    df_rolled.dropna(inplace=True)
    
    return df_rolled

def scale_features(df, method='minmax'):
    """
    Scales the features using MinMaxScaler or StandardScaler.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        method (str): 'minmax' or 'standard'.
        
    Returns:
        pd.DataFrame: Scaled DataFrame.
        scaler: The fitted scaler object.
    """
    if method == 'minmax':
        scaler = MinMaxScaler()
    elif method == 'standard':
        scaler = StandardScaler()
    else:
        raise ValueError("Method must be 'minmax' or 'standard'")
        
    # Fit and transform
    data_scaled = scaler.fit_transform(df)
    
    # Convert back to DataFrame to keep column names and index
    df_scaled = pd.DataFrame(data_scaled, columns=df.columns, index=df.index)
    
    return df_scaled, scaler

if __name__ == "__main__":
    # Test code (mock data)
    import numpy as np
    dates = pd.date_range(start='2023-01-01', periods=20, freq='H')
    data = np.random.randn(20, 2)
    df_test = pd.DataFrame(data, index=dates, columns=['sensor1', 'sensor2'])
    
    print("Original shape:", df_test.shape)
    df_rolled = add_rolling_features(df_test, window_size=3)
    print("Rolled shape:", df_rolled.shape)
    print(df_rolled.head())
    
    df_scaled, _ = scale_features(df_rolled)
    print("Scaled stats:\n", df_scaled.describe())
