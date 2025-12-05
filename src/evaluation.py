import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def plot_anomaly_scores(scores, threshold=None, title='Anomaly Scores'):
    """
    Plots the anomaly scores over time.
    
    Args:
        scores (pd.Series or np.array): Anomaly scores.
        threshold (float): Threshold for anomaly detection.
        title (str): Plot title.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(scores, label='Score', color='blue')
    
    if threshold is not None:
        plt.axhline(y=threshold, color='red', linestyle='--', label='Threshold')
        
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.show()

def visualize_anomalies(data, anomalies, title='Detected Anomalies'):
    """
    Visualizes the original data with anomalies highlighted.
    
    Args:
        data (pd.Series): Original time series data (e.g., one sensor channel).
        anomalies (pd.Series or np.array): Boolean mask or 0/1 where 1 is anomaly.
        title (str): Plot title.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data, label='Data', color='blue', alpha=0.6)
    
    # Highlight anomalies
    anomaly_indices = data.index[anomalies == 1]
    anomaly_values = data[anomalies == 1]
    
    if len(anomaly_indices) > 0:
        plt.scatter(anomaly_indices, anomaly_values, color='red', label='Anomaly', s=20, zorder=5)
        
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    plt.show()

def evaluate_model(model_name, scores, threshold=None, true_labels=None):
    """
    Prints evaluation metrics.
    
    Args:
        model_name (str): Name of the model.
        scores (np.array): Anomaly scores.
        threshold (float): Threshold to determine anomaly.
        true_labels (np.array): Ground truth labels (if available).
    """
    print(f"--- Evaluation for {model_name} ---")
    print(f"Score stats: Mean={np.mean(scores):.4f}, Std={np.std(scores):.4f}, Min={np.min(scores):.4f}, Max={np.max(scores):.4f}")
    
    if threshold is not None:
        anomalies = (scores > threshold).astype(int)
        n_anomalies = np.sum(anomalies)
        print(f"Detected {n_anomalies} anomalies (Threshold={threshold})")
        
    if true_labels is not None:
        # Calculate precision, recall, f1 if labels exist
        from sklearn.metrics import classification_report
        # Assuming scores are converted to 0/1 predictions based on threshold
        preds = (scores > threshold).astype(int)
        print(classification_report(true_labels, preds))
