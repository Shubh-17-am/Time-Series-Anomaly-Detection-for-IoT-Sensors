# IoT Anomaly Detection - NASA Bearing Dataset

This project implements an end-to-end anomaly detection system for IoT sensor data using the NASA Bearing Dataset. It uses both statistical (Isolation Forest) and deep learning (LSTM Autoencoder) approaches to detect equipment failure.

## Project Structure

```
.
├── data/                   # Data directory (contains NASA Bearing Dataset)
├── notebooks/
│   └── main.ipynb          # Main Jupyter notebook for analysis and modeling
├── src/
│   ├── data_loader.py      # Data loading and aggregation logic
│   ├── feature_engineering.py # Rolling statistics and scaling
│   ├── models.py           # Isolation Forest and LSTM Autoencoder models
│   └── evaluation.py       # Plotting and evaluation metrics
├── README.md               # This file
└── summary.md              # Project summary and findings
```

## Step-by-Step Run Instructions

Follow these steps to set up and run the project from scratch.

### 1. Prerequisites
- Python 3.8 or higher installed.
- Terminal access.

### 2. Set up a Virtual Environment
It is highly recommended to use a virtual environment to avoid package conflicts (like the `pyzmq` error).

```bash
# Navigate to the project directory
cd "/Users/shubhamjadhav/Documents/Time Series for IOT"

# Create a virtual environment named 'venv'
python3 -m venv venv

# Activate the virtual environment
# On Mac/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate
```

### 3. Install Dependencies
With the virtual environment activated, install the required libraries:

```bash
pip install -r requirements.txt
```

### 4. Verify Data
Ensure your data is in the correct place.
- You should have a folder `data/2nd_test` containing the bearing files.
- Run the data loader script to verify it can read the data:

```bash
python3 src/data_loader.py
```
*If successful, you will see output like "Loaded data shape: (984, 20)".*

### 5. Run the Analysis Notebook
Now launch Jupyter Notebook from the virtual environment:

```bash
jupyter notebook
```

1.  In the browser that opens, click on `notebooks` -> `main.ipynb`.
2.  **Important**: Ensure the kernel is set to your virtual environment.
    - If you don't see your venv as a kernel, run this inside your terminal (with venv activated):
      ```bash
      python -m ipykernel install --user --name=venv --display-name "Python (venv)"
      ```
    - Then refresh the notebook page and select "Kernel" -> "Change Kernel" -> "Python (venv)".
3.  Click "Cell" -> "Run All" to execute the entire analysis.

### 6. View Results
- The notebook will generate plots for:
    - Raw sensor data.
    - Anomaly scores from the Isolation Forest.
    - Reconstruction error from the LSTM Autoencoder.
    - Detected anomalies highlighted on the time series.


## Approach

1.  **Data Loading**: The raw data consists of high-frequency snapshots. We aggregate each snapshot into a single row of statistics (mean, std, rms, etc.).
2.  **Feature Engineering**: We calculate rolling statistics (mean, std) over time to capture trends and smooth out noise.
3.  **Modeling**:
    *   **Isolation Forest**: An unsupervised method that isolates anomalies.
    *   **LSTM Autoencoder**: A neural network that learns to reconstruct normal data; high reconstruction error indicates anomalies.
4.  **Evaluation**: We visualize the anomaly scores and compare them against the known failure point at the end of the dataset.
