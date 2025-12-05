# Project Summary: IoT Anomaly Detection

## Problem Understanding
The goal was to build an anomaly detection system for IoT sensors to identify equipment failure. We used the NASA Bearing Dataset, which contains vibration data from four bearings. The objective is to detect the degradation of the bearings before catastrophic failure.

## Approach
We implemented a pipeline consisting of:
1.  **Data Aggregation**: Converting high-frequency raw files into time-series features (Mean, RMS, Kurtosis, etc.).
2.  **Feature Engineering**: Adding rolling window statistics to capture temporal trends.
3.  **Modeling**:
    *   **Statistical**: Isolation Forest.
    *   **Deep Learning**: LSTM Autoencoder.

## Feature Engineering Rationale
*   **Time-domain features** (Mean, RMS, etc.) are standard for vibration analysis.
*   **Rolling statistics** help the model see the "velocity" of the degradation rather than just the instantaneous state, making it more robust to noise.
*   **Scaling** (MinMax) was essential for the LSTM and Isolation Forest to perform correctly.

## Model Selection & Comparison
*   **Isolation Forest**:
    *   *Pros*: Fast, easy to tune, handles high dimensions well.
    *   *Cons*: Can be sensitive to the `contamination` parameter.
    *   *Result*: Successfully detected the outliers at the end of the series.
*   **LSTM Autoencoder**:
    *   *Pros*: Captures complex temporal dependencies.
    *   *Cons*: Slower to train, requires more data.
    *   *Result*: The reconstruction error (MSE) showed a clear increasing trend as the bearing degraded, providing a continuous health score.

## Key Findings
*   Both models were able to detect the anomaly at the end of the test set.
*   The LSTM Autoencoder provided a smoother "health score" (reconstruction error) which might be more useful for predictive maintenance than the binary output of Isolation Forest.
*   The dataset shows a clear degradation pattern in the last few days, which the models picked up.

## Limitations & Future Improvements
*   **Data**: We only used one test set (`2nd_test`). Validating on other sets would improve robustness.
*   **Hyperparameters**: Grid search could optimize the window size and model architecture.
*   **Real-time**: The current pipeline is batch-based. Converting it to a streaming pipeline would be necessary for real-time monitoring.
