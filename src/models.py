import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, RepeatVector, TimeDistributed, Input
from tensorflow.keras.callbacks import EarlyStopping

class IsolationForestModel:
    def __init__(self, contamination=0.05, random_state=42):
        """
        Wrapper for Isolation Forest model.
        
        Args:
            contamination (float): Expected proportion of outliers in the data.
            random_state (int): Seed for reproducibility.
        """
        self.model = IsolationForest(contamination=contamination, random_state=random_state)
        
    def train(self, X):
        """
        Trains the Isolation Forest model.
        
        Args:
            X (pd.DataFrame or np.array): Training data.
        """
        print("Training Isolation Forest...")
        self.model.fit(X)
        
    def predict(self, X):
        """
        Predicts anomalies.
        
        Args:
            X (pd.DataFrame or np.array): Data to predict on.
            
        Returns:
            np.array: 1 for normal, -1 for anomaly.
            np.array: Anomaly scores (lower is more anomalous).
        """
        preds = self.model.predict(X)
        scores = self.model.decision_function(X)
        return preds, scores

class LSTMAutoencoder:
    def __init__(self, input_dim, time_steps=1):
        """
        LSTM Autoencoder for anomaly detection.
        
        Args:
            input_dim (int): Number of features.
            time_steps (int): Number of time steps in the input sequence (usually 1 for simple reconstruction, 
                              or >1 if using sequences).
        """
        self.input_dim = input_dim
        self.time_steps = time_steps
        self.model = self._build_model()
        
    def _build_model(self):
        model = Sequential([
            Input(shape=(self.time_steps, self.input_dim)),
            LSTM(64, activation='relu', return_sequences=True),
            LSTM(32, activation='relu', return_sequences=False),
            RepeatVector(self.time_steps),
            LSTM(32, activation='relu', return_sequences=True),
            LSTM(64, activation='relu', return_sequences=True),
            TimeDistributed(Dense(self.input_dim))
        ])
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def train(self, X, epochs=50, batch_size=32, validation_split=0.1):
        """
        Trains the Autoencoder.
        
        Args:
            X (np.array): Training data. Should be reshaped to (samples, time_steps, features).
        """
        print("Training LSTM Autoencoder...")
        # Reshape X if necessary to (samples, time_steps, features)
        if len(X.shape) == 2:
            X = X.reshape((X.shape[0], self.time_steps, X.shape[1]))
            
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        
        history = self.model.fit(
            X, X,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping],
            verbose=1
        )
        return history
        
    def predict(self, X):
        """
        Predicts reconstruction error.
        
        Args:
            X (np.array): Data to predict on.
            
        Returns:
            np.array: Mean Squared Error (MSE) per sample.
        """
        if len(X.shape) == 2:
            X = X.reshape((X.shape[0], self.time_steps, X.shape[1]))
            
        X_pred = self.model.predict(X)
        mse = np.mean(np.power(X - X_pred, 2), axis=1)
        # If time_steps > 1, mse is (samples, time_steps, features), we want scalar per sample
        if len(mse.shape) > 1:
             mse = np.mean(mse, axis=1) # Average over time steps
        if len(mse.shape) > 1:
             mse = np.mean(mse, axis=1) # Average over features if still needed
             
        return mse

if __name__ == "__main__":
    # Test code
    X_dummy = np.random.rand(100, 5)
    
    # IF
    iso_forest = IsolationForestModel()
    iso_forest.train(X_dummy)
    preds, scores = iso_forest.predict(X_dummy)
    print("IF Preds shape:", preds.shape)
    
    # LSTM
    lstm_ae = LSTMAutoencoder(input_dim=5, time_steps=1)
    lstm_ae.train(X_dummy, epochs=2)
    mse = lstm_ae.predict(X_dummy)
    print("LSTM MSE shape:", mse.shape)
