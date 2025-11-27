"""
Deep Ensemble Surrogate Model für Laser Welding Optimization
=============================================================
Erstellt Ersatzmodelle für die Wobble-Datenbank mit Uncertainty Quantification
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

# Reproduzierbarkeit
np.random.seed(42)
tf.random.set_seed(42)

class DeepEnsembleSurrogate:
    """Deep Ensemble für Multi-Output Regression mit Uncertainty Quantification"""
    
    def __init__(self, n_models=5, hidden_layers=[64, 32], epochs=500):
        self.n_models = n_models
        self.hidden_layers = hidden_layers
        self.epochs = epochs
        self.models = []
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.input_names = None
        self.output_names = None
        
    def _build_model(self, input_dim, output_dim, seed):
        """Einzelnes NN mit spezifischem Seed"""
        tf.random.set_seed(seed)
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(input_dim,)))
        
        for units in self.hidden_layers:
            model.add(tf.keras.layers.Dense(units, activation='relu',
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed)))
        
        model.add(tf.keras.layers.Dense(output_dim))
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def fit(self, X, y, input_names=None, output_names=None, verbose=0):
        """Training des Ensembles"""
        self.input_names = input_names
        self.output_names = output_names
        
        # Normalisierung
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y)
        
        # Train/Val Split
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled, y_scaled, test_size=0.2, random_state=42)
        
        # Ensemble trainieren
        self.models = []
        for i in range(self.n_models):
            print(f"Training model {i+1}/{self.n_models}...")
            model = self._build_model(X.shape[1], y.shape[1], seed=i*100)
            
            early_stop = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=30, restore_best_weights=True)
            
            model.fit(X_train, y_train, 
                     validation_data=(X_val, y_val),
                     epochs=self.epochs, batch_size=32,
                     callbacks=[early_stop], verbose=verbose)
            self.models.append(model)
        
        print(f"Ensemble mit {self.n_models} Modellen trainiert!")
        
    def predict(self, X, return_std=True):
        """Prediction mit Uncertainty"""
        X_scaled = self.scaler_X.transform(X)
        
        # Predictions von allen Modellen
        predictions = np.array([m.predict(X_scaled, verbose=0) for m in self.models])
        
        # Mean und Std über Ensemble
        mean_scaled = np.mean(predictions, axis=0)
        std_scaled = np.std(predictions, axis=0)
        
        # Rücktransformation
        mean = self.scaler_y.inverse_transform(mean_scaled)
        std = std_scaled * self.scaler_y.scale_  # Std nur mit Scale multiplizieren
        
        if return_std:
            return mean, std
        return mean
    
    def save(self, path):
        """Speichert das komplette Ensemble"""
        os.makedirs(path, exist_ok=True)
        
        # Modelle speichern
        for i, model in enumerate(self.models):
            model.save(os.path.join(path, f'model_{i}.keras'))
        
        # Scaler und Metadaten
        metadata = {
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'n_models': self.n_models,
            'input_names': self.input_names,
            'output_names': self.output_names,
            'hidden_layers': self.hidden_layers
        }
        with open(os.path.join(path, 'metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f)
        print(f"Ensemble gespeichert in {path}")
    
    @classmethod
    def load(cls, path):
        """Lädt ein gespeichertes Ensemble"""
        with open(os.path.join(path, 'metadata.pkl'), 'rb') as f:
            metadata = pickle.load(f)
        
        instance = cls(n_models=metadata['n_models'], 
                      hidden_layers=metadata['hidden_layers'])
        instance.scaler_X = metadata['scaler_X']
        instance.scaler_y = metadata['scaler_y']
        instance.input_names = metadata['input_names']
        instance.output_names = metadata['output_names']
        
        instance.models = []
        for i in range(metadata['n_models']):
            model = tf.keras.models.load_model(os.path.join(path, f'model_{i}.keras'))
            instance.models.append(model)
        
        print(f"Ensemble mit {instance.n_models} Modellen geladen!")
        return instance


if __name__ == "__main__":
    # Lade Wobble-Daten
    df = pd.read_excel('Data/Laserweldingwobble_5paramter/Datenbank Laserschweißen Wobbleprozess.xlsx')
    
    input_cols = ['Laser power [W]', 'velocity [m/s]', 'Focal spot diameter [µm]', 
                  'Frequency [Hz]', 'Amplitude x [mm]']
    output_cols = ['Einschweißtiefe [mm]', 'Einschweißbreite [mm]', 'Spritzer [n/cm]']
    
    # NaN entfernen
    df_clean = df[input_cols + output_cols].dropna()
    print(f"Samples nach Bereinigung: {len(df_clean)}")
    
    X = df_clean[input_cols].values
    y = df_clean[output_cols].values
    
    # Ensemble trainieren
    ensemble = DeepEnsembleSurrogate(n_models=5, hidden_layers=[64, 32], epochs=500)
    ensemble.fit(X, y, input_names=input_cols, output_names=output_cols)
    
    # Speichern
    ensemble.save('models/wobble_ensemble')
    
    # Test Prediction
    test_input = X[:5]
    mean, std = ensemble.predict(test_input)
    print("\nTest Predictions:")
    for i, name in enumerate(output_cols):
        print(f"  {name}: {mean[0,i]:.3f} ± {std[0,i]:.3f}")
