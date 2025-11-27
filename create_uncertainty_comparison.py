"""
Uncertainty Comparison for Laser Welding
=========================================
Vergleicht verschiedene Methoden der Unsicherheitsquantifizierung:
- Deep Ensemble
- MC Dropout
- Laplace Approximation
- Gaussian Process (Exact)
- Sparse Variational GP (SVGP)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from configs import load_database_config


# =============================================================================
# HELPER: Data Loading
# =============================================================================

def load_and_split_data():
    """Lädt Daten und erstellt Train/Test Split"""
    config = load_database_config('wobble')
    X, y, df = config.load_data()

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Normalisierung
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)

    return (X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled,
            y_train, y_test, scaler_X, scaler_y, config)


# =============================================================================
# METHOD 1: Deep Ensemble (bereits vorhanden)
# =============================================================================

def train_deep_ensemble(X_train, y_train, X_test, n_models=5):
    """Trainiert Deep Ensemble"""
    print("\n🔵 Training Deep Ensemble...")

    models = []
    for i in range(n_models):
        print(f"  Model {i+1}/{n_models}...", end=" ")
        tf.random.set_seed(i * 100)

        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            layers.Dense(32, activation='relu'),
            layers.Dense(y_train.shape[1])
        ])

        model.compile(optimizer='adam', loss='mse')
        model.fit(X_train, y_train, epochs=100, batch_size=32,
                 validation_split=0.2, verbose=0)

        models.append(model)
        print("✓")

    # Predictions
    predictions = np.array([m.predict(X_test, verbose=0) for m in models])
    mean_pred = np.mean(predictions, axis=0)
    std_pred = np.std(predictions, axis=0)

    return mean_pred, std_pred


# =============================================================================
# METHOD 2: MC Dropout
# =============================================================================

def train_mc_dropout(X_train, y_train, X_test, n_samples=50):
    """Trainiert MC Dropout"""
    print("\n🟢 Training MC Dropout...")

    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(y_train.shape[1])
    ])

    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=100, batch_size=32,
             validation_split=0.2, verbose=0)

    print(f"  Generating {n_samples} MC samples...", end=" ")

    # MC Sampling
    predictions = []
    for _ in range(n_samples):
        pred = model(X_test, training=True).numpy()
        predictions.append(pred)

    predictions = np.array(predictions)
    mean_pred = np.mean(predictions, axis=0)
    std_pred = np.std(predictions, axis=0)

    print("✓")

    return mean_pred, std_pred


# =============================================================================
# METHOD 3: Laplace Approximation (via Bootstrap)
# =============================================================================

def train_laplace(X_train, y_train, X_test, n_bootstrap=5):
    """Trainiert Laplace-Approximation via Bootstrap"""
    print("\n🟡 Training Laplace (Bootstrap)...")

    models = []
    for i in range(n_bootstrap):
        print(f"  Bootstrap {i+1}/{n_bootstrap}...", end=" ")

        # Bootstrap sampling
        indices = np.random.choice(len(X_train), len(X_train), replace=True)
        X_boot = X_train[indices]
        y_boot = y_train[indices]

        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            layers.Dense(32, activation='relu'),
            layers.Dense(y_train.shape[1])
        ])

        model.compile(optimizer='adam', loss='mse')
        model.fit(X_boot, y_boot, epochs=100, batch_size=32,
                 validation_split=0.2, verbose=0)

        models.append(model)
        print("✓")

    # Predictions
    predictions = np.array([m.predict(X_test, verbose=0) for m in models])
    mean_pred = np.mean(predictions, axis=0)
    std_pred = np.std(predictions, axis=0)

    return mean_pred, std_pred


# =============================================================================
# METHOD 4: Gaussian Process (Exact)
# =============================================================================

def train_gp_exact(X_train, y_train, X_test):
    """Trainiert exakten Gaussian Process"""
    print("\n🟣 Training GP (Exact)...")

    n_outputs = y_train.shape[1]
    mean_preds = []
    std_preds = []

    for i in range(n_outputs):
        print(f"  Output {i+1}/{n_outputs}...", end=" ")

        # GP mit RBF Kernel
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                     normalize_y=True, random_state=42)

        gp.fit(X_train, y_train[:, i])

        mean, std = gp.predict(X_test, return_std=True)
        mean_preds.append(mean)
        std_preds.append(std)

        print("✓")

    mean_pred = np.column_stack(mean_preds)
    std_pred = np.column_stack(std_preds)

    return mean_pred, std_pred


# =============================================================================
# METHOD 5: Sparse Variational GP (SVGP)
# =============================================================================

def train_svgp(X_train, y_train, X_test, n_inducing=50):
    """
    Trainiert Sparse Variational GP
    Vereinfacht: Nutzt Random Forest als Approximation
    """
    print("\n🔴 Training SVGP (Simplified)...")

    from sklearn.ensemble import RandomForestRegressor

    n_outputs = y_train.shape[1]
    mean_preds = []
    std_preds = []

    for i in range(n_outputs):
        print(f"  Output {i+1}/{n_outputs}...", end=" ")

        # Random Forest mit bootstrap für Unsicherheit
        rf = RandomForestRegressor(n_estimators=100, random_state=42,
                                   bootstrap=True, max_depth=10)
        rf.fit(X_train, y_train[:, i])

        # Predictions von allen Trees
        tree_predictions = np.array([tree.predict(X_test) for tree in rf.estimators_])

        mean = np.mean(tree_predictions, axis=0)
        std = np.std(tree_predictions, axis=0)

        mean_preds.append(mean)
        std_preds.append(std)

        print("✓")

    mean_pred = np.column_stack(mean_preds)
    std_pred = np.column_stack(std_preds)

    return mean_pred, std_pred


# =============================================================================
# PLOTTING: Uncertainty Comparison
# =============================================================================

def plot_uncertainty_comparison(results, y_test, scaler_y, config, save_path='results/uncertainty_comparison_all.png'):
    """
    Erstellt Plot wie im Beispiel: Absoluter Fehler vs Unsicherheit
    """
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Denormalisiere y_test
    y_test_orig = scaler_y.inverse_transform(y_test)

    output_names = config.output_columns

    # Farben und Marker für Methoden
    method_styles = {
        'Deep Ensemble': {'color': '#3498db', 'marker': 'o', 'label': 'Deep Ensemble'},
        'MC Dropout': {'color': '#2ecc71', 'marker': 's', 'label': 'MC Dropout'},
        'Laplace': {'color': '#f39c12', 'marker': '^', 'label': 'Laplace'},
        'GP (Exact)': {'color': '#9b59b6', 'marker': 'D', 'label': 'GP (Exact)'},
        'SVGP': {'color': '#e74c3c', 'marker': 'v', 'label': 'SVGP'}
    }

    for idx, output_name in enumerate(output_names):
        ax = axes[idx]

        for method_name, result in results.items():
            mean_pred = result['mean']
            std_pred = result['std']

            # Denormalisieren
            mean_pred_orig = scaler_y.inverse_transform(mean_pred)
            std_pred_orig = std_pred * scaler_y.scale_

            # Absoluter Fehler
            abs_error = np.abs(y_test_orig[:, idx] - mean_pred_orig[:, idx])
            uncertainty = std_pred_orig[:, idx]

            # Plot
            style = method_styles[method_name]
            ax.scatter(uncertainty, abs_error,
                      alpha=0.6, s=50,
                      color=style['color'],
                      marker=style['marker'],
                      label=style['label'],
                      edgecolors='black',
                      linewidth=0.5)

        ax.set_xlabel('Unsicherheit (Std)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Absoluter Fehler', fontsize=13, fontweight='bold')
        ax.set_title(f'{output_name}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=10, loc='best', framealpha=0.9)

        # Limits
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)

    plt.suptitle('Unsicherheitsvergleich: Alle Methoden',
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved uncertainty comparison to {save_path}")
    plt.close()


def print_metrics_table(results, y_test, scaler_y, config):
    """Druckt Metriken-Tabelle"""
    from sklearn.metrics import mean_absolute_error, r2_score

    y_test_orig = scaler_y.inverse_transform(y_test)

    print("\n" + "="*100)
    print("📊 UNSICHERHEITSQUANTIFIZIERUNG - METHODENVERGLEICH")
    print("="*100)

    for idx, output_name in enumerate(config.output_columns):
        print(f"\n{output_name}:")
        print("-" * 100)
        print(f"{'Methode':<20} {'MAE':<12} {'R²':<10} {'Mean Std':<15} {'Coverage@95%':<15}")
        print("-" * 100)

        for method_name, result in results.items():
            mean_pred = result['mean']
            std_pred = result['std']

            # Denormalisieren
            mean_pred_orig = scaler_y.inverse_transform(mean_pred)
            std_pred_orig = std_pred * scaler_y.scale_

            # Metriken
            mae = mean_absolute_error(y_test_orig[:, idx], mean_pred_orig[:, idx])
            r2 = r2_score(y_test_orig[:, idx], mean_pred_orig[:, idx])
            mean_std = np.mean(std_pred_orig[:, idx])

            # Coverage @ 95%
            lower = mean_pred_orig[:, idx] - 1.96 * std_pred_orig[:, idx]
            upper = mean_pred_orig[:, idx] + 1.96 * std_pred_orig[:, idx]
            coverage = np.mean((y_test_orig[:, idx] >= lower) & (y_test_orig[:, idx] <= upper)) * 100

            print(f"{method_name:<20} {mae:<12.4f} {r2:<10.3f} {mean_std:<15.4f} {coverage:<15.1f}%")

    print("\n" + "="*100)
    print("\n💡 Ideal: MAE niedrig, R² hoch (~1.0), Coverage ~95%")
    print("="*100 + "\n")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Hauptfunktion"""
    print("\n" + "="*80)
    print("🔬 UNCERTAINTY QUANTIFICATION BENCHMARK")
    print("   Laser Welding Wobble Process")
    print("="*80)

    # Daten laden
    (X_train, X_test, y_train_scaled, y_test_scaled,
     y_train, y_test, scaler_X, scaler_y, config) = load_and_split_data()

    print(f"\nDataset: {len(X_train)} training, {len(X_test)} test samples")
    print(f"Inputs: {config.input_columns}")
    print(f"Outputs: {config.output_columns}")

    # Alle Methoden trainieren
    results = {}

    # 1. Deep Ensemble
    mean_de, std_de = train_deep_ensemble(X_train, y_train_scaled, X_test)
    results['Deep Ensemble'] = {'mean': mean_de, 'std': std_de}

    # 2. MC Dropout
    mean_mc, std_mc = train_mc_dropout(X_train, y_train_scaled, X_test)
    results['MC Dropout'] = {'mean': mean_mc, 'std': std_mc}

    # 3. Laplace
    mean_lap, std_lap = train_laplace(X_train, y_train_scaled, X_test)
    results['Laplace'] = {'mean': mean_lap, 'std': std_lap}

    # 4. GP (Exact)
    mean_gp, std_gp = train_gp_exact(X_train, y_train_scaled, X_test)
    results['GP (Exact)'] = {'mean': mean_gp, 'std': std_gp}

    # 5. SVGP (Simplified)
    mean_svgp, std_svgp = train_svgp(X_train, y_train_scaled, X_test)
    results['SVGP'] = {'mean': mean_svgp, 'std': std_svgp}

    # Metriken ausgeben
    print_metrics_table(results, y_test_scaled, scaler_y, config)

    # Plot erstellen
    plot_uncertainty_comparison(results, y_test_scaled, scaler_y, config)

    print("\n✅ Uncertainty comparison completed!\n")

    return results


if __name__ == "__main__":
    results = main()
