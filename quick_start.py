"""
Quick Start Example
===================
Einfaches Beispiel für die Verwendung des Benchmark-Frameworks
"""

import numpy as np
from pathlib import Path

# Import Framework-Komponenten
from configs import load_database_config
from surrogate_model import DeepEnsembleSurrogate
from optimizers import (
    RandomSearchOptimizer,
    BayesianOptimizer,
    CMAESOptimizer
)
from benchmarks import BenchmarkRunner
from utils.visualization import plot_benchmark_results


def quick_benchmark_demo():
    """
    Schnelle Demo des Benchmark-Frameworks
    - Lädt Wobble-Datenbank
    - Trainiert/Lädt Ersatzmodell
    - Vergleicht 3 Optimierer
    - Erstellt Visualisierung
    """
    print("\n" + "="*70)
    print("QUICK START DEMO - Laser Process Optimization Benchmark")
    print("="*70 + "\n")

    # 1. Datenbank-Konfiguration laden
    print(">>> Step 1: Loading database configuration...")
    config = load_database_config('wobble')
    print(f"✓ Loaded: {config.name}")
    print(f"  - {len(config.input_columns)} inputs")
    print(f"  - {len(config.output_columns)} outputs")

    # 2. Daten laden
    print("\n>>> Step 2: Loading data...")
    X, y, df = config.load_data()
    print(f"✓ Loaded {len(df)} samples")

    # 3. Ersatzmodell laden oder trainieren
    print("\n>>> Step 3: Setting up surrogate model...")
    model_path = 'models/wobble_ensemble'

    if Path(model_path).exists():
        print(f"Loading existing model from {model_path}...")
        surrogate = DeepEnsembleSurrogate.load(model_path)
        print("✓ Model loaded!")
    else:
        print("Training new surrogate model (this may take a few minutes)...")
        surrogate = DeepEnsembleSurrogate(
            n_models=5,
            hidden_layers=[64, 32],
            epochs=300  # Reduziert für Demo
        )
        surrogate.fit(X, y,
                     input_names=config.input_columns,
                     output_names=config.output_columns)
        surrogate.save(model_path)
        print(f"✓ Model trained and saved to {model_path}")

    # 4. Test Prediction
    print("\n>>> Step 4: Testing surrogate model...")
    test_x = X[:1]
    mean, std = surrogate.predict(test_x)
    print("Test prediction (first sample):")
    for i, name in enumerate(config.output_columns):
        print(f"  {name}: {mean[0,i]:.3f} ± {std[0,i]:.3f}")

    # 5. Optimierer erstellen (nur 3 für schnelle Demo)
    print("\n>>> Step 5: Creating optimizers...")
    optimizers = [
        RandomSearchOptimizer(config.bounds),
        BayesianOptimizer(config.bounds, n_initial=5),
        CMAESOptimizer(config.bounds, pop_size=15)
    ]
    print(f"✓ Created {len(optimizers)} optimizers:")
    for opt in optimizers:
        print(f"  - {opt.name}")

    # 6. Benchmark durchführen (reduzierte Parameter für Demo)
    print("\n>>> Step 6: Running benchmark...")
    print("Settings:")
    print("  - Max iterations: 50")
    print("  - Runs per optimizer: 3")
    print("  - Cost function: weighted_sum")

    targets = config.get_optimization_targets()
    runner = BenchmarkRunner(
        surrogate,
        targets,
        config.bounds,
        cost_mode='weighted_sum'
    )

    results_df, detailed_results = runner.compare_optimizers(
        optimizers,
        max_iterations=50,
        n_runs=3,
        verbose=1
    )

    # 7. Ergebnisse anzeigen
    print("\n>>> Step 7: Results Summary")
    print("\n" + results_df.to_string(index=False))

    # 8. Visualisierung erstellen
    print("\n>>> Step 8: Creating visualization...")
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)

    plot_benchmark_results(
        results_df,
        metric='iterations_mean',
        title='Quick Demo: Optimizer Comparison',
        save_path=results_dir / 'quick_demo_comparison.png',
        show=False
    )
    print(f"✓ Visualization saved to {results_dir / 'quick_demo_comparison.png'}")

    print("\n" + "="*70)
    print("DEMO COMPLETED!")
    print("="*70)
    print("\nNext steps:")
    print("1. Run full benchmark: python run_benchmark.py --mode benchmark")
    print("2. Compare cost functions: python run_benchmark.py --mode cost_comparison")
    print("3. See README.md for more examples")
    print()


def minimal_example():
    """
    Minimales Beispiel für eigene Optimierung
    """
    print("\n" + "="*70)
    print("MINIMAL EXAMPLE - Single Optimizer Run")
    print("="*70 + "\n")

    # Konfiguration laden
    config = load_database_config('wobble')
    X, y, _ = config.load_data()

    # Ersatzmodell laden
    model_path = 'models/wobble_ensemble'
    if Path(model_path).exists():
        surrogate = DeepEnsembleSurrogate.load(model_path)
    else:
        print("Please run quick_benchmark_demo() first to train the model!")
        return

    # Einen Optimierer testen
    optimizer = BayesianOptimizer(config.bounds, n_initial=5)
    targets = config.get_optimization_targets()

    runner = BenchmarkRunner(surrogate, targets, config.bounds)
    result = runner.run_optimizer(
        optimizer,
        max_iterations=30,
        n_runs=2,
        verbose=2
    )

    print("\n" + "="*70)
    print("RESULTS:")
    print(f"  Mean iterations: {result['iterations_mean']:.1f}")
    print(f"  Success rate: {result['success_rate']*100:.0f}%")
    print(f"  Best cost: {result['best_cost_mean']:.4f}")
    print("="*70 + "\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'minimal':
        minimal_example()
    else:
        quick_benchmark_demo()
