"""
Main Benchmark Script
=====================
Umfassendes Benchmark-Framework für Laserprozess-Optimierung
"""

import numpy as np
import argparse
from pathlib import Path
import sys

# Eigene Module
from surrogate_model import DeepEnsembleSurrogate
from configs import load_database_config
from optimizers import (
    RandomSearchOptimizer,
    GeneticAlgorithmOptimizer,
    BayesianOptimizer,
    DifferentialEvolutionOptimizer,
    CMAESOptimizer,
    ParticleSwarmOptimizer
)
from benchmarks import BenchmarkRunner
from utils.visualization import (
    plot_multi_convergence,
    plot_benchmark_results,
    plot_objective_space
)


def train_or_load_surrogate(config, model_path: str = None, force_retrain: bool = False):
    """
    Trainiert neues Ersatzmodell oder lädt bestehendes

    Parameters
    ----------
    config : DatabaseConfig
        Datenbank-Konfiguration
    model_path : str, optional
        Pfad zum gespeicherten Modell
    force_retrain : bool
        Erzwingt Neutraining

    Returns
    -------
    DeepEnsembleSurrogate
    """
    if model_path is None:
        model_path = f'models/{config.name.lower().replace(" ", "_")}_ensemble'

    model_path_obj = Path(model_path)

    if model_path_obj.exists() and not force_retrain:
        print(f"\nLoading existing surrogate model from {model_path}...")
        surrogate = DeepEnsembleSurrogate.load(model_path)
    else:
        print(f"\nTraining new surrogate model...")
        X, y, df_clean = config.load_data()

        surrogate = DeepEnsembleSurrogate(
            n_models=5,
            hidden_layers=[64, 32],
            epochs=500
        )
        surrogate.fit(X, y,
                     input_names=config.input_columns,
                     output_names=config.output_columns)

        surrogate.save(model_path)
        print(f"Surrogate model saved to {model_path}")

    return surrogate


def create_optimizers(bounds):
    """
    Erstellt alle Optimierer für Benchmark

    Parameters
    ----------
    bounds : np.ndarray
        Parameter-Grenzen

    Returns
    -------
    List[BaseOptimizer]
    """
    optimizers = [
        RandomSearchOptimizer(bounds),
        GeneticAlgorithmOptimizer(bounds, pop_size=20),
        BayesianOptimizer(bounds, n_initial=10),
        DifferentialEvolutionOptimizer(bounds, pop_size=20, strategy='best1bin'),
        CMAESOptimizer(bounds, pop_size=None),
        ParticleSwarmOptimizer(bounds, n_particles=20)
    ]
    return optimizers


def run_full_benchmark(database: str = 'wobble',
                      cost_mode: str = 'weighted_sum',
                      max_iterations: int = 200,
                      n_runs: int = 10,
                      force_retrain: bool = False,
                      visualize: bool = True):
    """
    Führt vollständigen Benchmark durch

    Parameters
    ----------
    database : str
        Datenbank-Name ('wobble' oder 'welding_3param')
    cost_mode : str
        Kostenfunktions-Modus
    max_iterations : int
        Max Iterationen pro Run
    n_runs : int
        Anzahl Runs pro Optimierer
    force_retrain : bool
        Erzwingt Neutraining des Ersatzmodells
    visualize : bool
        Ob Plots erstellt werden sollen
    """
    print("\n" + "="*70)
    print("LASER PROCESS OPTIMIZATION BENCHMARK")
    print("="*70)

    # 1. Konfiguration laden
    print(f"\n>>> Loading database configuration: {database}")
    config = load_database_config(database)
    config.print_info()

    # 2. Daten laden (für Bounds)
    X, y, df = config.load_data()
    bounds = config.bounds
    targets = config.get_optimization_targets()

    # 3. Ersatzmodell trainieren/laden
    surrogate = train_or_load_surrogate(config, force_retrain=force_retrain)

    # 4. Optimierer erstellen
    print(f"\n>>> Creating optimizers...")
    optimizers = create_optimizers(bounds)
    print(f"Created {len(optimizers)} optimizers:")
    for opt in optimizers:
        print(f"  - {opt.name}")

    # 5. Benchmark durchführen
    print(f"\n>>> Running benchmark...")
    print(f"  Cost mode: {cost_mode}")
    print(f"  Max iterations: {max_iterations}")
    print(f"  Runs per optimizer: {n_runs}")

    runner = BenchmarkRunner(surrogate, targets, bounds, cost_mode=cost_mode)
    results_df, detailed_results = runner.compare_optimizers(
        optimizers,
        max_iterations=max_iterations,
        n_runs=n_runs,
        verbose=1
    )

    # 6. Visualisierungen
    if visualize:
        print(f"\n>>> Creating visualizations...")
        results_dir = Path('results')
        results_dir.mkdir(exist_ok=True)

        # Convergence Comparison
        histories = {}
        for opt_name, result in detailed_results.items():
            # Nimm beste Run für Visualisierung
            best_run_idx = np.argmin(result['all_costs'])
            best_solution = result['best_solutions'][best_run_idx]
            # Rekonstruiere History vom besten Run
            # (Hier vereinfacht - in echter Implementation History per Run speichern)

        # Benchmark Results Bar Plot
        plot_benchmark_results(
            results_df,
            metric='iterations_mean',
            title=f'Benchmark Results - {config.name} ({cost_mode})',
            save_path=results_dir / 'benchmark_comparison.png',
            show=False
        )

        plot_benchmark_results(
            results_df,
            metric='success_rate',
            title=f'Success Rate - {config.name}',
            save_path=results_dir / 'success_rates.png',
            show=False
        )

        print(f"Visualizations saved to {results_dir}/")

    print("\n" + "="*70)
    print("BENCHMARK COMPLETED")
    print("="*70)

    return results_df, detailed_results


def compare_cost_functions(database: str = 'wobble',
                          optimizer: str = 'bayesian',
                          max_iterations: int = 200,
                          n_runs: int = 5):
    """
    Vergleicht verschiedene Kostenfunktionen

    Parameters
    ----------
    database : str
        Datenbank-Name
    optimizer : str
        Optimierer ('bayesian', 'genetic', 'cmaes')
    max_iterations : int
        Max Iterationen
    n_runs : int
        Anzahl Runs
    """
    print("\n" + "="*70)
    print("COST FUNCTION COMPARISON")
    print("="*70)

    # Config laden
    config = load_database_config(database)
    X, y, df = config.load_data()
    bounds = config.bounds
    targets = config.get_optimization_targets()

    # Ersatzmodell laden
    surrogate = train_or_load_surrogate(config)

    # Optimierer auswählen
    optimizer_map = {
        'bayesian': BayesianOptimizer,
        'genetic': GeneticAlgorithmOptimizer,
        'cmaes': CMAESOptimizer,
        'differential': DifferentialEvolutionOptimizer
    }

    if optimizer.lower() not in optimizer_map:
        raise ValueError(f"Unknown optimizer: {optimizer}")

    optimizer_class = optimizer_map[optimizer.lower()]

    # Cost Modes
    cost_modes = ['weighted_sum', 'constraint', 'penalty_squared', 'augmented_tchebycheff']

    # Benchmark
    runner = BenchmarkRunner(surrogate, targets, bounds)
    results_df = runner.evaluate_cost_functions(
        optimizer_class,
        cost_modes,
        max_iterations=max_iterations,
        n_runs=n_runs,
        pop_size=20 if optimizer in ['genetic', 'differential'] else None
    )

    print("\nCost function comparison completed!")
    return results_df


def main():
    """Main Entry Point"""
    parser = argparse.ArgumentParser(
        description='Laser Process Optimization Benchmark Framework'
    )

    parser.add_argument(
        '--database', '-d',
        type=str,
        default='wobble',
        choices=['wobble', 'welding_3param'],
        help='Database to use'
    )

    parser.add_argument(
        '--mode', '-m',
        type=str,
        default='benchmark',
        choices=['benchmark', 'cost_comparison', 'info'],
        help='Run mode'
    )

    parser.add_argument(
        '--cost-function', '-c',
        type=str,
        default='weighted_sum',
        choices=['weighted_sum', 'constraint', 'penalty_squared', 'augmented_tchebycheff'],
        help='Cost function mode'
    )

    parser.add_argument(
        '--max-iterations', '-i',
        type=int,
        default=200,
        help='Maximum iterations per run'
    )

    parser.add_argument(
        '--n-runs', '-r',
        type=int,
        default=10,
        help='Number of runs per optimizer'
    )

    parser.add_argument(
        '--force-retrain',
        action='store_true',
        help='Force retraining of surrogate model'
    )

    parser.add_argument(
        '--no-visualize',
        action='store_true',
        help='Disable visualizations'
    )

    parser.add_argument(
        '--optimizer',
        type=str,
        default='bayesian',
        choices=['bayesian', 'genetic', 'cmaes', 'differential'],
        help='Optimizer for cost function comparison'
    )

    args = parser.parse_args()

    if args.mode == 'info':
        # Nur Info ausgeben
        config = load_database_config(args.database)
        config.print_info()
        X, y, df = config.load_data()

    elif args.mode == 'benchmark':
        # Vollständiger Benchmark
        run_full_benchmark(
            database=args.database,
            cost_mode=args.cost_function,
            max_iterations=args.max_iterations,
            n_runs=args.n_runs,
            force_retrain=args.force_retrain,
            visualize=not args.no_visualize
        )

    elif args.mode == 'cost_comparison':
        # Cost Function Vergleich
        compare_cost_functions(
            database=args.database,
            optimizer=args.optimizer,
            max_iterations=args.max_iterations,
            n_runs=args.n_runs
        )


if __name__ == "__main__":
    main()
