"""
Benchmark Runner
================
Führt Benchmark-Vergleiche verschiedener Optimierer durch
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from pathlib import Path
import time
from datetime import datetime

from optimizers.base_optimizer import BaseOptimizer
from utils.cost_functions import CostFunction
from utils.optimization_target import OptimizationTarget


class BenchmarkRunner:
    """Führt systematische Benchmark-Vergleiche durch"""

    def __init__(self, surrogate_model, targets: List[OptimizationTarget],
                 bounds: np.ndarray, cost_mode: str = 'weighted_sum'):
        """
        Parameters
        ----------
        surrogate_model
            Trainiertes Ersatzmodell (DeepEnsembleSurrogate)
        targets : List[OptimizationTarget]
            Optimierungsziele mit Zielfenstern
        bounds : np.ndarray
            Parameter-Grenzen (n_params, 2)
        cost_mode : str
            Kostenfunktions-Modus
        """
        self.surrogate = surrogate_model
        self.cost_fn = CostFunction(targets, mode=cost_mode)
        self.bounds = bounds
        self.targets = targets
        self.cost_mode = cost_mode

    def run_optimizer(self, optimizer: BaseOptimizer, max_iterations: int = 200,
                     n_runs: int = 10, verbose: int = 1,
                     early_stopping: bool = True) -> Dict:
        """
        Führt Optimierung mit einem Optimierer durch

        Parameters
        ----------
        optimizer : BaseOptimizer
            Zu testender Optimierer
        max_iterations : int
            Maximale Iterationen pro Run
        n_runs : int
            Anzahl unabhängiger Runs
        verbose : int
            Verbosity Level (0: still, 1: progress, 2: detailed)
        early_stopping : bool
            Stop wenn Ziel erreicht

        Returns
        -------
        Dict
            Benchmark-Ergebnisse mit Statistiken
        """
        if verbose >= 1:
            print(f"\n{'='*60}")
            print(f"Benchmarking: {optimizer.name}")
            print(f"{'='*60}")

        iterations_to_target = []
        best_costs = []
        best_solutions = []
        success_count = 0
        total_time = 0

        for run in range(n_runs):
            if verbose >= 1:
                print(f"\nRun {run+1}/{n_runs}...")

            optimizer.reset()
            np.random.seed(run * 42)

            start_time = time.time()
            found_at = None
            best_cost = np.inf
            best_x = None
            best_pred = None

            for i in range(max_iterations):
                # Vorschlag vom Optimierer
                x = optimizer.suggest()

                # Evaluation auf Ersatzmodell
                mean_pred, std_pred = self.surrogate.predict(x.reshape(1, -1))
                predictions = mean_pred[0]

                # Kosten berechnen
                cost = self.cost_fn.evaluate(predictions)

                # Update Best
                if cost < best_cost:
                    best_cost = cost
                    best_x = x.copy()
                    best_pred = predictions.copy()

                # Update Optimierer
                optimizer.update(x, cost, predictions)

                # Check ob Ziel erreicht
                if found_at is None and self.cost_fn.all_targets_met(predictions):
                    found_at = i + 1
                    if verbose >= 2:
                        print(f"  ✓ Target reached at iteration {found_at}")
                    if early_stopping:
                        break

            run_time = time.time() - start_time
            total_time += run_time

            # Speichere Ergebnisse
            if found_at is not None:
                iterations_to_target.append(found_at)
                success_count += 1
            else:
                iterations_to_target.append(max_iterations)

            best_costs.append(best_cost)
            best_solutions.append({
                'x': best_x,
                'cost': best_cost,
                'predictions': best_pred,
                'run': run
            })

            if verbose >= 2:
                print(f"  Best cost: {best_cost:.4f} | Time: {run_time:.2f}s")

        # Statistiken berechnen
        results = {
            'optimizer': optimizer.name,
            'cost_mode': self.cost_mode,
            'n_runs': n_runs,
            'max_iterations': max_iterations,

            # Iterations Metrics
            'iterations_mean': np.mean(iterations_to_target),
            'iterations_std': np.std(iterations_to_target),
            'iterations_median': np.median(iterations_to_target),
            'iterations_min': np.min(iterations_to_target),
            'iterations_max': np.max(iterations_to_target),

            # Cost Metrics
            'best_cost_mean': np.mean(best_costs),
            'best_cost_std': np.std(best_costs),
            'best_cost_min': np.min(best_costs),
            'best_cost_max': np.max(best_costs),

            # Success Rate
            'success_rate': success_count / n_runs,
            'n_successes': success_count,

            # Timing
            'total_time': total_time,
            'time_per_run': total_time / n_runs,

            # Detailed Data
            'all_iterations': iterations_to_target,
            'all_costs': best_costs,
            'best_solutions': best_solutions,
        }

        if verbose >= 1:
            print(f"\n{'='*60}")
            print(f"Results for {optimizer.name}:")
            print(f"  Iterations: {results['iterations_mean']:.1f} ± {results['iterations_std']:.1f}")
            print(f"  Success Rate: {results['success_rate']*100:.1f}% ({success_count}/{n_runs})")
            print(f"  Best Cost: {results['best_cost_mean']:.4f} ± {results['best_cost_std']:.4f}")
            print(f"  Time per Run: {results['time_per_run']:.2f}s")
            print(f"{'='*60}")

        return results

    def compare_optimizers(self, optimizers: List[BaseOptimizer],
                          max_iterations: int = 200, n_runs: int = 10,
                          verbose: int = 1, save_results: bool = True,
                          results_dir: str = 'results') -> pd.DataFrame:
        """
        Vergleicht mehrere Optimierer

        Parameters
        ----------
        optimizers : List[BaseOptimizer]
            Liste von Optimierern
        max_iterations : int
            Maximale Iterationen
        n_runs : int
            Anzahl Runs pro Optimierer
        verbose : int
            Verbosity Level
        save_results : bool
            Ob Ergebnisse gespeichert werden sollen
        results_dir : str
            Verzeichnis für Ergebnisse

        Returns
        -------
        pd.DataFrame
            Vergleichstabelle
        """
        print(f"\n{'#'*70}")
        print(f"# BENCHMARK COMPARISON")
        print(f"# Optimizers: {len(optimizers)}")
        print(f"# Runs per optimizer: {n_runs}")
        print(f"# Max iterations: {max_iterations}")
        print(f"# Cost mode: {self.cost_mode}")
        print(f"{'#'*70}\n")

        results = []
        detailed_results = {}

        for opt in optimizers:
            result = self.run_optimizer(opt, max_iterations, n_runs, verbose)
            results.append(result)
            detailed_results[opt.name] = result

        # DataFrame erstellen
        df = pd.DataFrame([{
            'optimizer': r['optimizer'],
            'iterations_mean': r['iterations_mean'],
            'iterations_std': r['iterations_std'],
            'iterations_median': r['iterations_median'],
            'success_rate': r['success_rate'],
            'best_cost_mean': r['best_cost_mean'],
            'best_cost_std': r['best_cost_std'],
            'time_per_run': r['time_per_run']
        } for r in results])

        # Sortiere nach Iterations Mean
        df = df.sort_values('iterations_mean')

        # Ausgabe
        print(f"\n{'='*70}")
        print("FINAL COMPARISON")
        print(f"{'='*70}")
        print(df.to_string(index=False))
        print(f"{'='*70}\n")

        # Speichern
        if save_results:
            Path(results_dir).mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # CSV
            csv_path = Path(results_dir) / f"benchmark_comparison_{timestamp}.csv"
            df.to_csv(csv_path, index=False)
            print(f"Saved results to: {csv_path}")

            # Detaillierte Ergebnisse als JSON
            import json
            json_path = Path(results_dir) / f"benchmark_detailed_{timestamp}.json"
            # Konvertiere numpy arrays zu Listen für JSON
            json_results = {}
            for name, res in detailed_results.items():
                json_res = res.copy()
                # Entferne best_solutions (zu komplex für JSON)
                json_res.pop('best_solutions', None)
                # Konvertiere Arrays
                for key in ['all_iterations', 'all_costs']:
                    if key in json_res:
                        json_res[key] = [float(x) for x in json_res[key]]
                json_results[name] = json_res

            with open(json_path, 'w') as f:
                json.dump(json_results, f, indent=2)
            print(f"Saved detailed results to: {json_path}")

        return df, detailed_results

    def evaluate_cost_functions(self, optimizer_class, cost_modes: List[str],
                               max_iterations: int = 200, n_runs: int = 5,
                               **optimizer_kwargs) -> pd.DataFrame:
        """
        Vergleicht verschiedene Kostenfunktionen mit demselben Optimierer

        Parameters
        ----------
        optimizer_class : class
            Optimierer-Klasse (z.B. BayesianOptimizer)
        cost_modes : List[str]
            Zu testende Kostenfunktions-Modi
        max_iterations : int
            Max Iterationen
        n_runs : int
            Anzahl Runs
        **optimizer_kwargs
            Kwargs für Optimierer-Konstruktor

        Returns
        -------
        pd.DataFrame
            Vergleichstabelle
        """
        print(f"\n{'='*60}")
        print(f"Comparing Cost Functions with {optimizer_class.__name__}")
        print(f"{'='*60}\n")

        results = []

        for mode in cost_modes:
            print(f"\n>>> Testing cost mode: {mode}")

            # Neuer Runner mit dieser Kostenfunktion
            runner = BenchmarkRunner(self.surrogate, self.targets,
                                    self.bounds, cost_mode=mode)

            # Optimierer erstellen
            optimizer = optimizer_class(self.bounds, **optimizer_kwargs)

            # Benchmark
            result = runner.run_optimizer(optimizer, max_iterations, n_runs, verbose=1)
            result['cost_mode'] = mode
            results.append(result)

        # DataFrame
        df = pd.DataFrame([{
            'cost_mode': r['cost_mode'],
            'iterations_mean': r['iterations_mean'],
            'success_rate': r['success_rate'],
            'best_cost_mean': r['best_cost_mean']
        } for r in results])

        print(f"\n{'='*60}")
        print("Cost Function Comparison:")
        print(df.to_string(index=False))
        print(f"{'='*60}\n")

        return df
