"""
Optimizer Benchmark Framework
=============================
Vergleicht verschiedene Optimierer auf Ersatzmodellen:
- Bayesian Optimization (BO)
- Genetische Algorithmen (GA)
- Differential Evolution (DE)
- Particle Swarm Optimization (PSO)

Metrik: Iterationen bis Zielfenster erreicht
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Callable
import time

class OptimizationTarget:
    """Definition eines Optimierungsziels"""
    def __init__(self, name: str, target_min: float, target_max: float, weight: float = 1.0):
        self.name = name
        self.target_min = target_min
        self.target_max = target_max
        self.weight = weight
        
    def in_target(self, value: float) -> bool:
        return self.target_min <= value <= self.target_max
    
    def distance_to_target(self, value: float) -> float:
        """Distanz zum Zielfenster (0 wenn drin)"""
        if value < self.target_min:
            return self.target_min - value
        elif value > self.target_max:
            return value - self.target_max
        return 0.0

class CostFunction:
    """Multi-Objective Kostenfunktion"""
    
    def __init__(self, targets: List[OptimizationTarget], mode='weighted_sum'):
        self.targets = targets
        self.mode = mode  # 'weighted_sum', 'constraint', 'pareto'
        
    def evaluate(self, predictions: np.ndarray) -> float:
        """
        Berechnet Kosten für gegebene Predictions
        predictions: Array der Vorhersagen für alle Zielgrößen
        """
        if self.mode == 'weighted_sum':
            return self._weighted_sum(predictions)
        elif self.mode == 'constraint':
            return self._constraint_based(predictions)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
    
    def _weighted_sum(self, predictions: np.ndarray) -> float:
        """Gewichtete Summe der Distanzen zu Zielfenstern"""
        total_cost = 0.0
        for i, target in enumerate(self.targets):
            dist = target.distance_to_target(predictions[i])
            total_cost += target.weight * dist
        return total_cost
    
    def _constraint_based(self, predictions: np.ndarray) -> float:
        """Constraint-basiert: Primärziel + Penalties für Verletzungen"""
        # Erstes Ziel ist primär (z.B. minimiere Spritzer)
        primary_cost = predictions[0] if len(predictions) > 0 else 0
        
        # Penalties für verletzte Constraints
        penalty = 0.0
        for i, target in enumerate(self.targets):
            dist = target.distance_to_target(predictions[i])
            if dist > 0:
                penalty += 1000 * dist * target.weight
        
        return primary_cost + penalty
    
    def all_targets_met(self, predictions: np.ndarray) -> bool:
        """Prüft ob alle Ziele erreicht sind"""
        for i, target in enumerate(self.targets):
            if not target.in_target(predictions[i]):
                return False
        return True


class BaseOptimizer(ABC):
    """Basis-Klasse für alle Optimierer"""
    
    def __init__(self, name: str, bounds: np.ndarray):
        self.name = name
        self.bounds = bounds  # Shape: (n_params, 2) mit [min, max]
        self.history = []
        
    @abstractmethod
    def suggest(self) -> np.ndarray:
        """Schlägt nächsten Punkt vor"""
        pass
    
    @abstractmethod
    def update(self, x: np.ndarray, y: float, predictions: np.ndarray):
        """Update mit neuem Ergebnis"""
        pass
    
    def reset(self):
        """Reset für neue Optimierung"""
        self.history = []


class RandomSearchOptimizer(BaseOptimizer):
    """Baseline: Random Search"""
    
    def __init__(self, bounds: np.ndarray):
        super().__init__("Random Search", bounds)
        
    def suggest(self) -> np.ndarray:
        return np.random.uniform(self.bounds[:, 0], self.bounds[:, 1])
    
    def update(self, x: np.ndarray, y: float, predictions: np.ndarray):
        self.history.append({'x': x, 'cost': y, 'predictions': predictions})


class GeneticAlgorithmOptimizer(BaseOptimizer):
    """Genetischer Algorithmus mit pymoo"""
    
    def __init__(self, bounds: np.ndarray, pop_size: int = 20):
        super().__init__("Genetic Algorithm", bounds)
        self.pop_size = pop_size
        self.population = None
        self.fitness = None
        self.generation = 0
        self._init_population()
        
    def _init_population(self):
        """Initialisiere zufällige Population"""
        n_params = len(self.bounds)
        self.population = np.random.uniform(
            self.bounds[:, 0], self.bounds[:, 1], 
            size=(self.pop_size, n_params)
        )
        self.fitness = np.full(self.pop_size, np.inf)
        self.eval_idx = 0
        
    def suggest(self) -> np.ndarray:
        """Nächstes Individuum zur Evaluation"""
        if self.eval_idx < self.pop_size:
            return self.population[self.eval_idx]
        else:
            # Neue Generation durch Selection, Crossover, Mutation
            self._evolve()
            self.eval_idx = 0
            return self.population[self.eval_idx]
    
    def update(self, x: np.ndarray, y: float, predictions: np.ndarray):
        self.fitness[self.eval_idx] = y
        self.history.append({'x': x, 'cost': y, 'predictions': predictions})
        self.eval_idx += 1
        
    def _evolve(self):
        """Evolution: Selection, Crossover, Mutation"""
        # Tournament Selection
        new_pop = []
        for _ in range(self.pop_size):
            # Tournament mit 3 Kandidaten
            candidates = np.random.choice(self.pop_size, 3, replace=False)
            winner = candidates[np.argmin(self.fitness[candidates])]
            new_pop.append(self.population[winner].copy())
        
        new_pop = np.array(new_pop)
        
        # Crossover (SBX)
        for i in range(0, self.pop_size - 1, 2):
            if np.random.random() < 0.9:  # Crossover probability
                alpha = np.random.random(len(self.bounds))
                child1 = alpha * new_pop[i] + (1 - alpha) * new_pop[i + 1]
                child2 = (1 - alpha) * new_pop[i] + alpha * new_pop[i + 1]
                new_pop[i], new_pop[i + 1] = child1, child2
        
        # Mutation (Polynomial)
        for i in range(self.pop_size):
            for j in range(len(self.bounds)):
                if np.random.random() < 0.1:  # Mutation probability
                    range_j = self.bounds[j, 1] - self.bounds[j, 0]
                    new_pop[i, j] += np.random.normal(0, 0.1 * range_j)
                    new_pop[i, j] = np.clip(new_pop[i, j], self.bounds[j, 0], self.bounds[j, 1])
        
        self.population = new_pop
        self.fitness = np.full(self.pop_size, np.inf)
        self.generation += 1
        
    def reset(self):
        super().reset()
        self._init_population()
        self.generation = 0


class BayesianOptimizer(BaseOptimizer):
    """Bayesian Optimization mit Gaussian Process"""
    
    def __init__(self, bounds: np.ndarray, n_initial: int = 10):
        super().__init__("Bayesian Optimization", bounds)
        self.n_initial = n_initial
        self.X_observed = []
        self.y_observed = []
        
    def suggest(self) -> np.ndarray:
        if len(self.X_observed) < self.n_initial:
            # Initial: Latin Hypercube oder Random
            return np.random.uniform(self.bounds[:, 0], self.bounds[:, 1])
        
        # Nach Initial-Phase: GP + Acquisition Function
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import Matern
            
            X = np.array(self.X_observed)
            y = np.array(self.y_observed)
            
            # GP fitten
            kernel = Matern(nu=2.5)
            gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
            gp.fit(X, y)
            
            # Expected Improvement maximieren via Random Search
            best_y = np.min(y)
            best_x = None
            best_ei = -np.inf
            
            for _ in range(1000):
                x_cand = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1])
                mu, sigma = gp.predict([x_cand], return_std=True)
                
                # Expected Improvement
                if sigma > 0:
                    z = (best_y - mu) / sigma
                    from scipy.stats import norm
                    ei = (best_y - mu) * norm.cdf(z) + sigma * norm.pdf(z)
                    if ei > best_ei:
                        best_ei = ei
                        best_x = x_cand
            
            return best_x if best_x is not None else np.random.uniform(
                self.bounds[:, 0], self.bounds[:, 1])
                
        except Exception as e:
            print(f"BO fallback to random: {e}")
            return np.random.uniform(self.bounds[:, 0], self.bounds[:, 1])
    
    def update(self, x: np.ndarray, y: float, predictions: np.ndarray):
        self.X_observed.append(x)
        self.y_observed.append(y)
        self.history.append({'x': x, 'cost': y, 'predictions': predictions})
        
    def reset(self):
        super().reset()
        self.X_observed = []
        self.y_observed = []


class BenchmarkRunner:
    """Führt Benchmark-Vergleiche durch"""
    
    def __init__(self, surrogate_model, targets: List[OptimizationTarget], 
                 bounds: np.ndarray, cost_mode: str = 'weighted_sum'):
        self.surrogate = surrogate_model
        self.cost_fn = CostFunction(targets, mode=cost_mode)
        self.bounds = bounds
        self.targets = targets
        
    def run_optimizer(self, optimizer: BaseOptimizer, max_iterations: int = 200,
                     n_runs: int = 10) -> Dict:
        """
        Führt Optimierung durch und misst Performance
        Returns: Dict mit Statistiken
        """
        iterations_to_target = []
        best_costs = []
        
        for run in range(n_runs):
            optimizer.reset()
            np.random.seed(run * 42)
            
            found_at = None
            best_cost = np.inf
            
            for i in range(max_iterations):
                # Vorschlag vom Optimierer
                x = optimizer.suggest()
                
                # Evaluation auf Ersatzmodell
                mean_pred, _ = self.surrogate.predict(x.reshape(1, -1))
                predictions = mean_pred[0]
                
                # Kosten berechnen
                cost = self.cost_fn.evaluate(predictions)
                best_cost = min(best_cost, cost)
                
                # Update Optimierer
                optimizer.update(x, cost, predictions)
                
                # Check ob Ziel erreicht
                if found_at is None and self.cost_fn.all_targets_met(predictions):
                    found_at = i + 1
                    
            iterations_to_target.append(found_at if found_at else max_iterations)
            best_costs.append(best_cost)
            
        return {
            'optimizer': optimizer.name,
            'iterations_mean': np.mean(iterations_to_target),
            'iterations_std': np.std(iterations_to_target),
            'iterations_median': np.median(iterations_to_target),
            'success_rate': sum(1 for x in iterations_to_target if x < max_iterations) / n_runs,
            'best_cost_mean': np.mean(best_costs),
            'all_iterations': iterations_to_target
        }
    
    def compare_optimizers(self, optimizers: List[BaseOptimizer], 
                          max_iterations: int = 200, n_runs: int = 10) -> pd.DataFrame:
        """Vergleicht mehrere Optimierer"""
        import pandas as pd
        
        results = []
        for opt in optimizers:
            print(f"\nBenchmarking {opt.name}...")
            result = self.run_optimizer(opt, max_iterations, n_runs)
            results.append(result)
            print(f"  Mean iterations: {result['iterations_mean']:.1f} ± {result['iterations_std']:.1f}")
            print(f"  Success rate: {result['success_rate']*100:.1f}%")
            
        return pd.DataFrame(results)



if __name__ == "__main__":
    from surrogate_model import DeepEnsembleSurrogate
    import os
    
    # Lade oder trainiere Ersatzmodell
    model_path = 'models/wobble_ensemble'
    
    if os.path.exists(model_path):
        print("Lade bestehendes Ersatzmodell...")
        surrogate = DeepEnsembleSurrogate.load(model_path)
    else:
        print("Trainiere neues Ersatzmodell...")
        df = pd.read_excel('Data/Laserweldingwobble_5paramter/Datenbank Laserschweißen Wobbleprozess.xlsx')
        
        input_cols = ['Laser power [W]', 'velocity [m/s]', 'Focal spot diameter [µm]', 
                      'Frequency [Hz]', 'Amplitude x [mm]']
        output_cols = ['Einschweißtiefe [mm]', 'Einschweißbreite [mm]', 'Spritzer [n/cm]']
        
        df_clean = df[input_cols + output_cols].dropna()
        X = df_clean[input_cols].values
        y = df_clean[output_cols].values
        
        surrogate = DeepEnsembleSurrogate(n_models=5, hidden_layers=[64, 32], epochs=500)
        surrogate.fit(X, y, input_names=input_cols, output_names=output_cols)
        surrogate.save(model_path)
    
    # Zielfenster definieren
    targets = [
        OptimizationTarget("Tiefe", target_min=1.8, target_max=2.2, weight=1.0),
        OptimizationTarget("Breite", target_min=1.8, target_max=2.2, weight=1.0),
        OptimizationTarget("Spritzer", target_min=0, target_max=10, weight=1.5)  # Höheres Gewicht
    ]
    
    # Bounds aus Daten
    df = pd.read_excel('Data/Laserweldingwobble_5paramter/Datenbank Laserschweißen Wobbleprozess.xlsx')
    input_cols = ['Laser power [W]', 'velocity [m/s]', 'Focal spot diameter [µm]', 
                  'Frequency [Hz]', 'Amplitude x [mm]']
    df_clean = df[input_cols].dropna()
    
    bounds = np.array([
        [df_clean[col].min(), df_clean[col].max()] for col in input_cols
    ])
    
    print("\n=== Parameter Bounds ===")
    for i, col in enumerate(input_cols):
        print(f"  {col}: [{bounds[i,0]:.2f}, {bounds[i,1]:.2f}]")
    
    print("\n=== Zielfenster ===")
    for t in targets:
        print(f"  {t.name}: [{t.target_min}, {t.target_max}]")
    
    # Optimierer erstellen
    optimizers = [
        RandomSearchOptimizer(bounds),
        GeneticAlgorithmOptimizer(bounds, pop_size=20),
        BayesianOptimizer(bounds, n_initial=10),
    ]
    
    # Benchmark
    print("\n" + "="*60)
    print("BENCHMARK: Iterationen bis Zielfenster erreicht")
    print("="*60)
    
    runner = BenchmarkRunner(surrogate, targets, bounds, cost_mode='weighted_sum')
    results = runner.compare_optimizers(optimizers, max_iterations=200, n_runs=10)
    
    print("\n=== ERGEBNISSE ===")
    print(results[['optimizer', 'iterations_mean', 'iterations_std', 'success_rate']].to_string())
    
    # Speichern
    results.to_csv('benchmark_results.csv', index=False)
    print("\nErgebnisse gespeichert in benchmark_results.csv")
