"""
Genetic Algorithm Optimizer
============================
Evolutionärer Algorithmus mit Tournament Selection, SBX Crossover und Polynomial Mutation
"""

import numpy as np
from .base_optimizer import BaseOptimizer


class GeneticAlgorithmOptimizer(BaseOptimizer):
    """Genetischer Algorithmus"""

    def __init__(self, bounds: np.ndarray, pop_size: int = 20,
                 crossover_prob: float = 0.9, mutation_prob: float = 0.1):
        """
        Parameters
        ----------
        bounds : np.ndarray
            Parameter-Grenzen
        pop_size : int
            Populationsgröße
        crossover_prob : float
            Crossover-Wahrscheinlichkeit
        mutation_prob : float
            Mutations-Wahrscheinlichkeit pro Gen
        """
        super().__init__("Genetic Algorithm", bounds)
        self.pop_size = pop_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.population = None
        self.fitness = None
        self.generation = 0
        self.eval_idx = 0
        self._init_population()

    def _init_population(self):
        """Initialisiere zufällige Population"""
        self.population = np.array([self._random_sample() for _ in range(self.pop_size)])
        self.fitness = np.full(self.pop_size, np.inf)
        self.eval_idx = 0
        self.generation = 0

    def suggest(self) -> np.ndarray:
        """Nächstes Individuum zur Evaluation"""
        if self.eval_idx < self.pop_size:
            return self.population[self.eval_idx].copy()
        else:
            # Neue Generation erzeugen
            self._evolve()
            self.eval_idx = 0
            self.generation += 1
            return self.population[self.eval_idx].copy()

    def update(self, x: np.ndarray, y: float, predictions: np.ndarray = None):
        """Update mit Fitness-Wert"""
        self.fitness[self.eval_idx] = y
        self.history.append({
            'x': x.copy(),
            'cost': y,
            'predictions': predictions.copy() if predictions is not None else None,
            'iteration': self.iteration,
            'generation': self.generation
        })
        self.eval_idx += 1
        self.iteration += 1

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

        # Simulated Binary Crossover (SBX)
        for i in range(0, self.pop_size - 1, 2):
            if np.random.random() < self.crossover_prob:
                eta_c = 20  # Distribution index for crossover
                u = np.random.random(self.n_params)
                beta = np.where(u <= 0.5,
                                (2 * u) ** (1.0 / (eta_c + 1)),
                                (1.0 / (2 * (1 - u))) ** (1.0 / (eta_c + 1)))

                child1 = 0.5 * ((1 + beta) * new_pop[i] + (1 - beta) * new_pop[i + 1])
                child2 = 0.5 * ((1 - beta) * new_pop[i] + (1 + beta) * new_pop[i + 1])

                new_pop[i] = self._clip_to_bounds(child1)
                new_pop[i + 1] = self._clip_to_bounds(child2)

        # Polynomial Mutation
        for i in range(self.pop_size):
            for j in range(self.n_params):
                if np.random.random() < self.mutation_prob:
                    eta_m = 20  # Distribution index for mutation
                    u = np.random.random()
                    delta_max = (self.bounds[j, 1] - new_pop[i, j]) / (self.bounds[j, 1] - self.bounds[j, 0])
                    delta_min = (new_pop[i, j] - self.bounds[j, 0]) / (self.bounds[j, 1] - self.bounds[j, 0])

                    if u <= 0.5:
                        delta = (2 * u) ** (1.0 / (eta_m + 1)) - 1
                        delta = delta * delta_min
                    else:
                        delta = 1 - (2 * (1 - u)) ** (1.0 / (eta_m + 1))
                        delta = delta * delta_max

                    range_j = self.bounds[j, 1] - self.bounds[j, 0]
                    new_pop[i, j] += delta * range_j
                    new_pop[i, j] = np.clip(new_pop[i, j], self.bounds[j, 0], self.bounds[j, 1])

        self.population = new_pop
        self.fitness = np.full(self.pop_size, np.inf)

    def reset(self):
        """Reset für neue Optimierung"""
        super().reset()
        self._init_population()
