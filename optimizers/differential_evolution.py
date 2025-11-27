"""
Differential Evolution Optimizer
=================================
DE/rand/1/bin Strategie mit adaptiven Parametern
"""

import numpy as np
from .base_optimizer import BaseOptimizer


class DifferentialEvolutionOptimizer(BaseOptimizer):
    """Differential Evolution"""

    def __init__(self, bounds: np.ndarray, pop_size: int = 20,
                 F: float = 0.8, CR: float = 0.9, strategy: str = 'best1bin'):
        """
        Parameters
        ----------
        bounds : np.ndarray
            Parameter-Grenzen
        pop_size : int
            Populationsgröße
        F : float
            Differential weight (0-2, typisch 0.5-1.0)
        CR : float
            Crossover probability (0-1, typisch 0.8-1.0)
        strategy : str
            DE-Strategie: 'best1bin', 'rand1bin', 'best2bin'
        """
        super().__init__("Differential Evolution", bounds)
        self.pop_size = pop_size
        self.F = F
        self.CR = CR
        self.strategy = strategy
        self.population = None
        self.fitness = None
        self.generation = 0
        self.eval_idx = 0
        self.trial_vector = None
        self._init_population()

    def _init_population(self):
        """Initialisiere zufällige Population"""
        self.population = np.array([self._random_sample() for _ in range(self.pop_size)])
        self.fitness = np.full(self.pop_size, np.inf)
        self.eval_idx = 0
        self.generation = 0
        self.trial_vector = None

    def suggest(self) -> np.ndarray:
        """Schlägt nächsten Punkt vor"""
        # Initial Population evaluieren
        if self.generation == 0 and self.eval_idx < self.pop_size:
            return self.population[self.eval_idx].copy()

        # Trial Vector erzeugen
        if self.trial_vector is None:
            self.trial_vector = self._create_trial_vector(self.eval_idx % self.pop_size)

        return self.trial_vector.copy()

    def update(self, x: np.ndarray, y: float, predictions: np.ndarray = None):
        """Update mit Fitness-Wert"""
        current_idx = self.eval_idx % self.pop_size

        if self.generation == 0 and self.eval_idx < self.pop_size:
            # Initial Population
            self.fitness[current_idx] = y
        else:
            # Trial vs Target Selection
            if y < self.fitness[current_idx]:
                # Trial ist besser -> ersetze Target
                self.population[current_idx] = x.copy()
                self.fitness[current_idx] = y

            # Nächsten Trial vorbereiten
            self.trial_vector = None

            # Wenn alle evaluiert: neue Generation
            if (self.eval_idx + 1) % self.pop_size == 0:
                self.generation += 1

        self.history.append({
            'x': x.copy(),
            'cost': y,
            'predictions': predictions.copy() if predictions is not None else None,
            'iteration': self.iteration,
            'generation': self.generation
        })
        self.eval_idx += 1
        self.iteration += 1

    def _create_trial_vector(self, target_idx: int) -> np.ndarray:
        """Erzeugt Trial Vector gemäß DE-Strategie"""
        # Wähle drei verschiedene Individuen (nicht target_idx)
        candidates = [i for i in range(self.pop_size) if i != target_idx]

        if self.strategy == 'best1bin':
            # best/1/bin: v = best + F * (r1 - r2)
            best_idx = np.argmin(self.fitness)
            r1, r2 = np.random.choice(candidates, 2, replace=False)
            mutant = self.population[best_idx] + self.F * (self.population[r1] - self.population[r2])

        elif self.strategy == 'rand1bin':
            # rand/1/bin: v = r0 + F * (r1 - r2)
            r0, r1, r2 = np.random.choice(candidates, 3, replace=False)
            mutant = self.population[r0] + self.F * (self.population[r1] - self.population[r2])

        elif self.strategy == 'best2bin':
            # best/2/bin: v = best + F * (r1 - r2 + r3 - r4)
            best_idx = np.argmin(self.fitness)
            r1, r2, r3, r4 = np.random.choice(candidates, 4, replace=False)
            mutant = self.population[best_idx] + self.F * (
                self.population[r1] - self.population[r2] +
                self.population[r3] - self.population[r4]
            )
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        # Bounds einhalten
        mutant = self._clip_to_bounds(mutant)

        # Binomial Crossover
        trial = self.population[target_idx].copy()
        j_rand = np.random.randint(0, self.n_params)  # Mindestens ein Gen vom Mutant

        for j in range(self.n_params):
            if np.random.random() < self.CR or j == j_rand:
                trial[j] = mutant[j]

        return trial

    def reset(self):
        """Reset für neue Optimierung"""
        super().reset()
        self._init_population()
