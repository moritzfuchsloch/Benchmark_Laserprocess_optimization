"""
CMA-ES Optimizer
================
Covariance Matrix Adaptation Evolution Strategy
"""

import numpy as np
from .base_optimizer import BaseOptimizer


class CMAESOptimizer(BaseOptimizer):
    """CMA-ES (Covariance Matrix Adaptation Evolution Strategy)"""

    def __init__(self, bounds: np.ndarray, pop_size: int = None, sigma0: float = 0.3):
        """
        Parameters
        ----------
        bounds : np.ndarray
            Parameter-Grenzen
        pop_size : int, optional
            Populationsgröße (default: 4 + floor(3*log(n)))
        sigma0 : float
            Initiale Schrittweite (relativ zum Suchraum)
        """
        super().__init__("CMA-ES", bounds)

        # Standard-Population Size
        if pop_size is None:
            pop_size = 4 + int(3 * np.log(self.n_params))
        self.pop_size = pop_size

        # Initialisierung
        self.mean = None
        self.sigma = sigma0
        self.C = None  # Covariance Matrix
        self.pc = None  # Evolution Path für C
        self.ps = None  # Evolution Path für sigma
        self.generation = 0
        self.eval_idx = 0
        self.population = None
        self.fitness = None

        # Strategie-Parameter
        self._init_strategy_parameters()
        self._init_cmaes()

    def _init_strategy_parameters(self):
        """CMA-ES Strategie-Parameter"""
        n = self.n_params
        lam = self.pop_size

        # Selection
        mu = lam // 2
        self.mu = mu
        self.weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.weights /= np.sum(self.weights)
        self.mueff = 1.0 / np.sum(self.weights ** 2)

        # Adaptation
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs

        # Expectation of ||N(0,I)||
        self.chiN = np.sqrt(n) * (1 - 1.0 / (4 * n) + 1.0 / (21 * n ** 2))

    def _init_cmaes(self):
        """Initialisiere CMA-ES State"""
        # Mean: Mitte des Suchraums
        self.mean = (self.bounds[:, 0] + self.bounds[:, 1]) / 2.0

        # Covariance Matrix
        self.C = np.eye(self.n_params)
        self.B = np.eye(self.n_params)  # Eigenvektoren
        self.D = np.ones(self.n_params)  # sqrt(Eigenwerte)

        # Evolution Paths
        self.pc = np.zeros(self.n_params)
        self.ps = np.zeros(self.n_params)

        # Population
        self.population = []
        self.fitness = []
        self.eval_idx = 0
        self.generation = 0

    def suggest(self) -> np.ndarray:
        """Generiert nächsten Kandidaten"""
        if self.eval_idx >= self.pop_size:
            # Neue Generation: Update und neu samplen
            self._update_distribution()
            self.population = []
            self.fitness = []
            self.eval_idx = 0
            self.generation += 1

        # Sample aus aktueller Distribution
        z = np.random.randn(self.n_params)
        y = self.B @ (self.D * z)
        x = self.mean + self.sigma * y

        # Bounds einhalten
        x = self._clip_to_bounds(x)

        # Speichere (für Update)
        self.population.append((x, y, z))

        return x

    def update(self, x: np.ndarray, y: float, predictions: np.ndarray = None):
        """Update mit Fitness-Wert"""
        self.fitness.append(y)
        self.history.append({
            'x': x.copy(),
            'cost': y,
            'predictions': predictions.copy() if predictions is not None else None,
            'iteration': self.iteration,
            'generation': self.generation
        })
        self.eval_idx += 1
        self.iteration += 1

    def _update_distribution(self):
        """Update der CMA-ES Distribution"""
        if len(self.fitness) == 0:
            return

        # Sortiere nach Fitness
        sorted_indices = np.argsort(self.fitness)

        # Selection: Beste mu Individuen
        x_old = self.mean.copy()
        y_weighted = np.zeros(self.n_params)

        for i in range(self.mu):
            idx = sorted_indices[i]
            _, y, _ = self.population[idx]
            y_weighted += self.weights[i] * y

        # Update Mean
        self.mean = x_old + self.sigma * y_weighted
        self.mean = self._clip_to_bounds(self.mean)

        # Evolution Path für sigma
        C_invsqrt = self.B @ np.diag(1.0 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + \
                  np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (C_invsqrt @ y_weighted)

        # Evolution Path für C
        hsig = (np.linalg.norm(self.ps) /
                np.sqrt(1 - (1 - self.cs) ** (2 * (self.generation + 1))) / self.chiN
                < 1.4 + 2.0 / (self.n_params + 1))

        self.pc = (1 - self.cc) * self.pc + \
                  hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * y_weighted

        # Update Covariance Matrix
        artmp = np.array([self.population[sorted_indices[i]][1] for i in range(self.mu)])
        self.C = (1 - self.c1 - self.cmu) * self.C + \
                 self.c1 * (np.outer(self.pc, self.pc) +
                            (1 - hsig) * self.cc * (2 - self.cc) * self.C) + \
                 self.cmu * (artmp.T @ np.diag(self.weights) @ artmp)

        # Update sigma
        self.sigma = self.sigma * np.exp((self.cs / self.damps) *
                                          (np.linalg.norm(self.ps) / self.chiN - 1))

        # Eigendecomposition
        self.C = (self.C + self.C.T) / 2  # Sicherstellen dass C symmetrisch
        eigenvalues, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(eigenvalues, 1e-10))

    def reset(self):
        """Reset für neue Optimierung"""
        super().reset()
        self._init_cmaes()
