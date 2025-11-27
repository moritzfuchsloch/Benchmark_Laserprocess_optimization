"""
Bayesian Optimization
=====================
Gaussian Process basierte Optimierung mit Expected Improvement
"""

import numpy as np
from .base_optimizer import BaseOptimizer


class BayesianOptimizer(BaseOptimizer):
    """Bayesian Optimization mit GP und Expected Improvement"""

    def __init__(self, bounds: np.ndarray, n_initial: int = 10, xi: float = 0.01):
        """
        Parameters
        ----------
        bounds : np.ndarray
            Parameter-Grenzen
        n_initial : int
            Anzahl initialer Random Samples
        xi : float
            Exploration-Exploitation Trade-off (Expected Improvement)
        """
        super().__init__("Bayesian Optimization", bounds)
        self.n_initial = n_initial
        self.xi = xi
        self.X_observed = []
        self.y_observed = []

    def suggest(self) -> np.ndarray:
        """Schlägt nächsten Punkt via GP + EI vor"""
        if len(self.X_observed) < self.n_initial:
            # Initial: Random Sampling
            return self._random_sample()

        # Nach Initial-Phase: GP + Acquisition Function
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
            from scipy.stats import norm

            X = np.array(self.X_observed)
            y = np.array(self.y_observed).reshape(-1, 1)

            # GP mit Matern Kernel fitten
            kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-5)
            gp = GaussianProcessRegressor(
                kernel=kernel,
                n_restarts_optimizer=10,
                normalize_y=True,
                alpha=1e-6
            )
            gp.fit(X, y)

            # Expected Improvement maximieren
            best_y = np.min(y)
            best_x = None
            best_ei = -np.inf

            # Random Search über EI
            n_candidates = 1000
            candidates = np.array([self._random_sample() for _ in range(n_candidates)])

            mu, sigma = gp.predict(candidates, return_std=True)
            mu = mu.flatten()

            # Expected Improvement
            with np.errstate(divide='ignore'):
                Z = (best_y - mu - self.xi) / sigma
                ei = (best_y - mu - self.xi) * norm.cdf(Z) + sigma * norm.pdf(Z)
                ei[sigma == 0.0] = 0.0

            # Punkt mit höchstem EI
            best_idx = np.argmax(ei)
            return candidates[best_idx]

        except Exception as e:
            print(f"BO fallback to random: {e}")
            return self._random_sample()

    def update(self, x: np.ndarray, y: float, predictions: np.ndarray = None):
        """Update mit neuem Ergebnis"""
        self.X_observed.append(x.copy())
        self.y_observed.append(y)
        self.history.append({
            'x': x.copy(),
            'cost': y,
            'predictions': predictions.copy() if predictions is not None else None,
            'iteration': self.iteration
        })
        self.iteration += 1

    def reset(self):
        """Reset für neue Optimierung"""
        super().reset()
        self.X_observed = []
        self.y_observed = []
