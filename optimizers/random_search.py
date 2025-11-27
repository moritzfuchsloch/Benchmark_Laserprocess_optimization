"""
Random Search Optimizer
========================
Baseline: Zufällige Suche im Parameterraum
"""

import numpy as np
from .base_optimizer import BaseOptimizer


class RandomSearchOptimizer(BaseOptimizer):
    """Random Search als Baseline"""

    def __init__(self, bounds: np.ndarray):
        super().__init__("Random Search", bounds)

    def suggest(self) -> np.ndarray:
        """Schlägt zufälligen Punkt vor"""
        return self._random_sample()

    def update(self, x: np.ndarray, y: float, predictions: np.ndarray = None):
        """Speichert Ergebnis"""
        self.history.append({
            'x': x.copy(),
            'cost': y,
            'predictions': predictions.copy() if predictions is not None else None,
            'iteration': self.iteration
        })
        self.iteration += 1
