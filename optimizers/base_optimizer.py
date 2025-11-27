"""
Base Optimizer Class
====================
Abstrakte Basisklasse für alle Optimierer
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple


class BaseOptimizer(ABC):
    """Basis-Klasse für alle Optimierer"""

    def __init__(self, name: str, bounds: np.ndarray):
        """
        Parameters
        ----------
        name : str
            Name des Optimierers
        bounds : np.ndarray
            Parameter-Grenzen mit Shape (n_params, 2) [min, max]
        """
        self.name = name
        self.bounds = bounds
        self.n_params = len(bounds)
        self.history = []
        self.iteration = 0

    @abstractmethod
    def suggest(self) -> np.ndarray:
        """
        Schlägt nächsten Parametersatz vor

        Returns
        -------
        np.ndarray
            Vorgeschlagener Parametersatz
        """
        pass

    @abstractmethod
    def update(self, x: np.ndarray, y: float, predictions: np.ndarray = None):
        """
        Update mit neuem Ergebnis

        Parameters
        ----------
        x : np.ndarray
            Evaluierter Parametersatz
        y : float
            Kostenwert
        predictions : np.ndarray, optional
            Vorhersagen für alle Zielgrößen
        """
        pass

    def reset(self):
        """Reset für neue Optimierung"""
        self.history = []
        self.iteration = 0

    def get_best(self) -> Tuple[np.ndarray, float]:
        """
        Gibt besten gefundenen Punkt zurück

        Returns
        -------
        Tuple[np.ndarray, float]
            Beste Parameter und zugehöriger Kostenwert
        """
        if not self.history:
            return None, np.inf

        best_idx = np.argmin([h['cost'] for h in self.history])
        return self.history[best_idx]['x'], self.history[best_idx]['cost']

    def _clip_to_bounds(self, x: np.ndarray) -> np.ndarray:
        """Clippt Parameter auf gültige Grenzen"""
        return np.clip(x, self.bounds[:, 0], self.bounds[:, 1])

    def _random_sample(self) -> np.ndarray:
        """Zufälliger Sample innerhalb der Grenzen"""
        return np.random.uniform(self.bounds[:, 0], self.bounds[:, 1])
