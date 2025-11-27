"""
Optimization Target
===================
Definition von Optimierungszielen mit Zielfenstern
"""

import numpy as np
from typing import Optional


class OptimizationTarget:
    """Definition eines Optimierungsziels mit Zielfenster"""

    def __init__(self, name: str, target_min: float, target_max: float,
                 weight: float = 1.0, minimize: bool = True):
        """
        Parameters
        ----------
        name : str
            Name des Ziels
        target_min : float
            Minimale erlaubte Grenze
        target_max : float
            Maximale erlaubte Grenze
        weight : float
            Gewichtung bei Multi-Objective (default: 1.0)
        minimize : bool
            True wenn minimiert werden soll, False für Maximierung
        """
        self.name = name
        self.target_min = target_min
        self.target_max = target_max
        self.weight = weight
        self.minimize = minimize

    def in_target(self, value: float) -> bool:
        """
        Prüft ob Wert im Zielfenster liegt

        Parameters
        ----------
        value : float
            Zu prüfender Wert

        Returns
        -------
        bool
            True wenn im Zielfenster
        """
        return self.target_min <= value <= self.target_max

    def distance_to_target(self, value: float) -> float:
        """
        Berechnet Distanz zum Zielfenster

        Parameters
        ----------
        value : float
            Zu prüfender Wert

        Returns
        -------
        float
            Distanz zum Zielfenster (0 wenn drin)
        """
        if value < self.target_min:
            return self.target_min - value
        elif value > self.target_max:
            return value - self.target_max
        return 0.0

    def normalized_distance(self, value: float) -> float:
        """
        Normalisierte Distanz (relativ zur Fensterbreite)

        Parameters
        ----------
        value : float
            Zu prüfender Wert

        Returns
        -------
        float
            Normalisierte Distanz
        """
        dist = self.distance_to_target(value)
        window_size = self.target_max - self.target_min
        return dist / window_size if window_size > 0 else dist

    def __repr__(self):
        return f"Target('{self.name}': [{self.target_min}, {self.target_max}], w={self.weight})"
