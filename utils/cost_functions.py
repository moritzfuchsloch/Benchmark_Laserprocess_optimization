"""
Cost Functions
==============
Verschiedene Kostenfunktionen für Multi-Objective Optimierung
"""

import numpy as np
from typing import List
from .optimization_target import OptimizationTarget


class CostFunction:
    """Multi-Objective Kostenfunktion mit verschiedenen Modi"""

    def __init__(self, targets: List[OptimizationTarget], mode: str = 'weighted_sum'):
        """
        Parameters
        ----------
        targets : List[OptimizationTarget]
            Liste von Optimierungszielen
        mode : str
            Kostenfunktions-Modus:
            - 'weighted_sum': Gewichtete Summe der Distanzen
            - 'constraint': Primärziel + Penalties für Constraint-Verletzungen
            - 'augmented_tchebycheff': Tchebycheff mit Augmentation
            - 'penalty_squared': Quadratische Penalties außerhalb Zielfenster
        """
        self.targets = targets
        self.mode = mode

        # Validierung
        valid_modes = ['weighted_sum', 'constraint', 'augmented_tchebycheff', 'penalty_squared']
        if mode not in valid_modes:
            raise ValueError(f"Unknown mode: {mode}. Valid: {valid_modes}")

    def evaluate(self, predictions: np.ndarray) -> float:
        """
        Berechnet Kosten für gegebene Predictions

        Parameters
        ----------
        predictions : np.ndarray
            Array der Vorhersagen für alle Zielgrößen

        Returns
        -------
        float
            Kostenwert (niedriger ist besser)
        """
        if self.mode == 'weighted_sum':
            return self._weighted_sum(predictions)
        elif self.mode == 'constraint':
            return self._constraint_based(predictions)
        elif self.mode == 'augmented_tchebycheff':
            return self._augmented_tchebycheff(predictions)
        elif self.mode == 'penalty_squared':
            return self._penalty_squared(predictions)

    def _weighted_sum(self, predictions: np.ndarray) -> float:
        """
        Gewichtete Summe der Distanzen zu Zielfenstern

        Gut für: Einfache Probleme, gleich wichtige Ziele
        """
        total_cost = 0.0
        for i, target in enumerate(self.targets):
            dist = target.distance_to_target(predictions[i])
            total_cost += target.weight * dist
        return total_cost

    def _constraint_based(self, predictions: np.ndarray, penalty_factor: float = 1000.0) -> float:
        """
        Constraint-basiert: Primärziel + hohe Penalties für Verletzungen

        Gut für: Ein Hauptziel mit Nebenbedingungen (z.B. minimiere Spritzer,
                 aber Tiefe und Breite müssen im Fenster sein)
        """
        # Erstes Ziel ist primär (z.B. minimiere Spritzer)
        if len(predictions) == 0:
            return 0.0

        primary_cost = predictions[0] if self.targets[0].minimize else -predictions[0]

        # Hohe Penalties für verletzte Constraints
        penalty = 0.0
        for i, target in enumerate(self.targets):
            dist = target.distance_to_target(predictions[i])
            if dist > 0:
                penalty += penalty_factor * dist * target.weight

        return primary_cost + penalty

    def _augmented_tchebycheff(self, predictions: np.ndarray, rho: float = 0.05) -> float:
        """
        Augmented Tchebycheff Funktion

        Gut für: Multi-Objective mit Pareto-Front Exploration
        Verwendet idealen Punkt (Mitte des Zielfensters)
        """
        max_weighted_dist = 0.0
        sum_dist = 0.0

        for i, target in enumerate(self.targets):
            # Idealer Punkt: Mitte des Zielfensters
            ideal = (target.target_min + target.target_max) / 2.0
            dist = abs(predictions[i] - ideal)

            weighted_dist = target.weight * dist
            max_weighted_dist = max(max_weighted_dist, weighted_dist)
            sum_dist += dist

        # Augmented Term verhindert schwache Pareto-Optimalität
        return max_weighted_dist + rho * sum_dist

    def _penalty_squared(self, predictions: np.ndarray) -> float:
        """
        Quadratische Penalties außerhalb des Zielfensters

        Gut für: Starke Bestrafung großer Abweichungen
        """
        total_cost = 0.0
        for i, target in enumerate(self.targets):
            dist = target.distance_to_target(predictions[i])
            # Quadratische Bestrafung
            total_cost += target.weight * (dist ** 2)
        return total_cost

    def all_targets_met(self, predictions: np.ndarray) -> bool:
        """
        Prüft ob alle Ziele erreicht sind

        Parameters
        ----------
        predictions : np.ndarray
            Vorhersagen für alle Zielgrößen

        Returns
        -------
        bool
            True wenn alle Ziele im Zielfenster
        """
        for i, target in enumerate(self.targets):
            if not target.in_target(predictions[i]):
                return False
        return True

    def get_violations(self, predictions: np.ndarray) -> dict:
        """
        Gibt detaillierte Info über Zielverletzungen

        Parameters
        ----------
        predictions : np.ndarray
            Vorhersagen für alle Zielgrößen

        Returns
        -------
        dict
            Dict mit Verletzungen pro Ziel
        """
        violations = {}
        for i, target in enumerate(self.targets):
            dist = target.distance_to_target(predictions[i])
            if dist > 0:
                violations[target.name] = {
                    'value': predictions[i],
                    'target_range': (target.target_min, target.target_max),
                    'distance': dist
                }
        return violations

    def __repr__(self):
        return f"CostFunction(mode='{self.mode}', n_targets={len(self.targets)})"
