"""
Benchmark Metrics
=================
Metriken zur Evaluation von Optimierungsläufen
"""

import numpy as np
from typing import List, Dict, Tuple


class BenchmarkMetrics:
    """Sammlung von Metriken für Benchmark-Evaluation"""

    @staticmethod
    def iterations_to_target(history: List[Dict], targets, max_iter: int) -> int:
        """
        Anzahl Iterationen bis alle Ziele erreicht

        Returns
        -------
        int
            Iteration bei der Ziel erreicht wurde (max_iter wenn nie erreicht)
        """
        for i, h in enumerate(history):
            if h['predictions'] is not None:
                all_met = True
                for j, target in enumerate(targets):
                    if not target.in_target(h['predictions'][j]):
                        all_met = False
                        break
                if all_met:
                    return i + 1
        return max_iter

    @staticmethod
    def convergence_rate(history: List[Dict], window: int = 10) -> float:
        """
        Konvergenzrate über rollierendes Fenster

        Returns
        -------
        float
            Durchschnittliche Verbesserung pro Iteration
        """
        costs = [h['cost'] for h in history]
        if len(costs) < window:
            return 0.0

        improvements = []
        for i in range(window, len(costs)):
            old_best = min(costs[i-window:i])
            new_best = min(costs[i-window:i+1])
            if old_best > 0:
                improvement = (old_best - new_best) / old_best
                improvements.append(improvement)

        return np.mean(improvements) if improvements else 0.0

    @staticmethod
    def exploration_diversity(history: List[Dict]) -> float:
        """
        Misst Diversität der explorierten Parameter

        Returns
        -------
        float
            Diversitäts-Score (höher = mehr Exploration)
        """
        if len(history) < 2:
            return 0.0

        params = np.array([h['x'] for h in history])

        # Durchschnittliche paarweise Distanz (normalisiert)
        n = len(params)
        total_dist = 0.0
        count = 0

        for i in range(n):
            for j in range(i+1, min(i+20, n)):  # Nur nahe Nachbarn für Effizienz
                dist = np.linalg.norm(params[i] - params[j])
                total_dist += dist
                count += 1

        return total_dist / count if count > 0 else 0.0

    @staticmethod
    def exploitation_intensity(history: List[Dict], top_k: int = 10) -> float:
        """
        Misst wie intensiv die besten Regionen exploited werden

        Returns
        -------
        float
            Exploitation Score (höher = mehr lokale Suche um beste Punkte)
        """
        if len(history) < top_k:
            return 0.0

        # Sortiere nach Kosten
        sorted_history = sorted(history, key=lambda h: h['cost'])
        best_k = sorted_history[:top_k]

        # Durchschnittliche Distanz zwischen besten k Punkten
        params = np.array([h['x'] for h in best_k])
        avg_dist = 0.0
        count = 0

        for i in range(len(params)):
            for j in range(i+1, len(params)):
                avg_dist += np.linalg.norm(params[i] - params[j])
                count += 1

        return 1.0 / (1.0 + avg_dist / count) if count > 0 else 0.0

    @staticmethod
    def constraint_satisfaction_rate(history: List[Dict], targets) -> Tuple[float, Dict]:
        """
        Rate wie oft jedes Constraint erfüllt wurde

        Returns
        -------
        Tuple[float, Dict]
            (Gesamt-Rate, {target_name: rate})
        """
        satisfaction_counts = {target.name: 0 for target in targets}
        total = len([h for h in history if h['predictions'] is not None])

        if total == 0:
            return 0.0, satisfaction_counts

        for h in history:
            if h['predictions'] is not None:
                for j, target in enumerate(targets):
                    if target.in_target(h['predictions'][j]):
                        satisfaction_counts[target.name] += 1

        # Konvertiere zu Raten
        satisfaction_rates = {name: count/total for name, count in satisfaction_counts.items()}
        overall_rate = np.mean(list(satisfaction_rates.values()))

        return overall_rate, satisfaction_rates

    @staticmethod
    def best_n_solutions(history: List[Dict], n: int = 5) -> List[Dict]:
        """
        Gibt die n besten Lösungen zurück

        Returns
        -------
        List[Dict]
            Sortierte Liste der besten n Lösungen
        """
        sorted_history = sorted(history, key=lambda h: h['cost'])
        return sorted_history[:n]

    @staticmethod
    def robustness_score(results_list: List[Dict]) -> float:
        """
        Robustheit über mehrere Runs
        Niedriger Coefficient of Variation = robuster

        Parameters
        ----------
        results_list : List[Dict]
            Liste von Ergebnissen mehrerer Runs

        Returns
        -------
        float
            Robustness Score (1 - CoV), höher ist besser
        """
        best_costs = [r['best_cost_mean'] for r in results_list]
        mean = np.mean(best_costs)
        std = np.std(best_costs)

        if mean == 0:
            return 0.0

        cov = std / mean  # Coefficient of Variation
        return max(0, 1 - cov)  # Invert so höher = robuster

    @staticmethod
    def efficiency_score(iterations: int, max_iterations: int,
                        success: bool) -> float:
        """
        Effizienz-Score basierend auf Iterationen und Erfolg

        Returns
        -------
        float
            Score zwischen 0 und 1
        """
        if not success:
            return 0.0

        # Weniger Iterationen = höherer Score
        return 1.0 - (iterations / max_iterations)

    @staticmethod
    def compute_all_metrics(history: List[Dict], targets,
                           max_iterations: int) -> Dict:
        """
        Berechnet alle Metriken für eine Optimierung

        Parameters
        ----------
        history : List[Dict]
            Optimierungs-History
        targets : List[OptimizationTarget]
            Ziele
        max_iterations : int
            Maximale Iterationen

        Returns
        -------
        Dict
            Alle Metriken
        """
        metrics = BenchmarkMetrics()

        iter_to_target = metrics.iterations_to_target(history, targets, max_iterations)
        success = iter_to_target < max_iterations

        return {
            'iterations_to_target': iter_to_target,
            'success': success,
            'convergence_rate': metrics.convergence_rate(history),
            'exploration_diversity': metrics.exploration_diversity(history),
            'exploitation_intensity': metrics.exploitation_intensity(history),
            'constraint_satisfaction_rate': metrics.constraint_satisfaction_rate(history, targets)[0],
            'efficiency_score': metrics.efficiency_score(iter_to_target, max_iterations, success),
            'best_cost': min([h['cost'] for h in history]),
            'n_evaluations': len(history)
        }
