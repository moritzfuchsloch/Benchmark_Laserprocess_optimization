"""
Pareto Utilities
================
Funktionen für Pareto-Front Analyse bei Multi-Objective Optimierung
"""

import numpy as np
from typing import List, Tuple


def dominated(obj1: np.ndarray, obj2: np.ndarray, minimize: List[bool] = None) -> bool:
    """
    Prüft ob obj1 von obj2 dominiert wird (obj2 ist besser oder gleich in allen Zielen)

    Parameters
    ----------
    obj1 : np.ndarray
        Zielfunktionswerte von Lösung 1
    obj2 : np.ndarray
        Zielfunktionswerte von Lösung 2
    minimize : List[bool], optional
        True für Minimierung, False für Maximierung pro Ziel
        Default: alle minimieren

    Returns
    -------
    bool
        True wenn obj1 von obj2 dominiert wird
    """
    if minimize is None:
        minimize = [True] * len(obj1)

    better_in_at_least_one = False
    for i in range(len(obj1)):
        if minimize[i]:
            if obj1[i] < obj2[i]:  # obj1 ist besser in diesem Ziel
                return False
            if obj2[i] < obj1[i]:  # obj2 ist besser in diesem Ziel
                better_in_at_least_one = True
        else:
            if obj1[i] > obj2[i]:  # obj1 ist besser (Maximierung)
                return False
            if obj2[i] > obj1[i]:  # obj2 ist besser
                better_in_at_least_one = True

    return better_in_at_least_one


def calculate_pareto_front(objectives: np.ndarray, minimize: List[bool] = None) -> np.ndarray:
    """
    Berechnet Pareto-Front aus Menge von Zielfunktionswerten

    Parameters
    ----------
    objectives : np.ndarray
        Array mit Shape (n_solutions, n_objectives)
    minimize : List[bool], optional
        True für Minimierung, False für Maximierung pro Ziel

    Returns
    -------
    np.ndarray
        Boolean Array: True für Lösungen auf der Pareto-Front
    """
    n_solutions = len(objectives)
    is_pareto = np.ones(n_solutions, dtype=bool)

    for i in range(n_solutions):
        if not is_pareto[i]:
            continue
        for j in range(n_solutions):
            if i == j:
                continue
            if dominated(objectives[i], objectives[j], minimize):
                is_pareto[i] = False
                break

    return is_pareto


def crowding_distance(objectives: np.ndarray) -> np.ndarray:
    """
    Berechnet Crowding Distance für NSGA-II Style Selection

    Die Crowding Distance misst wie "isoliert" eine Lösung im Objective Space ist.
    Höhere Werte bedeuten mehr Diversität.

    Parameters
    ----------
    objectives : np.ndarray
        Array mit Shape (n_solutions, n_objectives)

    Returns
    -------
    np.ndarray
        Crowding Distance für jede Lösung
    """
    n_solutions, n_objectives = objectives.shape
    distances = np.zeros(n_solutions)

    for m in range(n_objectives):
        # Sortiere nach Objektiv m
        sorted_indices = np.argsort(objectives[:, m])

        # Boundary points bekommen unendliche Distance
        distances[sorted_indices[0]] = np.inf
        distances[sorted_indices[-1]] = np.inf

        # Normalisierung
        obj_range = objectives[sorted_indices[-1], m] - objectives[sorted_indices[0], m]
        if obj_range == 0:
            continue

        # Crowding Distance für innere Punkte
        for i in range(1, n_solutions - 1):
            idx = sorted_indices[i]
            distances[idx] += (objectives[sorted_indices[i + 1], m] -
                             objectives[sorted_indices[i - 1], m]) / obj_range

    return distances


def hypervolume_2d(front: np.ndarray, reference: np.ndarray = None) -> float:
    """
    Berechnet 2D Hypervolume (nur für 2 Ziele)

    Der Hypervolume ist ein Qualitätsmaß für die Pareto-Front.

    Parameters
    ----------
    front : np.ndarray
        Pareto-Front mit Shape (n_solutions, 2)
    reference : np.ndarray, optional
        Referenzpunkt (default: worst in jeder Dimension + 10%)

    Returns
    -------
    float
        Hypervolume
    """
    if front.shape[1] != 2:
        raise ValueError("Hypervolume nur für 2D implementiert")

    if len(front) == 0:
        return 0.0

    # Default Reference Point
    if reference is None:
        reference = np.max(front, axis=0) * 1.1

    # Sortiere nach erstem Objektiv
    sorted_front = front[np.argsort(front[:, 0])]

    # Berechne Hypervolume
    hv = 0.0
    for i in range(len(sorted_front)):
        if i == 0:
            width = sorted_front[i, 0] - 0
        else:
            width = sorted_front[i, 0] - sorted_front[i - 1, 0]

        height = reference[1] - sorted_front[i, 1]
        hv += width * height

    return hv


def ideal_nadir_points(objectives: np.ndarray, minimize: List[bool] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Berechnet Ideal- und Nadir-Punkt

    Ideal Point: Beste Werte in jeder Dimension
    Nadir Point: Schlechteste Werte auf der Pareto-Front

    Parameters
    ----------
    objectives : np.ndarray
        Zielfunktionswerte
    minimize : List[bool], optional
        Minimierung pro Ziel

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (ideal_point, nadir_point)
    """
    if minimize is None:
        minimize = [True] * objectives.shape[1]

    # Pareto-Front berechnen
    is_pareto = calculate_pareto_front(objectives, minimize)
    pareto_front = objectives[is_pareto]

    ideal = np.zeros(objectives.shape[1])
    nadir = np.zeros(objectives.shape[1])

    for i, min_obj in enumerate(minimize):
        if min_obj:
            ideal[i] = np.min(pareto_front[:, i])
            nadir[i] = np.max(pareto_front[:, i])
        else:
            ideal[i] = np.max(pareto_front[:, i])
            nadir[i] = np.min(pareto_front[:, i])

    return ideal, nadir
