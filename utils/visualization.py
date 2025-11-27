"""
Visualization Utilities
=======================
Funktionen zum Plotten von Benchmark-Ergebnissen
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import pandas as pd
from pathlib import Path


def plot_convergence(history: List[Dict], title: str = "Convergence",
                    save_path: str = None, show: bool = True):
    """
    Plottet Konvergenz der Kostenfunktion über Iterationen

    Parameters
    ----------
    history : List[Dict]
        Optimierungs-History mit 'cost' und 'iteration'
    title : str
        Plot-Titel
    save_path : str, optional
        Pfad zum Speichern
    show : bool
        Ob Plot angezeigt werden soll
    """
    costs = [h['cost'] for h in history]
    iterations = [h['iteration'] for h in history]

    # Best so far
    best_so_far = np.minimum.accumulate(costs)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(iterations, costs, 'o-', alpha=0.5, label='Evaluations', markersize=3)
    ax.plot(iterations, best_so_far, 'r-', linewidth=2, label='Best so far')

    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Cost', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved convergence plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_multi_convergence(histories: Dict[str, List[Dict]], title: str = "Optimizer Comparison",
                          save_path: str = None, show: bool = True):
    """
    Vergleicht Konvergenz mehrerer Optimierer

    Parameters
    ----------
    histories : Dict[str, List[Dict]]
        Dict mit optimizer_name -> history
    title : str
        Plot-Titel
    save_path : str, optional
        Pfad zum Speichern
    show : bool
        Ob Plot angezeigt werden soll
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    for opt_name, history in histories.items():
        costs = [h['cost'] for h in history]
        iterations = [h['iteration'] for h in history]
        best_so_far = np.minimum.accumulate(costs)
        ax.plot(iterations, best_so_far, linewidth=2, label=opt_name, marker='o',
               markersize=4, markevery=max(1, len(iterations)//20))

    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Best Cost', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_pareto_front_2d(objectives: np.ndarray, is_pareto: np.ndarray = None,
                        objective_names: List[str] = None,
                        title: str = "Pareto Front",
                        save_path: str = None, show: bool = True):
    """
    Plottet 2D Pareto-Front

    Parameters
    ----------
    objectives : np.ndarray
        Zielfunktionswerte (n_solutions, 2)
    is_pareto : np.ndarray, optional
        Boolean Array für Pareto-Front
    objective_names : List[str], optional
        Namen der Ziele
    title : str
        Plot-Titel
    save_path : str, optional
        Pfad zum Speichern
    show : bool
        Ob Plot angezeigt werden soll
    """
    if objectives.shape[1] != 2:
        print("Warning: Pareto plot nur für 2D")
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    if is_pareto is None:
        from .pareto import calculate_pareto_front
        is_pareto = calculate_pareto_front(objectives)

    # Non-dominated solutions
    ax.scatter(objectives[~is_pareto, 0], objectives[~is_pareto, 1],
              c='lightblue', s=50, alpha=0.6, label='Dominated')

    # Pareto-Front
    pareto_obj = objectives[is_pareto]
    sorted_idx = np.argsort(pareto_obj[:, 0])
    ax.plot(pareto_obj[sorted_idx, 0], pareto_obj[sorted_idx, 1],
           'ro-', markersize=8, linewidth=2, label='Pareto Front')

    if objective_names:
        ax.set_xlabel(objective_names[0], fontsize=12)
        ax.set_ylabel(objective_names[1], fontsize=12)
    else:
        ax.set_xlabel('Objective 1', fontsize=12)
        ax.set_ylabel('Objective 2', fontsize=12)

    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved Pareto front plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_benchmark_results(results_df: pd.DataFrame, metric: str = 'iterations_mean',
                          title: str = None, save_path: str = None, show: bool = True):
    """
    Barplot für Benchmark-Ergebnisse

    Parameters
    ----------
    results_df : pd.DataFrame
        Benchmark-Ergebnisse
    metric : str
        Zu plottende Metrik
    title : str, optional
        Plot-Titel
    save_path : str, optional
        Pfad zum Speichern
    show : bool
        Ob Plot angezeigt werden soll
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    optimizers = results_df['optimizer']
    values = results_df[metric]

    # Sortiere nach Wert
    sorted_indices = np.argsort(values)
    optimizers = optimizers.iloc[sorted_indices]
    values = values.iloc[sorted_indices]

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(optimizers)))
    bars = ax.barh(range(len(optimizers)), values, color=colors)

    # Error bars wenn vorhanden
    if metric.endswith('_mean') and metric.replace('_mean', '_std') in results_df.columns:
        std_metric = metric.replace('_mean', '_std')
        stds = results_df[std_metric].iloc[sorted_indices]
        ax.errorbar(values, range(len(optimizers)), xerr=stds,
                   fmt='none', ecolor='black', capsize=5, alpha=0.7)

    ax.set_yticks(range(len(optimizers)))
    ax.set_yticklabels(optimizers)
    ax.set_xlabel(metric.replace('_', ' ').title(), fontsize=12)

    if title is None:
        title = f"Benchmark Results: {metric}"
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved benchmark results to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_parameter_evolution(history: List[Dict], param_names: List[str] = None,
                            title: str = "Parameter Evolution",
                            save_path: str = None, show: bool = True):
    """
    Plottet Evolution der Parameter über Iterationen

    Parameters
    ----------
    history : List[Dict]
        Optimierungs-History mit 'x' und 'iteration'
    param_names : List[str], optional
        Namen der Parameter
    title : str
        Plot-Titel
    save_path : str, optional
        Pfad zum Speichern
    show : bool
        Ob Plot angezeigt werden soll
    """
    iterations = [h['iteration'] for h in history]
    params = np.array([h['x'] for h in history])
    n_params = params.shape[1]

    if param_names is None:
        param_names = [f"Param {i+1}" for i in range(n_params)]

    fig, axes = plt.subplots(n_params, 1, figsize=(12, 3*n_params), sharex=True)
    if n_params == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(iterations, params[:, i], 'o-', alpha=0.6, markersize=3)
        ax.set_ylabel(param_names[i], fontsize=11)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Iteration', fontsize=12)
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved parameter evolution plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_objective_space(history: List[Dict], objective_names: List[str] = None,
                        targets=None, title: str = "Objective Space Exploration",
                        save_path: str = None, show: bool = True):
    """
    Plottet Exploration im Objective Space (für 2-3 Ziele)

    Parameters
    ----------
    history : List[Dict]
        Optimierungs-History mit 'predictions'
    objective_names : List[str], optional
        Namen der Ziele
    targets : List[OptimizationTarget], optional
        Zielfenster zum Einzeichnen
    title : str
        Plot-Titel
    save_path : str, optional
        Pfad zum Speichern
    show : bool
        Ob Plot angezeigt werden soll
    """
    objectives = np.array([h['predictions'] for h in history if h['predictions'] is not None])

    if len(objectives) == 0:
        print("No objectives to plot")
        return

    n_objectives = objectives.shape[1]

    if n_objectives == 2:
        _plot_2d_objectives(objectives, objective_names, targets, title, save_path, show)
    elif n_objectives == 3:
        _plot_3d_objectives(objectives, objective_names, targets, title, save_path, show)
    else:
        print(f"Objective space plot für {n_objectives} Ziele nicht implementiert")


def _plot_2d_objectives(objectives, objective_names, targets, title, save_path, show):
    """Helper für 2D Objective Space"""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Farbcodierung nach Zeit
    colors = plt.cm.viridis(np.linspace(0, 1, len(objectives)))

    scatter = ax.scatter(objectives[:, 0], objectives[:, 1],
                        c=np.arange(len(objectives)), cmap='viridis',
                        s=50, alpha=0.6, edgecolors='black', linewidth=0.5)

    # Target-Fenster
    if targets and len(targets) >= 2:
        rect = plt.Rectangle(
            (targets[0].target_min, targets[1].target_min),
            targets[0].target_max - targets[0].target_min,
            targets[1].target_max - targets[1].target_min,
            fill=False, edgecolor='red', linewidth=2, linestyle='--',
            label='Target Window'
        )
        ax.add_patch(rect)

    plt.colorbar(scatter, ax=ax, label='Iteration')

    if objective_names:
        ax.set_xlabel(objective_names[0], fontsize=12)
        ax.set_ylabel(objective_names[1], fontsize=12)
    else:
        ax.set_xlabel('Objective 1', fontsize=12)
        ax.set_ylabel('Objective 2', fontsize=12)

    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved objective space plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def _plot_3d_objectives(objectives, objective_names, targets, title, save_path, show):
    """Helper für 3D Objective Space"""
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    scatter = ax.scatter(objectives[:, 0], objectives[:, 1], objectives[:, 2],
                        c=np.arange(len(objectives)), cmap='viridis',
                        s=50, alpha=0.6, edgecolors='black', linewidth=0.5)

    plt.colorbar(scatter, ax=ax, label='Iteration', shrink=0.5)

    if objective_names:
        ax.set_xlabel(objective_names[0], fontsize=11)
        ax.set_ylabel(objective_names[1], fontsize=11)
        ax.set_zlabel(objective_names[2], fontsize=11)
    else:
        ax.set_xlabel('Objective 1', fontsize=11)
        ax.set_ylabel('Objective 2', fontsize=11)
        ax.set_zlabel('Objective 3', fontsize=11)

    ax.set_title(title, fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved 3D objective space plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()
