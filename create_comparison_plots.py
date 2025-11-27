"""
Comprehensive Comparison Plots
==============================
Erstellt detaillierte Vergleichsplots für alle Optimierer
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
from pathlib import Path

from configs import load_database_config
from surrogate_model import DeepEnsembleSurrogate
from optimizers import (
    RandomSearchOptimizer,
    GeneticAlgorithmOptimizer,
    BayesianOptimizer,
    DifferentialEvolutionOptimizer,
    CMAESOptimizer,
    ParticleSwarmOptimizer
)
from benchmarks import BenchmarkRunner
from utils import OptimizationTarget


def run_detailed_benchmark():
    """
    Führt detaillierten Benchmark durch und sammelt History
    """
    print("="*80)
    print("RUNNING DETAILED BENCHMARK FOR VISUALIZATION")
    print("="*80)

    # Setup
    config = load_database_config('wobble')
    X, y, df = config.load_data()
    surrogate = DeepEnsembleSurrogate.load('models/wobble_ensemble')

    # Realistische Zielfenster
    targets = [
        OptimizationTarget('Einschweißtiefe [mm]', target_min=1.2, target_max=1.8, weight=1.0),
        OptimizationTarget('Einschweißbreite [mm]', target_min=1.2, target_max=1.8, weight=1.0),
        OptimizationTarget('Spritzer [n/cm]', target_min=0.0, target_max=30.0, weight=1.5)
    ]

    # Optimierer
    optimizers = [
        RandomSearchOptimizer(config.bounds),
        GeneticAlgorithmOptimizer(config.bounds, pop_size=20),
        BayesianOptimizer(config.bounds, n_initial=10),
        DifferentialEvolutionOptimizer(config.bounds, pop_size=20),
        CMAESOptimizer(config.bounds),
        ParticleSwarmOptimizer(config.bounds, n_particles=20)
    ]

    # Benchmark mit History-Tracking
    runner = BenchmarkRunner(surrogate, targets, config.bounds, cost_mode='weighted_sum')

    histories = {}
    detailed_results = {}

    for opt in optimizers:
        print(f"\nRunning {opt.name}...")

        # 5 Runs für Robustheit
        all_histories = []

        for run in range(5):
            opt.reset()
            np.random.seed(run * 42)

            run_history = []
            for i in range(150):
                x = opt.suggest()
                mean_pred, std_pred = surrogate.predict(x.reshape(1, -1))
                predictions = mean_pred[0]

                # Kosten berechnen
                from utils import CostFunction
                cost_fn = CostFunction(targets, mode='weighted_sum')
                cost = cost_fn.evaluate(predictions)

                opt.update(x, cost, predictions)

                run_history.append({
                    'iteration': i,
                    'cost': cost,
                    'predictions': predictions.copy(),
                    'x': x.copy()
                })

                # Early stopping wenn Ziel erreicht
                if cost_fn.all_targets_met(predictions):
                    print(f"  Run {run+1}: Target reached at iteration {i+1}")
                    break

            all_histories.append(run_history)

        # Speichere beste Run-History
        best_run_idx = np.argmin([h[-1]['cost'] for h in all_histories])
        histories[opt.name] = all_histories[best_run_idx]
        detailed_results[opt.name] = all_histories

    return histories, detailed_results, targets, config


def plot_convergence_comparison(histories, save_path='results/convergence_comparison.png'):
    """
    Vergleicht Konvergenz aller Optimierer
    """
    fig, ax = plt.subplots(figsize=(14, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))

    for idx, (opt_name, history) in enumerate(histories.items()):
        iterations = [h['iteration'] for h in history]
        costs = [h['cost'] for h in history]
        best_so_far = np.minimum.accumulate(costs)

        ax.plot(iterations, best_so_far,
               linewidth=2.5,
               label=opt_name,
               color=colors[idx],
               marker='o',
               markersize=4,
               markevery=max(1, len(iterations)//20),
               alpha=0.8)

    ax.set_xlabel('Iteration', fontsize=14, fontweight='bold')
    ax.set_ylabel('Best Cost (lower is better)', fontsize=14, fontweight='bold')
    ax.set_title('Optimizer Convergence Comparison\nLaser Welding Wobble Process (5 Parameters)',
                fontsize=16, fontweight='bold', pad=20)
    ax.legend(fontsize=11, loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved convergence comparison to {save_path}")
    plt.close()


def plot_objective_space_comparison(histories, targets, save_path='results/objective_space_comparison.png'):
    """
    Zeigt Exploration im Objective Space für alle Optimierer
    """
    n_optimizers = len(histories)
    n_cols = 3
    n_rows = (n_optimizers + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for idx, (opt_name, history) in enumerate(histories.items()):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]

        # Extrahiere Objectives (Tiefe, Breite)
        objectives = np.array([h['predictions'][:2] for h in history])
        costs = [h['cost'] for h in history]

        # Farbcodierung nach Iteration
        scatter = ax.scatter(objectives[:, 0], objectives[:, 1],
                           c=np.arange(len(objectives)),
                           cmap='viridis',
                           s=50,
                           alpha=0.6,
                           edgecolors='black',
                           linewidth=0.5)

        # Target-Fenster einzeichnen
        rect = plt.Rectangle(
            (targets[0].target_min, targets[1].target_min),
            targets[0].target_max - targets[0].target_min,
            targets[1].target_max - targets[1].target_min,
            fill=False,
            edgecolor='red',
            linewidth=3,
            linestyle='--',
            label='Target Window'
        )
        ax.add_patch(rect)

        # Beste Lösung markieren
        best_idx = np.argmin(costs)
        ax.scatter(objectives[best_idx, 0], objectives[best_idx, 1],
                  marker='*', s=500, c='red', edgecolors='black',
                  linewidth=2, zorder=10, label='Best Solution')

        ax.set_xlabel(targets[0].name, fontsize=11, fontweight='bold')
        ax.set_ylabel(targets[1].name, fontsize=11, fontweight='bold')
        ax.set_title(opt_name, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

        plt.colorbar(scatter, ax=ax, label='Iteration')

    # Leere Subplots ausblenden
    for idx in range(len(histories), n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')

    plt.suptitle('Objective Space Exploration\nEinschweißtiefe vs Einschweißbreite',
                fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved objective space comparison to {save_path}")
    plt.close()


def plot_performance_metrics_grid(detailed_results, save_path='results/performance_metrics.png'):
    """
    Grid-Plot mit Performance-Metriken für alle Optimierer
    """
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)

    opt_names = list(detailed_results.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(opt_names)))

    # 1. Iterations to Target (Box Plot)
    ax1 = fig.add_subplot(gs[0, 0])
    iterations_data = []
    labels = []
    for opt_name, runs in detailed_results.items():
        iterations = [len(run) for run in runs]
        iterations_data.append(iterations)
        labels.append(opt_name.replace(' ', '\n'))

    bp = ax1.boxplot(iterations_data, labels=labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax1.set_ylabel('Iterations to Target', fontsize=12, fontweight='bold')
    ax1.set_title('Iterations to Target (lower is better)', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

    # 2. Best Cost (Box Plot)
    ax2 = fig.add_subplot(gs[0, 1])
    cost_data = []
    for opt_name, runs in detailed_results.items():
        costs = [min([h['cost'] for h in run]) for run in runs]
        cost_data.append(costs)

    bp = ax2.boxplot(cost_data, labels=labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax2.set_ylabel('Best Cost', fontsize=12, fontweight='bold')
    ax2.set_title('Best Cost Achieved (lower is better)', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

    # 3. Success Rate (Bar Plot)
    ax3 = fig.add_subplot(gs[1, 0])
    success_rates = []
    for opt_name, runs in detailed_results.items():
        # Success = fand Lösung in <150 Iterationen
        successes = sum(1 for run in runs if run[-1]['cost'] < 0.01)
        success_rates.append(successes / len(runs) * 100)

    bars = ax3.bar(range(len(opt_names)), success_rates, color=colors, alpha=0.7, edgecolor='black')
    ax3.set_xticks(range(len(opt_names)))
    ax3.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax3.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    ax3.set_title('Success Rate (% reaching target)', fontsize=13, fontweight='bold')
    ax3.set_ylim([0, 105])
    ax3.grid(True, alpha=0.3, axis='y')

    # Werte auf Balken schreiben
    for bar, rate in zip(bars, success_rates):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{rate:.0f}%', ha='center', va='bottom', fontweight='bold')

    # 4. Mean Convergence Speed (durchschnittliche Kurven)
    ax4 = fig.add_subplot(gs[1, 1])
    for idx, (opt_name, runs) in enumerate(detailed_results.items()):
        # Durchschnittliche Konvergenz über alle Runs
        max_len = max(len(run) for run in runs)

        # Interpoliere alle Runs auf gleiche Länge
        interpolated = []
        for run in runs:
            costs = [h['cost'] for h in run]
            best_so_far = np.minimum.accumulate(costs)

            # Fülle auf max_len auf (letzer Wert bleibt)
            if len(best_so_far) < max_len:
                best_so_far = np.concatenate([best_so_far,
                                             np.full(max_len - len(best_so_far), best_so_far[-1])])
            interpolated.append(best_so_far)

        mean_convergence = np.mean(interpolated, axis=0)
        std_convergence = np.std(interpolated, axis=0)

        iterations = np.arange(len(mean_convergence))
        ax4.plot(iterations, mean_convergence, linewidth=2.5,
                label=opt_name, color=colors[idx], alpha=0.8)
        ax4.fill_between(iterations,
                        mean_convergence - std_convergence,
                        mean_convergence + std_convergence,
                        alpha=0.2, color=colors[idx])

    ax4.set_xlabel('Iteration', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Mean Best Cost', fontsize=12, fontweight='bold')
    ax4.set_title('Average Convergence (mean ± std)', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=9, loc='best')
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')

    # 5. Robustness (Std of Final Costs)
    ax5 = fig.add_subplot(gs[2, 0])
    robustness = []
    for opt_name, runs in detailed_results.items():
        final_costs = [run[-1]['cost'] for run in runs]
        std_cost = np.std(final_costs)
        robustness.append(std_cost)

    bars = ax5.bar(range(len(opt_names)), robustness, color=colors, alpha=0.7, edgecolor='black')
    ax5.set_xticks(range(len(opt_names)))
    ax5.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax5.set_ylabel('Std of Final Costs', fontsize=12, fontweight='bold')
    ax5.set_title('Robustness (lower std = more robust)', fontsize=13, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')

    # 6. Pareto Front (Multi-Objective View)
    ax6 = fig.add_subplot(gs[2, 1])

    for idx, (opt_name, runs) in enumerate(detailed_results.items()):
        # Sammle alle finalen Lösungen
        final_objectives = []
        for run in runs:
            final_objectives.append(run[-1]['predictions'][:2])  # Tiefe, Breite

        final_objectives = np.array(final_objectives)

        # Plotte als Scatter
        ax6.scatter(final_objectives[:, 0], final_objectives[:, 1],
                   s=100, alpha=0.7, color=colors[idx],
                   label=opt_name, edgecolors='black', linewidth=1)

    ax6.set_xlabel('Einschweißtiefe [mm]', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Einschweißbreite [mm]', fontsize=12, fontweight='bold')
    ax6.set_title('Final Solutions in Objective Space', fontsize=13, fontweight='bold')
    ax6.legend(fontsize=9, loc='best')
    ax6.grid(True, alpha=0.3)

    # Target-Fenster
    from matplotlib.patches import Rectangle
    targets = [
        OptimizationTarget('Einschweißtiefe [mm]', 1.2, 1.8, 1.0),
        OptimizationTarget('Einschweißbreite [mm]', 1.2, 1.8, 1.0)
    ]
    rect = Rectangle((targets[0].target_min, targets[1].target_min),
                     targets[0].target_max - targets[0].target_min,
                     targets[1].target_max - targets[1].target_min,
                     fill=False, edgecolor='red', linewidth=2.5, linestyle='--')
    ax6.add_patch(rect)

    plt.suptitle('Optimizer Performance Metrics - Laser Welding Optimization',
                fontsize=16, fontweight='bold', y=0.995)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved performance metrics to {save_path}")
    plt.close()


def plot_summary_comparison(detailed_results, save_path='results/summary_comparison.png'):
    """
    Kompakter Summary-Plot wie im Beispielbild
    """
    fig, ax = plt.subplots(figsize=(16, 10))

    opt_names = list(detailed_results.keys())
    n_opts = len(opt_names)

    # Metriken sammeln
    metrics = {
        'iterations_mean': [],
        'iterations_std': [],
        'cost_mean': [],
        'cost_std': [],
        'success_rate': []
    }

    for opt_name, runs in detailed_results.items():
        iterations = [len(run) for run in runs]
        costs = [min([h['cost'] for h in run]) for run in runs]
        successes = sum(1 for run in runs if run[-1]['cost'] < 0.01)

        metrics['iterations_mean'].append(np.mean(iterations))
        metrics['iterations_std'].append(np.std(iterations))
        metrics['cost_mean'].append(np.mean(costs))
        metrics['cost_std'].append(np.std(costs))
        metrics['success_rate'].append(successes / len(runs) * 100)

    # Tabellen-artiger Plot
    y_positions = np.arange(n_opts) * 1.5
    colors = plt.cm.tab10(np.linspace(0, 1, n_opts))

    # Sortiere nach Performance (iterations_mean)
    sorted_indices = np.argsort(metrics['iterations_mean'])

    for plot_idx, orig_idx in enumerate(sorted_indices):
        y = y_positions[plot_idx]
        color = colors[orig_idx]
        opt_name = opt_names[orig_idx]

        # Name
        ax.text(-0.5, y, opt_name, ha='right', va='center',
               fontsize=13, fontweight='bold')

        # Iterations (Bar)
        iter_mean = metrics['iterations_mean'][orig_idx]
        iter_std = metrics['iterations_std'][orig_idx]
        ax.barh(y, iter_mean, height=0.3, color=color, alpha=0.7, edgecolor='black')
        ax.errorbar(iter_mean, y, xerr=iter_std, fmt='none',
                   ecolor='black', capsize=5, capthick=2)

        # Text mit Werten
        ax.text(iter_mean + 5, y + 0.5,
               f'{iter_mean:.1f}±{iter_std:.1f} iter',
               fontsize=10, va='center')

        # Success Rate
        success = metrics['success_rate'][orig_idx]
        ax.text(iter_mean + 5, y - 0.5,
               f'Success: {success:.0f}%',
               fontsize=10, va='center', color='green' if success > 90 else 'orange')

    ax.set_ylim(-1, max(y_positions) + 1)
    ax.set_xlabel('Iterations to Target', fontsize=14, fontweight='bold')
    ax.set_title('Optimizer Ranking - Laser Welding Process Optimization\n' +
                '(Sorted by mean iterations, lower is better)',
                fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved summary comparison to {save_path}")
    plt.close()


def main():
    """Hauptfunktion"""
    print("\n" + "="*80)
    print("CREATING COMPREHENSIVE COMPARISON PLOTS")
    print("="*80 + "\n")

    # Results Ordner erstellen
    Path('results').mkdir(exist_ok=True)

    # Benchmark durchführen
    histories, detailed_results, targets, config = run_detailed_benchmark()

    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80 + "\n")

    # 1. Konvergenz-Vergleich
    print("1. Creating convergence comparison...")
    plot_convergence_comparison(histories)

    # 2. Objective Space Vergleich
    print("2. Creating objective space comparison...")
    plot_objective_space_comparison(histories, targets)

    # 3. Performance Metrics Grid
    print("3. Creating performance metrics grid...")
    plot_performance_metrics_grid(detailed_results)

    # 4. Summary Comparison
    print("4. Creating summary comparison...")
    plot_summary_comparison(detailed_results)

    print("\n" + "="*80)
    print("✅ ALL VISUALIZATIONS COMPLETED!")
    print("="*80)
    print("\nGenerated files:")
    print("  - results/convergence_comparison.png")
    print("  - results/objective_space_comparison.png")
    print("  - results/performance_metrics.png")
    print("  - results/summary_comparison.png")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
