# Laser Process Optimization Benchmark Framework

Umfassendes Benchmark-Framework für die Optimierung von Laserschweißprozessen mit Deep Learning Ersatzmodellen und verschiedenen Optimierungsalgorithmen.

## 🎯 Übersicht

Dieses Framework ermöglicht:
- **Deep Ensemble Ersatzmodelle** für schnelle Prozess-Evaluation mit Unsicherheitsquantifizierung
- **Systematische Benchmarks** von 6 verschiedenen Optimierungsalgorithmen
- **Multi-Objective Optimierung** mit verschiedenen Kostenfunktionen
- **Modulare Architektur** für einfache Erweiterung um neue Datenbanken

### Implementierte Optimierer

1. **Random Search** - Baseline
2. **Genetic Algorithm (GA)** - Evolutionärer Algorithmus mit SBX Crossover
3. **Bayesian Optimization (BO)** - Gaussian Process mit Expected Improvement
4. **Differential Evolution (DE)** - best/1/bin Strategie
5. **CMA-ES** - Covariance Matrix Adaptation Evolution Strategy
6. **Particle Swarm Optimization (PSO)** - Schwarmintelligenz

### Kostenfunktionen

- **Weighted Sum**: Gewichtete Summe der Distanzen zu Zielfenstern
- **Constraint-based**: Primärziel + hohe Penalties für Constraint-Verletzungen
- **Penalty Squared**: Quadratische Bestrafung großer Abweichungen
- **Augmented Tchebycheff**: Multi-Objective mit Pareto-Front Exploration

## 📁 Projektstruktur

```
Benchmark_Laserprocess_optimization/
├── Data/                           # Datenbanken
│   ├── Laserweldingwobble_5paramter/
│   └── Laserwelding_3parameter/
├── configs/                        # Datenbank-Konfigurationen
│   ├── database_config.py
│   ├── wobble_5param.py
│   └── welding_3param.py
├── optimizers/                     # Optimierungsalgorithmen
│   ├── base_optimizer.py
│   ├── random_search.py
│   ├── genetic_algorithm.py
│   ├── bayesian_optimization.py
│   ├── differential_evolution.py
│   ├── cmaes.py
│   └── particle_swarm.py
├── benchmarks/                     # Benchmark-Framework
│   ├── benchmark_runner.py
│   └── metrics.py
├── utils/                          # Hilfsfunktionen
│   ├── optimization_target.py
│   ├── cost_functions.py
│   ├── pareto.py
│   └── visualization.py
├── models/                         # Gespeicherte Ersatzmodelle
├── results/                        # Benchmark-Ergebnisse
├── surrogate_model.py             # Deep Ensemble Implementierung
├── run_benchmark.py               # Haupt-Skript
└── requirements.txt
```

## 🚀 Installation

```bash
# Repository klonen
cd Benchmark_Laserprocess_optimization

# Abhängigkeiten installieren
pip install -r requirements.txt
```

## 💻 Verwendung

### 1. Datenbank-Info anzeigen

```bash
python run_benchmark.py --mode info --database wobble
```

### 2. Vollständiger Benchmark

```bash
# Wobble-Datenbank (5 Parameter) mit weighted_sum Kostenfunktion
python run_benchmark.py \
    --mode benchmark \
    --database wobble \
    --cost-function weighted_sum \
    --max-iterations 200 \
    --n-runs 10
```

**Parameter:**
- `--database`: `wobble` oder `welding_3param`
- `--cost-function`: `weighted_sum`, `constraint`, `penalty_squared`, `augmented_tchebycheff`
- `--max-iterations`: Maximale Iterationen pro Run (default: 200)
- `--n-runs`: Anzahl unabhängiger Runs pro Optimierer (default: 10)
- `--force-retrain`: Erzwingt Neutraining des Ersatzmodells
- `--no-visualize`: Deaktiviert Visualisierungen

### 3. Kostenfunktionen vergleichen

```bash
python run_benchmark.py \
    --mode cost_comparison \
    --database wobble \
    --optimizer bayesian \
    --max-iterations 200 \
    --n-runs 5
```

### 4. Programmtisch verwenden

```python
from configs import load_database_config
from surrogate_model import DeepEnsembleSurrogate
from optimizers import BayesianOptimizer
from benchmarks import BenchmarkRunner

# Config laden
config = load_database_config('wobble')
X, y, df = config.load_data()

# Ersatzmodell trainieren
surrogate = DeepEnsembleSurrogate(n_models=5)
surrogate.fit(X, y,
              input_names=config.input_columns,
              output_names=config.output_columns)

# Optimierer erstellen
optimizer = BayesianOptimizer(config.bounds)

# Benchmark
targets = config.get_optimization_targets()
runner = BenchmarkRunner(surrogate, targets, config.bounds)
results = runner.run_optimizer(optimizer, max_iterations=200, n_runs=10)

print(f"Mean iterations to target: {results['iterations_mean']:.1f}")
print(f"Success rate: {results['success_rate']*100:.1f}%")
```

## 📊 Wobble-Datenbank (5 Parameter)

### Eingabeparameter
1. **Laser power [W]** - Laserleistung
2. **velocity [m/s]** - Schweißgeschwindigkeit
3. **Focal spot diameter [µm]** - Fokusdurchmesser
4. **Frequency [Hz]** - Wobble-Frequenz
5. **Amplitude x [mm]** - Wobble-Amplitude

### Ausgabegrößen & Zielfenster
- **Einschweißtiefe [mm]**: 1.8 - 2.2 mm
- **Einschweißbreite [mm]**: 1.8 - 2.2 mm
- **Spritzer [n/cm]**: 0 - 10 n/cm (höheres Gewicht: 1.5)

### Datensatz
- 402 Experimente
- ~364 nach NaN-Entfernung

## 📈 Benchmark-Metriken

Das Framework erfasst folgende Metriken:

### Performance-Metriken
- **Iterations to Target**: Iterationen bis alle Ziele erreicht
- **Success Rate**: Anteil erfolgreicher Runs
- **Best Cost**: Bester gefundener Kostenwert
- **Convergence Rate**: Konvergenzgeschwindigkeit

### Qualitäts-Metriken
- **Exploration Diversity**: Diversität der explorierten Parameter
- **Exploitation Intensity**: Intensität lokaler Suche
- **Constraint Satisfaction Rate**: Rate erfüllter Constraints
- **Efficiency Score**: Effizienz (weniger Iterationen = besser)

## 📊 Visualisierungen

Das Framework erstellt automatisch:
- **Convergence Plots**: Konvergenz über Iterationen
- **Benchmark Comparison**: Bar-Plots für Vergleiche
- **Objective Space Exploration**: 2D/3D Plots im Objective Space
- **Parameter Evolution**: Evolution der Parameter über Zeit
- **Pareto Fronts**: Pareto-Fronten für Multi-Objective

Alle Plots werden im `results/` Verzeichnis gespeichert.

## 🔧 Neue Datenbank hinzufügen

1. **Konfiguration erstellen** (`configs/my_database.py`):

```python
from .database_config import DatabaseConfig

MY_DATABASE_CONFIG = DatabaseConfig(
    name="My Process Database",
    data_path="Data/my_database/data.xlsx",
    input_columns=['param1', 'param2', 'param3'],
    output_columns=['output1', 'output2'],
    targets={
        'output1': (min_val, max_val),
        'output2': (min_val, max_val)
    },
    target_weights={'output1': 1.0, 'output2': 1.5},
    description="Description of the database"
)
```

2. **In `configs/__init__.py` importieren**:

```python
from .my_database import MY_DATABASE_CONFIG
```

3. **In `database_config.py` hinzufügen**:

```python
def load_database_config(name: str):
    if name == 'my_database':
        from .my_database import MY_DATABASE_CONFIG
        return MY_DATABASE_CONFIG
    # ...
```

## 🎓 Beispiel-Workflow

```python
# 1. Datenbank laden und inspizieren
from configs import load_database_config

config = load_database_config('wobble')
config.print_info()
X, y, df = config.load_data()

# 2. Ersatzmodell trainieren
from surrogate_model import DeepEnsembleSurrogate

surrogate = DeepEnsembleSurrogate(n_models=5, hidden_layers=[64, 32])
surrogate.fit(X, y, input_names=config.input_columns,
              output_names=config.output_columns)
surrogate.save('models/my_model')

# 3. Optimierer vergleichen
from optimizers import *
from benchmarks import BenchmarkRunner

optimizers = [
    RandomSearchOptimizer(config.bounds),
    GeneticAlgorithmOptimizer(config.bounds, pop_size=20),
    BayesianOptimizer(config.bounds, n_initial=10),
    CMAESOptimizer(config.bounds)
]

targets = config.get_optimization_targets()
runner = BenchmarkRunner(surrogate, targets, config.bounds,
                        cost_mode='weighted_sum')
results_df, detailed = runner.compare_optimizers(
    optimizers, max_iterations=200, n_runs=10
)

# 4. Visualisierungen
from utils.visualization import plot_benchmark_results

plot_benchmark_results(results_df, metric='iterations_mean',
                      save_path='results/comparison.png')
```

## 📝 Ergebnisse

Benchmark-Ergebnisse werden gespeichert als:
- **CSV**: Zusammenfassung (`benchmark_comparison_TIMESTAMP.csv`)
- **JSON**: Detaillierte Ergebnisse (`benchmark_detailed_TIMESTAMP.json`)
- **PNG**: Visualisierungen (`*.png`)

Beispiel CSV-Struktur:
```
optimizer,iterations_mean,iterations_std,success_rate,best_cost_mean
Bayesian Optimization,87.3,23.4,0.90,2.15
CMA-ES,92.1,19.8,0.85,2.31
Genetic Algorithm,105.7,31.2,0.80,2.89
...
```

## 🔬 Erweiterte Features

### Multi-Objective mit Pareto-Front

```python
from utils.pareto import calculate_pareto_front, crowding_distance

# Objektive aus History extrahieren
objectives = np.array([h['predictions'] for h in history])

# Pareto-Front berechnen
is_pareto = calculate_pareto_front(objectives, minimize=[True, True, True])
pareto_solutions = objectives[is_pareto]

# Crowding Distance für Selection
distances = crowding_distance(pareto_solutions)
```

### Custom Optimierer

```python
from optimizers.base_optimizer import BaseOptimizer

class MyOptimizer(BaseOptimizer):
    def __init__(self, bounds):
        super().__init__("My Optimizer", bounds)

    def suggest(self):
        # Implementiere Vorschlagsstrategie
        return self._random_sample()

    def update(self, x, y, predictions=None):
        # Implementiere Update-Logik
        self.history.append({'x': x, 'cost': y})
```

## 📚 Literatur & Referenzen

- **CMA-ES**: Hansen & Ostermeier (2001)
- **Differential Evolution**: Storn & Price (1997)
- **Bayesian Optimization**: Mockus (1989), Snoek et al. (2012)
- **NSGA-II**: Deb et al. (2002)

## 🤝 Erweiterungen & Contribution

Das Framework ist modular aufgebaut für einfache Erweiterungen:

1. **Neue Optimierer**: Erbe von `BaseOptimizer` in `optimizers/`
2. **Neue Kostenfunktionen**: Erweitere `CostFunction` in `utils/cost_functions.py`
3. **Neue Metriken**: Füge zu `BenchmarkMetrics` in `benchmarks/metrics.py` hinzu
4. **Neue Visualisierungen**: Erweitere `utils/visualization.py`

## 📧 Kontakt & Support

Für Fragen und Support:
- Erstelle ein Issue im Repository
- Dokumentation: Siehe Code-Kommentare und Docstrings

## 📄 Lizenz

Dieses Projekt ist für Forschungs- und Bildungszwecke.

---

**Version**: 1.0
**Letzte Aktualisierung**: 2025
