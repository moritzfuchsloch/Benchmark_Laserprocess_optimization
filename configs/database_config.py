"""
Database Configuration
======================
Basis-Klasse für Datenbank-Konfigurationen
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from pathlib import Path


class DatabaseConfig:
    """Konfiguration für eine Datenbank"""

    def __init__(self, name: str, data_path: str,
                 input_columns: List[str], output_columns: List[str],
                 targets: Dict[str, Tuple[float, float]],
                 target_weights: Dict[str, float] = None,
                 description: str = ""):
        """
        Parameters
        ----------
        name : str
            Name der Datenbank
        data_path : str
            Pfad zur Excel/CSV-Datei
        input_columns : List[str]
            Namen der Input-Parameter
        output_columns : List[str]
            Namen der Output-Größen
        targets : Dict[str, Tuple[float, float]]
            Zielfenster {output_name: (min, max)}
        target_weights : Dict[str, float], optional
            Gewichtungen {output_name: weight}
        description : str
            Beschreibung der Datenbank
        """
        self.name = name
        self.data_path = data_path
        self.input_columns = input_columns
        self.output_columns = output_columns
        self.targets = targets
        self.target_weights = target_weights or {name: 1.0 for name in output_columns}
        self.description = description

        # Wird beim Laden gesetzt
        self.bounds = None
        self.data_statistics = None

    def load_data(self, remove_nan: bool = True) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Lädt Daten aus Datei

        Parameters
        ----------
        remove_nan : bool
            Ob NaN-Zeilen entfernt werden sollen

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, pd.DataFrame]
            (X, y, df_clean)
        """
        # Datei laden
        if self.data_path.endswith('.xlsx'):
            df = pd.read_excel(self.data_path)
        elif self.data_path.endswith('.csv'):
            df = pd.read_csv(self.data_path)
        else:
            raise ValueError(f"Unsupported file format: {self.data_path}")

        # Relevante Spalten
        all_columns = self.input_columns + self.output_columns
        df_subset = df[all_columns]

        # NaN entfernen
        if remove_nan:
            df_clean = df_subset.dropna()
            print(f"Removed {len(df_subset) - len(df_clean)} rows with NaN values")
        else:
            df_clean = df_subset

        print(f"Loaded {len(df_clean)} samples from {self.name}")

        # X und y extrahieren
        X = df_clean[self.input_columns].values
        y = df_clean[self.output_columns].values

        # Bounds berechnen
        self.bounds = np.array([
            [X[:, i].min(), X[:, i].max()] for i in range(X.shape[1])
        ])

        # Statistiken
        self.data_statistics = {
            'n_samples': len(df_clean),
            'n_inputs': len(self.input_columns),
            'n_outputs': len(self.output_columns),
            'input_ranges': {
                col: (X[:, i].min(), X[:, i].max(), X[:, i].mean(), X[:, i].std())
                for i, col in enumerate(self.input_columns)
            },
            'output_ranges': {
                col: (y[:, i].min(), y[:, i].max(), y[:, i].mean(), y[:, i].std())
                for i, col in enumerate(self.output_columns)
            }
        }

        return X, y, df_clean

    def get_optimization_targets(self):
        """
        Erstellt OptimizationTarget-Objekte

        Returns
        -------
        List[OptimizationTarget]
        """
        from utils.optimization_target import OptimizationTarget

        targets = []
        for output_name in self.output_columns:
            if output_name in self.targets:
                min_val, max_val = self.targets[output_name]
                weight = self.target_weights.get(output_name, 1.0)
                target = OptimizationTarget(
                    name=output_name,
                    target_min=min_val,
                    target_max=max_val,
                    weight=weight
                )
                targets.append(target)

        return targets

    def print_info(self):
        """Gibt Info über Datenbank aus"""
        print(f"\n{'='*60}")
        print(f"Database: {self.name}")
        print(f"{'='*60}")
        if self.description:
            print(f"Description: {self.description}")
        print(f"\nData Path: {self.data_path}")
        print(f"\nInputs ({len(self.input_columns)}):")
        for col in self.input_columns:
            print(f"  - {col}")
        print(f"\nOutputs ({len(self.output_columns)}):")
        for col in self.output_columns:
            print(f"  - {col}")
        print(f"\nTargets:")
        for name, (min_val, max_val) in self.targets.items():
            weight = self.target_weights.get(name, 1.0)
            print(f"  - {name}: [{min_val}, {max_val}] (weight: {weight})")

        if self.data_statistics:
            print(f"\nData Statistics:")
            print(f"  Samples: {self.data_statistics['n_samples']}")
            print(f"\n  Input Ranges:")
            for col, (min_v, max_v, mean_v, std_v) in self.data_statistics['input_ranges'].items():
                print(f"    {col}: [{min_v:.2f}, {max_v:.2f}] (μ={mean_v:.2f}, σ={std_v:.2f})")
            print(f"\n  Output Ranges:")
            for col, (min_v, max_v, mean_v, std_v) in self.data_statistics['output_ranges'].items():
                print(f"    {col}: [{min_v:.2f}, {max_v:.2f}] (μ={mean_v:.2f}, σ={std_v:.2f})")

        print(f"{'='*60}\n")


def load_database_config(name: str) -> DatabaseConfig:
    """
    Lädt Datenbank-Konfiguration nach Name

    Parameters
    ----------
    name : str
        Name der Datenbank ('wobble', 'welding_3param')

    Returns
    -------
    DatabaseConfig
    """
    if name.lower() == 'wobble':
        from .wobble_5param import WOBBLE_CONFIG
        return WOBBLE_CONFIG
    elif name.lower() == 'welding_3param':
        from .welding_3param import WELDING_3PARAM_CONFIG
        return WELDING_3PARAM_CONFIG
    else:
        raise ValueError(f"Unknown database: {name}. Available: 'wobble', 'welding_3param'")
