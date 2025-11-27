"""
Wobble 5-Parameter Configuration
=================================
Konfiguration für Laserschweißen Wobbleprozess Datenbank
"""

from .database_config import DatabaseConfig

WOBBLE_CONFIG = DatabaseConfig(
    name="Laserwelding Wobble (5 Parameters)",
    data_path="Data/Laserweldingwobble_5paramter/Datenbank Laserschweißen Wobbleprozess.xlsx",

    input_columns=[
        'Laser power [W]',
        'velocity [m/s]',
        'Focal spot diameter [µm]',
        'Frequency [Hz]',
        'Amplitude x [mm]'
    ],

    output_columns=[
        'Einschweißtiefe [mm]',
        'Einschweißbreite [mm]',
        'Spritzer [n/cm]'
    ],

    targets={
        'Einschweißtiefe [mm]': (1.8, 2.2),
        'Einschweißbreite [mm]': (1.8, 2.2),
        'Spritzer [n/cm]': (0.0, 10.0)
    },

    target_weights={
        'Einschweißtiefe [mm]': 1.0,
        'Einschweißbreite [mm]': 1.0,
        'Spritzer [n/cm]': 1.5  # Höheres Gewicht für Spritzer
    },

    description="""
    5-Parameter Laserschweißen mit Wobbleprozess
    - Ziel: Optimale Parameter finden für gewünschte Schweißnaht-Geometrie
    - 402 Experimente mit verschiedenen Parameterkombinationen
    - 3 Outputs mit Zielfenstern
    """
)
