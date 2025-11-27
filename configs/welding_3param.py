"""
Welding 3-Parameter Configuration
==================================
Konfiguration für 3-Parameter Laserschweißen Datenbank
"""

from .database_config import DatabaseConfig

WELDING_3PARAM_CONFIG = DatabaseConfig(
    name="Laser Welding (3 Parameters)",
    data_path="Data/Laserwelding_3parameter/25.08.11 Spatter data laser welding.xlsx",

    input_columns=[
        'Laser power [W]',
        'velocity [m/s]',
        'Focal spot diameter [m]'
    ],

    output_columns=[
        'Einschweißtiefe [mm]',
        'Einschweißbreite [mm]'
    ],

    targets={
        'Einschweißtiefe [mm]': (1.5, 2.5),
        'Einschweißbreite [mm]': (1.5, 2.5)
    },

    target_weights={
        'Einschweißtiefe [mm]': 1.0,
        'Einschweißbreite [mm]': 1.0
    },

    description="""
    3-Parameter Laserschweißen ohne Wobble
    - Einfachere Parametrisierung mit 3 Inputs
    - 70 Experimente
    - 2 Outputs (Tiefe, Breite)
    - Weniger Daten, aber schneller zu trainieren
    """
)
