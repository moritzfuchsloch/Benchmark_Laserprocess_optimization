"""
Configuration Module
====================
Konfigurationen für verschiedene Datenbanken und Benchmark-Szenarien
"""

from .database_config import DatabaseConfig, load_database_config
from .wobble_5param import WOBBLE_CONFIG
from .welding_3param import WELDING_3PARAM_CONFIG

__all__ = [
    'DatabaseConfig',
    'load_database_config',
    'WOBBLE_CONFIG',
    'WELDING_3PARAM_CONFIG'
]
