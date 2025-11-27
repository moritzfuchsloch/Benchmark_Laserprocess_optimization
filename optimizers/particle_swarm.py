"""
Particle Swarm Optimization
============================
PSO mit Inertia Weight und Constriction Factor
"""

import numpy as np
from .base_optimizer import BaseOptimizer


class ParticleSwarmOptimizer(BaseOptimizer):
    """Particle Swarm Optimization"""

    def __init__(self, bounds: np.ndarray, n_particles: int = 20,
                 w: float = 0.7, c1: float = 1.5, c2: float = 1.5):
        """
        Parameters
        ----------
        bounds : np.ndarray
            Parameter-Grenzen
        n_particles : int
            Anzahl der Partikel
        w : float
            Inertia weight (0.4-0.9)
        c1 : float
            Cognitive parameter (personal best)
        c2 : float
            Social parameter (global best)
        """
        super().__init__("Particle Swarm", bounds)
        self.n_particles = n_particles
        self.w = w
        self.c1 = c1
        self.c2 = c2

        self.positions = None
        self.velocities = None
        self.pbest_positions = None
        self.pbest_fitness = None
        self.gbest_position = None
        self.gbest_fitness = np.inf
        self.eval_idx = 0
        self.generation = 0

        self._init_swarm()

    def _init_swarm(self):
        """Initialisiere Schwarm"""
        # Positionen
        self.positions = np.array([self._random_sample() for _ in range(self.n_particles)])

        # Velocities
        velocity_range = 0.1 * (self.bounds[:, 1] - self.bounds[:, 0])
        self.velocities = np.random.uniform(-velocity_range, velocity_range,
                                           (self.n_particles, self.n_params))

        # Personal Best
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = np.full(self.n_particles, np.inf)

        # Global Best
        self.gbest_position = None
        self.gbest_fitness = np.inf

        self.eval_idx = 0
        self.generation = 0

    def suggest(self) -> np.ndarray:
        """Schlägt nächste Position vor"""
        if self.eval_idx >= self.n_particles:
            # Neue Generation: Update Velocities und Positions
            self._update_swarm()
            self.eval_idx = 0
            self.generation += 1

        return self.positions[self.eval_idx].copy()

    def update(self, x: np.ndarray, y: float, predictions: np.ndarray = None):
        """Update mit Fitness-Wert"""
        idx = self.eval_idx

        # Update Personal Best
        if y < self.pbest_fitness[idx]:
            self.pbest_fitness[idx] = y
            self.pbest_positions[idx] = x.copy()

        # Update Global Best
        if y < self.gbest_fitness:
            self.gbest_fitness = y
            self.gbest_position = x.copy()

        self.history.append({
            'x': x.copy(),
            'cost': y,
            'predictions': predictions.copy() if predictions is not None else None,
            'iteration': self.iteration,
            'generation': self.generation
        })
        self.eval_idx += 1
        self.iteration += 1

    def _update_swarm(self):
        """Update Velocities und Positions"""
        if self.gbest_position is None:
            return

        for i in range(self.n_particles):
            r1 = np.random.random(self.n_params)
            r2 = np.random.random(self.n_params)

            # Velocity Update
            cognitive = self.c1 * r1 * (self.pbest_positions[i] - self.positions[i])
            social = self.c2 * r2 * (self.gbest_position - self.positions[i])
            self.velocities[i] = self.w * self.velocities[i] + cognitive + social

            # Velocity Clamping (optional)
            v_max = 0.2 * (self.bounds[:, 1] - self.bounds[:, 0])
            self.velocities[i] = np.clip(self.velocities[i], -v_max, v_max)

            # Position Update
            self.positions[i] = self.positions[i] + self.velocities[i]
            self.positions[i] = self._clip_to_bounds(self.positions[i])

    def reset(self):
        """Reset für neue Optimierung"""
        super().reset()
        self._init_swarm()
