"""Tests for the per-particle Monte-Carlo velocity selection in FinalCodes/psoMC_code.py.

Run from the repository root:  python -m pytest tests
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "FinalCodes"))
import psoMC_code as m  # noqa: E402


def _random_swarm(seed, n_particles):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-5, 10, size=(2, n_particles))
    V = rng.normal(0, 1, size=(2, n_particles))
    dx = 0.2 * (abs(V[0]) + abs(V[1]))
    return X, V, dx


@pytest.mark.parametrize("seed", range(50))
@pytest.mark.parametrize("n_particles", [1, 2, 7, 15])
def test_no_particle_worse_than_pso_velocity(seed, n_particles):
    """Each particle's chosen velocity scores no worse than its original PSO velocity."""
    X, V, dx = _random_swarm(seed, n_particles)
    np.random.seed(seed)
    chosen = m.MCVelocity(X, V, 0.8, 0.1, 0.1, None, None, dx)

    f_pso = m.objective_function(X[0] + V[0], X[1] + V[1])
    f_chosen = m.objective_function(X[0] + chosen[0], X[1] + chosen[1])
    assert np.all(f_chosen <= f_pso)


def test_shape_and_input_untouched():
    """Particle count comes from X, and the caller's V is not modified."""
    X, V, dx = _random_swarm(0, 7)
    V_before = V.copy()
    chosen = m.MCVelocity(X, V, 0.8, 0.1, 0.1, None, None, dx)
    assert chosen.shape == (2, 7)
    assert np.array_equal(V, V_before)


def test_choice_is_per_particle():
    """Particles can keep different candidates: some move off the PSO velocity, some don't."""
    moved_any, kept_any = False, False
    for seed in range(20):
        X, V, dx = _random_swarm(seed, 15)
        np.random.seed(seed)
        chosen = m.MCVelocity(X, V, 0.8, 0.1, 0.1, None, None, dx)
        same = np.all(np.isclose(chosen, V), axis=0)
        moved_any |= bool((~same).any())
        kept_any |= bool(same.any())
    assert moved_any and kept_any
