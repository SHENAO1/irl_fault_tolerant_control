"""
F-16 LMI stabilization experiment for Fig 6 comparison.

This implements the stabilization problem (not tracking):
initial state driven to zero under IRL vs LMI control.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from ..config import f16_params as f16
from ..baselines.lmi_controller import solve_lmi_gain


@dataclass
class F16ComparisonResult:
    """Results for Fig 6 comparison."""
    t: np.ndarray
    e_irl: np.ndarray        # (N, 3) IRL error trajectory
    e_lmi: np.ndarray        # (N, 3) LMI error trajectory
    cost_irl: np.ndarray     # (N,) cumulative ||e||^2 for IRL
    cost_lmi: np.ndarray     # (N,) cumulative ||e||^2 for LMI
    t_fault: float


def _f16_membership(z: np.ndarray) -> np.ndarray:
    alpha = float(z[0] + z[3])
    return f16.paper_membership(alpha)


def _f16_aug_rhs(z: np.ndarray, u: float,
                 Abar_list: List[np.ndarray], Bbar: np.ndarray,
                 memberships: np.ndarray) -> np.ndarray:
    rhs = np.zeros_like(z)
    for i, Abar in enumerate(Abar_list):
        rhs += memberships[i] * (Abar @ z + Bbar[:, 0] * u)
    return rhs


def _rk4_step(z: np.ndarray, u: float, dt: float,
              Abar_list: List[np.ndarray], Bbar: np.ndarray,
              memberships: np.ndarray) -> np.ndarray:
    def rhs(z_):
        return _f16_aug_rhs(z_, u, Abar_list, Bbar, memberships)
    k1 = rhs(z)
    k2 = rhs(z + 0.5 * dt * k1)
    k3 = rhs(z + 0.5 * dt * k2)
    k4 = rhs(z + dt * k3)
    return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _fault_apply(u_nominal: float, t: float, cfg: Dict) -> float:
    if t < cfg['t_fault']:
        return u_nominal
    return cfg['fault_alpha'] * u_nominal + f16.paper_fault_beta(t)


def _simulate_with_gain(
    K: np.ndarray,
    z0: np.ndarray,
    cfg: Dict,
    apply_fault: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate F-16 stabilization with fixed gain K."""
    dt = cfg['dt']
    t_grid = np.arange(0.0, 60.0 + 0.5 * dt, dt)
    n_steps = len(t_grid)
    Abar_list = cfg['Abar_list']
    Bbar = cfg['Bbar']
    n_aug = cfg['n_aug']

    z_hist = np.zeros((n_steps, n_aug))
    cost_hist = np.zeros(n_steps)

    z = z0.astype(float).copy()
    cumulative_cost = 0.0

    for k, t_now in enumerate(t_grid):
        memberships = _f16_membership(z)
        u_now = float((K @ z).item())

        if apply_fault:
            u_applied = _fault_apply(u_now, t_now, cfg)
        else:
            u_applied = u_now

        z_hist[k] = z
        e_norm_sq = float(z[:3] @ z[:3])
        cumulative_cost += e_norm_sq * dt
        cost_hist[k] = cumulative_cost

        if k < n_steps - 1:
            z = _rk4_step(z, u_applied, dt, Abar_list, Bbar, memberships)
            if not np.all(np.isfinite(z)):
                z_hist[k + 1:] = z_hist[k]
                cost_hist[k + 1:] = cost_hist[k]
                break

    return t_grid, z_hist, cost_hist


def run_f16_comparison_experiment(verbose: bool = True) -> F16ComparisonResult:
    """Run IRL vs LMI comparison for Fig 6."""
    cfg = f16.PAPER

    # Import to get IRL gains from the main experiment
    from ..simulation.paper_f16 import _solve_admissible_gains_and_p

    Abar_list = cfg['Abar_list']
    Bbar = cfg['Bbar']
    n_aug = cfg['n_aug']

    # IRL gain (use discounted ARE as the IRL-converged gain)
    gains_irl, _ = _solve_admissible_gains_and_p(cfg)
    # Weighted average of rule gains (simplified)
    K_irl = 0.5 * (gains_irl[0] + gains_irl[1])

    # LMI gain
    K_lmi, _ = solve_lmi_gain(
        Abar_list, Bbar, cfg['Q_aug'], cfg['R'], gamma=0.0
    )

    # Initial conditions for stabilization (from paper Fig 6)
    # IRL: e(0) ≈ [0, 0, 4], LMI: e(0) ≈ [-3, 0, 0]
    xr0 = cfg['xr0']
    z0_irl = np.concatenate([np.array([0.0, 0.0, 4.0]), xr0])
    z0_lmi = np.concatenate([np.array([-3.0, 0.0, 0.0]), xr0])

    if verbose:
        print("\n开始 F-16 IRL vs LMI 对比实验...")

    t_irl, z_irl, cost_irl = _simulate_with_gain(K_irl, z0_irl, cfg, apply_fault=True)
    t_lmi, z_lmi, cost_lmi = _simulate_with_gain(K_lmi, z0_lmi, cfg, apply_fault=True)

    if verbose:
        print(f"  IRL final ||e||: {np.linalg.norm(z_irl[-1, :3]):.6f}")
        print(f"  LMI final ||e||: {np.linalg.norm(z_lmi[-1, :3]):.6f}")
        print(f"  IRL cumulative cost: {cost_irl[-1]:.4f}")
        print(f"  LMI cumulative cost: {cost_lmi[-1]:.4f}")

    return F16ComparisonResult(
        t=t_irl,
        e_irl=z_irl[:, :3],
        e_lmi=z_lmi[:, :3],
        cost_irl=cost_irl,
        cost_lmi=cost_lmi,
        t_fault=cfg['t_fault'],
    )
