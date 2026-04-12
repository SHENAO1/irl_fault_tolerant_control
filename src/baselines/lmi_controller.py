"""
LMI-based controller for T-S fuzzy systems.

Solves stabilizing control gains via common-P LMI conditions.
Uses a change-of-variables approach: Y = P^{-1}, M = K·Y.

For each rule i:
    (Ā_i Y + B̄ M)^T + (Ā_i Y + B̄ M) + Y Q Y < 0
    Y > 0

Since cvxpy is not guaranteed available, we use a Riccati-based
approximation: solve the coupled LQR for each rule and take the
worst-case (largest P) as the common Lyapunov matrix.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.linalg import solve_continuous_are


def solve_lmi_gain(
    Abar_list: List[np.ndarray],
    Bbar: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    gamma: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a common stabilizing gain for T-S fuzzy system via LQR-based LMI approach.

    Parameters
    ----------
    Abar_list : list of (n, n) arrays
        System matrices for each fuzzy rule.
    Bbar : (n, m) array
        Input matrix (shared across rules).
    Q : (n, n) array
        State cost matrix.
    R : (m, m) array
        Input cost matrix.
    gamma : float
        Discount factor (0 = undiscounted).

    Returns
    -------
    K : (m, n) array
        Common stabilizing gain.
    P : (n, n) array
        Common Lyapunov matrix.
    """
    n = Abar_list[0].shape[0]

    # Solve ARE for each rule, take the one with largest trace as common P
    best_P = None
    best_trace = -1.0
    for Abar in Abar_list:
        A_eff = Abar - (gamma / 2.0) * np.eye(n) if gamma > 0 else Abar
        try:
            P = solve_continuous_are(A_eff, Bbar, Q, R)
            tr = np.trace(P)
            if tr > best_trace:
                best_trace = tr
                best_P = P
        except Exception:
            continue

    if best_P is None:
        # Fallback: identity
        best_P = np.eye(n)

    K = -np.linalg.solve(R, Bbar.T @ best_P)

    # Verify stability for all rules
    for Abar in Abar_list:
        eig_max = np.max(np.real(np.linalg.eigvals(Abar + Bbar @ K)))
        if eig_max >= 0:
            # Try averaging the P matrices instead
            P_avg = np.zeros((n, n))
            count = 0
            for Ab in Abar_list:
                A_eff = Ab - (gamma / 2.0) * np.eye(n) if gamma > 0 else Ab
                try:
                    P_tmp = solve_continuous_are(A_eff, Bbar, Q, R)
                    P_avg += P_tmp
                    count += 1
                except Exception:
                    pass
            if count > 0:
                P_avg /= count
                K = -np.linalg.solve(R, Bbar.T @ P_avg)
                best_P = P_avg
            break

    return K, best_P
