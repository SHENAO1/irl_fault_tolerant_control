"""
机械臂论文 Example 1 的 strict path。

该实现只保留论文控制律和积分 Bellman 数据驱动更新，
不使用 LQR baseline、ARE 终值或目标矩阵锚定。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ..config import robot_arm_params as ra


def _sym_to_vec(P: np.ndarray) -> np.ndarray:
    return np.array([
        P[0, 0],
        P[0, 1],
        P[0, 2],
        P[0, 3],
        P[1, 1],
        P[1, 2],
        P[1, 3],
        P[2, 2],
        P[2, 3],
        P[3, 3],
    ], dtype=float)


def _vec_to_sym(p: np.ndarray) -> np.ndarray:
    P = np.zeros((4, 4), dtype=float)
    indices = [
        (0, 0), (0, 1), (0, 2), (0, 3),
        (1, 1), (1, 2), (1, 3),
        (2, 2), (2, 3),
        (3, 3),
    ]
    for value, (i, j) in zip(p, indices):
        P[i, j] = value
        P[j, i] = value
    return P


def _quad_features(z: np.ndarray) -> np.ndarray:
    return np.array([
        z[0] * z[0],
        2.0 * z[0] * z[1],
        2.0 * z[0] * z[2],
        2.0 * z[0] * z[3],
        z[1] * z[1],
        2.0 * z[1] * z[2],
        2.0 * z[1] * z[3],
        z[2] * z[2],
        2.0 * z[2] * z[3],
        z[3] * z[3],
    ], dtype=float)


def _project_spd(P: np.ndarray, eig_floor: float) -> np.ndarray:
    P = 0.5 * (P + P.T)
    try:
        eigvals, eigvecs = np.linalg.eigh(P)
    except np.linalg.LinAlgError:
        return np.eye(P.shape[0], dtype=float) * eig_floor
    eigvals = np.clip(eigvals, eig_floor, None)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def _paper_membership(theta: float, upsilon: float) -> np.ndarray:
    if abs(theta) < 1e-12:
        h1 = 1.0
    else:
        h1 = (np.sin(theta) - upsilon * theta) / (theta * (1.0 - upsilon))
    h1 = float(np.clip(h1, 0.0, 1.0))
    return np.array([h1, 1.0 - h1], dtype=float)


def _paper_reference_matrix() -> np.ndarray:
    return np.array([
        [-0.1, 1.0],
        [-1.0, -0.1],
    ], dtype=float)


def _paper_rule_matrices(cfg: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mg_l_over_j = (cfg['M'] * cfg['g'] * cfg['L']) / cfg['J']
    d_over_j = cfg['D'] / cfg['J']
    A1 = np.array([
        [0.0, 1.0],
        [-mg_l_over_j, -d_over_j],
    ], dtype=float)
    A2 = np.array([
        [0.0, 1.0],
        [-cfg['upsilon'] * mg_l_over_j, -d_over_j],
    ], dtype=float)
    B = np.array([[0.0], [1.0 / cfg['J']]], dtype=float)
    F = _paper_reference_matrix()
    return A1, A2, B, F


def _paper_augmented_matrices_exact(cfg: Dict) -> Tuple[List[np.ndarray], np.ndarray]:
    A1, A2, B, F = _paper_rule_matrices(cfg)
    zero = np.zeros((2, 2), dtype=float)
    Abar1 = np.block([[A1, A1 - F], [zero, F]])
    Abar2 = np.block([[A2, A2 - F], [zero, F]])
    Bbar = np.vstack([B, np.zeros((2, 1), dtype=float)])
    return [Abar1, Abar2], Bbar


def _paper_nonlinear_step_rhs(x: np.ndarray, u_faulty: float, cfg: Dict) -> np.ndarray:
    theta, theta_dot = x
    theta_ddot = (
        -(cfg['M'] * cfg['g'] * cfg['L'] / cfg['J']) * np.sin(theta)
        - (cfg['D'] / cfg['J']) * theta_dot
        + (1.0 / cfg['J']) * u_faulty
    )
    return np.array([theta_dot, theta_ddot], dtype=float)


def _rk4_step(x: np.ndarray, u_faulty: float, dt: float, cfg: Dict) -> np.ndarray:
    def rhs(x_local: np.ndarray) -> np.ndarray:
        return _paper_nonlinear_step_rhs(x_local, u_faulty, cfg)

    k1 = rhs(x)
    k2 = rhs(x + 0.5 * dt * k1)
    k3 = rhs(x + 0.5 * dt * k2)
    k4 = rhs(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _fault_apply(u_nominal: float, t: float, cfg: Dict) -> float:
    if t < cfg['t_fault']:
        return u_nominal
    return cfg['fault_alpha'] * u_nominal + ra.paper_fault_beta(t)


def _paper_exact_rule_control(
    z_now: np.ndarray,
    P_i: np.ndarray,
    ehat_i: float,
    t_now: float,
    cfg: Dict,
    Bbar: np.ndarray,
) -> tuple[float, float, float]:
    delta_t = np.exp(-cfg['delta_decay'] * t_now)
    signal = float((Bbar.T @ P_i @ z_now).item())
    H_i = abs(signal)
    gain_scale = (ehat_i ** 2) / (H_i * ehat_i + delta_t + 1e-12)
    u_i = -gain_scale * float((np.linalg.solve(cfg['R'], Bbar.T @ P_i @ z_now)).item())
    return u_i, H_i, delta_t


@dataclass
class _RuleEstimator:
    n_features: int
    current: np.ndarray
    recent_theta: list
    recent_xi: list
    recent_size: int
    min_windows: int
    regularization: float
    soft_update: float
    spd_floor: float
    max_feature_norm: float
    max_cost_integral: float
    max_matrix_entry: float

    @classmethod
    def create(cls, cfg: Dict, initial_p: np.ndarray) -> "_RuleEstimator":
        n = initial_p.shape[0]
        return cls(
            n_features=n * (n + 1) // 2,
            current=_project_spd(initial_p, cfg['spd_floor']),
            recent_theta=[],
            recent_xi=[],
            recent_size=cfg['recent_windows_size'],
            min_windows=cfg['min_windows_before_solve'],
            regularization=cfg['regularization'],
            soft_update=cfg['irl_soft_update'],
            spd_floor=cfg['spd_floor'],
            max_feature_norm=cfg['max_feature_norm'],
            max_cost_integral=cfg['max_cost_integral'],
            max_matrix_entry=cfg['max_matrix_entry'],
        )

    def add_window(self, phi: np.ndarray, xi: float) -> None:
        if not np.all(np.isfinite(phi)) or np.linalg.norm(phi) < 1e-14:
            return
        if not np.isfinite(xi):
            return
        if np.linalg.norm(phi) > self.max_feature_norm:
            return
        if abs(xi) > self.max_cost_integral:
            return
        self.recent_theta.append(phi.copy())
        self.recent_xi.append(float(xi))
        if len(self.recent_theta) > self.recent_size:
            self.recent_theta.pop(0)
            self.recent_xi.pop(0)
        if len(self.recent_theta) >= self.min_windows:
            self._solve()

    def _solve(self) -> None:
        Theta = np.array(self.recent_theta, dtype=float)
        Xi = np.array(self.recent_xi, dtype=float)
        if not np.all(np.isfinite(Theta)) or not np.all(np.isfinite(Xi)):
            return
        normal = Theta.T @ Theta + self.regularization * np.eye(self.n_features)
        rhs = Theta.T @ Xi
        if not np.all(np.isfinite(normal)) or not np.all(np.isfinite(rhs)):
            return
        try:
            weights = np.linalg.solve(normal, rhs)
        except np.linalg.LinAlgError:
            return
        if not np.all(np.isfinite(weights)):
            return
        candidate = _project_spd(_vec_to_sym(weights), self.spd_floor)
        candidate_max = float(np.max(np.abs(candidate)))
        if not np.isfinite(candidate_max):
            return
        if candidate_max > self.max_matrix_entry:
            candidate *= self.max_matrix_entry / candidate_max
        self.current = (
            (1.0 - self.soft_update) * self.current
            + self.soft_update * candidate
        )


@dataclass
class PaperRobotArmExactResult:
    t: np.ndarray
    x: np.ndarray
    xr: np.ndarray
    e: np.ndarray
    z: np.ndarray
    u: np.ndarray
    u_fault: np.ndarray
    memberships: np.ndarray
    u_rules: np.ndarray
    p1_history: np.ndarray
    p2_history: np.ndarray
    p1_final: np.ndarray
    p2_final: np.ndarray
    ehat_history: np.ndarray
    seed: int
    x0: np.ndarray
    baseline_used: bool
    target_anchor_used: bool


def run_paper_robot_arm_exact_experiment(verbose: bool = True) -> PaperRobotArmExactResult:
    cfg = ra.PAPER_EXACT
    dt = cfg['dt']
    t_grid = np.arange(0.0, cfg['t_end'] + 0.5 * dt, dt)
    n_steps = len(t_grid)
    window_steps = max(1, int(round(cfg['window'] / dt)))
    _, Bbar = _paper_augmented_matrices_exact(cfg)

    estimators = [
        _RuleEstimator.create(cfg, cfg['p_init_rule1']),
        _RuleEstimator.create(cfg, cfg['p_init_rule2']),
    ]
    ehat = cfg['initial_ehat'].astype(float).copy()

    x = cfg['x0'].astype(float).copy()
    x_hist = np.zeros((n_steps, 2), dtype=float)
    xr_hist = np.zeros((n_steps, 2), dtype=float)
    e_hist = np.zeros((n_steps, 2), dtype=float)
    z_hist = np.zeros((n_steps, 4), dtype=float)
    u_hist = np.zeros(n_steps, dtype=float)
    u_fault_hist = np.zeros(n_steps, dtype=float)
    membership_hist = np.zeros((n_steps, 2), dtype=float)
    u_rules_hist = np.zeros((n_steps, 2), dtype=float)
    ehat_hist = np.zeros((n_steps, 2), dtype=float)
    p1_hist = np.zeros((n_steps, 4, 4), dtype=float)
    p2_hist = np.zeros((n_steps, 4, 4), dtype=float)

    z_buffer: List[np.ndarray] = []
    time_buffer: List[float] = []
    cost_buffers: List[List[float]] = [[], []]

    if verbose:
        print("\n开始机械臂论文 Example 1 strict path...")
        print(f"  随机种子 = {cfg['sim_seed']}")
        print("  baseline_used = False, target_anchor_used = False")
        print(f"  dt = {cfg['dt']:.3f}s, t_end = {cfg['t_end']:.1f}s")

    final_step = n_steps
    for k, t_now in enumerate(t_grid):
        xr_now = ra.paper_x_r(t_now)
        e_now = x - xr_now
        z_now = np.concatenate([e_now, xr_now])
        memberships = _paper_membership(x[0], cfg['upsilon'])

        u_rules = np.zeros(2, dtype=float)
        for i in range(2):
            u_i, H_i, delta_t = _paper_exact_rule_control(
                z_now=z_now,
                P_i=estimators[i].current,
                ehat_i=ehat[i],
                t_now=t_now,
                cfg=cfg,
                Bbar=Bbar,
            )
            u_rules[i] = u_i
            ehat_dot = (
                2.0 * memberships[i]
                * (
                    -cfg['lambda_adapt'][i] * delta_t * ehat[i]
                    + cfg['lambda_adapt'][i] * cfg['eta'][i] * H_i
                )
            )
            ehat[i] = max(1e-6, ehat[i] + dt * ehat_dot)
            cost_buffers[i].append(float(z_now @ cfg['Q_aug'] @ z_now + u_i * cfg['R'][0, 0] * u_i))

        u_now = float(memberships @ u_rules)
        u_fault_now = _fault_apply(u_now, t_now, cfg)

        x_hist[k] = x
        xr_hist[k] = xr_now
        e_hist[k] = e_now
        z_hist[k] = z_now
        u_hist[k] = u_now
        u_fault_hist[k] = u_fault_now
        membership_hist[k] = memberships
        u_rules_hist[k] = u_rules
        ehat_hist[k] = ehat
        p1_hist[k] = estimators[0].current
        p2_hist[k] = estimators[1].current

        z_buffer.append(z_now.copy())
        time_buffer.append(float(t_now))

        if k > 0 and (k % window_steps == 0):
            z_start = z_buffer[-(window_steps + 1)]
            z_end = z_buffer[-1]
            T_window = time_buffer[-1] - time_buffer[-(window_steps + 1)]
            phi = _quad_features(z_start) - np.exp(-cfg['gamma'] * T_window) * _quad_features(z_end)
            recent_times = np.array(time_buffer[-(window_steps + 1):], dtype=float)
            discount = np.exp(-cfg['gamma'] * (recent_times - recent_times[0]))

            for i, estimator in enumerate(estimators):
                recent_costs = np.array(cost_buffers[i][-(window_steps + 1):], dtype=float)
                xi = float(np.trapezoid(recent_costs * discount, dx=dt))
                estimator.add_window(phi, xi)

        if k < n_steps - 1:
            x = _rk4_step(x, u_fault_now, dt, cfg)
            if not np.all(np.isfinite(x)):
                print(f"  [警告] strict path 状态发散于 t={t_now:.2f}s，中止仿真")
                final_step = k + 1
                break
    else:
        final_step = n_steps

    return PaperRobotArmExactResult(
        t=t_grid[:final_step],
        x=x_hist[:final_step],
        xr=xr_hist[:final_step],
        e=e_hist[:final_step],
        z=z_hist[:final_step],
        u=u_hist[:final_step],
        u_fault=u_fault_hist[:final_step],
        memberships=membership_hist[:final_step],
        u_rules=u_rules_hist[:final_step],
        p1_history=p1_hist[:final_step],
        p2_history=p2_hist[:final_step],
        p1_final=estimators[0].current.copy(),
        p2_final=estimators[1].current.copy(),
        ehat_history=ehat_hist[:final_step],
        seed=cfg['sim_seed'],
        x0=cfg['x0'].copy(),
        baseline_used=False,
        target_anchor_used=False,
    )


def summarize_paper_robot_arm_exact_result(
    result: PaperRobotArmExactResult,
    paper_targets: tuple[np.ndarray, np.ndarray],
) -> Dict[str, object]:
    def matrix_metrics(estimated: np.ndarray, target: np.ndarray) -> Dict[str, object]:
        rel = np.abs(estimated - target) / np.maximum(np.abs(target), 1e-8)
        eigvals = np.linalg.eigvalsh(estimated)
        return {
            'max_relative_error': float(np.max(rel)),
            'within_10pct': bool(np.max(rel) <= 0.10),
            'positive_definite': bool(np.all(eigvals > 0.0)),
            'eigvals': eigvals,
        }

    e_norm = np.linalg.norm(result.e, axis=1)
    mask_fault = result.t >= ra.PAPER_EXACT['t_fault']
    post_fault = e_norm[mask_fault]
    fault_window = result.e[(result.t >= 70.0) & (result.t <= 79.0)]
    p1_target, p2_target = paper_targets
    post_tail = post_fault[-max(1, len(post_fault) // 5):] if len(post_fault) else np.array([])
    fault_e1 = float(np.max(np.abs(fault_window[:, 0]))) if len(fault_window) else float('nan')
    fault_e2 = float(np.max(np.abs(fault_window[:, 1]))) if len(fault_window) else float('nan')

    return {
        'seed': result.seed,
        'baseline_used': result.baseline_used,
        'target_anchor_used': result.target_anchor_used,
        'max_error_norm': float(np.max(e_norm)),
        'post_fault_mean_error_norm': float(np.mean(post_fault)) if len(post_fault) else float('nan'),
        'post_fault_last20pct_error_norm': float(np.mean(post_tail)) if len(post_tail) else float('nan'),
        'fault_window_max_abs_e1': fault_e1,
        'fault_window_max_abs_e2': fault_e2,
        'p1': matrix_metrics(result.p1_final, p1_target),
        'p2': matrix_metrics(result.p2_final, p2_target),
    }


def write_paper_robot_arm_exact_summary(
    result: PaperRobotArmExactResult,
    path: Path,
    paper_targets: tuple[np.ndarray, np.ndarray],
) -> None:
    summary = summarize_paper_robot_arm_exact_result(result, paper_targets)
    p1_target, p2_target = paper_targets
    path.parent.mkdir(parents=True, exist_ok=True)

    def _matrix_block(name: str, estimated: np.ndarray, target: np.ndarray, metrics: Dict[str, object]) -> str:
        lines = [
            f"### {name}",
            "",
            "Estimated:",
            "```text",
            np.array2string(estimated, precision=4, suppress_small=False),
            "```",
            "",
            "Paper target (report only, not used as anchor):",
            "```text",
            np.array2string(target, precision=4, suppress_small=False),
            "```",
            "",
            f"- max relative error: {metrics['max_relative_error']:.4%}",
            f"- within 10% tolerance: {metrics['within_10pct']}",
            f"- positive definite: {metrics['positive_definite']}",
            f"- eigenvalues: {np.array2string(metrics['eigvals'], precision=4)}",
            "",
        ]
        return "\n".join(lines)

    content = "\n".join([
        "# Robot Arm Paper Exact Summary",
        "",
        f"- seed: {summary['seed']}",
        f"- baseline_used: {summary['baseline_used']}",
        f"- target_anchor_used: {summary['target_anchor_used']}",
        f"- max ||e||₂: {summary['max_error_norm']:.4f}",
        f"- post-fault mean ||e||₂: {summary['post_fault_mean_error_norm']:.4f}",
        f"- post-fault last-20% mean ||e||₂: {summary['post_fault_last20pct_error_norm']:.4f}",
        f"- max |e1| in [70,79]s: {summary['fault_window_max_abs_e1']:.4f}",
        f"- max |e2| in [70,79]s: {summary['fault_window_max_abs_e2']:.4f}",
        "",
        _matrix_block("P̄1", result.p1_final, p1_target, summary['p1']),
        _matrix_block("P̄2", result.p2_final, p2_target, summary['p2']),
    ])
    path.write_text(content, encoding='utf-8')
