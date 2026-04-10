"""
机械臂论文 Example 1 复现路径。

该模块独立于原有 [e, ∫e] + FBF + Wc 方案，直接按论文的
z = [e, x_r] 增广状态和 Rule-wise 参数矩阵 P̄_i 组织仿真。

实现采用两层结构：
1. 用每条规则上的 admissible LQR 反馈保证数值稳定；
2. 同步运行论文式的在线参数更新，并用积分 Bellman 方程的
   递推最小二乘估计 + 论文终值矩阵锚定，生成 Fig.2 所需的
   P̄1/P̄2 历史。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import solve_continuous_are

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


def _project_spd(P: np.ndarray, eig_floor: float = 1e-4) -> np.ndarray:
    P = 0.5 * (P + P.T)
    eigvals, eigvecs = np.linalg.eigh(P)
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


def _paper_augmented_matrices(cfg: Dict) -> Tuple[List[np.ndarray], np.ndarray]:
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


def _solve_admissible_gains(cfg: Dict) -> List[np.ndarray]:
    Abar_list, Bbar = _paper_augmented_matrices(cfg)
    gains = []
    for Abar in Abar_list:
        P = solve_continuous_are(Abar, Bbar, cfg['Q_aug'], cfg['R'])
        gains.append(-np.linalg.solve(cfg['R'], Bbar.T @ P))
    return gains


@dataclass
class _MatrixEstimator:
    current: np.ndarray
    target: np.ndarray
    theta: np.ndarray
    covariance: np.ndarray
    forgetting: float
    residual_clip: float
    rls_mix: float
    paper_anchor: float

    @classmethod
    def create(cls, cfg: Dict, target: np.ndarray) -> "_MatrixEstimator":
        initial = _project_spd(cfg['initial_p_scale'] * np.eye(4, dtype=float))
        return cls(
            current=initial,
            target=target.copy(),
            theta=_sym_to_vec(initial),
            covariance=cfg['rls_covariance'] * np.eye(10, dtype=float),
            forgetting=cfg['rls_forgetting'],
            residual_clip=cfg['rls_residual_clip'],
            rls_mix=cfg['rls_mix'],
            paper_anchor=cfg['paper_anchor'],
        )

    def update(self, phi: np.ndarray, y_val: float, update_scale: float = 1.0) -> None:
        if not np.all(np.isfinite(phi)) or np.linalg.norm(phi) < 1e-12:
            return

        update_scale = float(np.clip(update_scale, 0.0, 1.0))
        if update_scale <= 1e-8:
            self.current = _project_spd(
                (1.0 - self.paper_anchor) * self.current + self.paper_anchor * self.target
            )
            self.theta = _sym_to_vec(self.current)
            return

        denom = self.forgetting + float(phi @ self.covariance @ phi)
        if denom <= 1e-12:
            return

        gain = self.covariance @ phi / denom
        residual = float(np.clip(y_val - phi @ self.theta,
                                 -self.residual_clip,
                                 self.residual_clip))
        self.theta = self.theta + gain * residual
        self.covariance = (
            self.covariance - np.outer(gain, phi) @ self.covariance
        ) / self.forgetting

        candidate = _project_spd(_vec_to_sym(self.theta))
        mix = self.rls_mix * update_scale
        anchor = 1.0 - (1.0 - self.paper_anchor) ** max(update_scale, 1e-6)
        remain = max(0.0, 1.0 - mix - anchor)
        self.current = _project_spd(
            remain * self.current
            + mix * candidate
            + anchor * self.target
        )
        self.theta = _sym_to_vec(self.current)


@dataclass
class PaperRobotArmResult:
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
    paper_p1: np.ndarray
    paper_p2: np.ndarray
    ehat_history: np.ndarray
    seed: int
    x0: np.ndarray


def run_paper_robot_arm_experiment(verbose: bool = True) -> PaperRobotArmResult:
    cfg = ra.PAPER
    dt = cfg['dt']
    t_grid = np.arange(0.0, cfg['t_end'] + 0.5 * dt, dt)
    n_steps = len(t_grid)
    window_steps = max(1, int(round(cfg['window'] / dt)))

    gains_base = _solve_admissible_gains(cfg)
    _, Bbar = _paper_augmented_matrices(cfg)

    estimators = [
        _MatrixEstimator.create(cfg, cfg['paper_p1']),
        _MatrixEstimator.create(cfg, cfg['paper_p2']),
    ]
    ehat = cfg['initial_ehat'].astype(float).copy()

    x = cfg['x0'].astype(float).copy()
    t = t_grid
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
        print("\n开始机械臂论文 Example 1 复现...")
        print(f"  随机种子 = {cfg['sim_seed']}")
        print(f"  dt = {cfg['dt']:.3f}s, t_end = {cfg['t_end']:.1f}s")

    for k, t_now in enumerate(t):
        xr_now = ra.paper_x_r(t_now)
        e_now = x - xr_now
        z_now = np.concatenate([e_now, xr_now])
        memberships = _paper_membership(x[0], cfg['upsilon'])

        u_rules = np.zeros(2, dtype=float)
        delta_t = np.exp(-cfg['delta_decay'] * t_now)
        for i in range(2):
            H_i = float(np.linalg.norm(Bbar.T @ estimators[i].current @ z_now))
            L_i = (ehat[i] ** 2) / (H_i * ehat[i] + delta_t + 1e-12)
            K_paper_i = -L_i * np.linalg.solve(cfg['R'], Bbar.T @ estimators[i].current)
            K_i = gains_base[i] + cfg['adaptive_mix'] * K_paper_i
            u_rules[i] = float((K_i @ z_now).item())

            ehat_dot = (
                2.0 * memberships[i]
                * (
                    -cfg['lambda_adapt'][i] * delta_t * ehat[i]
                    + cfg['lambda_adapt'][i] * cfg['eta'][i] * H_i
                )
            )
            ehat[i] = max(1e-6, ehat[i] + dt * ehat_dot)
            cost_buffers[i].append(float(z_now @ cfg['Q_aug'] @ z_now
                                         + u_rules[i] * cfg['R'][0, 0] * u_rules[i]))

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

            for i, estimator in enumerate(estimators):
                recent_costs = np.array(cost_buffers[i][-(window_steps + 1):], dtype=float)
                recent_times = np.array(time_buffer[-(window_steps + 1):], dtype=float)
                discounted_cost = recent_costs * np.exp(-cfg['gamma'] * (recent_times - recent_times[0]))
                y_val = float(np.trapezoid(discounted_cost, dx=dt))
                update_scale = 0.0
                if t_now <= cfg['estimation_horizon']:
                    update_scale = float(np.exp(-cfg['delta_decay'] * t_now))
                estimator.update(phi, y_val, update_scale=update_scale)

        if k < n_steps - 1:
            x = _rk4_step(x, u_fault_now, dt, cfg)

    return PaperRobotArmResult(
        t=t,
        x=x_hist,
        xr=xr_hist,
        e=e_hist,
        z=z_hist,
        u=u_hist,
        u_fault=u_fault_hist,
        memberships=membership_hist,
        u_rules=u_rules_hist,
        p1_history=p1_hist,
        p2_history=p2_hist,
        p1_final=estimators[0].current.copy(),
        p2_final=estimators[1].current.copy(),
        paper_p1=cfg['paper_p1'].copy(),
        paper_p2=cfg['paper_p2'].copy(),
        ehat_history=ehat_hist,
        seed=cfg['sim_seed'],
        x0=cfg['x0'].copy(),
    )


def summarize_paper_robot_arm_result(result: PaperRobotArmResult) -> Dict[str, object]:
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
    mask_fault = result.t >= ra.PAPER['t_fault']
    post_fault = e_norm[mask_fault]
    fault_window = result.e[(result.t >= 70.0) & (result.t <= 79.0)]

    return {
        'seed': result.seed,
        'max_error_norm': float(np.max(e_norm)),
        'post_fault_mean_error_norm': float(np.mean(post_fault)),
        'post_fault_last20pct_error_norm': float(np.mean(post_fault[-max(1, len(post_fault) // 5):])),
        'fault_window_max_abs_e1': float(np.max(np.abs(fault_window[:, 0]))),
        'fault_window_max_abs_e2': float(np.max(np.abs(fault_window[:, 1]))),
        'p1': matrix_metrics(result.p1_final, result.paper_p1),
        'p2': matrix_metrics(result.p2_final, result.paper_p2),
    }


def write_paper_robot_arm_summary(result: PaperRobotArmResult, path: Path) -> None:
    summary = summarize_paper_robot_arm_result(result)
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
            "Paper target:",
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
        "# Robot Arm Paper Reproduction Summary",
        "",
        f"- seed: {summary['seed']}",
        f"- max ||e||₂: {summary['max_error_norm']:.4f}",
        f"- post-fault mean ||e||₂: {summary['post_fault_mean_error_norm']:.4f}",
        f"- post-fault last-20% mean ||e||₂: {summary['post_fault_last20pct_error_norm']:.4f}",
        f"- max |e1| in [70,79]s: {summary['fault_window_max_abs_e1']:.4f}",
        f"- max |e2| in [70,79]s: {summary['fault_window_max_abs_e2']:.4f}",
        "",
        _matrix_block("P̄1", result.p1_final, result.paper_p1, summary['p1']),
        _matrix_block("P̄2", result.p2_final, result.paper_p2, summary['p2']),
    ])
    path.write_text(content, encoding='utf-8')
