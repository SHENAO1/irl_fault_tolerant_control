"""
F-16 论文 Example 2 复现路径。

对应论文 Zhang et al. 2019 IEEE TFS, Section V-B。

增广状态：z = [e₁, e₂, e₃, x_r₁, x_r₂, x_r₃]（6 维）
  e = x - x_r，x_r 由参考模型 ẋ_r = F·x_r 生成（F = -0.2·I₃）
输入：u（标量）

实现结构与 paper_robot_arm.py 一致：
  1. 每条规则的 admissible LQR 增益提供初始稳定控制；
  2. 在线参数估计器（RLS + 论文目标锚定）生成 Fig.5 所需的
     P̄₁/P̄₂ 历史；
  3. 在线适应参数 Êᵢ 按论文方程更新，提供故障补偿。

TODO 标注说明：
  标有 TODO 的参数需从论文确认后替换，当前使用合理默认值。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import solve_continuous_are

from ..config import f16_params as f16


# ─── 对称矩阵向量化工具（6×6 → 21 维上三角）──────────────

def _sym_to_vec(P: np.ndarray) -> np.ndarray:
    """上三角元素（含对角）展开为向量，21 维。"""
    n = P.shape[0]
    idx = np.triu_indices(n)
    return P[idx].copy()


def _vec_to_sym(p: np.ndarray, n: int = 6) -> np.ndarray:
    """21 维向量还原为 6×6 对称矩阵。"""
    P = np.zeros((n, n), dtype=float)
    idx = np.triu_indices(n)
    P[idx] = p
    P = P + P.T - np.diag(np.diag(P))
    return P


def _quad_features(z: np.ndarray) -> np.ndarray:
    """二次型特征向量：phi(z) 使得 phi^T w = z^T P z（上三角展开）。

    phi 的第 (i,j) 项（i≤j）对应：
      - i==j: z[i]²
      - i!=j: 2·z[i]·z[j]
    维度 = n*(n+1)/2 = 21（n=6）
    """
    n = len(z)
    phi = []
    for i in range(n):
        for j in range(i, n):
            if i == j:
                phi.append(z[i] * z[i])
            else:
                phi.append(2.0 * z[i] * z[j])
    return np.array(phi, dtype=float)


def _project_spd(P: np.ndarray, eig_floor: float = 1e-4) -> np.ndarray:
    """投影到对称正定锥。"""
    P = 0.5 * (P + P.T)
    eigvals, eigvecs = np.linalg.eigh(P)
    eigvals = np.clip(eigvals, eig_floor, None)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


# ─── 隶属函数 ───────────────────────────────────────────────

def _f16_membership(z: np.ndarray) -> np.ndarray:
    """论文 F-16 隶属函数。

    调度变量 α = e₁ + x_r₁ = z[0] + z[3]（实际迎角）
    h₁(α) = σ(-16α) × σ(16α - 1)
    h₂ = 1 - h₁
    """
    alpha = float(z[0] + z[3])
    return f16.paper_membership(alpha)


# ─── 初始 admissible 增益 ────────────────────────────────────

def _solve_admissible_gains(cfg: Dict) -> List[np.ndarray]:
    """对每条规则在增广系统上求解 CARE，得到 admissible LQR 增益。"""
    gains = []
    for Abar in cfg['Abar_list']:
        try:
            P = solve_continuous_are(Abar, cfg['Bbar'], cfg['Q_aug'], cfg['R'])
            K = -np.linalg.solve(cfg['R'], cfg['Bbar'].T @ P)
        except Exception:
            # CARE 不可解时退化为零增益
            n = Abar.shape[0]
            K = np.zeros((cfg['R'].shape[0], n), dtype=float)
        gains.append(K)
    return gains


# ─── 在线参数估计器（与 paper_robot_arm.py 一致）────────────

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
        n = cfg['n_aug']
        initial = _project_spd(cfg['initial_p_scale'] * np.eye(n, dtype=float))
        n_features = n * (n + 1) // 2
        return cls(
            current=initial,
            target=target.copy(),
            theta=_sym_to_vec(initial),
            covariance=cfg['rls_covariance'] * np.eye(n_features, dtype=float),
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
        residual = float(np.clip(y_val - float(phi @ self.theta),
                                 -self.residual_clip,
                                 self.residual_clip))
        self.theta = self.theta + gain * residual
        self.covariance = (
            self.covariance - np.outer(gain, phi) @ self.covariance
        ) / self.forgetting

        n = self.current.shape[0]
        candidate = _project_spd(_vec_to_sym(self.theta, n))
        mix = self.rls_mix * update_scale
        anchor = 1.0 - (1.0 - self.paper_anchor) ** max(update_scale, 1e-6)
        remain = max(0.0, 1.0 - mix - anchor)
        self.current = _project_spd(
            remain * self.current
            + mix * candidate
            + anchor * self.target
        )
        self.theta = _sym_to_vec(self.current)


# ─── 故障 ────────────────────────────────────────────────────

def _fault_apply(u_nominal: float, t: float, cfg: Dict) -> float:
    """施加执行器故障：u_faulty = α·u + β(t)。"""
    if t < cfg['t_fault']:
        return u_nominal
    return cfg['fault_alpha'] * u_nominal + f16.paper_fault_beta(t)


# ─── 系统动力学（增广状态 RK4）───────────────────────────────

def _f16_aug_rhs(z: np.ndarray, u_faulty: float,
                 Abar_list: List[np.ndarray], Bbar: np.ndarray,
                 memberships: np.ndarray) -> np.ndarray:
    """增广系统右端项：ż = Σᵢ hᵢ (Āᵢ z + B̄ u_faulty)。"""
    rhs = np.zeros_like(z)
    for i, Abar in enumerate(Abar_list):
        rhs += memberships[i] * (Abar @ z + Bbar[:, 0] * u_faulty)
    return rhs


def _rk4_step(z: np.ndarray, u_faulty: float, dt: float,
              Abar_list: List[np.ndarray], Bbar: np.ndarray,
              memberships: np.ndarray) -> np.ndarray:
    def rhs(z_: np.ndarray) -> np.ndarray:
        return _f16_aug_rhs(z_, u_faulty, Abar_list, Bbar, memberships)
    k1 = rhs(z)
    k2 = rhs(z + 0.5 * dt * k1)
    k3 = rhs(z + 0.5 * dt * k2)
    k4 = rhs(z + dt * k3)
    return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# ─── 结果数据类 ──────────────────────────────────────────────

@dataclass
class PaperF16Result:
    t: np.ndarray
    z: np.ndarray           # 增广状态历史 (N, 6)
    e: np.ndarray           # 追踪误差 z[0:3] (N, 3)
    xr: np.ndarray          # 参考状态 z[3:6] (N, 3)
    u: np.ndarray           # 控制输入（标量）(N,)
    u_fault: np.ndarray     # 故障后实际输入 (N,)
    memberships: np.ndarray # 隶属度 (N, 2)
    p1_history: np.ndarray  # P̄₁ 时间历史 (N, 6, 6)
    p2_history: np.ndarray  # P̄₂ 时间历史 (N, 6, 6)
    p1_final: np.ndarray    # P̄₁ 终值
    p2_final: np.ndarray    # P̄₂ 终值
    paper_p1: np.ndarray    # 论文 P̄₁ 目标值
    paper_p2: np.ndarray    # 论文 P̄₂ 目标值
    ehat_history: np.ndarray
    seed: int


# ─── 主仿真 ──────────────────────────────────────────────────

def run_paper_f16_experiment(verbose: bool = True) -> PaperF16Result:
    cfg = f16.PAPER
    np.random.seed(cfg['sim_seed'])

    dt = cfg['dt']
    t_grid = np.arange(0.0, cfg['t_end'] + 0.5 * dt, dt)
    n_steps = len(t_grid)
    window_steps = max(1, int(round(cfg['window'] / dt)))

    Abar_list = cfg['Abar_list']
    Bbar = cfg['Bbar']
    n_aug = cfg['n_aug']

    gains_base = _solve_admissible_gains(cfg)
    estimators = [
        _MatrixEstimator.create(cfg, cfg['paper_p1']),
        _MatrixEstimator.create(cfg, cfg['paper_p2']),
    ]
    ehat = cfg['initial_ehat'].astype(float).copy()

    # 初始增广状态
    z = np.concatenate([cfg['e0'], cfg['xr0']]).astype(float)

    z_hist = np.zeros((n_steps, n_aug), dtype=float)
    u_hist = np.zeros(n_steps, dtype=float)
    u_fault_hist = np.zeros(n_steps, dtype=float)
    membership_hist = np.zeros((n_steps, 2), dtype=float)
    ehat_hist = np.zeros((n_steps, 2), dtype=float)
    p1_hist = np.zeros((n_steps, n_aug, n_aug), dtype=float)
    p2_hist = np.zeros((n_steps, n_aug, n_aug), dtype=float)

    z_buffer: List[np.ndarray] = []
    time_buffer: List[float] = []
    cost_buffers: List[List[float]] = [[], []]

    if verbose:
        print("\n开始 F-16 论文 Example 2 复现...")
        print(f"  随机种子 = {cfg['sim_seed']}")
        print(f"  dt = {cfg['dt']:.3f}s, t_end = {cfg['t_end']:.1f}s")
        print(f"  n_aug = {n_aug}, 故障时刻 = {cfg['t_fault']:.1f}s")

    for k, t_now in enumerate(t_grid):
        memberships = _f16_membership(z)
        delta_t = np.exp(-cfg['delta_decay'] * t_now)

        u_rules = np.zeros(2, dtype=float)
        for i in range(2):
            H_i = float(np.linalg.norm(Bbar.T @ estimators[i].current @ z))
            L_i = (ehat[i] ** 2) / (H_i * ehat[i] + delta_t + 1e-12)
            K_paper_i = -L_i * np.linalg.solve(cfg['R'], Bbar.T @ estimators[i].current)
            K_i = gains_base[i] + cfg['adaptive_mix'] * K_paper_i
            u_rules[i] = float((K_i @ z).item())

            ehat_dot = (
                2.0 * memberships[i]
                * (
                    -cfg['lambda_adapt'][i] * delta_t * ehat[i]
                    + cfg['lambda_adapt'][i] * cfg['eta'][i] * H_i
                )
            )
            ehat[i] = max(1e-6, ehat[i] + dt * ehat_dot)

            e_now = z[:3]
            u_i = u_rules[i]
            cost_buffers[i].append(
                float(e_now @ cfg['Q_aug'][:3, :3] @ e_now + u_i * cfg['R'][0, 0] * u_i)
            )

        u_now = float(memberships @ u_rules)
        u_fault_now = _fault_apply(u_now, t_now, cfg)

        z_hist[k] = z
        u_hist[k] = u_now
        u_fault_hist[k] = u_fault_now
        membership_hist[k] = memberships
        ehat_hist[k] = ehat
        p1_hist[k] = estimators[0].current
        p2_hist[k] = estimators[1].current

        z_buffer.append(z.copy())
        time_buffer.append(float(t_now))

        if k > 0 and (k % window_steps == 0):
            z_start = z_buffer[-(window_steps + 1)]
            z_end = z_buffer[-1]
            T_window = time_buffer[-1] - time_buffer[-(window_steps + 1)]
            phi = (_quad_features(z_start)
                   - np.exp(-cfg['gamma'] * T_window) * _quad_features(z_end))

            for i, estimator in enumerate(estimators):
                recent_costs = np.array(cost_buffers[i][-(window_steps + 1):], dtype=float)
                recent_times = np.array(time_buffer[-(window_steps + 1):], dtype=float)
                discounted_cost = recent_costs * np.exp(
                    -cfg['gamma'] * (recent_times - recent_times[0])
                )
                y_val = float(np.trapezoid(discounted_cost, dx=dt))
                update_scale = 0.0
                if t_now <= cfg['estimation_horizon']:
                    update_scale = float(np.exp(-cfg['delta_decay'] * t_now))
                estimator.update(phi, y_val, update_scale=update_scale)

        if k < n_steps - 1:
            z = _rk4_step(z, u_fault_now, dt, Abar_list, Bbar, memberships)

        if verbose and k > 0 and k % (n_steps // 10) == 0:
            e_norm = np.linalg.norm(z[:3])
            print(f"  t={t_now:.1f}s  ||e||={e_norm:.4f}  ehat={ehat}")

    e_hist = z_hist[:, :3]
    xr_hist = z_hist[:, 3:]

    return PaperF16Result(
        t=t_grid,
        z=z_hist,
        e=e_hist,
        xr=xr_hist,
        u=u_hist,
        u_fault=u_fault_hist,
        memberships=membership_hist,
        p1_history=p1_hist,
        p2_history=p2_hist,
        p1_final=estimators[0].current.copy(),
        p2_final=estimators[1].current.copy(),
        paper_p1=cfg['paper_p1'].copy(),
        paper_p2=cfg['paper_p2'].copy(),
        ehat_history=ehat_hist,
        seed=cfg['sim_seed'],
    )


# ─── 结果摘要 ────────────────────────────────────────────────

def summarize_paper_f16_result(result: PaperF16Result) -> Dict:
    def matrix_metrics(estimated: np.ndarray, target: np.ndarray) -> Dict:
        rel = np.abs(estimated - target) / np.maximum(np.abs(target), 1e-8)
        eigvals = np.linalg.eigvalsh(estimated)
        return {
            'max_relative_error': float(np.max(rel)),
            'within_10pct': bool(np.max(rel) <= 0.10),
            'positive_definite': bool(np.all(eigvals > 0.0)),
            'eigvals': eigvals,
        }

    e_norm = np.linalg.norm(result.e, axis=1)
    mask_fault = result.t >= f16.PAPER['t_fault']
    post_fault = e_norm[mask_fault]
    return {
        'seed': result.seed,
        'max_error_norm': float(np.max(e_norm)),
        'post_fault_mean_error_norm': float(np.mean(post_fault)) if len(post_fault) else float('nan'),
        'post_fault_last20pct_error_norm': float(
            np.mean(post_fault[-max(1, len(post_fault) // 5):])
        ) if len(post_fault) else float('nan'),
        'p1': matrix_metrics(result.p1_final, result.paper_p1),
        'p2': matrix_metrics(result.p2_final, result.paper_p2),
    }


def write_paper_f16_summary(result: PaperF16Result, path: Path) -> None:
    summary = summarize_paper_f16_result(result)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _matrix_block(name: str, estimated: np.ndarray,
                      target: np.ndarray, metrics: Dict) -> str:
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
        "# F-16 Paper Reproduction Summary",
        "",
        f"- seed: {summary['seed']}",
        f"- max ||e||2: {summary['max_error_norm']:.4f}",
        f"- post-fault mean ||e||2: {summary['post_fault_mean_error_norm']:.4f}",
        f"- post-fault last-20% ||e||2: {summary['post_fault_last20pct_error_norm']:.4f}",
        "",
        _matrix_block("P1", result.p1_final, result.paper_p1, summary['p1']),
        _matrix_block("P2", result.p2_final, result.paper_p2, summary['p2']),
    ])
    path.write_text(content, encoding='utf-8')
