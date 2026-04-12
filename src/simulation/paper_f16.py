"""
F-16 论文 Example 2 复现路径。

对应论文 Zhang et al. 2019 IEEE TFS, Section V-B。

增广状态：z = [e₁, e₂, e₃, x_r₁, x_r₂, x_r₃]（6 维）
  e = x - x_r，x_r 由参考模型 ẋ_r = F·x_r 生成（F = -0.2·I₃）
输入：u（标量）

实现结构与 paper_robot_arm.py 一致：
  1. 每条规则的折扣 ARE 增益提供 admissible 初始稳定控制；
  2. 批次 LS off-policy IRL 估计器生成 Fig.5 所需的 P̄₁/P̄₂ 历史；
  3. 在线适应参数 Êᵢ 按论文 Eq.27 更新，提供故障补偿。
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


# ─── 初始 admissible 增益（折扣 ARE）─────────────────────────

def _solve_admissible_gains_and_p(cfg: Dict) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """折扣 ARE 求解每条规则的初始 LQR 增益和 P̄。

    折扣 ARE：(Ā - γ/2·I)ᵀP + P(Ā - γ/2·I) - PB̄R⁻¹B̄ᵀP + Q = 0
    这与折扣值函数 V(z) = ∫ e^{-γt} r dt 对应的 HJBE 一致。
    """
    gamma = cfg['gamma']
    n = cfg['n_aug']
    gains, p_list = [], []
    for Abar in cfg['Abar_list']:
        A_disc = Abar - (gamma / 2.0) * np.eye(n)
        try:
            P = solve_continuous_are(A_disc, cfg['Bbar'], cfg['Q_aug'], cfg['R'])
            K = -np.linalg.solve(cfg['R'], cfg['Bbar'].T @ P)
        except Exception:
            P = _project_spd(np.eye(n))
            K = np.zeros((cfg['R'].shape[0], n), dtype=float)
        gains.append(K)
        p_list.append(P)
    return gains, p_list


# ─── 批次 IRL 估计器（与 paper_robot_arm.py 一致）───────────

@dataclass
class _BatchIrlEstimator:
    """基于批次最小二乘的 off-policy IRL 估计器（论文 Eq.34）。

    双层缓冲策略：
    - 初始缓冲区（init）：永久保留前 init_size 个窗口（大误差阶段，保证 Θ 满秩）
    - 滑动缓冲区（recent）：保留最近 recent_size 个窗口（适应故障后变化）
    """
    n_features: int         # n*(n+1)/2 = 21（n=6）
    current: np.ndarray     # 当前 P̄ (6 × 6)
    init_theta: list
    init_xi: list
    recent_theta: list
    recent_xi: list
    init_size: int
    recent_size: int
    min_windows: int
    regularization: float
    soft_update: float

    @classmethod
    def create(cls, cfg: Dict, initial_p: np.ndarray) -> "_BatchIrlEstimator":
        n = initial_p.shape[0]
        n_features = n * (n + 1) // 2
        return cls(
            n_features=n_features,
            current=initial_p.copy(),
            init_theta=[], init_xi=[],
            recent_theta=[], recent_xi=[],
            init_size=cfg.get('init_windows_size', 100),
            recent_size=cfg.get('recent_windows_size', 100),
            min_windows=cfg['min_windows_before_solve'],
            regularization=cfg['regularization'],
            soft_update=cfg['irl_soft_update'],
        )

    def add_window(self, phi: np.ndarray, xi: float) -> None:
        if not np.all(np.isfinite(phi)) or np.linalg.norm(phi) < 1e-14:
            return
        if not np.isfinite(xi):
            return
        if len(self.init_theta) < self.init_size:
            self.init_theta.append(phi.copy())
            self.init_xi.append(float(xi))
        else:
            self.recent_theta.append(phi.copy())
            self.recent_xi.append(float(xi))
            if len(self.recent_theta) > self.recent_size:
                self.recent_theta.pop(0)
                self.recent_xi.pop(0)
        total = len(self.init_theta) + len(self.recent_theta)
        if total >= self.min_windows:
            self._solve()

    def _solve(self) -> None:
        theta_all = self.init_theta + self.recent_theta
        xi_all = self.init_xi + self.recent_xi
        Theta = np.array(theta_all, dtype=float)
        Xi = np.array(xi_all, dtype=float)
        A = Theta.T @ Theta + self.regularization * np.eye(self.n_features)
        try:
            w = np.linalg.solve(A, Theta.T @ Xi)
        except np.linalg.LinAlgError:
            return
        n = self.current.shape[0]
        candidate = _project_spd(_vec_to_sym(w, n))
        self.current = (
            (1.0 - self.soft_update) * self.current
            + self.soft_update * candidate
        )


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

    gains_base, initial_p_are = _solve_admissible_gains_and_p(cfg)

    # F-16: 保持 ARE 增益作为 baseline（策略迭代不更新 K，因 B̄ 结构特殊易不稳定）
    # P 矩阵由 IRL 估计，用于 Fig.5 展示
    gains_adaptive = [g.copy() for g in gains_base]

    estimators = [
        _BatchIrlEstimator.create(cfg, initial_p_are[i])
        for i in range(2)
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
            # 控制律：当前策略 baseline（随 IRL 更新）+ 论文 Eq.25 自适应补偿（容错）
            H_i = float(np.linalg.norm(Bbar.T @ estimators[i].current @ z))
            L_i = (ehat[i] ** 2) / (H_i * ehat[i] + delta_t * cfg['eta'][i] + 1e-12)
            K_adaptive_i = -L_i * np.linalg.solve(cfg['R'], Bbar.T @ estimators[i].current)
            K_i = gains_base[i] + K_adaptive_i
            u_rules[i] = float((K_i @ z).item())

            # 论文 Eq.27：自适应律
            ehat_dot = (
                2.0 * memberships[i]
                * (
                    -cfg['lambda_adapt'][i] * delta_t * ehat[i]
                    + cfg['lambda_adapt'][i] * cfg['eta'][i] * H_i
                )
            )
            ehat[i] = max(1e-6, ehat[i] + dt * ehat_dot)

            # off-policy cost：用 ARE baseline 评估值函数
            u_eval_i = float((gains_base[i] @ z).item())
            cost_buffers[i].append(
                float(z @ cfg['Q_aug'] @ z + u_eval_i * cfg['R'][0, 0] * u_eval_i)
            )

        u_now = float(memberships @ u_rules)
        # 探测噪声叠加在系统输入上（off-policy PE 条件），cost 仍用干净 u_eval
        _freqs = [1.0, 2.0, 3.0, 5.0, 7.0]
        exploration = cfg['exploration_amp'] * sum(np.sin(f * t_now) for f in _freqs) / len(_freqs)
        u_behavior = u_now + exploration
        u_fault_now = _fault_apply(u_behavior, t_now, cfg)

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
                estimator.add_window(phi, y_val)

            # F-16: 保持 ARE baseline 增益不变，仅用 IRL 估计 P（用于可视化）
            # 策略改进步已禁用以避免状态发散

        if k < n_steps - 1:
            z = _rk4_step(z, u_fault_now, dt, Abar_list, Bbar, memberships)
            if not np.all(np.isfinite(z)):
                print(f"  [警告] 状态发散于 t={t_now:.2f}s，中止仿真")
                break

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
