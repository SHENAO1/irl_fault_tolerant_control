"""
Off-policy 积分强化学习（Integral Reinforcement Learning）核心算法

论文核心：将 HJB 方程转化为积分 Bellman 方程，
通过轨迹数据构造线性回归问题求解评判函数权重 Wc。

不需要知道系统矩阵 A(θ)，只需要知道 B(θ)（输入矩阵）。

积分 Bellman 方程（时间窗口 [tₖ, tₖ+T]）：
    [φ(ē_k) - φ(ē_{k+1}) - ∫(∂φ/∂ē)·B̄·u dt] · Wc
        = ∫[ēᵀQ̄ē + uᵀRu] dt

矩阵形式（N 个窗口）：
    Θ · Wc = Ξ
    Wc = lstsq(Θ, Ξ)

策略改进：
    u*(ē) = -½ R⁻¹ B̄(x)ᵀ (∂φ/∂ē)ᵀ Wc
"""
import numpy as np
from typing import Callable, List, Tuple
from dataclasses import dataclass

from .fuzzy_basis import FuzzyBasisFunction
from ..simulation.simulator import Simulator, Trajectory


@dataclass
class IRLData:
    """单个时间窗口的 IRL 数据"""
    theta_row: np.ndarray    # Θ 矩阵的一行, shape (L,)
    xi_val: float            # Ξ 向量的一个元素（代价积分）
    e_aug_start: np.ndarray  # 窗口起始增广误差
    e_aug_end: np.ndarray    # 窗口终止增广误差


class OffPolicyIRL:
    """
    Off-policy 积分强化学习

    Parameters
    ----------
    fbf        : FuzzyBasisFunction   评判/执行器网络
    Q_aug      : ndarray (2n, 2n)     增广误差代价权重
    R          : ndarray (m, m)       控制代价权重
    B_aug_fn   : callable(x) -> B̄(x)  增广输入矩阵函数
    dt         : float                仿真步长
    T_window   : float                积分窗口长度
    regularize : float                最小二乘正则化系数
    """

    def __init__(
        self,
        fbf: FuzzyBasisFunction,
        Q_aug: np.ndarray,
        R: np.ndarray,
        B_aug_fn: Callable,
        dt: float = 0.001,
        T_window: float = 0.1,
        regularize: float = 1e-6,
    ):
        self.fbf = fbf
        self.Q_aug = Q_aug
        self.R = R
        self.R_inv = np.linalg.inv(R)
        self.B_aug_fn = B_aug_fn
        self.dt = dt
        self.T_window = T_window
        self.regularize = regularize
        self.n_basis = fbf.n_basis

    # ─────────────────────────────────────────────────────────
    # 数据收集：构建积分 Bellman 方程的回归矩阵
    # ─────────────────────────────────────────────────────────

    def collect_data(
        self,
        simulator: Simulator,
        behavior_policy: Callable,
        n_windows: int,
        x0: np.ndarray,
        integral_e0: np.ndarray,
        t_start: float = 0.0,
        restart_every: int = 20,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        收集 N 个时间窗口的数据，构建回归矩阵 Θ 和向量 Ξ

        每 restart_every 个窗口从初始状态重新开始，
        防止误差积分状态 σ=∫e dt 漂出 FBF 覆盖范围。

        Parameters
        ----------
        simulator      : 仿真器
        behavior_policy: 行为策略（目标策略 + 探测噪声）
        n_windows      : 数据窗口数 N
        x0             : 初始状态
        integral_e0    : 初始误差积分
        t_start        : 数据收集起始时刻
        restart_every  : 每隔多少窗口重置状态（防止积分漂移）

        Returns
        -------
        Theta : ndarray (N, L)
        Xi    : ndarray (N,)
        """
        Theta_rows = []
        Xi_vals = []

        steps_per_window = max(1, int(self.T_window / self.dt))
        windows_per_seg = restart_every  # 每段的窗口数

        # 计算需要的段数
        n_segments = (n_windows + windows_per_seg - 1) // windows_per_seg

        collected = 0
        for seg in range(n_segments):
            if collected >= n_windows:
                break

            windows_this_seg = min(windows_per_seg, n_windows - collected)
            seg_time = windows_this_seg * self.T_window
            seg_t_start = t_start + seg * 0.01  # 微小时间偏移使轨迹多样

            # 运行一段轨迹
            traj = simulator.run_dense(
                t_start=seg_t_start,
                t_end=seg_t_start + seg_time,
                policy=behavior_policy,
                x0=x0,
                integral_e0=integral_e0,
            )

            # 切分为窗口
            for k in range(windows_this_seg):
                if collected >= n_windows:
                    break

                i_start = k * steps_per_window
                i_end = min(i_start + steps_per_window, len(traj.t) - 1)

                if i_end <= i_start:
                    break

                e_aug_k = traj.e_aug[i_start]
                e_aug_k1 = traj.e_aug[i_end]
                e_aug_win = traj.e_aug[i_start:i_end+1]
                x_win = traj.x[i_start:i_end+1]
                u_win = traj.u_actual[i_start:i_end+1]

                theta_row = self._compute_theta_row(
                    e_aug_k, e_aug_k1, e_aug_win, x_win, u_win
                )
                xi_val = self._compute_xi(e_aug_win, u_win)

                Theta_rows.append(theta_row)
                Xi_vals.append(xi_val)
                collected += 1

        Theta = np.array(Theta_rows)   # (N, L)
        Xi = np.array(Xi_vals)         # (N,)
        return Theta, Xi

    def _compute_theta_row(
        self,
        e_aug_k: np.ndarray,
        e_aug_k1: np.ndarray,
        e_aug_win: np.ndarray,
        x_win: np.ndarray,
        u_win: np.ndarray,
    ) -> np.ndarray:
        """
        计算回归矩阵 Θ 的一行：
        θₖ = φ(ēₖ) - φ(ēₖ₊₁) - ∫(∂φ/∂ē)·B̄(x)·u dt
        """
        phi_k = self.fbf.evaluate(e_aug_k)    # (L,)
        phi_k1 = self.fbf.evaluate(e_aug_k1)  # (L,)

        # 计算积分项：∫(∂φ/∂ē)·B̄·u dt
        W = len(e_aug_win)
        integrand = np.zeros((W, self.n_basis))  # (W, L)

        for i in range(W):
            dphi = self.fbf.gradient(e_aug_win[i])   # (L, 2n)
            B_aug = self.B_aug_fn(x_win[i])          # (2n, m)
            u_i = u_win[i]                            # (m,)
            # (L, 2n) @ (2n, m) @ (m,) → (L,)
            integrand[i] = dphi @ B_aug @ u_i

        integral_Bu = np.trapezoid(integrand, dx=self.dt, axis=0)  # (L,)

        return phi_k - phi_k1 - integral_Bu

    def _compute_xi(
        self,
        e_aug_win: np.ndarray,
        u_win: np.ndarray,
    ) -> float:
        """
        计算代价积分：Ξₖ = ∫[ēᵀQ̄ē + uᵀRu] dt
        """
        W = len(e_aug_win)
        costs = np.zeros(W)
        for i in range(W):
            e = e_aug_win[i]
            u = u_win[i]
            costs[i] = e @ self.Q_aug @ e + u @ self.R @ u
        return float(np.trapezoid(costs, dx=self.dt))

    # ─────────────────────────────────────────────────────────
    # 策略评估：最小二乘求解 Wc
    # ─────────────────────────────────────────────────────────

    def policy_evaluation(
        self, Theta: np.ndarray, Xi: np.ndarray
    ) -> np.ndarray:
        """
        求解 Θ·Wc = Ξ，返回评判权重 Wc

        使用带正则化的最小二乘：
        Wc = (ΘᵀΘ + λI)⁻¹ Θᵀ Ξ
        """
        L = self.n_basis
        A = Theta.T @ Theta + self.regularize * np.eye(L)
        b = Theta.T @ Xi
        Wc = np.linalg.solve(A, b)
        return Wc

    # ─────────────────────────────────────────────────────────
    # 策略改进：由 Wc 计算最优控制
    # ─────────────────────────────────────────────────────────

    def policy_improvement(
        self, Wc: np.ndarray, x: np.ndarray, e_aug: np.ndarray
    ) -> np.ndarray:
        """
        u*(ē) = -½ R⁻¹ B̄(x)ᵀ (∂φ/∂ē)ᵀ Wc

        Parameters
        ----------
        Wc    : 评判权重, shape (L,)
        x     : 系统状态（用于计算 B̄(x)）
        e_aug : 增广误差状态, shape (2n,)

        Returns
        -------
        u : ndarray, shape (m,)
        """
        dphi = self.fbf.gradient(e_aug)    # (L, 2n)
        B_aug = self.B_aug_fn(x)           # (2n, m)
        # ∇V = (∂φ/∂ē)ᵀ Wc, shape (2n,)
        grad_V = dphi.T @ Wc               # (2n,)
        # u* = -½ R⁻¹ B̄ᵀ ∇V
        u = -0.5 * self.R_inv @ (B_aug.T @ grad_V)
        return u

    def make_policy(self, Wc: np.ndarray) -> Callable:
        """由评判权重 Wc 构造控制策略函数"""
        def policy(t, e_aug, x):
            return self.policy_improvement(Wc, x, e_aug)
        return policy

    # ─────────────────────────────────────────────────────────
    # 数据质量检查
    # ─────────────────────────────────────────────────────────

    def check_rank(self, Theta: np.ndarray) -> dict:
        """检查回归矩阵秩是否满足持续激励条件"""
        rank = np.linalg.matrix_rank(Theta)
        cond = np.linalg.cond(Theta)
        return {
            'rank': rank,
            'n_basis': self.n_basis,
            'is_sufficient': rank >= self.n_basis,
            'condition_number': cond,
        }
