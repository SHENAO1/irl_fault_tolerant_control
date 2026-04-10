"""
标准 LQR 控制器（用于基线比较）

重要说明：增广系统 Ā=[[A,0],[I,0]] 在λ=0处有不可镇定模式
（积分状态无直接控制通道），CARE 无法直接在增广系统上求解。

正确做法：在原始 n×n 系统上设计 LQR，作为 IRL 的初始稳定策略。
LQR 仅作用于误差 e（不含积分状态）：
    u = -K·e    其中 e = e_aug[:n]

连续时间代数 Riccati 方程（CARE）在原始系统 (A, B) 上求解：
    AᵀP + PA - PBR⁻¹BᵀP + Q = 0
    K = R⁻¹BᵀP
"""
import numpy as np
from scipy.linalg import solve_continuous_are
from typing import Optional


class LQRController:
    """
    原始误差系统 LQR 控制器（n×n 系统，非增广）

    用作 IRL 的初始稳定策略。控制律 u = -K·e 仅依赖原始跟踪误差，
    IRL 迭代后将自动学习积分控制分量。

    Parameters
    ----------
    A   : ndarray (n, n)  原始系统矩阵（名义值）
    B   : ndarray (n, m)  原始输入矩阵
    Q   : ndarray (n, n)  状态权重（针对原始误差）
    R   : ndarray (m, m)  控制权重
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
    ):
        self.A = A
        self.B = B
        self.Q = Q
        self.R = R
        self.n = A.shape[0]
        self.m = B.shape[1]

        # 求解 CARE（原始 n×n 系统）
        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.solve(R, B.T @ P)   # (m, n)
        self.P = P

        # 验证闭环稳定性
        A_cl = A - B @ self.K
        eigvals = np.linalg.eigvals(A_cl)
        if not np.all(eigvals.real < -1e-8):
            raise ValueError(
                f"LQR 闭环不稳定！特征值：{eigvals}"
            )

    def control(self, t: float, e_aug: np.ndarray, x: np.ndarray) -> np.ndarray:
        """
        u = -K·e（仅用原始误差，忽略积分状态）

        Parameters
        ----------
        t     : 时刻
        e_aug : 增广误差 [e(n); ∫e(n)]，取前 n 个分量
        x     : 系统状态（未用）

        Returns
        -------
        u : ndarray, shape (m,)
        """
        e = e_aug[:self.n]   # 仅用原始误差
        return -self.K @ e

    @property
    def gain(self) -> np.ndarray:
        """返回 LQR 增益矩阵 K，shape (m, n)"""
        return self.K

    @staticmethod
    def from_ts_system(ts_model, Q_aug: np.ndarray, R: np.ndarray,
                       x_eq: Optional[np.ndarray] = None) -> 'LQRController':
        """
        从 T-S 模糊系统在平衡点处构建 LQR

        参数 Q_aug 为 (2n, 2n) 增广权重矩阵，
        取左上角 (n, n) 块作为原始系统权重。

        Parameters
        ----------
        ts_model : TSFuzzySystem
        Q_aug    : ndarray (2n, 2n) 增广状态代价权重
        R        : ndarray (m, m)   控制代价权重
        x_eq     : 平衡点（默认零点）
        """
        if x_eq is None:
            x_eq = np.zeros(ts_model.n_states)

        n = ts_model.n_states
        A_nom = ts_model.A_global(x_eq)
        B_nom = ts_model.B_global(x_eq)
        Q_orig = Q_aug[:n, :n]   # 取原始状态权重块

        return LQRController(A_nom, B_nom, Q_orig, R)
