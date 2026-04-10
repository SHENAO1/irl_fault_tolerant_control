"""
T-S (Takagi-Sugeno) 模糊系统基类
支持任意数量规则，提供全局模型矩阵和增广误差系统矩阵
"""
import numpy as np
from typing import List, Callable


class TSFuzzySystem:
    """
    T-S 模糊系统：
        ẋ = Σᵢ hᵢ(z) [Aᵢx + Bᵢu]
           = A(z)x + B(z)u

    其中 hᵢ(z) 为归一化隶属度函数（Σhᵢ=1，hᵢ≥0）。

    Parameters
    ----------
    A_list : list of ndarray, shape (n,n)
        各规则的状态矩阵列表
    B_list : list of ndarray, shape (n,m)
        各规则的输入矩阵列表
    membership_fn : callable(x) -> ndarray shape (r,)
        调度变量到隶属度向量的函数，返回值之和为1
    """

    def __init__(
        self,
        A_list: List[np.ndarray],
        B_list: List[np.ndarray],
        membership_fn: Callable,
    ):
        self.A_list = [np.asarray(A) for A in A_list]
        self.B_list = [np.asarray(B) for B in B_list]
        self.membership_fn = membership_fn

        self.n_rules = len(A_list)
        self.n_states = A_list[0].shape[0]
        self.n_inputs = B_list[0].shape[1]
        self.n_aug = 2 * self.n_states   # 增广状态维度

    # ─────────────────────────────────────────────────────────
    # 全局模型矩阵
    # ─────────────────────────────────────────────────────────

    def membership(self, x: np.ndarray) -> np.ndarray:
        """计算隶属度向量 h(x)，形状 (r,)"""
        return self.membership_fn(x)

    def A_global(self, x: np.ndarray) -> np.ndarray:
        """A(x) = Σᵢ hᵢ(x) Aᵢ"""
        h = self.membership(x)
        return sum(h[i] * self.A_list[i] for i in range(self.n_rules))

    def B_global(self, x: np.ndarray) -> np.ndarray:
        """B(x) = Σᵢ hᵢ(x) Bᵢ"""
        h = self.membership(x)
        return sum(h[i] * self.B_list[i] for i in range(self.n_rules))

    # ─────────────────────────────────────────────────────────
    # 增广系统矩阵（含误差积分状态）
    # ─────────────────────────────────────────────────────────

    def A_aug(self, x: np.ndarray) -> np.ndarray:
        """
        增广状态矩阵 Ā(x)：
            ē = [e; ∫e]
            Ā = [[A(x), 0],
                 [I,    0]]
        """
        n = self.n_states
        A = self.A_global(x)
        return np.block([
            [A,           np.zeros((n, n))],
            [np.eye(n),   np.zeros((n, n))],
        ])

    def B_aug(self, x: np.ndarray) -> np.ndarray:
        """
        增广输入矩阵 B̄(x)：
            B̄ = [[B(x)],
                 [0   ]]
        """
        n = self.n_states
        B = self.B_global(x)
        m = self.n_inputs
        return np.block([
            [B               ],
            [np.zeros((n, m))],
        ])

    # ─────────────────────────────────────────────────────────
    # 动力学（用于已知系统仿真，非IRL核心）
    # ─────────────────────────────────────────────────────────

    def dynamics(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """线性 T-S 动力学：ẋ = A(x)x + B(x)u"""
        return self.A_global(x) @ x + self.B_global(x) @ u

    def augmented_dynamics(
        self,
        e_aug: np.ndarray,
        x: np.ndarray,
        u: np.ndarray,
    ) -> np.ndarray:
        """增广误差动力学：ē̇ = Ā(x)ē + B̄(x)u（不含参考轨迹项）"""
        return self.A_aug(x) @ e_aug + self.B_aug(x) @ u
