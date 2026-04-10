"""
单连杆机械臂系统
非线性 ODE 和对应的 T-S 模糊模型

动力学方程：
    M·θ̈ + B·θ̇ + m·g·l·sin(θ) = u
    其中 M = m·l²

状态：x = [θ, θ̇]ᵀ
输入：u（关节力矩，N·m）
"""
import numpy as np
from .ts_fuzzy_system import TSFuzzySystem


class SingleLinkRobotArm:
    """
    单连杆机械臂

    Parameters
    ----------
    m       : 质量 (kg)
    l       : 连杆长度 (m)
    g       : 重力加速度 (m/s²)
    B_damp  : 阻尼系数 (N·m·s/rad)
    """

    def __init__(self, m: float = 1.0, l: float = 1.0,
                 g: float = 9.8, B_damp: float = 2.0):
        self.m = m
        self.l = l
        self.g = g
        self.B_damp = B_damp
        self.M = m * l ** 2   # 转动惯量
        self.Ngl = m * g * l  # 重力力矩系数

        self.n_states = 2
        self.n_inputs = 1

        # T-S 模糊模型扇形边界
        self.a1 = 1.0               # lim_{θ→0} sin(θ)/θ = 1
        self.a2 = 2.0 / np.pi       # sin(π/2)/(π/2) ≈ 0.637

    # ─────────────────────────────────────────────────────────
    # 真实非线性动力学（用于 ODE 积分仿真）
    # ─────────────────────────────────────────────────────────

    def nonlinear_dynamics(self, t: float, x: np.ndarray,
                           u: np.ndarray) -> np.ndarray:
        """
        ẋ = f(x, u)
        x[0] = θ,  x[1] = θ̇
        """
        theta, theta_dot = x[0], x[1]
        u_scalar = float(u[0]) if hasattr(u, '__len__') else float(u)
        theta_ddot = (u_scalar - self.B_damp * theta_dot
                      - self.Ngl * np.sin(theta)) / self.M
        return np.array([theta_dot, theta_ddot])

    # ─────────────────────────────────────────────────────────
    # T-S 模糊模型构建
    # ─────────────────────────────────────────────────────────

    def _sinc_safe(self, theta: float) -> float:
        """sin(θ)/θ，θ→0 时安全处理"""
        return 1.0 if abs(theta) < 1e-8 else np.sin(theta) / theta

    def membership_functions(self, x: np.ndarray) -> np.ndarray:
        """
        基于 sin(θ)/θ 的扇形非线性隶属度函数
        h₁ = (sin(θ)/θ - a₂) / (a₁ - a₂)
        h₂ = 1 - h₁
        """
        theta = x[0]
        sinc = self._sinc_safe(theta)
        h1 = (sinc - self.a2) / (self.a1 - self.a2)
        h1 = np.clip(h1, 0.0, 1.0)  # 数值安全
        return np.array([h1, 1.0 - h1])

    def ts_fuzzy_model(self) -> TSFuzzySystem:
        """
        构建 2 规则 T-S 模糊模型
        A₁, A₂ 由 sin(θ)/θ 的扇形边界决定
        B₁ = B₂（输入矩阵与 θ 无关）
        """
        A1 = np.array([
            [0.0,                     1.0],
            [-self.Ngl * self.a1 / self.M, -self.B_damp / self.M],
        ])
        A2 = np.array([
            [0.0,                     1.0],
            [-self.Ngl * self.a2 / self.M, -self.B_damp / self.M],
        ])
        B = np.array([[0.0], [1.0 / self.M]])

        return TSFuzzySystem(
            A_list=[A1, A2],
            B_list=[B, B],
            membership_fn=self.membership_functions,
        )
