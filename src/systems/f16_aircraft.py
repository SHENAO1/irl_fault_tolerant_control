"""
F-16 战斗机纵向短周期模型
状态：x = [α (迎角 rad), q (俯仰角速率 rad/s)]
输入：u = δₑ (升降舵偏角 rad)

T-S 模糊模型：2条规则，调度变量为 α
参考：Tanaka-Wang (2001) 模糊控制基准系统
"""
import numpy as np
from .ts_fuzzy_system import TSFuzzySystem
from ..config.f16_params import TS_FUZZY


class F16Aircraft:
    """
    F-16 纵向短周期模型

    非线性动力学使用 T-S 模糊全局模型近似，
    同时保留一个简单的非线性形式用于仿真验证。
    """

    def __init__(self):
        self.A_list = TS_FUZZY['A_list']
        self.B_list = TS_FUZZY['B_list']
        self.alpha_bounds = TS_FUZZY['alpha_schedule']  # [α_min_rule2, α_max_rule2]

        self.n_states = 2
        self.n_inputs = 1

    # ─────────────────────────────────────────────────────────
    # 隶属度函数
    # ─────────────────────────────────────────────────────────

    def membership_functions(self, x: np.ndarray) -> np.ndarray:
        """
        以 α 为调度变量的隶属度函数
        使用 sin(α)/α 扇形非线性，类似机械臂
        α_bound = π/2 (最大有效迎角)
        """
        alpha = x[0]
        alpha_bound = self.alpha_bounds[1]  # π/2

        def sinc_safe(v):
            return 1.0 if abs(v) < 1e-8 else np.sin(v) / v

        sinc_alpha = sinc_safe(alpha)
        a1 = 1.0
        a2 = sinc_safe(alpha_bound)  # sin(π/2)/(π/2) = 2/π

        h1 = (sinc_alpha - a2) / (a1 - a2)
        h1 = np.clip(h1, 0.0, 1.0)
        return np.array([h1, 1.0 - h1])

    # ─────────────────────────────────────────────────────────
    # 非线性动力学（供仿真使用）
    # ─────────────────────────────────────────────────────────

    def nonlinear_dynamics(self, t: float, x: np.ndarray,
                           u: np.ndarray) -> np.ndarray:
        """
        使用 T-S 全局模型作为近似非线性动力学
        （论文中系统动力学部分已知为 T-S 模糊形式）
        ẋ = A(α)x + B(α)u
        """
        h = self.membership_functions(x)
        A = sum(h[i] * self.A_list[i] for i in range(2))
        B = sum(h[i] * self.B_list[i] for i in range(2))
        u_vec = np.atleast_1d(u)
        return A @ x + B @ u_vec

    # ─────────────────────────────────────────────────────────
    # T-S 模糊模型构建
    # ─────────────────────────────────────────────────────────

    def ts_fuzzy_model(self) -> TSFuzzySystem:
        """构建 F-16 的 T-S 模糊系统对象"""
        return TSFuzzySystem(
            A_list=self.A_list,
            B_list=self.B_list,
            membership_fn=self.membership_functions,
        )
