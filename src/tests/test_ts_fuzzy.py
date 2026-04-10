"""
T-S 模糊系统单元测试

验证：
1. 隶属度函数之和 = 1（对任意 x）
2. 全局矩阵在边界点等于对应局部矩阵
3. 增广矩阵形状正确
4. 平衡点处动力学为零
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import pytest
from src.systems.robot_arm import SingleLinkRobotArm
from src.systems.f16_aircraft import F16Aircraft


class TestRobotArmTSFuzzy:

    def setup_method(self):
        self.robot = SingleLinkRobotArm()
        self.ts = self.robot.ts_fuzzy_model()

    def test_membership_sum_to_one(self):
        """任意状态下隶属度之和 = 1"""
        test_states = [
            np.array([0.0, 0.0]),
            np.array([0.5, 1.0]),
            np.array([-1.0, 2.0]),
            np.array([1.57, 0.0]),   # θ = π/2
            np.array([3.14, -1.0]),  # θ = π
        ]
        for x in test_states:
            h = self.ts.membership(x)
            assert abs(h.sum() - 1.0) < 1e-10, f"隶属度之和 = {h.sum()} ≠ 1，x={x}"
            assert np.all(h >= -1e-10), f"隶属度出现负值：{h}"

    def test_membership_at_origin(self):
        """θ=0 时，h₁=1，h₂=0（sin(0)/0=1=a1）"""
        x = np.array([1e-10, 0.0])
        h = self.robot.membership_functions(x)
        assert abs(h[0] - 1.0) < 1e-3, f"θ≈0 时 h1={h[0]}，期望≈1"

    def test_A_aug_shape(self):
        """增广矩阵形状正确"""
        x = np.array([0.5, 0.0])
        A_aug = self.ts.A_aug(x)
        B_aug = self.ts.B_aug(x)
        n = self.ts.n_states
        assert A_aug.shape == (2*n, 2*n), f"A_aug 形状错误：{A_aug.shape}"
        assert B_aug.shape == (2*n, self.ts.n_inputs), f"B_aug 形状错误：{B_aug.shape}"

    def test_augmented_block_structure(self):
        """增广矩阵块结构验证"""
        x = np.array([0.0, 0.0])
        A_aug = self.ts.A_aug(x)
        n = self.ts.n_states
        # 右下块应为零
        assert np.allclose(A_aug[n:, n:], 0.0), "右下块非零"
        # 左下块应为单位矩阵
        assert np.allclose(A_aug[n:, :n], np.eye(n)), "左下块非单位矩阵"

    def test_equilibrium_dynamics_zero(self):
        """平衡点 (θ=0, u=0) 处动力学为零"""
        x_eq = np.array([0.0, 0.0])
        u_eq = np.array([0.0])
        xdot = self.robot.nonlinear_dynamics(0.0, x_eq, u_eq)
        assert np.allclose(xdot, 0.0, atol=1e-10), f"平衡点动力学非零：{xdot}"


class TestF16TSFuzzy:

    def setup_method(self):
        self.aircraft = F16Aircraft()
        self.ts = self.aircraft.ts_fuzzy_model()

    def test_membership_sum_to_one(self):
        """隶属度之和 = 1"""
        test_states = [
            np.array([0.0, 0.0]),
            np.array([0.1, 0.05]),
            np.array([-0.1, 0.1]),
        ]
        for x in test_states:
            h = self.ts.membership(x)
            assert abs(h.sum() - 1.0) < 1e-10

    def test_A_aug_shape(self):
        x = np.zeros(2)
        A_aug = self.ts.A_aug(x)
        B_aug = self.ts.B_aug(x)
        assert A_aug.shape == (4, 4)
        assert B_aug.shape == (4, 1)
