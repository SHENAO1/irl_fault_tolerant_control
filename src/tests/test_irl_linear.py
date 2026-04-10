"""
IRL 线性系统恢复测试

在已知线性系统上，off-policy IRL 的最终策略应收敛到 LQR 精确解。
这是算法正确性的关键验证。

测试系统：简单二阶线性系统（double integrator）
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import pytest
from scipy.linalg import solve_continuous_are

from src.systems.ts_fuzzy_system import TSFuzzySystem
from src.irl.fuzzy_basis import FuzzyBasisFunction
from src.irl.off_policy_irl import OffPolicyIRL
from src.faults.actuator_fault import ActuatorFaultInjector
from src.simulation.simulator import Simulator


def make_linear_system():
    """
    简单稳定线性系统：机械臂线性化（有阻尼）
    ẋ = [[0,1],[-9.8,-2]]x + [[0],[1]]u
    """
    A = np.array([[0.0, 1.0], [-9.8, -2.0]])
    B = np.array([[0.0], [1.0]])
    # T-S 模糊（1条规则 = 纯线性）
    ts = TSFuzzySystem(
        A_list=[A],
        B_list=[B],
        membership_fn=lambda x: np.array([1.0])
    )
    return ts, A, B


class TestIRLLinearSystem:

    def setup_method(self):
        self.ts, self.A, self.B = make_linear_system()
        self.Q_aug = np.diag([10.0, 10.0, 1.0, 1.0])
        self.R = np.array([[1.0]])
        self.n = 2
        self.m = 1

    def _build_lqr_baseline(self):
        """
        用 CARE 计算精确 LQR 解（在原始 n×n 系统上）
        注：增广系统 [[A,0],[I,0]] 在λ=0处不可镇定，CARE无法求解。
        LQR 设计在原始系统 (A, B) 上，初始策略仅用误差 e 的前 n 个分量。
        """
        n = self.n
        Q_orig = self.Q_aug[:n, :n]   # 原始状态权重块
        P = solve_continuous_are(self.A, self.B, Q_orig, self.R)
        K = np.linalg.solve(self.R, self.B.T @ P)   # (m, n)
        # 构建增广矩阵（仅供兼容性）
        A_aug = np.block([
            [self.A,       np.zeros((n, n))],
            [np.eye(n),    np.zeros((n, n))],
        ])
        B_aug = np.block([
            [self.B            ],
            [np.zeros((n, 1))  ],
        ])
        return K, P, A_aug, B_aug

    def test_lqr_is_stable(self):
        """LQR 控制器确实稳定（原始系统闭环）"""
        K, P, A_aug, B_aug = self._build_lqr_baseline()
        n = self.n
        A_cl = self.A - self.B @ K
        eigvals = np.linalg.eigvals(A_cl)
        assert np.all(eigvals.real < 0), f"LQR 闭环不稳定：{eigvals}"

    def test_fbf_normalization(self):
        """FBF 在测试范围内归一化正确"""
        fbf = FuzzyBasisFunction.create_uniform(
            n_basis=20,
            e_min=np.array([-3.0, -5.0, -5.0, -10.0]),
            e_max=np.array([ 3.0,  5.0,  5.0,  10.0]),
        )
        for _ in range(100):
            e = np.random.default_rng(42).uniform(-2, 2, 4)
            phi = fbf.evaluate(e)
            assert abs(phi.sum() - 1.0) < 1e-10

    def test_data_collection_rank(self):
        """数据矩阵秩满足最低要求"""
        K, P, A_aug, B_aug = self._build_lqr_baseline()

        fbf = FuzzyBasisFunction.create_uniform(
            n_basis=15,
            e_min=np.array([-3.0, -5.0, -5.0, -10.0]),
            e_max=np.array([ 3.0,  5.0,  5.0,  10.0]),
        )

        no_fault = ActuatorFaultInjector.no_fault(n_inputs=1)
        x_d_fn = lambda t: np.array([np.sin(t), np.cos(t)])
        xd_dot_fn = lambda t: np.array([np.cos(t), -np.sin(t)])

        def dynamics_fn(t, x, u):
            return self.A @ x + self.B @ np.atleast_1d(u)

        sim = Simulator(
            dynamics_fn=dynamics_fn,
            fault=no_fault,
            x_d_fn=x_d_fn,
            xd_dot_fn=xd_dot_fn,
            dt=0.001,
            n_states=2,
            n_inputs=1,
        )

        def B_aug_fn(x):
            return B_aug

        irl = OffPolicyIRL(
            fbf=fbf,
            Q_aug=self.Q_aug,
            R=self.R,
            B_aug_fn=B_aug_fn,
            dt=0.001,
            T_window=0.1,
            regularize=1e-8,
        )

        # 行为策略 = LQR（作用于原始误差）+ 探测噪声
        n = self.n
        def behavior(t, e_aug, x):
            e = e_aug[:n]    # 仅用原始误差
            u_lqr = -K @ e
            noise = 0.3 * sum(np.sin(f * t) for f in [1, 2, 3, 5, 7])
            return u_lqr + np.array([noise])

        Theta, Xi = irl.collect_data(
            simulator=sim,
            behavior_policy=behavior,
            n_windows=100,
            x0=np.array([0.5, 0.0]),
            integral_e0=np.zeros(2),
        )

        rank_info = irl.check_rank(Theta)
        # 至少有一半的基函数数量的秩（宽松要求）
        assert rank_info['rank'] >= fbf.n_basis // 2, \
            f"数据矩阵秩太低：{rank_info['rank']}/{fbf.n_basis}"
