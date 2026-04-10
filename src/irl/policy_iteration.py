"""
策略迭代主循环
基于 off-policy IRL 的自适应动态规划算法

算法流程：
1. 初始化：用名义系统 LQR 作为初始稳定策略
2. 采集数据：行为策略 = 当前策略 + 探测噪声
3. 策略评估：最小二乘求解 Wc（评判网络权重）
4. 策略改进：u_new = -½ R⁻¹ B̄ᵀ (∂φ/∂ē)ᵀ Wc
5. 检查收敛：||Wc_new - Wc_old|| < tol
6. 重复直至收敛
"""
import numpy as np
from typing import Callable, Optional, List
from dataclasses import dataclass, field

from .off_policy_irl import OffPolicyIRL
from ..simulation.simulator import Simulator


@dataclass
class IterationRecord:
    """单次策略迭代的记录"""
    iteration: int
    Wc: np.ndarray          # 评判权重
    delta_Wc: float         # ||Wc_new - Wc_old||
    theta_rank: int         # 数据矩阵秩
    converged: bool


@dataclass
class PolicyIterationResult:
    """策略迭代的最终结果"""
    Wc: np.ndarray                        # 收敛的评判权重
    history: List[IterationRecord]        # 每次迭代记录
    n_iterations: int                     # 实际迭代次数
    converged: bool


class PolicyIterationIRL:
    """
    基于 IRL 的策略迭代求解器

    Parameters
    ----------
    irl_algo   : OffPolicyIRL
    simulator  : Simulator
    x0         : 初始系统状态
    integral_e0: 初始误差积分
    max_iter   : 最大迭代次数
    tol        : 收敛阈值
    n_windows  : 每次迭代收集的数据窗口数
    exploration_amp : 探测噪声幅值
    """

    def __init__(
        self,
        irl_algo: OffPolicyIRL,
        simulator: Simulator,
        x0: np.ndarray,
        integral_e0: np.ndarray,
        max_iter: int = 50,
        tol: float = 1e-4,
        n_windows: int = 200,
        exploration_amp: float = 0.5,
    ):
        self.irl = irl_algo
        self.sim = simulator
        self.x0 = x0
        self.integral_e0 = integral_e0
        self.max_iter = max_iter
        self.tol = tol
        self.n_windows = n_windows
        self.exploration_amp = exploration_amp

    # ─────────────────────────────────────────────────────────
    # 主迭代循环
    # ─────────────────────────────────────────────────────────

    def run(
        self,
        initial_policy: Callable,
        verbose: bool = True,
    ) -> PolicyIterationResult:
        """
        执行策略迭代

        Parameters
        ----------
        initial_policy : 初始稳定策略，形如 policy(t, e_aug, x) -> u
                         建议使用名义系统 LQR
        verbose        : 是否打印迭代信息

        Returns
        -------
        PolicyIterationResult
        """
        Wc = np.zeros(self.irl.n_basis)
        current_policy = initial_policy
        history: List[IterationRecord] = []
        converged = False

        for iteration in range(self.max_iter):
            if verbose:
                print(f"  迭代 {iteration+1:3d}/{self.max_iter}", end="")

            # 1. 构建行为策略（目标策略 + 持续激励噪声）
            behavior_policy = self._make_behavior_policy(
                current_policy, iteration
            )

            # 2. 收集数据
            Theta, Xi = self.irl.collect_data(
                simulator=self.sim,
                behavior_policy=behavior_policy,
                n_windows=self.n_windows,
                x0=self.x0,
                integral_e0=self.integral_e0,
                t_start=0.0,
            )

            # 3. 检查数据质量
            rank_info = self.irl.check_rank(Theta)
            if not rank_info['is_sufficient']:
                if verbose:
                    print(f" | [!] 矩阵秩不足 {rank_info['rank']}/{rank_info['n_basis']}"
                          f"，增加探测噪声")
                # 临时增大探测幅值
                behavior_policy = self._make_behavior_policy(
                    current_policy, iteration, amp_scale=3.0
                )
                Theta, Xi = self.irl.collect_data(
                    simulator=self.sim,
                    behavior_policy=behavior_policy,
                    n_windows=self.n_windows,
                    x0=self.x0,
                    integral_e0=self.integral_e0,
                )

            # 4. 策略评估：求解 Wc
            Wc_new = self.irl.policy_evaluation(Theta, Xi)

            # 5. 收敛检查
            delta = float(np.linalg.norm(Wc_new - Wc))

            if verbose:
                print(f" | ΔWc = {delta:.2e}"
                      f" | rank = {rank_info['rank']}/{rank_info['n_basis']}"
                      f" | cond = {rank_info['condition_number']:.1e}")

            record = IterationRecord(
                iteration=iteration + 1,
                Wc=Wc_new.copy(),
                delta_Wc=delta,
                theta_rank=rank_info['rank'],
                converged=(delta < self.tol),
            )
            history.append(record)

            # 6. 策略改进
            Wc = Wc_new
            current_policy = self.irl.make_policy(Wc)

            if delta < self.tol and iteration > 0:
                converged = True
                if verbose:
                    print(f"  [OK] 收敛（第 {iteration+1} 次迭代，ΔWc = {delta:.2e}）")
                break

        if not converged and verbose:
            print(f"  [!] 达到最大迭代次数 {self.max_iter}，最终 ΔWc = {delta:.2e}")

        return PolicyIterationResult(
            Wc=Wc,
            history=history,
            n_iterations=len(history),
            converged=converged,
        )

    # ─────────────────────────────────────────────────────────
    # 行为策略构建（目标策略 + 探测噪声）
    # ─────────────────────────────────────────────────────────

    def _make_behavior_policy(
        self,
        target_policy: Callable,
        iteration: int,
        amp_scale: float = 1.0,
    ) -> Callable:
        """
        构建行为策略：u_b = u_target + 探测噪声

        探测噪声使用多频正弦信号，确保持续激励条件（PE）：
            noise(t) = A · Σᵢ sin(ωᵢ t)
        """
        amp = self.exploration_amp * amp_scale
        # 使用多个不同频率正弦叠加，保证 PE 条件
        frequencies = [1.0, 2.0, 3.0, 5.0, 7.0, 11.0]

        # 也加入随机噪声（种子随迭代变化）
        rng = np.random.default_rng(iteration * 137)
        n_inputs = self.sim.m

        def behavior(t, e_aug, x):
            u_target = target_policy(t, e_aug, x)
            # 多频正弦探测
            sine_noise = sum(np.sin(f * t) for f in frequencies)
            sine_noise *= amp / len(frequencies)
            # 少量随机扰动
            rand_noise = rng.normal(0, amp * 0.1, size=n_inputs)
            return u_target + sine_noise * np.ones(n_inputs) + rand_noise

        return behavior
