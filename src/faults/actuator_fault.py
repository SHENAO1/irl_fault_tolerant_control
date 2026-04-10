"""
执行器故障模型
支持：效能损失 (Loss of Effectiveness, LOE)、偏置故障 (Bias)、组合故障

故障模型：
    u_actual(t) = Λ(t) · u_desired(t) + d(t) + ξ(t)

    Λ(t): 效能矩阵，对角阵，λᵢ ∈ (0,1]
          t < t_fault: Λ = I（正常）
          t ≥ t_fault: Λ = diag(λ_fault)（效能损失）

    d(t): 常值偏置向量
          t < t_fault: d = 0
          t ≥ t_fault: d = bias

    ξ(t): 有界扰动（白噪声）
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FaultConfig:
    """故障配置"""
    t_fault: float          # 故障发生时刻 (s)
    lambda_fault: float     # LOE 系数，标量（单输入系统）
    bias: float             # 常值偏置，标量
    disturbance_std: float = 0.01  # 扰动标准差
    n_inputs: int = 1       # 输入维度


class ActuatorFaultInjector:
    """
    执行器故障注入器

    Parameters
    ----------
    config : FaultConfig
    seed   : 随机数种子（保证可重复性）
    """

    def __init__(self, config: FaultConfig, seed: Optional[int] = 42):
        self.cfg = config
        self.rng = np.random.default_rng(seed)

        # 构建向量形式参数
        m = config.n_inputs
        lam = config.lambda_fault
        b = config.bias

        self._lambda_healthy = np.ones(m)
        self._lambda_faulty = np.full(m, lam) if np.isscalar(lam) else np.asarray(lam)
        self._bias_faulty = np.full(m, b) if np.isscalar(b) else np.asarray(b)
        self._bias_healthy = np.zeros(m)

    # ─────────────────────────────────────────────────────────
    # 核心接口
    # ─────────────────────────────────────────────────────────

    def apply(self, t: float, u_desired: np.ndarray) -> np.ndarray:
        """
        施加故障，返回实际控制量
        u_actual = Λ(t)·u + d(t) + ξ(t)
        """
        u = np.atleast_1d(u_desired)
        lam = self.get_lambda(t)
        d = self.get_bias(t)
        xi = self._disturbance()
        return lam * u + d + xi

    def get_lambda(self, t: float) -> np.ndarray:
        """获取当前效能系数向量"""
        if t < self.cfg.t_fault:
            return self._lambda_healthy.copy()
        return self._lambda_faulty.copy()

    def get_bias(self, t: float) -> np.ndarray:
        """获取当前偏置向量"""
        if t < self.cfg.t_fault:
            return self._bias_healthy.copy()
        return self._bias_faulty.copy()

    def is_faulty(self, t: float) -> bool:
        return t >= self.cfg.t_fault

    def _disturbance(self) -> np.ndarray:
        return self.rng.normal(0.0, self.cfg.disturbance_std,
                               size=self.cfg.n_inputs)

    # ─────────────────────────────────────────────────────────
    # 工厂方法（便捷创建常见故障场景）
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def loe_only(t_fault: float, lambda_val: float,
                 n_inputs: int = 1, seed: int = 42) -> 'ActuatorFaultInjector':
        """仅效能损失"""
        return ActuatorFaultInjector(
            FaultConfig(t_fault=t_fault, lambda_fault=lambda_val,
                        bias=0.0, n_inputs=n_inputs), seed=seed)

    @staticmethod
    def bias_only(t_fault: float, bias_val: float,
                  n_inputs: int = 1, seed: int = 42) -> 'ActuatorFaultInjector':
        """仅偏置故障"""
        return ActuatorFaultInjector(
            FaultConfig(t_fault=t_fault, lambda_fault=1.0,
                        bias=bias_val, n_inputs=n_inputs), seed=seed)

    @staticmethod
    def combined(t_fault: float, lambda_val: float, bias_val: float,
                 n_inputs: int = 1, seed: int = 42) -> 'ActuatorFaultInjector':
        """LOE + 偏置组合故障"""
        return ActuatorFaultInjector(
            FaultConfig(t_fault=t_fault, lambda_fault=lambda_val,
                        bias=bias_val, n_inputs=n_inputs), seed=seed)

    @staticmethod
    def no_fault(n_inputs: int = 1) -> 'ActuatorFaultInjector':
        """无故障（用于基线比较）"""
        return ActuatorFaultInjector(
            FaultConfig(t_fault=1e9, lambda_fault=1.0,
                        bias=0.0, n_inputs=n_inputs), seed=0)
