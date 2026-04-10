"""
模糊基函数 (Fuzzy Basis Function, FBF) 网络
用于近似值函数 V(ē) ≈ Wcᵀφ(ē) 和控制策略 u(ē) ≈ Waᵀφ(ē)

FBF 结构（归一化高斯）：
    μᵢⱼ(ēⱼ) = exp(-(ēⱼ - cᵢⱼ)² / (2σᵢⱼ²))
    φᵢ(ē) = ∏ⱼ μᵢⱼ(ēⱼ) / Σₖ [∏ⱼ μₖⱼ(ēⱼ)]

梯度（商规则解析推导）：
    ∂φᵢ/∂ēⱼ = φᵢ · [-(ēⱼ - cᵢⱼ)/σᵢⱼ² - Σₖ φₖ·(-(ēⱼ - cₖⱼ)/σₖⱼ²)]
             = φᵢ · [-(ēⱼ - cᵢⱼ)/σᵢⱼ² + Σₖ φₖ·(ēⱼ - cₖⱼ)/σₖⱼ²]
"""
import numpy as np
from typing import Tuple


class FuzzyBasisFunction:
    """
    归一化高斯模糊基函数网络

    Parameters
    ----------
    centers : ndarray, shape (L, n_aug)
        各基函数的中心向量
    sigmas  : ndarray, shape (L, n_aug)
        各基函数各维度的宽度参数
    """

    def __init__(self, centers: np.ndarray, sigmas: np.ndarray):
        self.centers = np.asarray(centers, dtype=float)   # (L, d)
        self.sigmas = np.asarray(sigmas, dtype=float)     # (L, d)
        self.n_basis = centers.shape[0]
        self.n_states = centers.shape[1]

    # ─────────────────────────────────────────────────────────
    # 核心计算
    # ─────────────────────────────────────────────────────────

    def evaluate(self, e: np.ndarray) -> np.ndarray:
        """
        计算归一化基函数值 φ(ē)

        Parameters
        ----------
        e : ndarray, shape (d,)
            增广误差状态

        Returns
        -------
        phi : ndarray, shape (L,)
            归一化基函数值，满足 Σφᵢ = 1
        """
        e = np.asarray(e, dtype=float)
        # 各基函数的原始激活值 raw[i] = ∏ⱼ μᵢⱼ(eⱼ)
        diff = e - self.centers                       # (L, d)
        exp_arg = -0.5 * (diff / self.sigmas) ** 2   # (L, d)
        raw = np.exp(np.sum(exp_arg, axis=1))         # (L,)

        total = raw.sum()
        if total < 1e-300:   # 防止除零（所有基函数远离当前点）
            # 返回距离最近的基函数为1，其余为0
            idx = np.argmin(np.sum(diff ** 2, axis=1))
            phi = np.zeros(self.n_basis)
            phi[idx] = 1.0
            return phi
        return raw / total

    def gradient(self, e: np.ndarray) -> np.ndarray:
        """
        计算归一化基函数的雅可比矩阵 ∂φ/∂ē

        解析推导（商规则）：
            ∂φᵢ/∂ēⱼ = φᵢ · [-(eⱼ-cᵢⱼ)/σᵢⱼ² + Σₖ φₖ·(eⱼ-cₖⱼ)/σₖⱼ²]

        Parameters
        ----------
        e : ndarray, shape (d,)

        Returns
        -------
        dphi : ndarray, shape (L, d)
            雅可比矩阵，dphi[i,j] = ∂φᵢ/∂ēⱼ
        """
        e = np.asarray(e, dtype=float)
        phi = self.evaluate(e)                         # (L,)
        diff = e - self.centers                        # (L, d)
        sigma2 = self.sigmas ** 2                      # (L, d)

        # 每个基函数对每维的"局部对数梯度"
        # log_grad[i,j] = -(eⱼ-cᵢⱼ)/σᵢⱼ²
        log_grad = -diff / sigma2                      # (L, d)

        # Σₖ φₖ · log_grad[k,j]  →  shape (d,)
        weighted_sum = phi @ log_grad                  # (d,)

        # ∂φᵢ/∂ēⱼ = φᵢ · (log_grad[i,j] - weighted_sum[j])
        dphi = phi[:, None] * (log_grad - weighted_sum[None, :])  # (L, d)
        return dphi

    def batch_evaluate(self, E: np.ndarray) -> np.ndarray:
        """
        批量计算 φ(ē)，向量化加速

        Parameters
        ----------
        E : ndarray, shape (N, d)

        Returns
        -------
        Phi : ndarray, shape (N, L)
        """
        N = E.shape[0]
        Phi = np.zeros((N, self.n_basis))
        for k in range(N):
            Phi[k] = self.evaluate(E[k])
        return Phi

    # ─────────────────────────────────────────────────────────
    # 工厂方法：自动生成均匀网格中心
    # ─────────────────────────────────────────────────────────

    @classmethod
    def create_uniform(
        cls,
        n_basis: int,
        e_min: np.ndarray,
        e_max: np.ndarray,
        sigma_scale: float = 1.5,
    ) -> 'FuzzyBasisFunction':
        """
        在误差范围内创建均匀分布的 FBF 网络

        采用 LHS（超立方体采样）生成均匀覆盖的中心点，
        对于高维增广状态比纯网格效率更高。

        Parameters
        ----------
        n_basis     : 基函数数量 L
        e_min       : 各维度最小值, shape (d,)
        e_max       : 各维度最大值, shape (d,)
        sigma_scale : σ = sigma_scale × 间距（控制重叠程度）

        Returns
        -------
        FuzzyBasisFunction
        """
        e_min = np.asarray(e_min, dtype=float)
        e_max = np.asarray(e_max, dtype=float)
        d = len(e_min)

        # 均匀随机采样（固定种子保证可重复）
        rng = np.random.default_rng(0)
        centers = rng.uniform(e_min, e_max, size=(n_basis, d))

        # σ 基于平均间距估计
        ranges = e_max - e_min
        mean_spacing = ranges / (n_basis ** (1.0 / d))
        sigma_vec = sigma_scale * mean_spacing
        sigmas = np.tile(sigma_vec, (n_basis, 1))

        return cls(centers=centers, sigmas=sigmas)
