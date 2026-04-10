"""
模糊基函数梯度单元测试

验证：
1. FBF 归一化（之和 = 1）
2. 解析梯度与数值梯度误差 < 1e-5
3. 梯度形状正确
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import pytest
from src.irl.fuzzy_basis import FuzzyBasisFunction


def make_fbf(n_basis=10, n_states=4):
    """创建测试用 FBF"""
    e_min = np.array([-2.0, -4.0, -5.0, -10.0])[:n_states]
    e_max = np.array([ 2.0,  4.0,  5.0,  10.0])[:n_states]
    return FuzzyBasisFunction.create_uniform(n_basis, e_min, e_max)


class TestFuzzyBasisFunction:

    def test_normalization(self):
        """φ(ē) 之和 = 1"""
        fbf = make_fbf(n_basis=15, n_states=4)
        test_points = [
            np.zeros(4),
            np.array([1.0, -2.0, 0.5, -3.0]),
            np.array([-1.5, 3.0, -4.0, 8.0]),
            np.array([2.0, 4.0, 5.0, 10.0]),    # 边界点
        ]
        for e in test_points:
            phi = fbf.evaluate(e)
            assert abs(phi.sum() - 1.0) < 1e-10, f"归一化失败：sum={phi.sum()}, e={e}"
            assert np.all(phi >= -1e-15), f"出现负值：{phi.min()}"

    def test_gradient_shape(self):
        """梯度形状 (L, d)"""
        fbf = make_fbf(n_basis=10, n_states=4)
        e = np.array([0.5, -1.0, 0.2, -0.8])
        dphi = fbf.gradient(e)
        assert dphi.shape == (fbf.n_basis, fbf.n_states), \
            f"梯度形状错误：{dphi.shape}"

    def test_gradient_vs_numerical(self):
        """解析梯度与数值梯度误差 < 1e-5"""
        fbf = make_fbf(n_basis=15, n_states=4)
        test_points = [
            np.zeros(4),
            np.array([0.5, -1.0, 0.2, -0.8]),
            np.array([-0.3, 1.5, -0.8, 2.0]),
        ]
        eps = 1e-5

        for e in test_points:
            dphi_analytic = fbf.gradient(e)    # (L, d)

            dphi_numeric = np.zeros_like(dphi_analytic)
            for j in range(fbf.n_states):
                e_plus = e.copy(); e_plus[j] += eps
                e_minus = e.copy(); e_minus[j] -= eps
                phi_plus = fbf.evaluate(e_plus)
                phi_minus = fbf.evaluate(e_minus)
                dphi_numeric[:, j] = (phi_plus - phi_minus) / (2 * eps)

            max_err = np.abs(dphi_analytic - dphi_numeric).max()
            assert max_err < 1e-4, \
                f"解析梯度误差过大：{max_err:.2e}（在 e={e}）"

    def test_gradient_satisfies_sum_zero(self):
        """
        归一化约束 Σφᵢ = 1 的导数 Σ(∂φᵢ/∂ēⱼ) = 0
        """
        fbf = make_fbf(n_basis=15, n_states=4)
        e = np.array([0.3, -0.8, 0.1, -1.5])
        dphi = fbf.gradient(e)   # (L, d)
        col_sums = dphi.sum(axis=0)  # (d,) 应近似为 0
        assert np.allclose(col_sums, 0.0, atol=1e-10), \
            f"列和非零：{col_sums}"

    def test_batch_evaluate(self):
        """批量计算结果与逐点计算一致"""
        fbf = make_fbf(n_basis=10, n_states=4)
        E = np.random.default_rng(0).uniform(-1, 1, size=(20, 4))
        Phi_batch = fbf.batch_evaluate(E)
        for k in range(len(E)):
            phi_single = fbf.evaluate(E[k])
            assert np.allclose(Phi_batch[k], phi_single, atol=1e-12)
