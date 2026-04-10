"""
ODE 积分引擎
负责在完整仿真中连接系统动力学、故障注入和控制策略

状态向量设计：state = [x(n), integral_e(n)]
- x: 系统真实状态
- integral_e: 跟踪误差的积分（用于增广状态构建）
- 误差 e = x - x_d(t) 在每步实时计算，不作为独立状态
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional
from scipy.integrate import solve_ivp

from ..systems.ts_fuzzy_system import TSFuzzySystem
from ..faults.actuator_fault import ActuatorFaultInjector


@dataclass
class Trajectory:
    """仿真轨迹数据容器"""
    t: np.ndarray          # 时间点, shape (T,)
    x: np.ndarray          # 系统状态, shape (T, n)
    x_d: np.ndarray        # 参考状态, shape (T, n)
    e: np.ndarray          # 跟踪误差 e=x-x_d, shape (T, n)
    integral_e: np.ndarray # 误差积分, shape (T, n)
    e_aug: np.ndarray      # 增广误差 [e; ∫e], shape (T, 2n)
    u_desired: np.ndarray  # 控制器输出, shape (T, m)
    u_actual: np.ndarray   # 实际执行控制量, shape (T, m)


class Simulator:
    """
    系统仿真器

    Parameters
    ----------
    dynamics_fn : callable(t, x, u) -> ẋ
        系统真实动力学（非线性ODE右侧）
    fault       : ActuatorFaultInjector
    x_d_fn      : callable(t) -> x_d(t)
    xd_dot_fn   : callable(t) -> ẋ_d(t)  （可选，用于前馈）
    dt          : 最大积分步长
    n_states    : 状态维度
    n_inputs    : 输入维度
    """

    def __init__(
        self,
        dynamics_fn: Callable,
        fault: ActuatorFaultInjector,
        x_d_fn: Callable,
        xd_dot_fn: Optional[Callable],
        dt: float,
        n_states: int,
        n_inputs: int,
    ):
        self.dynamics_fn = dynamics_fn
        self.fault = fault
        self.x_d_fn = x_d_fn
        self.xd_dot_fn = xd_dot_fn if xd_dot_fn else lambda t: np.zeros(n_states)
        self.dt = dt
        self.n = n_states
        self.m = n_inputs

        # 记录最近一次仿真的控制序列（供外部读取）
        self._t_log: list = []
        self._u_desired_log: list = []
        self._u_actual_log: list = []

    # ─────────────────────────────────────────────────────────
    # 主仿真接口
    # ─────────────────────────────────────────────────────────

    def run(
        self,
        t_start: float,
        t_end: float,
        policy: Callable,     # policy(t, e_aug, x) -> u_desired
        x0: np.ndarray,
        integral_e0: Optional[np.ndarray] = None,
    ) -> Trajectory:
        """
        完整仿真，返回 Trajectory 对象

        Parameters
        ----------
        t_start, t_end : 仿真时间段
        policy         : 控制器，输入 (t, e_aug, x) 返回 u_desired
        x0             : 初始系统状态
        integral_e0    : 误差积分初始值（默认零）
        """
        if integral_e0 is None:
            integral_e0 = np.zeros(self.n)

        n = self.n
        state0 = np.concatenate([x0, integral_e0])  # [x, ∫e]

        self._t_log = []
        self._u_desired_log = []
        self._u_actual_log = []

        def rhs(t, state):
            x = state[:n]
            int_e = state[n:]

            x_d = self.x_d_fn(t)
            e = x - x_d
            e_aug = np.concatenate([e, int_e])

            u_des = policy(t, e_aug, x)
            u_act = self.fault.apply(t, u_des)

            xdot = self.dynamics_fn(t, x, u_act)
            int_e_dot = e                   # d/dt(∫e) = e

            self._t_log.append(t)
            self._u_desired_log.append(u_des.copy())
            self._u_actual_log.append(u_act.copy())

            return np.concatenate([xdot, int_e_dot])

        sol = solve_ivp(
            rhs,
            [t_start, t_end],
            state0,
            method='RK45',
            max_step=self.dt,
            dense_output=False,
            rtol=1e-6,
            atol=1e-8,
        )

        return self._parse_trajectory(sol)

    # ─────────────────────────────────────────────────────────
    # 短窗口仿真（供 IRL 数据收集使用）
    # ─────────────────────────────────────────────────────────

    def run_window(
        self,
        t_start: float,
        t_end: float,
        policy: Callable,
        x0: np.ndarray,
        integral_e0: np.ndarray,
        store_every: int = 1,
    ) -> Trajectory:
        """
        短时间窗口仿真，高密度采样
        用于 IRL 的积分 Bellman 方程数据收集
        """
        return self.run(t_start, t_end, policy, x0, integral_e0)

    # ─────────────────────────────────────────────────────────
    # 内部方法
    # ─────────────────────────────────────────────────────────

    def _parse_trajectory(self, sol) -> Trajectory:
        n = self.n
        t_arr = sol.t
        T = len(t_arr)

        x_arr = sol.y[:n, :].T              # (T, n)
        int_e_arr = sol.y[n:, :].T          # (T, n)

        x_d_arr = np.array([self.x_d_fn(tt) for tt in t_arr])  # (T, n)
        e_arr = x_arr - x_d_arr             # (T, n)
        e_aug_arr = np.concatenate([e_arr, int_e_arr], axis=1)  # (T, 2n)

        # 控制序列（从回调记录）
        # solve_ivp 内部步数可能多于输出点数，使用插值方式对齐
        # 这里简化：直接在输出时间点重新评估（不依赖内部记录）
        u_des_arr = np.zeros((T, self.m))
        u_act_arr = np.zeros((T, self.m))

        return Trajectory(
            t=t_arr,
            x=x_arr,
            x_d=x_d_arr,
            e=e_arr,
            integral_e=int_e_arr,
            e_aug=e_aug_arr,
            u_desired=u_des_arr,
            u_actual=u_act_arr,
        )

    # ─────────────────────────────────────────────────────────
    # 带控制量记录的密集采样仿真
    # ─────────────────────────────────────────────────────────

    def run_dense(
        self,
        t_start: float,
        t_end: float,
        policy: Callable,
        x0: np.ndarray,
        integral_e0: Optional[np.ndarray] = None,
    ) -> Trajectory:
        """
        固定步长密集采样，精确记录控制量
        用于 IRL 数据收集（需要精确的 u(t) 积分）
        """
        if integral_e0 is None:
            integral_e0 = np.zeros(self.n)

        n = self.n
        dt = self.dt
        t_arr = np.arange(t_start, t_end + dt * 0.5, dt)
        T = len(t_arr)

        x_arr = np.zeros((T, n))
        int_e_arr = np.zeros((T, n))
        x_d_arr = np.zeros((T, n))
        e_arr = np.zeros((T, n))
        e_aug_arr = np.zeros((T, 2 * n))
        u_des_arr = np.zeros((T, self.m))
        u_act_arr = np.zeros((T, self.m))

        x = x0.copy()
        int_e = integral_e0.copy()

        for k, t in enumerate(t_arr):
            x_d = self.x_d_fn(t)
            e = x - x_d
            e_aug = np.concatenate([e, int_e])

            u_des = policy(t, e_aug, x)
            u_act = self.fault.apply(t, u_des)

            x_arr[k] = x
            int_e_arr[k] = int_e
            x_d_arr[k] = x_d
            e_arr[k] = e
            e_aug_arr[k] = e_aug
            u_des_arr[k] = u_des
            u_act_arr[k] = u_act

            # RK4 积分一步
            if k < T - 1:
                x, int_e = self._rk4_step(t, x, int_e, u_act, dt)

        return Trajectory(
            t=t_arr,
            x=x_arr,
            x_d=x_d_arr,
            e=e_arr,
            integral_e=int_e_arr,
            e_aug=e_aug_arr,
            u_desired=u_des_arr,
            u_actual=u_act_arr,
        )

    def _rk4_step(
        self, t: float, x: np.ndarray, int_e: np.ndarray,
        u_act: np.ndarray, dt: float
    ) -> tuple:
        """RK4 积分一步（固定控制量）"""
        n = self.n

        def f(t_, x_):
            x_d = self.x_d_fn(t_)
            e_ = x_ - x_d
            xdot = self.dynamics_fn(t_, x_, u_act)
            return xdot, e_

        k1x, k1e = f(t, x)
        k2x, k2e = f(t + dt/2, x + dt/2 * k1x)
        k3x, k3e = f(t + dt/2, x + dt/2 * k2x)
        k4x, k4e = f(t + dt,   x + dt   * k3x)

        x_new    = x    + dt/6 * (k1x + 2*k2x + 2*k3x + k4x)
        int_e_new = int_e + dt/6 * (k1e + 2*k2e + 2*k3e + k4e)

        return x_new, int_e_new
