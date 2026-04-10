"""
PID 控制器（用于基线比较）
作用于第一个状态分量的跟踪误差
"""
import numpy as np


class PIDController:
    """
    单输入 PID 控制器

    Parameters
    ----------
    Kp : 比例增益
    Ki : 积分增益
    Kd : 微分增益
    n_states : 状态维度（PID 仅对第一维误差 e[0] 作用）
    """

    def __init__(self, Kp: float, Ki: float, Kd: float, n_states: int = 2):
        self.Kp = float(Kp)
        self.Ki = float(Ki)
        self.Kd = float(Kd)
        self.n = n_states

        self._prev_e = 0.0
        self._prev_t = None

    def reset(self):
        self._prev_e = 0.0
        self._prev_t = None

    def control(self, t: float, e_aug: np.ndarray, x: np.ndarray) -> np.ndarray:
        """
        u = Kp·e + Ki·∫e dt + Kd·ė

        使用增广误差中的 e（前半段）和 ∫e（后半段）
        e_aug = [e(n), integral_e(n)]
        """
        n = self.n
        e = e_aug[:n]        # 当前误差向量
        int_e = e_aug[n:]    # 误差积分向量

        # 微分项（有限差分近似）
        if self._prev_t is None or t <= self._prev_t:
            de_dt = 0.0
        else:
            dt = t - self._prev_t
            de_dt = (e[0] - self._prev_e) / dt

        # PID 输出（作用于主控方向）
        u_pid = -(self.Kp * e[0] + self.Ki * int_e[0] + self.Kd * de_dt)

        self._prev_e = e[0]
        self._prev_t = t

        return np.array([u_pid])
