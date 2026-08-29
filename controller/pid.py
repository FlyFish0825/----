class PID:
    """
    基础 PID 控制器

    用于位置控制：

        e = reference - position

        u = Kp * e
          + Ki * integral(e)
          + Kd * de/dt

    对于位置给定值不随时间变化的情况：

        de/dt = -velocity

    因此可以直接利用 Car 的速度状态，
    避免对位置误差进行数值微分。
    """

    def __init__(
        self,
        kp=1.0,
        ki=0.0,
        kd=0.0,
        dt=0.01,
        u_min=None,
        u_max=None,
        integral_min=None,
        integral_max=None,
    ):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.dt = float(dt)

        # 输出限幅
        self.u_min = u_min
        self.u_max = u_max

        # 积分项限幅
        self.integral_min = integral_min
        self.integral_max = integral_max

        self.integral = 0.0
        self.last_error = 0.0
        self.last_output = 0.0

    def reset(self):
        """清空 PID 内部状态。"""
        self.integral = 0.0
        self.last_error = 0.0
        self.last_output = 0.0

    def _limit(self, value, minimum, maximum):
        if minimum is not None:
            value = max(value, minimum)

        if maximum is not None:
            value = min(value, maximum)

        return value

    def update(self, reference, position, velocity=0.0):
        """
        计算 PID 控制输出。

        参数
        ----
        reference : float
            目标位置

        position : float
            当前位置

        velocity : float
            当前速度

        返回
        ----
        u : float
            PID 控制输出
        """

        # -------------------------
        # 1. 位置误差
        # -------------------------
        error = float(reference) - float(position)

        # -------------------------
        # 2. 比例项
        # -------------------------
        p_term = self.kp * error

        # -------------------------
        # 3. 积分项
        # -------------------------
        self.integral += error * self.dt

        self.integral = self._limit(
            self.integral,
            self.integral_min,
            self.integral_max,
        )

        i_term = self.ki * self.integral

        # -------------------------
        # 4. 微分项
        #
        # reference 为常值时：
        #
        #   e = reference - x
        #   de/dt = -dx/dt
        #
        # 所以直接使用 -velocity
        # -------------------------
        error_rate = -float(velocity)

        d_term = self.kd * error_rate

        # -------------------------
        # 5. PID 输出
        # -------------------------
        u = p_term + i_term + d_term

        # 输出限幅
        u = self._limit(
            u,
            self.u_min,
            self.u_max,
        )

        self.last_error = error
        self.last_output = u

        return u
