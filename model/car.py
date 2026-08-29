import numpy as np


class Car:
    """
    经典二阶受控对象

    系统模型：
        x_ddot + 2*zeta*wn*x_dot + wn^2*x = gain*u

    状态：
        state[0] = x      位置
        state[1] = x_dot  速度

    状态空间：
        X_dot = A X + B u

    默认参数：
        wn   = 1.0
        zeta = 0.5
        gain = 1.0

    对应：
        x_ddot + x_dot + x = u
    """

    def __init__(
        self,
        wn=1.0,
        zeta=0.5,
        gain=1.0,
        dt=0.01,
        x0=None,
        u_min=None,
        u_max=None,
    ):
        # =========================
        # 系统参数
        # =========================
        self.wn = wn
        self.zeta = zeta
        self.gain = gain

        # 仿真步长
        self.dt = dt

        # 控制输入限制
        self.u_min = u_min
        self.u_max = u_max

        # =========================
        # 连续时间状态空间矩阵
        #
        # x_dot = A x + B u
        # =========================
        self.A = np.array([
            [0.0, 1.0],
            [-wn**2, -2.0 * zeta * wn]
        ])

        self.B = np.array([
            [0.0],
            [gain]
        ])

        self.C = np.array([
            [1.0, 0.0]
        ])

        self.D = np.array([
            [0.0]
        ])

        # =========================
        # 初始状态
        # =========================
        if x0 is None:
            x0 = [0.0, 0.0]

        self.initial_state = np.array(x0, dtype=float)

        self.state = self.initial_state.copy()

        self.time = 0.0

    # ==========================================================
    # 连续系统动力学
    # ==========================================================
    def dynamics(self, state, u):
        """
        计算：

            dx/dt = A*x + B*u
        """

        state = np.asarray(state, dtype=float)

        u = float(u)

        dx = self.A @ state + self.B.flatten() * u

        return dx

    # ==========================================================
    # 控制输入限幅
    # ==========================================================
    def limit_input(self, u):
        """
        对控制输入进行限幅
        """

        u = float(u)

        if self.u_min is not None:
            u = max(u, self.u_min)

        if self.u_max is not None:
            u = min(u, self.u_max)

        return u

    # ==========================================================
    # RK4 数值积分
    # ==========================================================
    def _rk4(self, u):
        """
        四阶 Runge-Kutta 积分

        用于计算一个 dt 后的新状态
        """

        dt = self.dt
        x = self.state

        k1 = self.dynamics(x, u)

        k2 = self.dynamics(
            x + 0.5 * dt * k1,
            u
        )

        k3 = self.dynamics(
            x + 0.5 * dt * k2,
            u
        )

        k4 = self.dynamics(
            x + dt * k3,
            u
        )

        x_next = x + dt / 6.0 * (
            k1
            + 2.0 * k2
            + 2.0 * k3
            + k4
        )

        return x_next

    # ==========================================================
    # 系统运行一步
    # ==========================================================
    def step(self, u):
        """
        输入控制量 u

        系统向前运行一个 dt

        返回：
            当前状态
        """

        # 输入限幅
        u = self.limit_input(u)

        # 数值积分
        self.state = self._rk4(u)

        # 时间推进
        self.time += self.dt

        return self.state.copy()

    # ==========================================================
    # 获取输出
    # ==========================================================
    def output(self, u=0.0):
        """
        y = Cx + Du
        """

        y = self.C @ self.state + self.D.flatten() * u

        return float(y[0])

    # ==========================================================
    # 获取位置
    # ==========================================================
    @property
    def position(self):
        return self.state[0]

    # ==========================================================
    # 获取速度
    # ==========================================================
    @property
    def velocity(self):
        return self.state[1]

    # ==========================================================
    # 重置系统
    # ==========================================================
    def reset(self, x0=None):
        """
        重置受控对象
        """

        if x0 is None:
            self.state = self.initial_state.copy()
        else:
            self.state = np.array(x0, dtype=float)

        self.time = 0.0

        return self.state.copy()

    # ==========================================================
    # 打印系统信息
    # ==========================================================
    def info(self):

        print("========== 二阶受控对象 ==========")

        print(f"自然频率 wn = {self.wn}")
        print(f"阻尼比 zeta = {self.zeta}")
        print(f"输入增益 gain = {self.gain}")
        print(f"仿真步长 dt = {self.dt}")

        print("\nA =")
        print(self.A)

        print("\nB =")
        print(self.B)

        print("\nC =")
        print(self.C)

        print("\nD =")
        print(self.D)

        print("\n当前状态 =")
        print(self.state)