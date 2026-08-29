import numpy as np


class Car:
    """
    经典二阶受控对象 + 扰动/采样误差实验接口

    连续时间模型：

        x_ddot + 2*zeta*wn*x_dot + wn^2*x
        = gain*u + disturbance_gain*d

    状态：

        state[0] = x       位置
        state[1] = x_dot   速度

    状态空间：

        X_dot = A X + B u + E d

    其中：

        A = [[0, 1],
             [-wn^2, -2*zeta*wn]]

        B = [[0],
             [gain]]

        E = [[0],
             [disturbance_gain]]

    默认参数：

        wn   = 1.0
        zeta = 0.5
        gain = 1.0

    对应：

        x_ddot + x_dot + x = u + d

    ----------------------------------------------------------------
    真实状态与测量状态
    ----------------------------------------------------------------

    self.state
        表示仿真中的“真实状态”。

    sample_state()
        表示传感器实际采样到的状态，可加入：

        1. 固定测量偏置 bias
        2. 高斯随机噪声 noise
        3. 量化误差 quantization

    注意：
        测量误差不会直接修改真实状态 self.state。
        控制器可以选择使用真实状态或采样状态进行控制。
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
        disturbance=0.0,
        disturbance_gain=1.0,
        disturbance_enabled=False,
        measurement_bias=None,
        measurement_noise_std=None,
        quantization=None,
        random_seed=None,
    ):
        # ==========================================================
        # 1. 系统参数
        # ==========================================================
        self.wn = float(wn)
        self.zeta = float(zeta)
        self.gain = float(gain)
        self.dt = float(dt)

        # ==========================================================
        # 2. 控制输入限制
        # ==========================================================
        self.u_min = u_min
        self.u_max = u_max

        # ==========================================================
        # 3. 连续时间状态空间矩阵
        # ==========================================================
        self.A = np.array([
            [0.0, 1.0],
            [-self.wn**2, -2.0 * self.zeta * self.wn]
        ])

        self.B = np.array([
            [0.0],
            [self.gain]
        ])

        self.C = np.array([
            [1.0, 0.0]
        ])

        self.D = np.array([
            [0.0]
        ])

        # 外部扰动通道：
        #
        # X_dot = A X + B u + E d
        #
        self.disturbance_gain = float(disturbance_gain)

        self.E = np.array([
            [0.0],
            [self.disturbance_gain]
        ])

        # ==========================================================
        # 4. 初始状态
        # ==========================================================
        if x0 is None:
            x0 = [0.0, 0.0]

        self.initial_state = np.asarray(
            x0,
            dtype=float,
        ).reshape(2)

        self.state = self.initial_state.copy()
        self.time = 0.0

        # ==========================================================
        # 5. 外部恒定扰动
        # ==========================================================
        self.disturbance = float(disturbance)
        self.disturbance_enabled = bool(disturbance_enabled)

        # ==========================================================
        # 6. 测量误差参数
        # ==========================================================
        if measurement_bias is None:
            measurement_bias = [0.0, 0.0]

        if measurement_noise_std is None:
            measurement_noise_std = [0.0, 0.0]

        self.measurement_bias = np.asarray(
            measurement_bias,
            dtype=float,
        ).reshape(2)

        self.measurement_noise_std = np.asarray(
            measurement_noise_std,
            dtype=float,
        ).reshape(2)

        # quantization:
        #
        # None            -> 不量化
        # [0.01, 0.02]    -> 位置/速度最小分辨率
        #
        if quantization is None:
            self.quantization = None
        else:
            q = np.asarray(
                quantization,
                dtype=float,
            )

            if q.ndim == 0:
                q = np.array([float(q), float(q)])

            q = q.reshape(2)

            if np.any(q <= 0.0):
                raise ValueError("quantization 必须大于 0")

            self.quantization = q

        # 随机数发生器
        self.rng = np.random.default_rng(random_seed)

        # ==========================================================
        # 7. 最近一次运行/测量信息
        # ==========================================================
        self.last_u_command = 0.0
        self.last_u_applied = 0.0
        self.last_disturbance = 0.0

        self.last_measurement = self.state.copy()
        self.last_measurement_error = np.zeros(2)

    # ==============================================================
    # 动力学
    # ==============================================================
    def dynamics(self, state, u):
        """
        计算连续时间状态导数：

            X_dot = A X + B u + E d

        其中 d 为外部恒定扰动。
        """

        state = np.asarray(
            state,
            dtype=float,
        ).reshape(2)

        u = float(u)

        if self.disturbance_enabled:
            d = self.disturbance
        else:
            d = 0.0

        dx = (
            self.A @ state
            + self.B.flatten() * u
            + self.E.flatten() * d
        )

        return dx

    # ==============================================================
    # 输入限幅
    # ==============================================================
    def limit_input(self, u):
        """对控制输入进行限幅。"""

        u = float(u)

        if self.u_min is not None:
            u = max(u, self.u_min)

        if self.u_max is not None:
            u = min(u, self.u_max)

        return u

    # ==============================================================
    # RK4 数值积分
    # ==============================================================
    def _rk4(self, u):
        """四阶 Runge-Kutta 积分。"""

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

        return x + dt / 6.0 * (
            k1
            + 2.0 * k2
            + 2.0 * k3
            + k4
        )

    # ==============================================================
    # 系统向前运行一步
    # ==============================================================
    def step(self, u):
        """
        输入控制量 u，系统向前运行一个 dt。

        返回：
            更新后的真实状态
        """

        self.last_u_command = float(u)

        # 控制输入限幅
        u_applied = self.limit_input(u)

        self.last_u_applied = u_applied

        if self.disturbance_enabled:
            self.last_disturbance = self.disturbance
        else:
            self.last_disturbance = 0.0

        # 数值积分
        self.state = self._rk4(u_applied)

        # 时间推进
        self.time += self.dt

        return self.state.copy()

    # ==============================================================
    # 真实输出
    # ==============================================================
    def output(self, u=0.0):
        """
        返回真实系统输出：

            y = Cx + Du

        当前默认输出为位置。
        """

        y = (
            self.C @ self.state
            + self.D.flatten() * float(u)
        )

        return float(y[0])

    # ==============================================================
    # 采样 / 测量模型
    # ==============================================================
    def sample_state(
        self,
        add_bias=True,
        add_noise=True,
        add_quantization=True,
    ):
        """
        对当前真实状态进行一次“传感器采样”。

        测量模型：

            x_meas = x_true + bias + noise

        若启用量化，则再执行：

            x_meas = round(x_meas / resolution) * resolution

        参数
        ----
        add_bias:
            是否加入固定测量偏置

        add_noise:
            是否加入高斯随机噪声

        add_quantization:
            是否加入量化误差

        返回
        ----
        measurement:
            采样得到的状态 [position, velocity]
        """

        measurement = self.state.copy()

        # ----------------------------------------------------------
        # 1. 固定偏置
        # ----------------------------------------------------------
        if add_bias:
            measurement += self.measurement_bias

        # ----------------------------------------------------------
        # 2. 随机高斯噪声
        # ----------------------------------------------------------
        if add_noise:
            noise = self.rng.normal(
                loc=0.0,
                scale=self.measurement_noise_std,
                size=2,
            )

            measurement += noise

        # ----------------------------------------------------------
        # 3. 量化误差
        # ----------------------------------------------------------
        if add_quantization and self.quantization is not None:
            measurement = (
                np.round(measurement / self.quantization)
                * self.quantization
            )

        self.last_measurement = measurement.copy()

        self.last_measurement_error = (
            measurement - self.state
        )

        return measurement.copy()

    def sample_position(self, **kwargs):
        """采样当前位置。"""
        return float(
            self.sample_state(**kwargs)[0]
        )

    def sample_velocity(self, **kwargs):
        """采样当前速度。"""
        return float(
            self.sample_state(**kwargs)[1]
        )

    def sample_output(self, **kwargs):
        """
        对输出进行采样。

        当前 C = [1, 0]，因此返回采样位置。
        """

        measurement = self.sample_state(**kwargs)

        y = self.C @ measurement

        return float(y[0])

    def get_measurement_error(self):
        """
        返回最近一次采样误差：

            error = measured_state - true_state
        """

        return self.last_measurement_error.copy()

    # ==============================================================
    # 测量误差配置
    # ==============================================================
    def set_measurement_bias(
        self,
        position_bias=0.0,
        velocity_bias=0.0,
    ):
        """
        设置固定测量偏置。
        """

        self.measurement_bias = np.array([
            position_bias,
            velocity_bias,
        ], dtype=float)

    def set_measurement_noise(
        self,
        position_std=0.0,
        velocity_std=0.0,
    ):
        """
        设置高斯测量噪声标准差。
        """

        if position_std < 0.0 or velocity_std < 0.0:
            raise ValueError("噪声标准差不能小于 0")

        self.measurement_noise_std = np.array([
            position_std,
            velocity_std,
        ], dtype=float)

    def set_quantization(
        self,
        position_resolution=None,
        velocity_resolution=None,
    ):
        """
        设置传感器量化分辨率。

        例如：

            car.set_quantization(
                position_resolution=0.01,
                velocity_resolution=0.02
            )

        表示位置最小分辨率为 0.01，
        速度最小分辨率为 0.02。

        两个参数都为 None 时关闭量化。
        """

        if (
            position_resolution is None
            and velocity_resolution is None
        ):
            self.quantization = None
            return

        if position_resolution is None:
            position_resolution = velocity_resolution

        if velocity_resolution is None:
            velocity_resolution = position_resolution

        if (
            position_resolution <= 0.0
            or velocity_resolution <= 0.0
        ):
            raise ValueError("量化分辨率必须大于 0")

        self.quantization = np.array([
            position_resolution,
            velocity_resolution,
        ], dtype=float)

    def clear_measurement_error(self):
        """
        清除所有测量误差设置：

            bias = 0
            noise = 0
            quantization = None
        """

        self.measurement_bias[:] = 0.0
        self.measurement_noise_std[:] = 0.0
        self.quantization = None

    def set_random_seed(self, seed):
        """重新设置测量噪声随机种子。"""
        self.rng = np.random.default_rng(seed)

    # ==============================================================
    # 外部恒定扰动配置
    # ==============================================================
    def set_constant_disturbance(
        self,
        disturbance,
        enable=True,
    ):
        """
        设置外部恒定扰动 d。

        系统模型：

            X_dot = A X + B u + E d

        默认 disturbance_gain = 1，
        因此：

            x_ddot + 2*zeta*wn*x_dot + wn^2*x
            = gain*u + d
        """

        self.disturbance = float(disturbance)
        self.disturbance_enabled = bool(enable)

    def enable_disturbance(self):
        """启用已经设置好的恒定扰动。"""
        self.disturbance_enabled = True

    def disable_disturbance(self):
        """
        暂时关闭扰动，但保留 disturbance 数值。
        """
        self.disturbance_enabled = False

    def clear_disturbance(self):
        """
        清除并关闭外部扰动。
        """
        self.disturbance = 0.0
        self.disturbance_enabled = False

    # ==============================================================
    # 状态属性
    # ==============================================================
    @property
    def position(self):
        """真实位置。"""
        return float(self.state[0])

    @property
    def velocity(self):
        """真实速度。"""
        return float(self.state[1])

    @property
    def true_state(self):
        """返回真实状态副本。"""
        return self.state.copy()

    # ==============================================================
    # 重置系统
    # ==============================================================
    def reset(
        self,
        x0=None,
        reset_measurement_history=True,
    ):
        """
        重置受控对象。

        注意：
            reset() 不会清除扰动和测量误差配置，
            便于重复进行相同实验。
        """

        if x0 is None:
            self.state = self.initial_state.copy()
        else:
            self.state = np.asarray(
                x0,
                dtype=float,
            ).reshape(2)

        self.time = 0.0

        self.last_u_command = 0.0
        self.last_u_applied = 0.0
        self.last_disturbance = 0.0

        if reset_measurement_history:
            self.last_measurement = self.state.copy()
            self.last_measurement_error = np.zeros(2)

        return self.state.copy()

    # ==============================================================
    # 打印系统信息
    # ==============================================================
    def info(self):
        """打印受控对象当前配置。"""

        print("========== 二阶受控对象 ==========")

        print(f"自然频率 wn        = {self.wn}")
        print(f"阻尼比 zeta        = {self.zeta}")
        print(f"输入增益 gain      = {self.gain}")
        print(f"仿真步长 dt        = {self.dt}")

        print("\nA =")
        print(self.A)

        print("\nB =")
        print(self.B)

        print("\nE =")
        print(self.E)

        print("\nC =")
        print(self.C)

        print("\nD =")
        print(self.D)

        print("\n当前真实状态 =")
        print(self.state)

        print("\n外部扰动：")
        print(f"disturbance         = {self.disturbance}")
        print(f"disturbance_enabled = {self.disturbance_enabled}")

        print("\n测量偏置 =")
        print(self.measurement_bias)

        print("\n测量噪声标准差 =")
        print(self.measurement_noise_std)

        print("\n量化分辨率 =")
        print(self.quantization)
