import numpy as np
from scipy.linalg import solve_continuous_are


class LQR:
    """
    连续时间 LQR 控制器

    系统模型：
        x_dot = A x + B u

    性能指标：
        J = ∫(x^T Q x + u^T R u) dt

    Riccati 方程：
        A^T P + P A - P B R^-1 B^T P + Q = 0

    最优反馈增益：
        K = R^-1 B^T P

    最优控制律：
        u = -K x

    若给定参考状态 x_ref，则使用状态误差：
        e = x - x_ref
        u = -K e
    """

    def __init__(
        self,
        A,
        B,
        Q,
        R,
        u_min=None,
        u_max=None,
    ):
        # =========================
        # 系统矩阵
        # =========================
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)

        # =========================
        # 权重矩阵
        # =========================
        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)

        # =========================
        # 输入限幅
        # =========================
        self.u_min = u_min
        self.u_max = u_max

        # =========================
        # 基本维度检查
        # =========================
        self.n = self.A.shape[0]
        self.m = self.B.shape[1]

        if self.A.shape != (self.n, self.n):
            raise ValueError("A 必须为 n×n 方阵")

        if self.B.shape[0] != self.n:
            raise ValueError("B 的行数必须与 A 的维度一致")

        if self.Q.shape != (self.n, self.n):
            raise ValueError("Q 必须为 n×n 矩阵")

        if self.R.shape != (self.m, self.m):
            raise ValueError("R 必须为 m×m 矩阵")

        # =========================
        # 求解连续时间代数 Riccati 方程
        #
        # A^T P + P A
        # - P B R^-1 B^T P
        # + Q = 0
        # =========================
        self.P = solve_continuous_are(
            self.A,
            self.B,
            self.Q,
            self.R,
        )

        # =========================
        # 计算 LQR 最优反馈增益
        #
        # K = R^-1 B^T P
        #
        # 使用 solve 而不是显式 inv(R)
        # =========================
        self.K = np.linalg.solve(
            self.R,
            self.B.T @ self.P,
        )

        # 闭环系统矩阵
        self.A_cl = self.A - self.B @ self.K

        # 闭环极点
        self.closed_loop_eigenvalues = np.linalg.eigvals(
            self.A_cl
        )

        self.last_error = np.zeros(self.n)
        self.last_output = np.zeros(self.m)

    def _limit_input(self, u):
        """
        控制输入限幅。

        u_min / u_max 可以是：
            None
            标量
            数组
        """
        u = np.asarray(u, dtype=float)

        if self.u_min is not None:
            u = np.maximum(u, self.u_min)

        if self.u_max is not None:
            u = np.minimum(u, self.u_max)

        return u

    def update(self, state, reference=None):
        """
        根据当前状态计算控制输入。

        参数
        ----
        state : array_like
            当前状态 x

        reference : array_like or None
            目标状态 x_ref
            若为 None，则默认目标为原点

        返回
        ----
        u :
            单输入系统返回 float
            多输入系统返回 ndarray
        """

        state = np.asarray(
            state,
            dtype=float,
        ).reshape(self.n)

        if reference is None:
            reference = np.zeros(self.n)
        else:
            reference = np.asarray(
                reference,
                dtype=float,
            ).reshape(self.n)

        # 状态误差
        #
        # e = x - x_ref
        #
        error = state - reference

        # 最优状态反馈
        #
        # u = -K e
        #
        u = -self.K @ error

        # 输入限幅
        u = self._limit_input(u)

        self.last_error = error.copy()
        self.last_output = u.copy()

        # 单输入系统直接返回标量
        if self.m == 1:
            return float(u[0])

        return u.copy()

    def info(self):
        """
        打印 LQR 参数和计算结果。
        """

        print("========== Continuous LQR ==========")

        print("\nA =")
        print(self.A)

        print("\nB =")
        print(self.B)

        print("\nQ =")
        print(self.Q)

        print("\nR =")
        print(self.R)

        print("\nP =")
        print(self.P)

        print("\nK =")
        print(self.K)

        print("\nA - B K =")
        print(self.A_cl)

        print("\nClosed-loop eigenvalues =")
        print(self.closed_loop_eigenvalues)
