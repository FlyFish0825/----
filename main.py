import numpy as np
import matplotlib.pyplot as plt

from model.car import Car
from controller.lqr import LQR


def main():

    # ==========================================================
    # 1. 仿真参数
    # ==========================================================
    dt = 0.01
    T = 10.0

    # ==========================================================
    # 2. 创建受控对象
    #
    # 默认系统：
    #
    #   x_ddot + x_dot + x = u
    #
    # 初始状态：
    #
    #   x(0)     = 1
    #   x_dot(0) = 0
    #
    # ==========================================================
    car = Car(
        wn=1.0,
        zeta=0.5,
        gain=1.0,
        dt=dt,
        x0=[1.0, 0.0],
        u_min=-10.0,
        u_max=10.0,
    )

    # ==========================================================
    # 3. LQR 权重矩阵
    #
    # 状态：
    #
    #   X = [position, velocity]^T
    #
    # Q:
    #   Q[0,0] -> 位置权重
    #   Q[1,1] -> 速度权重
    #
    # R:
    #   控制输入权重
    #
    # ==========================================================
    Q = np.array([
        [10.0, 0.0],
        [0.0, 1.0],
    ])

    R = np.array([
        [1.0]
    ])

    # ==========================================================
    # 4. 创建 LQR 控制器
    # ==========================================================
    lqr = LQR(
        A=car.A,
        B=car.B,
        Q=Q,
        R=R,
        u_min=-10.0,
        u_max=10.0,
    )

    # 打印 LQR 计算结果
    lqr.info()

    # ==========================================================
    # 5. 数据记录
    # ==========================================================
    time_data = []
    position_data = []
    velocity_data = []
    control_data = []

    # ==========================================================
    # 6. 闭环仿真
    # ==========================================================
    while car.time < T:

        # 当前状态
        x = car.state

        # ------------------------------------------
        # LQR 控制
        #
        # u = -Kx
        # ------------------------------------------
        u = lqr.update(x)

        # 受控对象向前运行一步
        car.step(u)

        # 保存数据
        time_data.append(car.time)
        position_data.append(car.position)
        velocity_data.append(car.velocity)
        control_data.append(u)

    # ==========================================================
    # 7. 绘制位置
    # ==========================================================
    plt.figure()

    plt.plot(
        time_data,
        position_data,
        label="Position",
    )

    plt.axhline(
        0.0,
        linestyle="--",
        label="Reference",
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Position")

    plt.title("LQR Position Response")

    plt.grid()
    plt.legend()

    # ==========================================================
    # 8. 绘制速度
    # ==========================================================
    plt.figure()

    plt.plot(
        time_data,
        velocity_data,
        label="Velocity",
    )

    plt.axhline(
        0.0,
        linestyle="--",
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Velocity")

    plt.title("LQR Velocity Response")

    plt.grid()
    plt.legend()

    # ==========================================================
    # 9. 绘制控制输入
    # ==========================================================
    plt.figure()

    plt.plot(
        time_data,
        control_data,
        label="Control Input u",
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Control Input")

    plt.title("LQR Control Input")

    plt.grid()
    plt.legend()

    # ==========================================================
    # 10. 显示图像
    # ==========================================================
    plt.show()


if __name__ == "__main__":
    main()